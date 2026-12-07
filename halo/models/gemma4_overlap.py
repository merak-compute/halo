"""Gemma 4's decoder layer with its dense MLP beside the routed experts' communication."""

# Every Gemma 4 MoE layer runs a dense ``Gemma4TextMLP`` and the routed experts on the same normed input, and adds
# their post-normed outputs. Upstream runs the MLP first, then the router, the DeepEP dispatch, the expert FFN and the
# combine; the dispatch and combine leave most SMs idle. Here the MLP and its post-norm run on a side stream, launched
# right before the router, so they fill those SMs. Autograd runs each backward node on the stream its forward ran on,
# so the MLP's backward also runs beside the experts' (the combine's backward is a dispatch, the dispatch's a combine).
# Every op takes the same inputs in the same dtype as upstream, so the results are the same.
# ``HALO_GEMMA4_MLP_OVERLAP=0`` turns it off.

from __future__ import annotations

import functools

import torch

from halo.env import env_flag, env_int, gemma4_short_row_min_seq

_PATCHED_ATTR = "_halo_mlp_overlap"
_side_streams: dict[int, torch.cuda.Stream] = {}


def gemma4_mlp_overlap_enabled() -> bool:
    """``HALO_GEMMA4_MLP_OVERLAP=0`` turns it off. On the current stack (deferred expert weight grads) it no longer
    measures faster (8192x1 0.777 vs 0.776 s, 4096x2 0.748 vs 0.747; j000242), but it is what every judged run so far
    trained with (8192x1 loss means 1.4045-1.4101 on the scoring machine), so it stays. FSDP2's decoder-unit
    post-backward waits on the side stream via :func:`wait_mlp_overlap_stream` before reduce-scattering or resharding
    the dense MLP's weights and gradients."""
    return env_flag("HALO_GEMMA4_MLP_OVERLAP", True)


def gemma4_mlp_overlap_min_tokens() -> int:
    """Tokens per rank from which the side stream pays: measured (8x H200, Gemma 4 26B EP8) 6% faster at 8,192 and 3%
    slower at 2,048, where the dense MLP is too short to fill the dispatch and the stream joins cost host time."""
    return env_int("HALO_GEMMA4_MLP_OVERLAP_MIN_TOKENS", 4096)


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    index = device.index if device.index is not None else torch.cuda.current_device()
    stream = _side_streams.get(index)
    if stream is None:
        stream = _side_streams[index] = torch.cuda.Stream(device=index)
    return stream


def wait_mlp_overlap_stream(device: torch.device | None = None) -> None:
    """Make ``device``'s current stream wait on the MLP overlap side stream, if one has been created on that device.

    Dense MLP backward ops (including weight-gradient GEMMs and ``AccumulateGrad``) execute on ``_side_stream``.
    FSDP2's ``post_backward`` synchronizes its reduce-scatter stream only with the main stream, so calling this at the
    start of each decoder unit's ``post_backward`` ensures every side-stream gradient write is visible before FSDP2
    reduces, accumulates, or reshards."""
    if not _side_streams:
        return
    if device is not None and device.type != "cuda":
        return
    index = device.index if device is not None and device.index is not None else torch.cuda.current_device()
    side = _side_streams.get(index)
    if side is not None:
        torch.cuda.current_stream(index).wait_stream(side)


def _overlapped_forward(original):
    @functools.wraps(original)
    def forward(
        self,
        hidden_states: torch.Tensor,
        per_layer_input: torch.Tensor | None = None,
        shared_kv_states=None,
        position_embeddings=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        **kwargs,
    ):
        if (
            not getattr(self, "enable_moe_block", False)
            or getattr(self, "hidden_size_per_layer_input", 0)
            or not hidden_states.is_cuda
            or not gemma4_mlp_overlap_enabled()
            or hidden_states.shape[:-1].numel() < gemma4_mlp_overlap_min_tokens()
            or (hidden_states.dim() >= 3 and hidden_states.shape[-2] < gemma4_short_row_min_seq())
            or torch.cuda.is_current_stream_capturing()
        ):
            return original(
                self,
                hidden_states,
                per_layer_input,
                shared_kv_states=shared_kv_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                **kwargs,
            )
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            shared_kv_states=shared_kv_states,
            position_ids=position_ids,
            cache=cache,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        main = torch.cuda.current_stream(residual.device)
        side = _side_stream(residual.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            dense = self.post_feedforward_layernorm_1(self.mlp(self.pre_feedforward_layernorm(residual)))
        # The side stream reads the residual; keep its block from being reused by the main stream until it is done.
        residual.record_stream(side)

        hidden_states_flat = residual.reshape(-1, residual.shape[-1])
        _, top_k_weights, top_k_index = self.router(hidden_states_flat)
        routed = self.pre_feedforward_layernorm_2(hidden_states_flat)
        routed = self.experts(routed, top_k_index, top_k_weights)
        routed = routed.reshape(residual.shape)
        routed = self.post_feedforward_layernorm_2(routed)

        main.wait_stream(side)
        dense.record_stream(main)
        hidden_states = dense + routed
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        hidden_states *= self.layer_scalar
        return hidden_states

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def install_gemma4_mlp_overlap() -> None:
    """Patch ``Gemma4TextDecoderLayer.forward`` (idempotent)."""
    try:
        from transformers.models.gemma4 import modeling_gemma4  # noqa: PLC0415
    except ImportError:
        return
    cls = getattr(modeling_gemma4, "Gemma4TextDecoderLayer", None)
    if cls is None or getattr(cls.forward, _PATCHED_ATTR, False):
        return
    cls.forward = _overlapped_forward(cls.forward)
