"""gpt-oss attention replayed from CUDA graphs on small, host-bound micro-batches."""
# At 1,024 tokens a rank (8x H200, EP8) a training step is bound by the host: the device idles between launches. Each
# ``GptOssAttention`` costs ~0.6 ms of host a layer in the forward (three projections, RoPE, the flash-attention call
# and its argument handling, the output projection) and about as much again in the backward, for ~0.1 ms of device
# work. Here each layer's attention, from its normed input to its output projection, is captured once as a forward and
# a backward CUDA graph and replayed: one autograd node a layer instead of a dozen, a handful of launches instead of
# dozens.
#
# The graphs run the same ops on the same values as the eager module: the projections through ``F.linear``, the
# family's ``apply_rotary_pos_emb`` (Liger's where it is installed), and ``flash_attn_varlen_func`` with the arguments
# transformers' flash path passes for one unpacked row. The layer's live parameters (FSDP2's unsharded tensors, whose
# storage moves from step to step) are copied into the graph's own buffers before each forward replay, and the
# gradients the backward graph leaves in its buffers return through autograd to those live parameters, where FSDP2
# reduces them. Served: a training forward with gradients, batch 1, at most ``HALO_GPT_OSS_ATTN_GRAPH_MAX_TOKENS``
# tokens (2,048), no attention mask or cache, FlashAttention 3 outside deterministic mode
# (``FLASH_ATTENTION_DETERMINISTIC``, which the graphed call does not pass on), neutralized sinks (``reset_sinks``),
# and a single unpacked sequence (position ids 0..S-1). Every other call runs the eager module. A module's first
# eligible call runs eagerly; its second captures (both in a run's untimed first steps). ``HALO_GPT_OSS_ATTN_GRAPH=0``
# turns it off; ``HALO_GPT_OSS_ATTN_GRAPH_CHECK=1`` compares each module's first replay with the eager forward and logs
# the largest difference.

from __future__ import annotations

import functools
import logging

import torch
import torch.nn.functional as F

from halo.env import env_flag, env_int
from halo.models.attention.gpt_oss_sinks import neutralized_sink_floor
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV, flash_attention_deterministic
from halo.models.gradient_checkpointing import patch_layer_forward

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_attention_graph"
_SINKS_NEUTRALIZED_ATTR = "_halo_attention_graph_sinks_neutralized"
_EAGER_CALLS_BEFORE_CAPTURE = 1
_ENABLED = env_flag("HALO_GPT_OSS_ATTN_GRAPH", True)
_MAX_TOKENS = env_int("HALO_GPT_OSS_ATTN_GRAPH_MAX_TOKENS", 2048)
_CHECK = env_flag("HALO_GPT_OSS_ATTN_GRAPH_CHECK", False)


def attention_graph_enabled() -> bool:
    return _ENABLED


def _max_tokens() -> int:
    return _MAX_TOKENS


class _UnpackedPositions:
    """Whether a forward's ``position_ids`` are ``0..S-1`` (one unpacked row): read once per tensor (a host read, as
    transformers' own packed-sequence probe makes once per forward), then answered from the tensor."""

    _ATTR = "_halo_single_unpacked_row"

    @classmethod
    def check(cls, position_ids: torch.Tensor | None, seq_len: int) -> bool:
        if position_ids is None:
            return True
        if position_ids.dim() != 2 or position_ids.shape != (1, seq_len) or position_ids.is_inference():
            return False
        memo = getattr(position_ids, cls._ATTR, None)
        if memo is not None and memo[0] == position_ids._version:
            return memo[1]
        expected = torch.arange(seq_len, device=position_ids.device, dtype=position_ids.dtype).unsqueeze(0)
        answer = bool(torch.equal(position_ids, expected))
        setattr(position_ids, cls._ATTR, (position_ids._version, answer))
        return answer


def _single_row_bounds(cu_seqlens, seq_len: int) -> bool:
    """Whether varlen bounds handed to attention (a padding-free collator's ``cu_seq_lens_*``) are ``[0, S]``: read
    once per tensor, then answered from it."""
    if cu_seqlens is None:
        return True
    if not torch.is_tensor(cu_seqlens) or cu_seqlens.shape != (2,) or cu_seqlens.is_inference():
        return False
    attr = "_halo_single_row_bounds"
    memo = getattr(cu_seqlens, attr, None)
    if memo is not None and memo[0] == cu_seqlens._version:
        return memo[1]
    answer = [int(v) for v in cu_seqlens.tolist()] == [0, seq_len]
    setattr(cu_seqlens, attr, (cu_seqlens._version, answer))
    return answer


def _single_row_length(max_length, seq_len: int) -> bool:
    if max_length is None:
        return True
    if torch.is_tensor(max_length):
        if max_length.numel() != 1 or max_length.is_inference():
            return False
        attr = "_halo_single_row_length"
        memo = getattr(max_length, attr, None)
        if memo is None or memo[0] != max_length._version:
            memo = (max_length._version, int(max_length.item()))
            setattr(max_length, attr, memo)
        return memo[1] == seq_len
    return int(max_length) == seq_len


_FLASH_KWARGS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")


def _live_params(attn) -> list[torch.Tensor] | None:
    params = []
    for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj):
        if proj.bias is None:
            return None
        params += [proj.weight, proj.bias]
    return params


class _AttentionGraph:
    """One layer's forward and backward graphs over static buffers, in a memory pool of their own."""

    def __init__(self, attn, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, params: list[torch.Tensor]):
        from flash_attn_interface import flash_attn_varlen_func  # noqa: PLC0415
        from transformers.models.gpt_oss import modeling_gpt_oss  # noqa: PLC0415

        self._varlen = flash_attn_varlen_func
        self._rotary = modeling_gpt_oss.apply_rotary_pos_emb
        self.seq_len = hidden.shape[1]
        self.head_dim = attn.head_dim
        self.scaling = attn.scaling
        window = attn.sliding_window
        self.window = (window - 1, window - 1) if window else (-1, -1)
        self.x = hidden.detach().clone().requires_grad_(True)
        self.cos = cos.detach().clone()
        self.sin = sin.detach().clone()
        self.params = [p.detach().clone().requires_grad_(True) for p in params]
        self.grad_out = torch.zeros((*hidden.shape[:-1], attn.o_proj.out_features), device=hidden.device, dtype=hidden.dtype)
        self.cu_seqlens = torch.tensor([0, self.seq_len], device=hidden.device, dtype=torch.int32)
        self._capture()

    def _compute(self) -> torch.Tensor:
        q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b = self.params
        x = self.x
        batch, seq_len = x.shape[:2]
        shape = (batch, seq_len, -1, self.head_dim)
        query = F.linear(x, q_w, q_b).view(shape).transpose(1, 2)
        key = F.linear(x, k_w, k_b).view(shape).transpose(1, 2)
        value = F.linear(x, v_w, v_b).view(shape).transpose(1, 2)
        query, key = self._rotary(query, key, self.cos, self.sin)
        # transformers' flash path: back to [batch, seq, heads, dim], one varlen row.
        query, key, value = (t.transpose(1, 2) for t in (query, key, value))
        out = self._varlen(
            query.reshape(batch * seq_len, query.shape[2], self.head_dim),
            key.reshape(batch * seq_len, key.shape[2], self.head_dim),
            value.reshape(batch * seq_len, value.shape[2], self.head_dim),
            cu_seqlens_q=self.cu_seqlens,
            cu_seqlens_k=self.cu_seqlens,
            max_seqlen_q=seq_len,
            max_seqlen_k=seq_len,
            softmax_scale=self.scaling,
            causal=True,
            window_size=self.window,
        )
        out = out.reshape(batch, seq_len, -1)
        return F.linear(out, o_w, o_b)

    def _grads(self, output: torch.Tensor):
        return torch.autograd.grad(output, [self.x, *self.params], self.grad_out, allow_unused=False)

    def _capture(self) -> None:
        # Warm-up on a side stream first (cuBLAS workspaces, allocator), as torch's make_graphed_callables does.
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._grads(self._compute())
        torch.cuda.current_stream().wait_stream(side)
        pool = torch.cuda.graph_pool_handle()
        self.forward_graph = torch.cuda.CUDAGraph()
        self.backward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.forward_graph, pool=pool, capture_error_mode="thread_local"):
            self.output = self._compute()
        with torch.cuda.graph(self.backward_graph, pool=pool, capture_error_mode="thread_local"):
            grads = self._grads(self.output)
        self.grad_x = grads[0]
        self.grad_params = list(grads[1:])

    @torch.no_grad()
    def load(self, hidden, cos, sin, params) -> None:
        self.x.copy_(hidden)
        self.cos.copy_(cos)
        self.sin.copy_(sin)
        for static, live in zip(self.params, params, strict=True):
            static.copy_(live)


class _GraphedAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, graph: _AttentionGraph, hidden, cos, sin, *params):
        graph.load(hidden, cos, sin, params)
        graph.forward_graph.replay()
        ctx.graph = graph
        # The graph's own output buffer: nothing writes it before this layer's next forward, after this backward.
        return graph.output.detach()

    @staticmethod
    def backward(ctx, grad_output):
        graph = ctx.graph
        with torch.no_grad():
            graph.grad_out.copy_(grad_output)
        graph.backward_graph.replay()
        # Autograd copies a gradient it does not own before it accumulates it, so the buffers stay the graph's.
        return (None, graph.grad_x, None, None, *graph.grad_params)


def _sinks_neutralized(attn, sinks: torch.Tensor) -> bool:
    """Whether every sink sits at the neutralized floor (``reset_sinks``: the dtype minimum, no softmax mass), the only
    sinks the graphed call, which passes none, matches. Read once per module (one host read): frozen sinks keep their
    values for the run."""
    neutralized = attn.__dict__.get(_SINKS_NEUTRALIZED_ATTR)
    if neutralized is None:
        local = sinks.to_local() if hasattr(sinks, "to_local") else sinks
        neutralized = not bool((local.detach() > neutralized_sink_floor(local)).any())
        attn.__dict__[_SINKS_NEUTRALIZED_ATTR] = neutralized
    return neutralized


def _ineligible(attn, hidden_states, position_embeddings, attention_mask, cache, kwargs) -> str | None:
    """Why this call runs eagerly, or None where the graphs serve it."""
    if not (attention_graph_enabled() and attn.training and torch.is_grad_enabled()):
        return "not a training forward with gradients"
    if attention_mask is not None or cache is not None or kwargs.get("past_key_values") is not None:
        return f"attention_mask {type(attention_mask).__name__} / cache"
    if any(key.startswith(("cu_seq_lens", "max_length")) and key not in _FLASH_KWARGS for key in kwargs):
        return f"flash kwargs {sorted(kwargs)}"
    implementation = getattr(attn.config, "_attn_implementation", None)
    if implementation != "flash_attention_3":
        return f"attn_implementation {implementation!r}"
    if flash_attention_deterministic():
        # transformers' flash path hands FA3 ``deterministic=True`` under this variable; the graphed call passes none.
        return f"deterministic flash attention ({FLASH_ATTENTION_DETERMINISTIC_ENV}=1)"
    sinks = getattr(attn, "sinks", None)
    if sinks is not None and sinks.requires_grad:
        return "trainable sinks"
    if sinks is not None and not _sinks_neutralized(attn, sinks):
        return "live sinks"
    if not (hidden_states.is_cuda and hidden_states.dtype == torch.bfloat16 and hidden_states.dim() == 3):
        return f"hidden {hidden_states.dtype} {tuple(hidden_states.shape)}"
    batch, seq_len = hidden_states.shape[:2]
    if batch != 1 or seq_len > _max_tokens() or not hidden_states.is_contiguous():
        return f"hidden shape {tuple(hidden_states.shape)} contiguous={hidden_states.is_contiguous()}"
    cos, sin = position_embeddings
    if cos.dtype != hidden_states.dtype or not (cos.is_contiguous() and sin.is_contiguous()):
        return f"cos {cos.dtype} {tuple(cos.shape)} contiguous={cos.is_contiguous()}"
    if not _UnpackedPositions.check(kwargs.get("position_ids"), seq_len):
        return "position_ids not 0..S-1"
    if not (
        _single_row_bounds(kwargs.get("cu_seq_lens_q"), seq_len)
        and _single_row_bounds(kwargs.get("cu_seq_lens_k"), seq_len)
        and _single_row_length(kwargs.get("max_length_q"), seq_len)
        and _single_row_length(kwargs.get("max_length_k"), seq_len)
    ):
        return "flash kwargs of more than one row"
    return None


_reported: set[str] = set()


def _eligible(attn, hidden_states, position_embeddings, attention_mask, cache, kwargs) -> bool:
    reason = _ineligible(attn, hidden_states, position_embeddings, attention_mask, cache, kwargs)
    if reason is not None and _CHECK and reason not in _reported and len(_reported) < 4:
        _reported.add(reason)
        logger.warning("GptOss attention graph: eager because %s (kwargs %s)", reason, sorted(kwargs))
    return reason is None


def _graphed_forward(original):
    @functools.wraps(original)
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        if not _eligible(self, hidden_states, position_embeddings, attention_mask, cache, kwargs):
            return original(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
        params = _live_params(self)
        if params is None or any(not p.requires_grad for p in params):
            return original(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
        cos, sin = position_embeddings
        state = self.__dict__.setdefault("_halo_attention_graphs", {"eager_calls": 0, "graph": None})
        graph = state["graph"]
        key = (tuple(hidden_states.shape), tuple(cos.shape), hidden_states.device)
        if graph is None or graph[0] != key:
            if state["eager_calls"] < _EAGER_CALLS_BEFORE_CAPTURE:
                state["eager_calls"] += 1
                return original(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
            graph = state["graph"] = (key, _AttentionGraph(self, hidden_states, cos, sin, params))
            state["checked"] = not _CHECK
        output = _GraphedAttention.apply(graph[1], hidden_states, cos, sin, *params)
        if not state.get("checked", True):
            state["checked"] = True
            with torch.no_grad():
                reference = original(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)[0]
            difference = (reference.float() - output.float()).abs().max().item()
            logger.warning("GptOss attention graph (layer %s): max |eager - graph| = %.3e", self.layer_idx, difference)
        return output, None

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def install_gpt_oss_attention_graphs() -> None:
    """Patch ``GptOssAttention.forward`` (idempotent)."""
    try:
        from transformers.models.gpt_oss import modeling_gpt_oss  # noqa: PLC0415
    except ImportError:
        return
    cls = getattr(modeling_gpt_oss, "GptOssAttention", None)
    if cls is None or getattr(cls.forward, _PATCHED_ATTR, False):
        return
    patch_layer_forward(cls, _graphed_forward(cls.forward))
