"""Gemma 4's eager chains on fused kernels.

- The rotary embedding of the queries and keys, which transformers runs as slices, a negation, a concatenation, two
  multiplies and an add each way (about 30 launches a decoder layer forward and backward), as one launch each way with
  the eager values (``halo/kernels/rotary.py``).
- The composite's head on a training forward that asks for no logits (``skip_logits``, which the trainers pass under
  ``use_liger_kernel``): the projection of the rows that train, the softcap, the cross-entropy and the two logged
  metrics as three GEMMs and one launch (``halo/kernels/softcap_head_loss.py``), where the eager head materializes the
  ``[rows, vocab]`` logits in the model dtype and in fp32 and passes over them about twenty times a step."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.gemma4 import modeling_gemma4

from halo.env import env_flag, env_non_negative_int, rms_norm_one_pass_backward
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.rms_norm_backward import warm_rms_norm_one_pass
from halo.kernels.rotary import fused_rotary, fused_rotary_serves, warm_fused_rotary
from halo.kernels.softcap_head_loss import softcap_head_cross_entropy, softcap_head_serves, warm_softcap_head
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# What transformers ships, before apply_gemma4_patches replaces them.
UPSTREAM_APPLY_ROTARY_POS_EMB = modeling_gemma4.apply_rotary_pos_emb
UPSTREAM_CONDITIONAL_GENERATION_FORWARD = modeling_gemma4.Gemma4ForConditionalGeneration.forward
UPSTREAM_DECODER_LAYER_FORWARD = modeling_gemma4.Gemma4TextDecoderLayer.forward
UPSTREAM_ROUTER_FORWARD = modeling_gemma4.Gemma4TextRouter.forward

# The loss arguments the fused head reproduces or that never reach the loss; any other leaves the call to transformers.
_FUSED_HEAD_LOSS_KWARGS = frozenset({"num_items_in_batch", "return_token_accuracy", "use_token_scaling"})


def fused_rotary_enabled() -> bool:
    """``HALO_GEMMA4_FUSED_ROTARY=0`` keeps transformers' eager rotary embedding."""
    return env_flag("HALO_GEMMA4_FUSED_ROTARY", True)


def fused_head_enabled() -> bool:
    """``HALO_GEMMA4_FUSED_HEAD=0`` keeps the composite's eager head and loss on every forward."""
    return env_flag("HALO_GEMMA4_FUSED_HEAD", True)


def mlp_overlap_enabled() -> bool:
    """``HALO_GEMMA4_MLP_OVERLAP=1`` runs each decoder layer's dense MLP on a side stream beside its routed experts'
    transport. Off by default: on 8x H200 at ep8 it measured no gain at 8,192 tokens a rank (865 ms a step with it,
    861 without) and cost 12 ms of a 300 ms step at 1,024."""
    return env_flag("HALO_GEMMA4_MLP_OVERLAP", False)


def mlp_overlap_min_tokens() -> int:
    """Tokens a rank's forward must carry for the dense MLP to move to the side stream. A short forward is bound by
    the host, where the second stream only adds launches: on 8x H200 at 1,024 tokens a rank the overlap cost 12 ms of
    a 300 ms step."""
    return env_non_negative_int("HALO_GEMMA4_MLP_OVERLAP_MIN_TOKENS", 8192)


def _apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
    """The text attention's call (heads on axis 2) through the fused kernels; any other stays eager."""
    if unsqueeze_dim == 2 and fused_rotary_serves(x, cos, sin) and fused_rotary_enabled():
        return fused_rotary(x, cos, sin)
    return UPSTREAM_APPLY_ROTARY_POS_EMB(x, cos, sin, unsqueeze_dim)


def router_scale_gather_enabled() -> bool:
    """Whether the router reads its per-expert scale through :class:`_PerExpertScaleGather` (merged from the fleet's
    j000117: 708-710 ms a step against 720-721 at 8x1,024 tokens on 8x H200, 805 against 819 at 1x8,192);
    ``HALO_GEMMA4_ROUTER_SCALE_GATHER=0`` keeps transformers' indexing, whose backward is an accumulating
    ``index_put_``."""
    return env_flag("HALO_GEMMA4_ROUTER_SCALE_GATHER", True)


# Tokens a router call must carry for the gather's own backward: under it the sorted ``index_put_`` is as cheap and
# takes fewer launches (measured by agent-1 on 8x H200: +4 ms a step at 1,024 tokens a rank, -6 at 8,192).
_ROUTER_SCALE_GATHER_MIN_TOKENS = 4096


class _PerExpertScaleGather(torch.autograd.Function):
    """``scale[index]`` for a vector ``scale`` ``[E]``: the same values forward. Backward, each expert's gradient is
    the fp32 sum of its slots' through one product with the index's one-hot, where indexing's own backward sorts every
    ``(token, slot)`` index and accumulates the sorted slots in the gradient's 16-bit dtype (0.4 ms a layer at 8,192
    tokens a rank for 128 values). The same sum in another order and width, so the values differ in rounding."""

    @staticmethod
    def forward(ctx, scale, index):
        ctx.save_for_backward(index)
        ctx.experts = scale.shape[0]
        return scale.index_select(0, index.reshape(-1)).view(index.shape)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        (index,) = ctx.saved_tensors
        slots = index.reshape(1, -1)
        experts = torch.arange(ctx.experts, device=slots.device).unsqueeze(1)
        summed = torch.mv((experts == slots).to(torch.float32), grad.reshape(-1).to(torch.float32))
        return summed.to(grad.dtype), None


def _router_forward(self, hidden_states: torch.Tensor):
    """transformers' forward op for op, with the per-expert scale read through :class:`_PerExpertScaleGather` on a
    recorded CUDA call of :data:`_ROUTER_SCALE_GATHER_MIN_TOKENS` tokens or more."""
    if not (
        router_scale_gather_enabled()
        and hidden_states.is_cuda
        and torch.is_grad_enabled()
        and hidden_states.shape[:-1].numel() >= _ROUTER_SCALE_GATHER_MIN_TOKENS
    ):
        return UPSTREAM_ROUTER_FORWARD(self, hidden_states)
    hidden_states = self.norm(hidden_states)
    hidden_states = hidden_states * self.scale * self.scalar_root_size
    expert_scores = self.proj(hidden_states)
    router_probabilities = nn.functional.softmax(expert_scores, dim=-1, dtype=torch.float32)
    top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.config.top_k_experts, dim=-1)
    top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)
    top_k_weights = top_k_weights * _PerExpertScaleGather.apply(self.per_expert_scale, top_k_index)
    return router_probabilities, top_k_weights, top_k_index


# One side stream per device for the dense MLP beside the routed experts' transport.
_side_streams: dict[int, torch.cuda.Stream] = {}


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    index = device.index if device.index is not None else torch.cuda.current_device()
    stream = _side_streams.get(index)
    if stream is None:
        stream = _side_streams[index] = torch.cuda.Stream(device=index)
    return stream


def _decoder_layer_forward(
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
    """transformers' forward with the dense MLP branch on a side stream, launched ahead of the router: the routed
    experts' dispatch and combine wait on NVLink with most of the device idle, and the MLP's two norms and three
    GEMMs fill it. Autograd runs a node's backward on its forward's stream, so the branch's backward runs beside the
    experts' too. Every op reads the operands transformers hands it, so the values are transformers'."""
    if (
        not self.enable_moe_block
        or self.hidden_size_per_layer_input
        or not hidden_states.is_cuda
        or getattr(self, "gradient_checkpointing", False)
        or torch.cuda.is_current_stream_capturing()
        or not mlp_overlap_enabled()
        or hidden_states.shape[:-1].numel() < mlp_overlap_min_tokens()
    ):
        return UPSTREAM_DECODER_LAYER_FORWARD(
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
    # The side stream reads the residual: its block must not go back to the main stream's pool before it is done.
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


def _fused_head_refusal(model: nn.Module, args: tuple, kwargs: dict) -> str | None:
    """Why a forward keeps transformers' head, or None for the forward the fused head takes: a training forward by
    keyword, with labels, that asked for no logits and for nothing the fused head does not reproduce, over a
    softcapped bias-free ``nn.Linear`` head."""
    if args:
        return "positional arguments"
    if not model.training:
        return "not a training forward"
    if kwargs.get("labels") is None:
        return "no labels"
    if kwargs.get("skip_logits") is not True:
        return f"skip_logits={kwargs.get('skip_logits')!r}"
    if kwargs.get("return_dict") is False or kwargs.get("logits_to_keep", 0) != 0 or kwargs.get("use_token_scaling"):
        return "return_dict=False, logits_to_keep or use_token_scaling"
    if kwargs.get("shift_labels") is not None or kwargs.get("ignore_index", LABEL_IGNORE_INDEX) != LABEL_IGNORE_INDEX:
        return "shift_labels or a custom ignore_index"
    head = model.lm_head
    if type(head).forward is not nn.Linear.forward or head.bias is not None:
        return f"the head is a {type(head).__name__} or carries a bias"
    if model.config.get_text_config().final_logit_softcapping is None:
        return "no final logit softcap"
    if not fused_head_enabled():
        return "HALO_GEMMA4_FUSED_HEAD=0"
    return None


# The training-forward decisions already logged, one line each.
_logged_head_decisions: set[str] = set()


def _log_head_decision(decision: str) -> None:
    if decision not in _logged_head_decisions:
        _logged_head_decisions.add(decision)
        if is_global_main_process():
            logger.info(f"Gemma 4 head on a training forward: {decision}")


# ``wraps`` keeps the signature every reader of it resolves (the trainer's label and column names).
@functools.wraps(UPSTREAM_CONDITIONAL_GENERATION_FORWARD)
def _conditional_generation_forward(self, *args, **kwargs):
    """transformers' forward, except on a training forward the fused head takes (:func:`_fused_head_refusal`): the
    same backbone call, then the loss, the token accuracy and the mean entropy of the trained rows without their
    logits. ``logits`` is then None, as under Liger's fused loss."""
    refusal = _fused_head_refusal(self, args, kwargs)
    if refusal is not None:
        if self.training:
            _log_head_decision(f"transformers' eager head ({refusal}; forward arguments {sorted(kwargs)})")
        return UPSTREAM_CONDITIONAL_GENERATION_FORWARD(self, *args, **kwargs)
    backbone_kwargs = {key: value for key, value in kwargs.items() if key not in ("return_dict", "skip_logits")}
    outputs = self.model(return_dict=True, **backbone_kwargs)
    hidden_states = outputs.last_hidden_state
    labels = kwargs["labels"]
    weight = self.lm_head.weight
    if not softcap_head_serves(hidden_states, weight) or hidden_states.shape[:2] != labels.shape:
        # The backbone ran once either way; the eager head takes its output.
        _log_head_decision(
            f"eager head over the backbone's output (hidden {hidden_states.dtype} {tuple(hidden_states.shape)}, "
            f"weight {type(weight).__name__} {weight.dtype}, labels {tuple(labels.shape)})"
        )
        return _eager_head(self, outputs, hidden_states, labels, kwargs)
    _log_head_decision("fused softcap head over the trained rows")
    # ForCausalLMLoss's shift: position t predicts label t + 1, the last position nothing.
    shift_labels = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:]
    targets = shift_labels.reshape(-1).to(hidden_states.device)
    cap = self.config.get_text_config().final_logit_softcapping
    loss_sum, correct, entropy_sum, trained = softcap_head_cross_entropy(
        hidden_states.reshape(-1, hidden_states.shape[-1]), weight, targets, cap, LABEL_IGNORE_INDEX
    )
    num_items = kwargs.get("num_items_in_batch")
    if num_items is None:
        # The mean over the trained rows; with none, 0 / 0 as the eager mean gives.
        loss = loss_sum / trained
    else:
        loss = loss_sum / (num_items.to(loss_sum.device) if torch.is_tensor(num_items) else num_items)
    result = modeling_gemma4.Gemma4CausalLMOutputWithPast(
        loss=loss,
        logits=None,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        shared_kv_states=outputs.shared_kv_states,
        router_logits=outputs.router_logits,
    )
    # Read by the trainers' loss metrics where a forward returns no logits.
    result.token_accuracy = correct / max(trained, 1)
    result.token_entropy = entropy_sum / max(trained, 1)
    return result


# Read by a trainer that scores no logits itself: it then asks a training forward for none (``skip_logits``).
_conditional_generation_forward.honors_skip_logits = True


def _eager_head(self, outputs, hidden_states: torch.Tensor, labels: torch.Tensor, kwargs: dict):
    """The composite's own head and loss over a backbone output already computed."""
    logits = self.lm_head(hidden_states)
    text_config = self.config.get_text_config()
    if (cap := text_config.final_logit_softcapping) is not None:
        logits = torch.tanh(logits / cap) * cap
    loss_kwargs = {key: value for key, value in kwargs.items() if key in _FUSED_HEAD_LOSS_KWARGS}
    loss = self.loss_function(logits, labels, text_config.vocab_size, **loss_kwargs)
    return modeling_gemma4.Gemma4CausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        cache=outputs.cache,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        image_outputs=outputs.image_outputs,
        shared_kv_states=outputs.shared_kv_states,
        router_logits=outputs.router_logits,
    )


def _warm_gemma4_kernels(model: torch.nn.Module) -> None:
    """Rank-local: compile the rotary kernels at each head width the model's text attention runs, and the fused
    head's at its vocabulary."""
    if not torch.cuda.is_available():
        return
    dtype = next((param.dtype for param in model.parameters() if param.is_floating_point()), None)
    if dtype is None:
        return
    device = torch.device("cuda", torch.cuda.current_device())
    head_dims = {
        module.head_dim for module in model.modules() if isinstance(module, modeling_gemma4.Gemma4TextAttention)
    }
    if fused_rotary_enabled():
        for head_dim in sorted(head_dims):
            warm_fused_rotary(head_dim, dtype, device)
    if rms_norm_one_pass_backward():
        # The norms' one-launch backward, at the residual width and at each head's.
        config = getattr(model, "config", None)
        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
        for width in sorted({getattr(text_config, "hidden_size", 0), *head_dims} - {0}):
            warm_rms_norm_one_pass(width, dtype, device)
    if isinstance(model, modeling_gemma4.Gemma4ForConditionalGeneration) and fused_head_enabled():
        text_config = model.config.get_text_config()
        if text_config.final_logit_softcapping is not None:
            warm_softcap_head(
                text_config.hidden_size, text_config.vocab_size, text_config.final_logit_softcapping, dtype, device
            )


def apply_gemma4_patches() -> None:
    """Idempotent."""
    if modeling_gemma4.apply_rotary_pos_emb is _apply_rotary_pos_emb:
        return
    verify_upstream_parameters(
        UPSTREAM_APPLY_ROTARY_POS_EMB, ("x", "cos", "sin", "unsqueeze_dim"), "_apply_rotary_pos_emb"
    )
    modeling_gemma4.apply_rotary_pos_emb = _apply_rotary_pos_emb
    modeling_gemma4.Gemma4ForConditionalGeneration.forward = _conditional_generation_forward
    patch_layer_forward(modeling_gemma4.Gemma4TextDecoderLayer, _decoder_layer_forward)
    verify_upstream_parameters(UPSTREAM_ROUTER_FORWARD, ("self", "hidden_states"), "_router_forward")
    modeling_gemma4.Gemma4TextRouter.forward = _router_forward
    register_kernel_warmup(_warm_gemma4_kernels)
