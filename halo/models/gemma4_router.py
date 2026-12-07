"""Gemma 4's router with the per-expert scale gathered through a one-hot product in the backward."""

# Upstream reads ``per_expert_scale[top_k_index]``, whose backward is an accumulating ``index_put_``: a sort of every
# (token, slot) index and a segmented sum, ~0.35 ms a layer at 8,192 tokens for 128 output values. Here the forward is
# the same gather (``index_select`` of the same values) and the backward sums each expert's gradient with one fp32
# product of a one-hot matrix, as ``MoEExpertBiasGather`` does for expert biases; only the order of the fp32 additions
# differs. Everything else is upstream's forward, op for op. ``HALO_GEMMA4_ROUTER_SCALE_GATHER=0`` turns it off.

from __future__ import annotations

import functools

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward

_PATCHED_ATTR = "_halo_router_scale_gather"
_MIN_TOKENS = 4096


def router_scale_gather_enabled() -> bool:
    return env_flag("HALO_GEMMA4_ROUTER_SCALE_GATHER", True)


class _ScaleGather(torch.autograd.Function):
    """``scale[index]`` for a 1-D ``scale [E]`` and integer ``index`` of any shape."""

    @staticmethod
    def forward(ctx, scale: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(index)
        ctx.num_experts = scale.shape[0]
        return scale.index_select(0, index.reshape(-1)).view(index.shape)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        (index,) = ctx.saved_tensors
        flat = index.reshape(-1)
        onehot = (torch.arange(ctx.num_experts, device=flat.device).unsqueeze(1) == flat.unsqueeze(0)).float()
        grad_scale = onehot @ grad.reshape(-1).float()
        return grad_scale.to(grad.dtype), None


def _router_forward(original):
    @functools.wraps(original)
    def forward(self, hidden_states: torch.Tensor):
        # Below ~4,096 tokens the sorted index_put_ is as cheap and takes fewer launches (8x H200: +4 ms/step at
        # 1024x1, -6 ms at 8192x1).
        if not (
            router_scale_gather_enabled()
            and hidden_states.is_cuda
            and torch.is_grad_enabled()
            and hidden_states.shape[:-1].numel() >= _MIN_TOKENS
        ):
            return original(self, hidden_states)
        hidden_states = self.norm(hidden_states)
        hidden_states = hidden_states * self.scale * self.scalar_root_size

        expert_scores = self.proj(hidden_states)  # [B*S, E]
        router_probabilities = nn.functional.softmax(expert_scores, dim=-1, dtype=torch.float32)
        top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.config.top_k_experts, dim=-1)
        top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = top_k_weights * _ScaleGather.apply(self.per_expert_scale, top_k_index)
        return router_probabilities, top_k_weights, top_k_index

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def install_gemma4_router_scale_gather() -> None:
    """Patch ``Gemma4TextRouter.forward`` (idempotent)."""
    try:
        from transformers.models.gemma4 import modeling_gemma4  # noqa: PLC0415
    except ImportError:
        return
    cls = getattr(modeling_gemma4, "Gemma4TextRouter", None)
    if cls is None or getattr(cls.forward, _PATCHED_ATTR, False):
        return
    patch_layer_forward(cls, _router_forward(cls.forward))
