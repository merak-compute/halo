"""gpt-oss's ``apply_rotary_pos_emb`` on :func:`halo.kernels.gptoss_rope.gptoss_rope`: the eager result's bits in one
kernel each way per tensor. Any call the kernel does not take runs upstream's function. ``HALO_GPT_OSS_FUSED_ROPE=0``
turns it off.

Not installed by the model preparation: under ``use_liger_kernel`` upstream Liger's applier already serves gpt-oss's
rotary with its own one-kernel Triton rope (q and k in one launch), which this would replace with the eager function's
roundings. Kept for runs without Liger, where :func:`install_gpt_oss_fused_rope` takes the eager chain."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.kernels.gptoss_rope import gptoss_rope, gptoss_rope_supported, warm_gptoss_rope_kernels

_PATCHED_ATTR = "_halo_fused_rope"


def gpt_oss_fused_rope_enabled() -> bool:
    return env_flag("HALO_GPT_OSS_FUSED_ROPE", True)


def _wrap(original):
    @functools.wraps(original)
    def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
        if (
            unsqueeze_dim == 1
            and gpt_oss_fused_rope_enabled()
            and gptoss_rope_supported(q, cos, sin)
            and gptoss_rope_supported(k, cos, sin)
        ):
            return gptoss_rope(q, cos, sin), gptoss_rope(k, cos, sin)
        return original(q, k, cos, sin, unsqueeze_dim)

    setattr(apply_rotary_pos_emb, _PATCHED_ATTR, True)
    return apply_rotary_pos_emb


def install_gpt_oss_fused_rope() -> None:
    """Patch ``modeling_gpt_oss.apply_rotary_pos_emb``, which the attention reads as a module global (idempotent). Left
    alone when something other than transformers' own function sits there (another kernel library's rotary)."""
    try:
        from transformers.models.gpt_oss import modeling_gpt_oss  # noqa: PLC0415
    except ImportError:
        return
    original = getattr(modeling_gpt_oss, "apply_rotary_pos_emb", None)
    if original is None or getattr(original, _PATCHED_ATTR, False):
        return
    if not getattr(original, "__module__", "").startswith("transformers."):
        return
    modeling_gpt_oss.apply_rotary_pos_emb = _wrap(original)


def warm_gpt_oss_rope_kernels(model: nn.Module, *, dtype: torch.dtype) -> None:
    """Compile the rotary kernel for the model's query and key head counts, so no rank compiles it mid-step."""
    if not gpt_oss_fused_rope_enabled() or not torch.cuda.is_available() or dtype != torch.bfloat16:
        return
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) != "gpt_oss":
        return
    try:
        from transformers.models.gpt_oss import modeling_gpt_oss  # noqa: PLC0415
    except ImportError:
        return
    if not getattr(modeling_gpt_oss.apply_rotary_pos_emb, _PATCHED_ATTR, False):
        return
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    warm_gptoss_rope_kernels(
        torch.device(f"cuda:{torch.cuda.current_device()}"),
        heads=(config.num_attention_heads, config.num_key_value_heads),
        dim=head_dim,
    )
