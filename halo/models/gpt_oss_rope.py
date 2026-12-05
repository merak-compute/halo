"""gpt-oss's ``apply_rotary_pos_emb`` on :func:`halo.kernels.gptoss_rope.gptoss_rope`: the eager result's bits in one
kernel each way per tensor. Any call the kernel does not take runs the function it wraps. (The kernel and the wrapper
are the fleet's j000080, agent-1; the installation differs, see :func:`install_gpt_oss_fused_rope`.)

Off unless ``HALO_GPT_OSS_FUSED_ROPE=1``. Against transformers' eager rotary the kernel is 7.5x faster (H200, two rows
of 8,192 tokens, 64 heads, forward + backward: 1.41 ms eager, 0.19 ms here, same bits). But a run with
``use_liger_kernel`` (every reference row) computes the rotary with Liger's kernel, in place and one launch for q and
k together, which is faster still on both the device (0.30 ms against 0.32 for q + k) and the host (261 us against 313
a layer at 1,024 tokens): there this wrapper would be a loss, so it is for runs without Liger's rotary."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.kernels.gptoss_rope import gptoss_rope, gptoss_rope_supported, warm_gptoss_rope_kernels

_PATCHED_ATTR = "_halo_fused_rope"


def gpt_oss_fused_rope_enabled() -> bool:
    return env_flag("HALO_GPT_OSS_FUSED_ROPE", False)


def _wrap(original):
    @functools.wraps(original)
    def apply_rotary_pos_emb(q, k, cos, sin, *args, **kwargs):
        if (
            not args
            and kwargs.get("unsqueeze_dim", 1) == 1
            and kwargs.get("position_ids") is None
            and gpt_oss_fused_rope_enabled()
            and gptoss_rope_supported(q, cos, sin)
            and gptoss_rope_supported(k, cos, sin)
        ):
            return gptoss_rope(q, cos, sin), gptoss_rope(k, cos, sin)
        return original(q, k, cos, sin, *args, **kwargs)

    setattr(apply_rotary_pos_emb, _PATCHED_ATTR, True)
    return apply_rotary_pos_emb


def install_gpt_oss_fused_rope() -> bool:
    """Wrap whatever ``modeling_gpt_oss.apply_rotary_pos_emb`` holds, which the attention reads as a module global at
    each call (idempotent; returns whether the wrapper is in place). A kernel library applied after this (Liger's
    rotary under ``use_liger_kernel``, set by the trainer's ``__init__``) replaces the global, wrapper included, so
    the trainer calls this again before its first step and the wrapper then sits on that library's function."""
    if not gpt_oss_fused_rope_enabled():
        return False
    try:
        from transformers.models.gpt_oss import modeling_gpt_oss  # noqa: PLC0415
    except ImportError:
        return False
    original = getattr(modeling_gpt_oss, "apply_rotary_pos_emb", None)
    if original is None:
        return False
    if not getattr(original, _PATCHED_ATTR, False):
        modeling_gpt_oss.apply_rotary_pos_emb = _wrap(original)
    return True


def warm_gpt_oss_rope_kernels(model: nn.Module, *, dtype: torch.dtype) -> None:
    """Compile the rotary kernel for the model's query and key head counts, so no rank compiles it mid-step."""
    if not gpt_oss_fused_rope_enabled() or not torch.cuda.is_available() or dtype != torch.bfloat16:
        return
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) != "gpt_oss":
        return
    if not install_gpt_oss_fused_rope():
        return
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    warm_gptoss_rope_kernels(
        torch.device(f"cuda:{torch.cuda.current_device()}"),
        heads=(config.num_attention_heads, config.num_key_value_heads),
        dim=head_dim,
    )
