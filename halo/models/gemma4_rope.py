"""Gemma 4's ``apply_rotary_pos_emb`` on :func:`halo.kernels.rope_exact.exact_rope`: the eager result's bits in one
kernel each way. Any call the kernel does not take runs upstream's function. ``HALO_EXACT_ROPE=0`` turns it off."""

from __future__ import annotations

import functools

import torch

from halo.env import env_flag, gemma4_short_row_min_seq
from halo.kernels.rope_exact import exact_rope, exact_rope_supported

_PATCHED_ATTR = "_halo_exact_rope"


def exact_rope_enabled() -> bool:
    return env_flag("HALO_EXACT_ROPE", True)


def _wrap(original):
    @functools.wraps(original)
    def apply_rotary_pos_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
        if (
            exact_rope_enabled()
            and x.dim() == 4
            and x.shape[1] >= gemma4_short_row_min_seq()
            and exact_rope_supported(x, cos, sin, unsqueeze_dim)
        ):
            return exact_rope(x, cos, sin)
        return original(x, cos, sin, unsqueeze_dim)

    setattr(apply_rotary_pos_emb, _PATCHED_ATTR, True)
    return apply_rotary_pos_emb


def install_gemma4_exact_rope() -> None:
    """Patch ``modeling_gemma4.apply_rotary_pos_emb``, which the text attention reads as a module global (idempotent)."""
    try:
        from transformers.models.gemma4 import modeling_gemma4  # noqa: PLC0415
    except ImportError:
        return
    original = getattr(modeling_gemma4, "apply_rotary_pos_emb", None)
    if original is None or getattr(original, _PATCHED_ATTR, False):
        return
    modeling_gemma4.apply_rotary_pos_emb = _wrap(original)
