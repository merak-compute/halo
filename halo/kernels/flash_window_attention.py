"""Causal sliding-window attention on PyTorch's built-in FlashAttention-2 kernels, called directly.

SDPA's dispatcher cannot reach them for a sliding window (it takes ``is_causal`` or a dense mask, and a wide-head model
pins SDPA to mem-efficient process-wide), but the ``aten._flash_attention_forward`` / ``_backward`` ops take a window,
grouped KV heads and head dims up to 256 themselves. The kernels read FlashAttention's ``[B, S, H, D]`` layout, which is
how the attention modules lay out their projections before the transpose SDPA wants, so no operand is copied."""

from __future__ import annotations

import torch

from halo.env import env_flag

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
FLASH_WINDOW_MAX_HEAD_DIM = 256


def flash_window_available() -> bool:
    return torch.cuda.is_available() and hasattr(torch.ops.aten, "_flash_attention_forward")


class _FlashWindowAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, window_left: int, scale: float):
        out, lse, rng_state, unused, _ = torch.ops.aten._flash_attention_forward(
            q,
            k,
            v,
            None,
            None,
            q.shape[1],
            k.shape[1],
            0.0,
            True,
            False,
            scale=scale,
            window_size_left=window_left,
            window_size_right=0,
        )
        ctx.save_for_backward(q, k, v, out, lse, rng_state, unused)
        ctx.window_left, ctx.scale = window_left, scale
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse, rng_state, unused = ctx.saved_tensors
        dq, dk, dv = torch.ops.aten._flash_attention_backward(
            grad_out.contiguous(),
            q,
            k,
            v,
            out,
            lse,
            None,
            None,
            q.shape[1],
            k.shape[1],
            0.0,
            True,
            rng_state,
            unused,
            scale=ctx.scale,
            window_size_left=ctx.window_left,
            window_size_right=0,
        )
        return dq, dk, dv, None, None


def flash_window_supported(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """Whether ``query [B, H, S, D]`` over ``key``/``value [B, Hkv, S, D]`` fits the kernels."""
    return (
        query.is_cuda
        and query.dim() == 4
        and query.dtype in _SUPPORTED_DTYPES
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and query.shape[-1] == key.shape[-1] == value.shape[-1]
        and query.shape[-1] <= FLASH_WINDOW_MAX_HEAD_DIM
        and query.shape[-1] % 8 == 0
        and query.shape[0] == key.shape[0] == value.shape[0]
        and query.shape[-2] == key.shape[-2] == value.shape[-2]
        and key.shape[1] == value.shape[1]
        and query.shape[1] % key.shape[1] == 0
    )


_fa3_func = None
_fa3_checked = False


def _flash3():
    """FlashAttention-3's ``flash_attn_func`` (Hopper build), opt-in with ``HALO_FLASH_WINDOW_FA3=1`` on SM 9.0, else
    None. It runs these windows ~35% faster than the built-in FA2 (fwd+bwd per Gemma 4 sliding layer: 1.39 vs 2.20 ms
    at 8,192 tokens), but on Gemma 4 26B EP8 training it does not reproduce the model's window: step-1 loss 7.041 vs
    7.028 (FA2 and the eager mask) and step 2 2.33 vs 2.10 at 4096x2, so it stays off by default."""
    global _fa3_func, _fa3_checked
    if not _fa3_checked:
        _fa3_checked = True
        if env_flag("HALO_FLASH_WINDOW_FA3", False) and torch.cuda.get_device_capability() == (9, 0):
            try:
                from hopper.flash_attn_interface import flash_attn_func  # noqa: PLC0415

                _fa3_func = flash_attn_func
            except Exception:  # noqa: BLE001 — not installed or not loadable: the built-in kernels serve
                _fa3_func = None
    return _fa3_func


def warm_flash_window(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
    """Import and load the window kernels (FA3's library is large) and run one tiny call each way."""
    with torch.enable_grad():
        q = torch.zeros((1, 2, 128, 256), device=device, dtype=dtype, requires_grad=True)
        k = torch.zeros((1, 1, 128, 256), device=device, dtype=dtype, requires_grad=True)
        flash_window_attention(q, k, k, 64, 1.0).float().sum().backward()


def flash_window_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, window: int | None, scale: float
) -> torch.Tensor:
    """Causal attention of ``query [B, H, S, D]`` over ``key``/``value [B, Hkv, S, D]``, each query seeing itself and the
    ``window - 1`` keys before it (every earlier key when ``window`` is None); returns ``[B, S, H, D]``."""
    q, k, v = (t.transpose(1, 2) for t in (query, key, value))
    q, k, v = (t if t.stride(-1) == 1 else t.contiguous() for t in (q, k, v))
    window_left = -1 if window is None else int(window) - 1
    fa3 = _flash3()
    if fa3 is not None:
        out = fa3(q, k, v, softmax_scale=float(scale), causal=True, window_size=(window_left, 0))
        return out[0] if isinstance(out, tuple) else out
    return _FlashWindowAttention.apply(q, k, v, window_left, float(scale))
