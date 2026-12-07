"""Causal sliding-window attention on PyTorch's built-in FlashAttention-2 kernels, called directly."""

# SDPA's dispatcher cannot reach them for a sliding window (it takes ``is_causal`` or a dense mask, and a wide-head
# model pins SDPA to mem-efficient process-wide), but the ``aten._flash_attention_forward`` / ``_backward`` ops take a
# window, grouped KV heads and head dims up to 256 themselves. The kernels read FlashAttention's ``[B, S, H, D]``
# layout, which is how the attention modules lay out their projections before the transpose SDPA wants, so no operand
# is copied.

from __future__ import annotations

import torch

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


def warm_flash_window(device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
    """Load the window kernels and run one tiny call each way."""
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
    return _FlashWindowAttention.apply(q, k, v, window_left, float(scale))
