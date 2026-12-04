"""transformers' eager rotary embedding, ``x * cos + rotate_half(x) * sin`` over ``[B, S, H, D]`` half-precision heads,
as one launch each way.

The eager chain is two slices, a negation, a concatenation, two multiplies and an add forward, and the backward of
each, every one a pass over the heads at memory bandwidth and a launch the host builds. The kernels compute the same
values in the same order with the same roundings: each product is rounded to the heads' dtype before the add, as the
eager multiplies store it, so the output and the gradient have the eager bits (a zero's sign aside, where the eager
backward adds the slices' zero padding)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.half_rounding import round_to_bf16

_ROWS = 8
# The kernels round as bf16 rounds.
_HALF_DTYPES = (torch.bfloat16,)


# The row count follows the batch; ``heads`` and ``seq`` only place a row's angles and strides.
@triton.jit(do_not_specialize=["n_rows", "heads", "seq", "angle_rows"])
def _rotary_fwd_kernel(
    x_ptr, cos_ptr, sin_ptr, out_ptr, n_rows, heads, seq, angle_rows, HALF: tl.constexpr, ROWS: tl.constexpr
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.arange(0, HALF)
    width = 2 * HALF
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = (cols < HALF) & (row < n_rows)
        angle = ((row // heads) % angle_rows) * width
        x1 = tl.load(x_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + row * width + HALF + cols, mask=mask, other=0.0).to(tl.float32)
        cos1 = tl.load(cos_ptr + angle + cols, mask=mask, other=0.0).to(tl.float32)
        cos2 = tl.load(cos_ptr + angle + HALF + cols, mask=mask, other=0.0).to(tl.float32)
        sin1 = tl.load(sin_ptr + angle + cols, mask=mask, other=0.0).to(tl.float32)
        sin2 = tl.load(sin_ptr + angle + HALF + cols, mask=mask, other=0.0).to(tl.float32)
        # Each product rounded as the eager multiply stores it, then the add, rounded as the eager add stores it.
        out1 = round_to_bf16(round_to_bf16(x1 * cos1) - round_to_bf16(x2 * sin1))
        out2 = round_to_bf16(round_to_bf16(x2 * cos2) + round_to_bf16(x1 * sin2))
        tl.store(out_ptr + row * width + cols, out1.to(tl.bfloat16), mask=mask)
        tl.store(out_ptr + row * width + HALF + cols, out2.to(tl.bfloat16), mask=mask)


@triton.jit(
    do_not_specialize=["n_rows", "heads", "seq", "angle_rows", "stride_b", "stride_s", "stride_h"],
    do_not_specialize_on_alignment=["grad_ptr"],
)
def _rotary_bwd_kernel(
    grad_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    n_rows,
    heads,
    seq,
    angle_rows,
    stride_b,
    stride_s,
    stride_h,
    HALF: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.arange(0, HALF)
    width = 2 * HALF
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = (cols < HALF) & (row < n_rows)
        token = row // heads
        angle = (token % angle_rows) * width
        # The gradient as it lies: ``[B, S, H, D]`` at any strides with unit-stride rows.
        source = (token // seq) * stride_b + (token % seq) * stride_s + (row % heads) * stride_h
        g1 = tl.load(grad_ptr + source + cols, mask=mask, other=0.0).to(tl.float32)
        g2 = tl.load(grad_ptr + source + HALF + cols, mask=mask, other=0.0).to(tl.float32)
        cos1 = tl.load(cos_ptr + angle + cols, mask=mask, other=0.0).to(tl.float32)
        cos2 = tl.load(cos_ptr + angle + HALF + cols, mask=mask, other=0.0).to(tl.float32)
        sin1 = tl.load(sin_ptr + angle + cols, mask=mask, other=0.0).to(tl.float32)
        sin2 = tl.load(sin_ptr + angle + HALF + cols, mask=mask, other=0.0).to(tl.float32)
        # d x1 = g1 * cos1 + (g * sin)[second half]; d x2 = g2 * cos2 - (g * sin)[first half].
        d1 = round_to_bf16(round_to_bf16(g1 * cos1) + round_to_bf16(g2 * sin2))
        d2 = round_to_bf16(round_to_bf16(g2 * cos2) - round_to_bf16(g1 * sin1))
        tl.store(out_ptr + row * width + cols, d1.to(tl.bfloat16), mask=mask)
        tl.store(out_ptr + row * width + HALF + cols, d2.to(tl.bfloat16), mask=mask)


def _angles(angle: torch.Tensor) -> torch.Tensor:
    return angle if angle.is_contiguous() else angle.contiguous()


class _FusedRotary(torch.autograd.Function):
    """``x`` contiguous ``[B, S, H, D]``; ``cos`` and ``sin`` ``[1 or B, S, D]`` in ``x``'s dtype, without a gradient."""

    @staticmethod
    def forward(ctx, x, cos, sin):
        batch, seq, heads, dim = x.shape
        cos, sin = _angles(cos), _angles(sin)
        out = torch.empty_like(x)
        n_rows = batch * seq * heads
        if n_rows:
            _rotary_fwd_kernel[(triton.cdiv(n_rows, _ROWS),)](
                x, cos, sin, out, n_rows, heads, seq, cos.shape[0] * seq, HALF=dim // 2, ROWS=_ROWS
            )
        ctx.save_for_backward(cos, sin)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        batch, seq, heads, dim = grad.shape
        if grad.stride(-1) != 1:
            grad = grad.contiguous()
        out = torch.empty(grad.shape, dtype=grad.dtype, device=grad.device)
        n_rows = batch * seq * heads
        if n_rows:
            _rotary_bwd_kernel[(triton.cdiv(n_rows, _ROWS),)](
                grad,
                cos,
                sin,
                out,
                n_rows,
                heads,
                seq,
                cos.shape[0] * seq,
                grad.stride(0),
                grad.stride(1),
                grad.stride(2),
                HALF=dim // 2,
                ROWS=_ROWS,
            )
        return out, None, None


def fused_rotary_serves(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> bool:
    """Contiguous half-precision CUDA heads ``[B, S, H, D]`` of an even width, and angles ``[1 or B, S, D]`` of their
    dtype that take no gradient."""
    return (
        type(x) is torch.Tensor
        and x.is_cuda
        and x.dim() == 4
        and x.dtype in _HALF_DTYPES
        and x.is_contiguous()
        and x.shape[-1] % 2 == 0
        and cos.dtype == sin.dtype == x.dtype
        and cos.dim() == sin.dim() == 3
        and cos.shape == sin.shape
        and cos.shape[0] in (1, x.shape[0])
        and cos.shape[1:] == (x.shape[1], x.shape[3])
        and not cos.requires_grad
        and not sin.requires_grad
    )


def fused_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """``x * cos[:, :, None] + rotate_half(x) * sin[:, :, None]`` for operands :func:`fused_rotary_serves` takes."""
    return _FusedRotary.apply(x, cos, sin)


def warm_fused_rotary(head_dim: int, dtype: torch.dtype, device: torch.device) -> None:
    """Compile and load both kernels at one head width. Call with grad enabled; zeros, drawn from no generator."""
    if dtype not in _HALF_DTYPES or device.type != "cuda" or head_dim % 2:
        return
    x = torch.zeros((1, 2, 2, head_dim), device=device, dtype=dtype, requires_grad=True)
    angles = torch.zeros((1, 2, head_dim), device=device, dtype=dtype)
    torch.autograd.grad(fused_rotary(x, angles, angles).float().sum(), x)
