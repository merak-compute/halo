"""``x * cos + rotate_half(x) * sin`` (transformers' ``apply_rotary_pos_emb`` over ``[B, S, H, D]`` with ``[B, S, D]``
cos/sin) in one kernel each way, with the eager ops' bits.

Eager, each op rounds to the half dtype: ``a = x*cos``, ``b = rotate_half(x)*sin``, ``out = a + b``. Its backward
rounds ``g*cos`` and ``g*sin`` and adds the two paths' contributions to ``x``: for the first half
``g[j]*cos[j] + g[j+D/2]*sin[j+D/2]``, for the second ``g[j+D/2]*cos[j+D/2] - g[j]*sin[j]``, each product rounded, then
the sum (adding the zeros the slice backward pads with is exact). The kernels do the same fp32 products and sums with the
same roundings, so forward and backward return the eager bits; they launch once instead of five and seven times."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rnd(x, DT: tl.constexpr):
    """``x`` rounded to bf16 (nearest, ties to even) and back, on the bits: a ``to(bf16).to(fp32)`` pair may be folded
    away by the compiler. Finite inputs only (the RoPE operands are)."""
    bits = x.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.to(tl.float32, bitcast=True)


@triton.jit(do_not_specialize=["seq", "cos_batch_stride"])
def _rope_kernel(
    X, COS, SIN, OUT, heads, seq, cos_batch_stride, BACKWARD: tl.constexpr, HALF: tl.constexpr, H_BLOCK: tl.constexpr
):
    """One program per position ``(b, s)``: every head's row of ``D = 2 * HALF``. ``cos_batch_stride`` is 0 when one
    cos/sin row set serves every batch row."""
    pos = tl.program_id(0).to(tl.int64)
    DT: tl.constexpr = X.dtype.element_ty
    d = tl.arange(0, HALF)
    cs = (pos // seq) * cos_batch_stride + (pos % seq) * 2 * HALF
    c1 = tl.load(COS + cs + d).to(tl.float32)
    c2 = tl.load(COS + cs + HALF + d).to(tl.float32)
    s1 = tl.load(SIN + cs + d).to(tl.float32)
    s2 = tl.load(SIN + cs + HALF + d).to(tl.float32)
    for h0 in range(0, heads, H_BLOCK):
        h = h0 + tl.arange(0, H_BLOCK)
        rows = (pos * heads + h).to(tl.int64)[:, None] * (2 * HALF)
        hm = (h < heads)[:, None]
        x1 = tl.load(X + rows + d[None, :], mask=hm, other=0.0).to(tl.float32)
        x2 = tl.load(X + rows + HALF + d[None, :], mask=hm, other=0.0).to(tl.float32)
        if BACKWARD:
            # x1's grad: g1*cos1 (the x*cos path) + g2*sin2 (rotate_half put x1 at the second half, times sin2).
            o1 = _rnd(_rnd(x1 * c1[None, :], DT) + _rnd(x2 * s2[None, :], DT), DT)
            # x2's grad: g2*cos2 - g1*sin1 (rotate_half put -x2 at the first half, times sin1).
            o2 = _rnd(_rnd(x2 * c2[None, :], DT) - _rnd(x1 * s1[None, :], DT), DT)
        else:
            # rotate_half(x) = cat(-x2, x1).
            o1 = _rnd(_rnd(x1 * c1[None, :], DT) + _rnd(-x2 * s1[None, :], DT), DT)
            o2 = _rnd(_rnd(x2 * c2[None, :], DT) + _rnd(x1 * s2[None, :], DT), DT)
        tl.store(OUT + rows + d[None, :], o1.to(DT), mask=hm)
        tl.store(OUT + rows + HALF + d[None, :], o2.to(DT), mask=hm)


def _launch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, backward: bool) -> torch.Tensor:
    batch, seq, heads, dim = x.shape
    out = torch.empty_like(x)
    if x.numel():
        cos_batch_stride = 0 if cos.shape[0] == 1 else seq * dim
        _rope_kernel[(batch * seq,)](
            x,
            cos,
            sin,
            out,
            heads,
            seq,
            cos_batch_stride,
            BACKWARD=backward,
            HALF=dim // 2,
            H_BLOCK=min(16, triton.next_power_of_2(heads)),
            num_warps=4,
        )
    return out


class _ExactRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _launch(x, cos, sin, backward=False)

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        return _launch(grad.contiguous(), cos, sin, backward=True), None, None


def exact_rope_supported(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int) -> bool:
    """``x [B, S, H, D]`` contiguous with ``cos``/``sin [B, S, D]`` (or ``[1, S, D]``, shared by every row), all bf16
    dtype on CUDA, D a power of two of at least 32, cos/sin not requiring grad."""
    if unsqueeze_dim != 2 or x.dim() != 4 or cos.dim() != 3 or not x.is_cuda:
        return False
    batch, seq, _, dim = x.shape
    return (
        x.dtype == torch.bfloat16
        and cos.dtype == x.dtype
        and sin.dtype == x.dtype
        and x.is_contiguous()
        and cos.is_contiguous()
        and sin.is_contiguous()
        and cos.shape in ((batch, seq, dim), (1, seq, dim))
        and sin.shape == cos.shape
        and dim >= 32
        and dim & (dim - 1) == 0
        and not cos.requires_grad
        and not sin.requires_grad
    )


def exact_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return _ExactRope.apply(x, cos, sin)
