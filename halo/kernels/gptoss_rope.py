"""gpt-oss's rotary embedding (``modeling_gpt_oss._apply_rotary_emb`` over ``[B, H, S, D]`` with half-width ``[B, S,
D/2]`` cos/sin) in one kernel each way, with the eager ops' bits. (From the fleet's j000080, agent-1.)

Eager, with ``x1, x2`` the two halves of the head dim and every op rounding to the half dtype:
``first = x1*cos - x2*sin`` and ``second = x2*cos + x1*sin`` (four products, a subtraction, an addition, a ``cat``),
and on the way back ``dx1 = g1*cos + g2*sin`` and ``dx2 = g2*cos - g1*sin`` (four products and the two halves' sums,
then the ``cat`` of the chunk's backward). The kernel does the same fp32 products and sums with the same roundings, so
both directions return the eager bits, in one launch each instead of seven and ten per tensor (about 800 launches a
step over gpt-oss-20b's 24 layers, each a host round trip on a host-bound step).

The forward writes a contiguous ``[B, H, S, D]`` as the eager ``cat`` does. The backward writes the input's gradient in
the input's own memory order (the projection's ``[B, S, H, D]`` rows, of which the rotary sees a transposed view), so
the projection's backward reads it as it is where the eager gradient is copied back to that order first."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rnd(x):
    """``x`` rounded to bf16 (nearest, ties to even) and back, by the hardware conversion behind inline assembly: a
    ``to(bf16).to(fp32)`` pair may be folded away by the compiler."""
    half = tl.inline_asm_elementwise("cvt.rn.bf16.f32 $0, $1;", "=h,f", [x], dtype=tl.bfloat16, is_pure=True, pack=1)
    return half.to(tl.float32)


@triton.jit(do_not_specialize=["seq", "heads", "cos_batch_stride"])
def _rope_kernel(
    X,
    COS,
    SIN,
    OUT,
    seq,
    heads,
    x_stride_b,
    x_stride_h,
    x_stride_s,
    o_stride_b,
    o_stride_h,
    o_stride_s,
    cos_batch_stride,
    HALF: tl.constexpr,
    HEADS_P: tl.constexpr,
    BACKWARD: tl.constexpr,
):
    """One position ``(b, s)`` a program, every head of it: its cos/sin row is loaded once for all heads."""
    pos = tl.program_id(0).to(tl.int64)
    b = pos // seq
    s = pos % seq
    h = tl.arange(0, HEADS_P).to(tl.int64)
    d = tl.arange(0, HALF)
    m = (h < heads)[:, None]
    cs = b * cos_batch_stride + s * HALF + d
    c = tl.load(COS + cs).to(tl.float32)[None, :]
    sn = tl.load(SIN + cs).to(tl.float32)[None, :]
    xs = b * x_stride_b + (h * x_stride_h)[:, None] + s * x_stride_s + d[None, :]
    x1 = tl.load(X + xs, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(X + xs + HALF, mask=m, other=0.0).to(tl.float32)
    if BACKWARD:
        o1 = _rnd(_rnd(x1 * c) + _rnd(x2 * sn))
        o2 = _rnd(_rnd(x2 * c) - _rnd(x1 * sn))
    else:
        o1 = _rnd(_rnd(x1 * c) - _rnd(x2 * sn))
        o2 = _rnd(_rnd(x2 * c) + _rnd(x1 * sn))
    os_ = b * o_stride_b + (h * o_stride_h)[:, None] + s * o_stride_s + d[None, :]
    tl.store(OUT + os_, o1.to(OUT.dtype.element_ty), mask=m)
    tl.store(OUT + os_ + HALF, o2.to(OUT.dtype.element_ty), mask=m)


def _launch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, out: torch.Tensor, backward: bool) -> None:
    batch, heads, seq, dim = x.shape
    if not x.numel():
        return
    _rope_kernel[(batch * seq,)](
        x,
        cos,
        sin,
        out,
        seq,
        heads,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        0 if cos.shape[0] == 1 else seq * (dim // 2),
        HALF=dim // 2,
        HEADS_P=triton.next_power_of_2(heads),
        BACKWARD=backward,
        num_warps=4,
    )


class _GptOssRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        ctx.x_order = x.stride()
        ctx.x_shape = x.shape
        out = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        _launch(x, cos, sin, out, backward=False)
        return out

    @staticmethod
    def backward(ctx, grad):
        cos, sin = ctx.saved_tensors
        if grad.stride(-1) != 1:
            grad = grad.contiguous()
        # The input's gradient in the input's own memory order.
        grad_x = torch.empty_strided(ctx.x_shape, ctx.x_order, device=grad.device, dtype=grad.dtype)
        _launch(grad, cos, sin, grad_x, backward=True)
        return grad_x, None, None


def _dense_order(x: torch.Tensor) -> bool:
    """Whether ``x``'s strides are a permutation of a dense layout (no gaps, no overlap), so ``empty_strided`` with them
    allocates exactly its elements."""
    sizes_strides = sorted(zip(x.stride(), x.shape))
    expected = 1
    for stride, size in sizes_strides:
        if size != 1 and stride != expected:
            return False
        expected *= size
    return True


def gptoss_rope_supported(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> bool:
    """``x [B, H, S, D]`` bf16 on CUDA with unit stride on the head dim and a dense layout, ``cos``/``sin`` contiguous
    ``[B, S, D/2]`` (or ``[1, S, D/2]``) bf16 not requiring grad, ``D/2`` a power of two."""
    if x.dim() != 4 or cos.dim() != 3 or not x.is_cuda:
        return False
    batch, _, seq, dim = x.shape
    half = dim // 2
    return (
        x.dtype == torch.bfloat16
        and cos.dtype == x.dtype
        and sin.dtype == x.dtype
        and x.stride(-1) == 1
        and _dense_order(x)
        and dim % 2 == 0
        and half & (half - 1) == 0
        and half <= 256
        and cos.is_contiguous()
        and sin.is_contiguous()
        and cos.shape in ((batch, seq, half), (1, seq, half))
        and sin.shape == cos.shape
        and not cos.requires_grad
        and not sin.requires_grad
    )


def gptoss_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return _GptOssRope.apply(x, cos, sin)


def warm_gptoss_rope_kernels(device: torch.device, heads: tuple[int, ...] = (64, 8), dim: int = 64) -> None:
    """Compile both directions for the head counts given (gpt-oss-20b: 64 query and 8 key heads of 64)."""
    with torch.enable_grad():
        for count in heads:
            base = torch.zeros((1, 2, count, dim), device=device, dtype=torch.bfloat16, requires_grad=True)
            cos = torch.zeros((1, 2, dim // 2), device=device, dtype=torch.bfloat16)
            gptoss_rope(base.transpose(1, 2), cos, cos).float().sum().backward()
