"""``x * cos + rotate_half(x) * sin`` (transformers' ``apply_rotary_pos_emb`` over ``[B, S, H, D]`` with ``[B, S, D]``
cos/sin) in one kernel each way, with the eager ops' bits."""

# Eager, each op rounds to the half dtype: ``a = x*cos``, ``b = rotate_half(x)*sin``, ``out = a + b``. Its backward
# rounds ``g*cos`` and ``g*sin`` and adds the two paths' contributions to ``x``: for the first half ``g[j]*cos[j] +
# g[j+D/2]*sin[j+D/2]``, for the second ``g[j+D/2]*cos[j+D/2] - g[j]*sin[j]``, each product rounded, then the sum
# (adding the zeros the slice backward pads with is exact). The kernel does the same fp32 products and sums with the
# same roundings, so forward and backward return the eager bits; it launches once instead of five and seven times.
#
# A program takes a block of positions with every head of each, the tile padded to powers of two of the head count and
# half width (one binary per pair; the direction is a runtime argument): each position's cos/sin row is loaded once for
# all its heads, and no lane idles on a padded half (a fixed 256-lane half left half of every head-256 row idle and ran
# the ~13 GB a step moves at 8,192 tokens at ~1 TB/s).

from __future__ import annotations

import torch
import triton
import triton.language as tl

_MAX_HALF = 256
# Elements of one half-row tile a program holds (positions x heads x half width).
_TILE_ELEMENTS = 1024


@triton.jit
def _rnd(x):
    """``x`` rounded to bf16 (nearest, ties to even) and back, by the hardware conversion behind inline assembly: a
    ``to(bf16).to(fp32)`` pair may be folded away by the compiler, and rounding on the bits costs five integer ops."""
    half = tl.inline_asm_elementwise("cvt.rn.bf16.f32 $0, $1;", "=h,f", [x], dtype=tl.bfloat16, is_pure=True, pack=1)
    return half.to(tl.float32)


@triton.jit(do_not_specialize=["positions", "heads", "seq", "cos_batch_stride", "half", "backward"])
def _rope_kernel(
    X,
    COS,
    SIN,
    OUT,
    positions,
    heads,
    seq,
    cos_batch_stride,
    half,
    backward,
    P_BLOCK: tl.constexpr,
    HEADS_P: tl.constexpr,
    HALF_P: tl.constexpr,
):
    """``P_BLOCK`` positions ``(b, s)`` a program, every head's row of ``D = 2 * half`` at each. ``cos_batch_stride``
    is 0 when one cos/sin row set serves every batch row; ``backward`` selects the gradient of the forward."""
    d = tl.arange(0, HALF_P)
    dm = d < half
    width = 2 * half
    if P_BLOCK == 1:
        # One position: its cos/sin row loaded once and broadcast over the heads.
        p = tl.program_id(0).to(tl.int64)
        h = tl.arange(0, HEADS_P)
        m = (h < heads)[:, None] & dm[None, :]
        cs = (p // seq) * cos_batch_stride + (p % seq) * width + d
        c1 = tl.load(COS + cs, mask=dm, other=0.0).to(tl.float32)[None, :]
        c2 = tl.load(COS + cs + half, mask=dm, other=0.0).to(tl.float32)[None, :]
        s1 = tl.load(SIN + cs, mask=dm, other=0.0).to(tl.float32)[None, :]
        s2 = tl.load(SIN + cs + half, mask=dm, other=0.0).to(tl.float32)[None, :]
        xs = ((p * heads + h) * width)[:, None] + d[None, :]
    else:
        # Tile rows: P_BLOCK positions of HEADS_P (padded) heads each, flattened; each row reads its position's cos/sin.
        i = tl.arange(0, P_BLOCK * HEADS_P)
        p = tl.program_id(0).to(tl.int64) * P_BLOCK + (i // HEADS_P).to(tl.int64)
        h = i % HEADS_P
        m = ((p < positions) & (h < heads))[:, None] & dm[None, :]
        cs = ((p // seq) * cos_batch_stride + (p % seq) * width)[:, None] + d[None, :]
        c1 = tl.load(COS + cs, mask=m, other=0.0).to(tl.float32)
        c2 = tl.load(COS + cs + half, mask=m, other=0.0).to(tl.float32)
        s1 = tl.load(SIN + cs, mask=m, other=0.0).to(tl.float32)
        s2 = tl.load(SIN + cs + half, mask=m, other=0.0).to(tl.float32)
        xs = ((p * heads + h) * width)[:, None] + d[None, :]
    x1 = tl.load(X + xs, mask=m, other=0.0).to(tl.float32)
    x2 = tl.load(X + xs + half, mask=m, other=0.0).to(tl.float32)
    if backward != 0:
        # x1's grad: g1*cos1 (the x*cos path) + g2*sin2 (rotate_half put x1 at the second half, times sin2).
        o1 = _rnd(_rnd(x1 * c1) + _rnd(x2 * s2))
        # x2's grad: g2*cos2 - g1*sin1 (rotate_half put -x2 at the first half, times sin1).
        o2 = _rnd(_rnd(x2 * c2) - _rnd(x1 * s1))
    else:
        # rotate_half(x) = cat(-x2, x1).
        o1 = _rnd(_rnd(x1 * c1) + _rnd(-x2 * s1))
        o2 = _rnd(_rnd(x2 * c2) + _rnd(x1 * s2))
    tl.store(OUT + xs, o1.to(OUT.dtype.element_ty), mask=m)
    tl.store(OUT + xs + half, o2.to(OUT.dtype.element_ty), mask=m)


_NUM_WARPS = 4
# (heads, half) -> (P_BLOCK, HEADS_P, HALF_P): the launch's host work stays a dict lookup.
_tiles: dict[tuple[int, int], tuple[int, int, int]] = {}


def _tile(heads: int, half: int) -> tuple[int, int, int]:
    """``(P_BLOCK, HEADS_P, HALF_P)`` for a call: heads and half width padded to powers of two, and as many positions
    as fill :data:`_TILE_ELEMENTS`."""
    tile = _tiles.get((heads, half))
    if tile is None:
        heads_p = triton.next_power_of_2(heads)
        half_p = triton.next_power_of_2(half)
        tile = _tiles[(heads, half)] = (max(1, _TILE_ELEMENTS // (heads_p * half_p)), heads_p, half_p)
    return tile


def _launch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, backward: bool) -> torch.Tensor:
    batch, seq, heads, dim = x.shape
    out = torch.empty_like(x)
    if x.numel():
        half = dim // 2
        positions = batch * seq
        p_block, heads_p, half_p = _tile(heads, half)
        _rope_kernel[((positions + p_block - 1) // p_block,)](
            x,
            cos,
            sin,
            out,
            positions,
            heads,
            seq,
            0 if cos.shape[0] == 1 else seq * dim,
            half,
            int(backward),
            P_BLOCK=p_block,
            HEADS_P=heads_p,
            HALF_P=half_p,
            num_warps=_NUM_WARPS,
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
    on CUDA, D even and at most ``2 * _MAX_HALF``, cos/sin not requiring grad."""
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
        and dim % 2 == 0
        and dim <= 2 * _MAX_HALF
        and not cos.requires_grad
        and not sin.requires_grad
    )


def exact_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return _ExactRope.apply(x, cos, sin)


# (heads, head_dim) of Gemma 4 26B-A4B's calls: sliding q and k, global q and k. Any other shape compiles at its first
# call.
_WARM_SHAPES = ((16, 256), (8, 256), (16, 512), (2, 512))


def warm_exact_rope_kernel(device: torch.device) -> None:
    """Compile the kernel's tiles for :data:`_WARM_SHAPES` (both directions share each binary)."""
    with torch.enable_grad():
        for heads, dim in _WARM_SHAPES:
            x = torch.zeros((1, 2, heads, dim), device=device, dtype=torch.bfloat16, requires_grad=True)
            cos = torch.zeros((1, 2, dim), device=device, dtype=torch.bfloat16)
            exact_rope(x, cos, cos).sum().backward()
