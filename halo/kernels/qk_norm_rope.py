"""The query/key RMSNorms of an attention block and the rotary embedding after them, as one kernel each way."""

# Forward: per token, every query and key head is normed (Liger's llama casting: the mean of squares and ``rstd`` in
# fp32, ``x * rstd`` rounded to the input dtype, times the weight in fp32, rounded once) and rotated as Liger's RoPE
# rotates it (the halves' products and sums in the cos/sin dtype). The separate kernels write the normed heads and read
# them back; here they never leave the registers. ``rstd`` is written for the backward.
#
# Backward: per token, the rotary backward of the attention's query/key gradients (Liger's expressions) and then the
# norms' input gradients with the weight frozen (:mod:`halo.kernels.rms_norm_backward`'s arithmetic), written over the
# incoming gradient.

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra.libdevice import rsqrt
except ModuleNotFoundError:  # older Triton layouts
    from triton.language.extra.cuda.libdevice import rsqrt

_NUM_WARPS = 4
# As Liger's kernels compile (contracted multiply-adds in the rotary): off, a third of the elements leave its bits.
_FP_FUSION = True
# Heads normed and rotated per step of a program: the tile shape whose code rounds as Liger's kernels do (measured
# bit-equal at 8 heads; a 32-head tile compiled to other multiply-add contractions).
_HEAD_GROUP = 8
# Liger's norm forward takes its one-row kernel under this many rows (of a head width up to 256), its 16-row block
# kernel from it on; the two sum a row's squares in different orders.
_LIGER_BLOCK_ROWS_FROM = 4096 * 8


@triton.jit
def _norm_rope_heads(
    x_ptr,
    out_ptr,
    w_ptr,
    rstd_ptr,
    token,
    cos_row,
    sin_row,
    eps,
    offset,
    HEADS: tl.constexpr,
    HALF: tl.constexpr,
    GROUP: tl.constexpr,
    ROWWISE: tl.constexpr,
):
    cols = tl.arange(0, HALF)
    row = token * HEADS * 2 * HALF
    w1 = offset + tl.load(w_ptr + cols).to(tl.float32)
    w2 = offset + tl.load(w_ptr + HALF + cols).to(tl.float32)
    dtype = out_ptr.dtype.element_ty
    for group in tl.static_range(HEADS // GROUP):
        heads = group * GROUP + tl.arange(0, GROUP)
        first = row + heads[:, None] * (2 * HALF) + cols[None, :]
        second = first + HALF
        # The mean of squares over each whole head row, one reduction, as Liger's norm sums it: one row at a time
        # where its launch takes the one-row kernel, a tile of rows where it takes the block kernel.
        if ROWWISE:
            rstd = tl.zeros((GROUP,), dtype=tl.float32)
            for head in tl.static_range(GROUP):
                one = tl.load(x_ptr + row + (group * GROUP + head) * (2 * HALF) + tl.arange(0, 2 * HALF))
                one = one.to(tl.float32)
                one_rstd = rsqrt(tl.sum(one * one, axis=0) / (2 * HALF) + eps)
                rstd = tl.where(tl.arange(0, GROUP) == head, one_rstd, rstd)
        else:
            whole = tl.load(x_ptr + row + heads[:, None] * (2 * HALF) + tl.arange(0, 2 * HALF)[None, :])
            whole = whole.to(tl.float32)
            rstd = rsqrt(tl.sum(whole * whole, axis=1) / (2 * HALF) + eps)
        x1 = tl.load(x_ptr + first).to(tl.float32)
        x2 = tl.load(x_ptr + second).to(tl.float32)
        tl.store(rstd_ptr + token * HEADS + heads, rstd)
        n1 = ((x1 * rstd[:, None]).to(dtype) * w1[None, :]).to(dtype).to(cos_row.dtype)
        n2 = ((x2 * rstd[:, None]).to(dtype) * w2[None, :]).to(dtype).to(cos_row.dtype)
        tl.store(out_ptr + first, n1 * cos_row - n2 * sin_row)
        tl.store(out_ptr + second, n2 * cos_row + n1 * sin_row)


@triton.jit(do_not_specialize=["seq_len"])
def _qk_norm_rope_forward_kernel(
    q_ptr,
    k_ptr,
    q_out_ptr,
    k_out_ptr,
    q_w_ptr,
    k_w_ptr,
    q_rstd_ptr,
    k_rstd_ptr,
    cos_ptr,
    sin_ptr,
    cos_batch_stride,
    cos_row_stride,
    seq_len,
    q_eps,
    k_eps,
    offset,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HALF: tl.constexpr,
    Q_GROUP: tl.constexpr,
    K_GROUP: tl.constexpr,
    Q_ROWWISE: tl.constexpr,
    K_ROWWISE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cos_offset = (token // seq_len) * cos_batch_stride + (token % seq_len) * cos_row_stride + tl.arange(0, HALF)
    cos_row = tl.load(cos_ptr + cos_offset)[None, :]
    sin_row = tl.load(sin_ptr + cos_offset)[None, :]
    _norm_rope_heads(
        q_ptr, q_out_ptr, q_w_ptr, q_rstd_ptr, token, cos_row, sin_row, q_eps, offset, Q_HEADS, HALF, Q_GROUP,
        Q_ROWWISE,
    )
    _norm_rope_heads(
        k_ptr, k_out_ptr, k_w_ptr, k_rstd_ptr, token, cos_row, sin_row, k_eps, offset, K_HEADS, HALF, K_GROUP,
        K_ROWWISE,
    )


@triton.jit
def _rope_norm_backward_heads(
    grad_ptr,
    x_ptr,
    w_ptr,
    rstd_ptr,
    token,
    cos_row,
    sin_row,
    offset,
    HEADS: tl.constexpr,
    HALF: tl.constexpr,
    GROUP: tl.constexpr,
):
    cols = tl.arange(0, HALF)
    row = token * HEADS * 2 * HALF
    w1 = tl.load(w_ptr + cols).to(tl.float32) + offset
    w2 = tl.load(w_ptr + HALF + cols).to(tl.float32) + offset
    dtype = grad_ptr.dtype.element_ty
    for group in tl.static_range(HEADS // GROUP):
        heads = group * GROUP + tl.arange(0, GROUP)
        first = row + heads[:, None] * (2 * HALF) + cols[None, :]
        second = first + HALF
        g1 = tl.load(grad_ptr + first).to(cos_row.dtype)
        g2 = tl.load(grad_ptr + second).to(cos_row.dtype)
        # The rotary backward as Liger computes it, rounded to the gradient's dtype as its in-place store rounds it.
        r1 = (g1 * cos_row + g2 * sin_row).to(dtype).to(tl.float32)
        r2 = (g2 * cos_row - g1 * sin_row).to(dtype).to(tl.float32)
        x1 = tl.load(x_ptr + first).to(tl.float32)
        x2 = tl.load(x_ptr + second).to(tl.float32)
        rstd = tl.load(rstd_ptr + token * HEADS + heads).to(tl.float32)
        s1 = r1 * w1[None, :]
        s2 = r2 * w2[None, :]
        dot = tl.sum(s1 * x1, axis=1) + tl.sum(s2 * x2, axis=1)
        factor = (rstd * rstd * dot / (2 * HALF))[:, None]
        tl.store(grad_ptr + first, (rstd[:, None] * (s1 - factor * x1)).to(dtype))
        tl.store(grad_ptr + second, (rstd[:, None] * (s2 - factor * x2)).to(dtype))


@triton.jit(do_not_specialize=["seq_len"])
def _qk_norm_rope_backward_kernel(
    q_grad_ptr,
    k_grad_ptr,
    q_ptr,
    k_ptr,
    q_w_ptr,
    k_w_ptr,
    q_rstd_ptr,
    k_rstd_ptr,
    cos_ptr,
    sin_ptr,
    cos_batch_stride,
    cos_row_stride,
    seq_len,
    offset,
    Q_HEADS: tl.constexpr,
    K_HEADS: tl.constexpr,
    HALF: tl.constexpr,
    Q_GROUP: tl.constexpr,
    K_GROUP: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    cos_offset = (token // seq_len) * cos_batch_stride + (token % seq_len) * cos_row_stride + tl.arange(0, HALF)
    cos_row = tl.load(cos_ptr + cos_offset)[None, :]
    sin_row = tl.load(sin_ptr + cos_offset)[None, :]
    _rope_norm_backward_heads(
        q_grad_ptr, q_ptr, q_w_ptr, q_rstd_ptr, token, cos_row, sin_row, offset, Q_HEADS, HALF, Q_GROUP
    )
    _rope_norm_backward_heads(
        k_grad_ptr, k_ptr, k_w_ptr, k_rstd_ptr, token, cos_row, sin_row, offset, K_HEADS, HALF, K_GROUP
    )


def _power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def can_fuse_qk_norm_rope(q_raw: torch.Tensor, k_raw: torch.Tensor, cos: torch.Tensor, head_dim: int) -> bool:
    """Whether the fused kernels take ``[tokens, heads * head_dim]`` query and key projections and a
    ``[batch or 1, seq, head_dim]`` cos table: contiguous CUDA tensors, power-of-two head counts and half head dim."""
    if q_raw.dim() != 2 or k_raw.dim() != 2 or cos.dim() != 3 or head_dim % 2:
        return False
    if q_raw.shape[1] % head_dim or k_raw.shape[1] % head_dim or q_raw.shape[0] != k_raw.shape[0]:
        return False
    heads = (q_raw.shape[1] // head_dim, k_raw.shape[1] // head_dim, head_dim // 2)
    if not all(_power_of_two(value) for value in heads) or cos.shape[-1] != head_dim:
        return False
    tensors = (q_raw, k_raw)
    if any(not t.is_cuda or not t.is_contiguous() or t.dtype != q_raw.dtype for t in tensors):
        return False
    return cos.is_cuda and cos.stride(-1) == 1


def _cos_strides(cos: torch.Tensor, batch: int) -> tuple[int, int]:
    batch_stride = cos.stride(0) if cos.shape[0] == batch and batch > 1 else 0
    return batch_stride, cos.stride(1)


def qk_norm_rope(
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_eps: float,
    k_eps: float,
    offset: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
    batch: int,
    head_dim: int,
    q_row_mode: bool = False,
    k_row_mode: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(rope(q_norm(q_raw)), rope(k_norm(k_raw)), q rstd, k rstd)``: the outputs ``[tokens, heads * head_dim]``
    in the token-major layout the attention call reads, the rstd ``[tokens * heads]`` fp32. ``*_row_mode`` is the
    Liger norm's own flag, which sends every launch to its one-row kernel."""
    tokens = q_raw.shape[0]
    q_heads, k_heads = q_raw.shape[1] // head_dim, k_raw.shape[1] // head_dim
    q_out, k_out = torch.empty_like(q_raw), torch.empty_like(k_raw)
    q_rstd = torch.empty(tokens * q_heads, device=q_raw.device, dtype=torch.float32)
    k_rstd = torch.empty(tokens * k_heads, device=q_raw.device, dtype=torch.float32)
    batch_stride, row_stride = _cos_strides(cos, batch)
    if tokens:
        _qk_norm_rope_forward_kernel[(tokens,)](
            q_raw, k_raw, q_out, k_out, q_weight, k_weight, q_rstd, k_rstd, cos, sin, batch_stride, row_stride,
            tokens // batch, float(q_eps), float(k_eps), float(offset),
            Q_HEADS=q_heads, K_HEADS=k_heads, HALF=head_dim // 2, Q_GROUP=min(q_heads, _HEAD_GROUP),
            K_GROUP=min(k_heads, _HEAD_GROUP), Q_ROWWISE=q_row_mode or tokens * q_heads < _LIGER_BLOCK_ROWS_FROM,
            K_ROWWISE=k_row_mode or tokens * k_heads < _LIGER_BLOCK_ROWS_FROM, num_warps=_NUM_WARPS,
            enable_fp_fusion=_FP_FUSION,
        )
    return q_out, k_out, q_rstd, k_rstd


def qk_norm_rope_backward_(
    q_grad: torch.Tensor,
    k_grad: torch.Tensor,
    q_raw: torch.Tensor,
    k_raw: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_rstd: torch.Tensor,
    k_rstd: torch.Tensor,
    offset: float,
    cos: torch.Tensor,
    sin: torch.Tensor,
    batch: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradients of ``q_raw`` and ``k_raw`` from those of :func:`qk_norm_rope`'s outputs (token-major
    ``[tokens, heads * head_dim]``, contiguous), written over them."""
    tokens = q_raw.shape[0]
    if q_grad.shape != q_raw.shape or k_grad.shape != k_raw.shape:
        raise ValueError("qk_norm_rope_backward_ takes gradients of the projections' shapes")
    if not (q_grad.is_contiguous() and k_grad.is_contiguous()):
        raise ValueError("qk_norm_rope_backward_ takes contiguous gradients")
    batch_stride, row_stride = _cos_strides(cos, batch)
    if tokens:
        _qk_norm_rope_backward_kernel[(tokens,)](
            q_grad, k_grad, q_raw, k_raw, q_weight, k_weight, q_rstd, k_rstd, cos, sin, batch_stride, row_stride,
            tokens // batch, float(offset),
            Q_HEADS=q_raw.shape[1] // head_dim, K_HEADS=k_raw.shape[1] // head_dim, HALF=head_dim // 2,
            Q_GROUP=min(q_raw.shape[1] // head_dim, _HEAD_GROUP), K_GROUP=min(k_raw.shape[1] // head_dim, _HEAD_GROUP),
            num_warps=_NUM_WARPS, enable_fp_fusion=_FP_FUSION,
        )
    return q_grad, k_grad
