"""Fused kernels for the Muse Glimmer decoder layer's elementwise chains, each reproducing the eager module's rounding
(fp32 math inside a norm, one bf16 rounding where the eager op writes a bf16 tensor):

- :func:`rms_norm` / :func:`rms_norm_residual`: ``MuseGlimmerTextCenteredRMSNorm`` (``x * rsqrt(mean(x^2) + eps) *
  (1 + w)``), and the sandwich post-norm added to the residual (``res + norm(x)``) in one pass.
- :func:`rms_norm_backward`: its input gradient (the weight is frozen), the row scale recomputed from ``x``.
- :func:`qk_norm_rope` / :func:`qk_norm_rope_backward_`: the weightless per-head q/k norm, the query scale
  (``qk_scale_factor``) and the rotary embedding, for the query and key of one token in one program.
- :func:`gate_dropout` / :func:`gate_backward_`: ``attn * sigmoid(gate)`` with the seeded dropout the output
  projection's adapter reads, and its backward joined with that adapter's dropped input gradient.
- :func:`softcap_cross_entropy_`: the head's ``softcap(m * logits)`` and the cross-entropy against one target per row,
  rewriting the logits with their gradient."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.seeded_dropout import (
    _BLOCK,
    _NUM_WARPS,
    _check,
    _keep,
    _masked_low_rank_term,
    can_add_low_rank_dropouts,
    dropout_threshold,
    tile_grid,
)


# --------------------------------------------------------------------------------------------------------- RMSNorm
@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_kernel(
    x_ptr, w_ptr, res_ptr, out_ptr, n_rows, n_cols, eps, offset,
    HAS_WEIGHT: tl.constexpr, HAS_RES: tl.constexpr, COLS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, COLS)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / n_cols + eps)
    y = x * rstd
    if HAS_WEIGHT:
        y = y * (tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + offset)
    dtype = out_ptr.dtype.element_ty
    if HAS_RES:
        y = y.to(dtype).to(tl.float32) + tl.load(res_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * n_cols + cols, y.to(dtype), mask=mask)


def _norm_launch(x: torch.Tensor, weight, eps: float, offset: float, residual, out: torch.Tensor) -> torch.Tensor:
    n_rows, n_cols = x.shape
    if n_rows:
        cols = triton.next_power_of_2(n_cols)
        _rms_norm_kernel[(n_rows,)](
            x, weight if weight is not None else x, residual if residual is not None else x, out, n_rows, n_cols,
            float(eps), float(offset), HAS_WEIGHT=weight is not None, HAS_RES=residual is not None, COLS=cols,
            num_warps=8 if cols >= 4096 else 4,
        )
    return out


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float, offset: float = 1.0) -> torch.Tensor:
    """``(x * rsqrt(mean(x^2) + eps) * (weight + offset))`` per row of a contiguous ``[rows, cols]`` ``x``, in fp32,
    rounded to ``x``'s dtype once."""
    return _norm_launch(x, weight, eps, offset, None, torch.empty_like(x))


def rms_norm_residual(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float, residual: torch.Tensor, offset: float = 1.0
) -> torch.Tensor:
    """``residual + rms_norm(x)``, the norm rounded first, as the eager sandwich adds it."""
    return _norm_launch(x, weight, eps, offset, residual, torch.empty_like(x))


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_backward_kernel(
    grad_ptr, x_ptr, w_ptr, skip_ptr, out_ptr, n_rows, n_cols, eps, offset,
    HAS_WEIGHT: tl.constexpr, HAS_SKIP: tl.constexpr, COLS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, COLS)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    grad = tl.load(grad_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / n_cols + eps)
    if HAS_WEIGHT:
        grad = grad * (tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32) + offset)
    dot = tl.sum(grad * x, axis=0)
    out = rstd * grad - x * (rstd * rstd * rstd * dot / n_cols)
    dtype = out_ptr.dtype.element_ty
    if HAS_SKIP:
        out = out.to(dtype).to(tl.float32) + tl.load(skip_ptr + row * n_cols + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * n_cols + cols, out.to(dtype), mask=mask)


def rms_norm_backward(
    grad: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
    offset: float = 1.0,
    skip: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """The gradient of :func:`rms_norm`'s input from its output's ``grad`` (a frozen weight), plus ``skip`` (the
    gradient arriving around the norm's branch), written to ``out`` (``grad`` itself may be passed: each row is read
    whole before it is written)."""
    n_rows, n_cols = grad.shape
    if out is None:
        out = torch.empty_like(grad)
    if n_rows:
        cols = triton.next_power_of_2(n_cols)
        _rms_norm_backward_kernel[(n_rows,)](
            grad, x, weight if weight is not None else x, skip if skip is not None else grad, out, n_rows, n_cols,
            float(eps), float(offset), HAS_WEIGHT=weight is not None, HAS_SKIP=skip is not None, COLS=cols,
            num_warps=8 if cols >= 4096 else 4,
        )
    return out


# ------------------------------------------------------------------------------------------ q/k norm, scale, rope
@triton.jit
def _qk_rows_forward(
    in_ptr, out_ptr, row, c1, c2, s1, s2, eps, scale,
    HEADS: tl.constexpr, D: tl.constexpr, SCALED: tl.constexpr, ROPE: tl.constexpr,
):
    HALF: tl.constexpr = D // 2
    heads = tl.arange(0, HEADS)
    half = tl.arange(0, HALF)
    base = row * (HEADS * D) + heads[:, None] * D + half[None, :]
    x1 = tl.load(in_ptr + base).to(tl.float32)
    x2 = tl.load(in_ptr + base + HALF).to(tl.float32)
    ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / D
    rstd = 1.0 / tl.sqrt(ms + eps)
    dtype = out_ptr.dtype.element_ty
    y1 = (x1 * rstd[:, None]).to(dtype).to(tl.float32)
    y2 = (x2 * rstd[:, None]).to(dtype).to(tl.float32)
    if SCALED:
        y1 = (y1 * scale).to(dtype).to(tl.float32)
        y2 = (y2 * scale).to(dtype).to(tl.float32)
    if ROPE:
        # q * cos + rotate_half(q) * sin, each product and the sum rounded as the eager bf16 ops round them.
        o1 = (y1 * c1[None, :]).to(dtype).to(tl.float32) + (-(y2 * s1[None, :])).to(dtype).to(tl.float32)
        o2 = (y2 * c2[None, :]).to(dtype).to(tl.float32) + (y1 * s2[None, :]).to(dtype).to(tl.float32)
        y1 = o1
        y2 = o2
    tl.store(out_ptr + base, y1.to(dtype))
    tl.store(out_ptr + base + HALF, y2.to(dtype))


@triton.jit
def _qk_rows_backward(
    grad_ptr, in_ptr, row, c1, c2, s1, s2, eps, scale,
    HEADS: tl.constexpr, D: tl.constexpr, SCALED: tl.constexpr, ROPE: tl.constexpr,
):
    HALF: tl.constexpr = D // 2
    heads = tl.arange(0, HEADS)
    half = tl.arange(0, HALF)
    base = row * (HEADS * D) + heads[:, None] * D + half[None, :]
    g1 = tl.load(grad_ptr + base).to(tl.float32)
    g2 = tl.load(grad_ptr + base + HALF).to(tl.float32)
    if ROPE:
        d1 = g1 * c1[None, :] + g2 * s2[None, :]
        d2 = g2 * c2[None, :] - g1 * s1[None, :]
        g1 = d1
        g2 = d2
    if SCALED:
        g1 = g1 * scale
        g2 = g2 * scale
    x1 = tl.load(in_ptr + base).to(tl.float32)
    x2 = tl.load(in_ptr + base + HALF).to(tl.float32)
    ms = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / D
    rstd = 1.0 / tl.sqrt(ms + eps)
    dot = tl.sum(g1 * x1, axis=1) + tl.sum(g2 * x2, axis=1)
    coef = rstd * rstd * rstd * dot / D
    dtype = grad_ptr.dtype.element_ty
    tl.store(grad_ptr + base, (rstd[:, None] * g1 - x1 * coef[:, None]).to(dtype))
    tl.store(grad_ptr + base + HALF, (rstd[:, None] * g2 - x2 * coef[:, None]).to(dtype))


@triton.jit
def _rope_rows(cos_ptr, sin_ptr, row, seq_len, cos_bstride, D: tl.constexpr, ROPE: tl.constexpr):
    HALF: tl.constexpr = D // 2
    half = tl.arange(0, HALF)
    if ROPE:
        base = (row // seq_len) * cos_bstride + (row % seq_len) * D
        c1 = tl.load(cos_ptr + base + half).to(tl.float32)
        c2 = tl.load(cos_ptr + base + HALF + half).to(tl.float32)
        s1 = tl.load(sin_ptr + base + half).to(tl.float32)
        s2 = tl.load(sin_ptr + base + HALF + half).to(tl.float32)
    else:
        c1 = tl.zeros((HALF,), tl.float32)
        c2 = c1
        s1 = c1
        s2 = c1
    return c1, c2, s1, s2


@triton.jit(do_not_specialize=["seq_len", "cos_bstride"])
def _qk_norm_rope_kernel(
    q_ptr, k_ptr, qo_ptr, ko_ptr, cos_ptr, sin_ptr, seq_len, cos_bstride, eps, q_scale,
    QH: tl.constexpr, KH: tl.constexpr, D: tl.constexpr, SCALED: tl.constexpr, ROPE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c1, c2, s1, s2 = _rope_rows(cos_ptr, sin_ptr, row, seq_len, cos_bstride, D, ROPE)
    _qk_rows_forward(q_ptr, qo_ptr, row, c1, c2, s1, s2, eps, q_scale, QH, D, SCALED, ROPE)
    _qk_rows_forward(k_ptr, ko_ptr, row, c1, c2, s1, s2, eps, 1.0, KH, D, False, ROPE)


@triton.jit(do_not_specialize=["seq_len", "cos_bstride"])
def _qk_norm_rope_backward_kernel(
    gq_ptr, gk_ptr, q_ptr, k_ptr, cos_ptr, sin_ptr, seq_len, cos_bstride, eps, q_scale,
    QH: tl.constexpr, KH: tl.constexpr, D: tl.constexpr, SCALED: tl.constexpr, ROPE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c1, c2, s1, s2 = _rope_rows(cos_ptr, sin_ptr, row, seq_len, cos_bstride, D, ROPE)
    _qk_rows_backward(gq_ptr, q_ptr, row, c1, c2, s1, s2, eps, q_scale, QH, D, SCALED, ROPE)
    _qk_rows_backward(gk_ptr, k_ptr, row, c1, c2, s1, s2, eps, 1.0, KH, D, False, ROPE)


def _rope_args(cos, sin, rows: int, seq_len: int, head_dim: int):
    if cos is None:
        return None, None, 0, False
    if cos.dim() != 3 or cos.shape[-1] != head_dim or cos.shape[1] != seq_len or sin.shape != cos.shape:
        raise ValueError(f"qk_norm_rope takes [B or 1, S, D] cos/sin, got {tuple(cos.shape)}")
    if not (cos.is_contiguous() and sin.is_contiguous()):
        cos, sin = cos.contiguous(), sin.contiguous()
    bstride = 0 if cos.shape[0] == 1 else seq_len * head_dim
    return cos, sin, bstride, True


def can_qk_norm_rope(q: torch.Tensor, k: torch.Tensor, q_heads: int, kv_heads: int, head_dim: int) -> bool:
    def pow2(value: int) -> bool:
        return value >= 1 and value & (value - 1) == 0

    return (
        q.is_cuda
        and q.dim() == 2
        and k.dim() == 2
        and q.is_contiguous()
        and k.is_contiguous()
        and q.shape[0] == k.shape[0]
        and q.shape[1] == q_heads * head_dim
        and k.shape[1] == kv_heads * head_dim
        and pow2(q_heads)
        and pow2(kv_heads)
        and pow2(head_dim)
        and head_dim >= 32
        and q.dtype == k.dtype
        and q.dtype in (torch.bfloat16, torch.float16)
    )


def qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    seq_len: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    eps: float,
    q_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(rope(norm(q) * q_scale), rope(norm(k)))`` of ``[rows, heads * head_dim]`` token-major projections, the rope
    skipped where ``cos`` is ``None``."""
    rows = q.shape[0]
    q_out, k_out = torch.empty_like(q), torch.empty_like(k)
    cos, sin, bstride, rope = _rope_args(cos, sin, rows, seq_len, head_dim)
    if rows:
        _qk_norm_rope_kernel[(rows,)](
            q, k, q_out, k_out, cos if rope else q, sin if rope else q, seq_len, bstride, float(eps), float(q_scale),
            QH=q_heads, KH=kv_heads, D=head_dim, SCALED=float(q_scale) != 1.0, ROPE=rope, num_warps=4,
        )
    return q_out, k_out


def qk_norm_rope_backward_(
    grad_q: torch.Tensor,
    grad_k: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor | None,
    sin: torch.Tensor | None,
    seq_len: int,
    q_heads: int,
    kv_heads: int,
    head_dim: int,
    eps: float,
    q_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradients of the raw projections ``q`` and ``k`` from those of :func:`qk_norm_rope`'s outputs, written over
    ``grad_q`` and ``grad_k`` (contiguous, token-major)."""
    rows = q.shape[0]
    cos, sin, bstride, rope = _rope_args(cos, sin, rows, seq_len, head_dim)
    if rows:
        _qk_norm_rope_backward_kernel[(rows,)](
            grad_q, grad_k, q, k, cos if rope else q, sin if rope else q, seq_len, bstride, float(eps),
            float(q_scale), QH=q_heads, KH=kv_heads, D=head_dim, SCALED=float(q_scale) != 1.0, ROPE=rope,
            num_warps=4,
        )
    return grad_q, grad_k


# ------------------------------------------------------------------------------------------------- sigmoid gate
@triton.jit(do_not_specialize=["salt", "n_elements", "threshold"])
def _gate_dropout_kernel(
    a_ptr, g_ptr, out_ptr, dropped_ptr, seed_ptr, salt, n_elements, threshold, scale,
    WITH_OUT: tl.constexpr, WITH_DROPPED: tl.constexpr, BLOCK: tl.constexpr,
):
    QUARTER: tl.constexpr = BLOCK // 4
    pid = tl.program_id(0)
    lane = tl.arange(0, QUARTER)
    offsets = pid.to(tl.int64) * BLOCK + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
    mask = offsets < n_elements
    dtype = a_ptr.dtype.element_ty
    a = tl.load(a_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g).to(dtype).to(tl.float32)
    out = (a * s).to(dtype)
    if WITH_OUT:
        tl.store(out_ptr + offsets, out, mask=mask)
    if WITH_DROPPED:
        keep = _keep(seed_ptr, salt, offsets, threshold)
        tl.store(dropped_ptr + offsets, tl.where(keep, out.to(tl.float32) * scale, 0.0).to(dtype), mask=mask)


def gate_dropout(
    a: torch.Tensor, g: torch.Tensor, seed: torch.Tensor, salt: int, p: float, with_out: bool = True
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """``(a * sigmoid(g), dropout(a * sigmoid(g)))`` (the sigmoid rounded first, as the eager bf16 op rounds it), the
    first ``None`` without ``with_out`` and the second ``None`` at ``p == 0``."""
    count = _check(a, seed)
    with_dropped = p > 0.0
    out = torch.empty_like(a) if (with_out or not with_dropped) else None
    dropped = torch.empty_like(a) if with_dropped else None
    if count:
        _gate_dropout_kernel[(triton.cdiv(count, _BLOCK),)](
            a, g, out if out is not None else dropped, dropped if dropped is not None else out, seed, salt, count,
            dropout_threshold(p), 1.0 / (1.0 - p), WITH_OUT=out is not None, WITH_DROPPED=with_dropped,
            BLOCK=_BLOCK, num_warps=_NUM_WARPS,
        )
    return out, dropped


@triton.jit(do_not_specialize=["salt", "n_rows", "threshold"])
def _gate_backward_kernel(
    acc_ptr, left_ptr, right_ptr, a_ptr, g_ptr, seed_ptr, salt, n_rows, n_cols, threshold, scale,
    HAS_TERM: tl.constexpr, RANK: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
    ROW_AXIS: tl.constexpr,
):
    rows = tl.program_id(ROW_AXIS).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1 - ROW_AXIS) * BLOCK_C + tl.arange(0, BLOCK_C)
    row_mask = rows < n_rows
    col_mask = cols < n_cols
    offsets = rows[:, None] * n_cols + cols[None, :]
    mask = row_mask[:, None] & col_mask[None, :]
    acc = tl.load(acc_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_TERM:
        term = _masked_low_rank_term(
            left_ptr, right_ptr, seed_ptr, salt, rows, cols, row_mask, col_mask, n_cols, threshold, offsets,
            RANK, BLOCK_M, BLOCK_C,
        )
        acc = acc + term * scale
    dtype = acc_ptr.dtype.element_ty
    grad = acc.to(dtype).to(tl.float32)
    a = tl.load(a_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g).to(dtype).to(tl.float32)
    grad_a = grad * s
    grad_g = (grad * a).to(dtype).to(tl.float32) * s * (1.0 - s)
    tl.store(acc_ptr + offsets, grad_a.to(dtype), mask=mask)
    tl.store(g_ptr + offsets, grad_g.to(dtype), mask=mask)


def gate_backward_(
    acc: torch.Tensor,
    left: torch.Tensor | None,
    right: torch.Tensor | None,
    a: torch.Tensor,
    g: torch.Tensor,
    seed: torch.Tensor,
    salt: int,
    p: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """From the gradient of ``a * sigmoid(g)``, given as ``acc`` plus (with ``left``/``right``) the output
    adapter's ``(left @ right) * mask / (1 - p)``, the gradients of ``a`` (written over ``acc``) and of ``g``
    (written over ``g``)."""
    has_term = left is not None
    if has_term and not can_add_low_rank_dropouts(acc, (left,), (right,)):
        raise ValueError("gate_backward_ got a low-rank term can_add_low_rank_dropouts refuses")
    if not (acc.shape == a.shape == g.shape and acc.is_contiguous() and a.is_contiguous() and g.is_contiguous()):
        raise ValueError("gate_backward_ takes contiguous tensors of one shape")
    n_rows, n_cols = acc.shape
    grid, row_axis = tile_grid(n_rows, n_cols, 32, 128)
    _gate_backward_kernel[grid](
        acc, left if has_term else acc, right if has_term else acc, a, g, seed, salt, n_rows, n_cols,
        dropout_threshold(p), 1.0 / (1.0 - p), HAS_TERM=has_term, RANK=left.shape[-1] if has_term else 16,
        BLOCK_M=32, BLOCK_C=128, ROW_AXIS=row_axis, num_warps=8,
    )
    return acc, g


# ------------------------------------------------------------------- LoRA down-projection through the dropout
# Where the dropped tensor comes from: itself, ``a * sigmoid(g)`` (the attention gate), ``silu(gate) * up`` (the MLP).
SOURCE_PLAIN = 0
SOURCE_GATE = 1
SOURCE_SWIGLU = 2


@triton.jit
def _source_tile(src0_ptr, src1_ptr, offsets, mask, SOURCE: tl.constexpr):
    """The dropped tensor's values on a tile, rounded as the eager op that writes it rounds them."""
    if SOURCE == 0:
        x = tl.load(src0_ptr + offsets, mask=mask, other=0.0)
    elif SOURCE == 1:
        dtype = src0_ptr.dtype.element_ty
        a = tl.load(src0_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        s = tl.sigmoid(tl.load(src1_ptr + offsets, mask=mask, other=0.0).to(tl.float32)).to(dtype).to(tl.float32)
        x = (a * s).to(dtype)
    else:
        gate = tl.load(src0_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(src1_ptr + offsets, mask=mask, other=0.0)
        x = (gate * tl.sigmoid(gate)).cast(up.dtype) * up
    return x


@triton.jit
def _dropped_tile(x, seed_ptr, salt, offsets, threshold, scale, DROP: tl.constexpr):
    if DROP:
        keep = _keep(seed_ptr, salt, offsets, threshold)
        return tl.where(keep, x.to(tl.float32) * scale, 0.0).to(x.dtype)
    return x


@triton.jit(do_not_specialize=["n_rows", "salt0", "salt1", "salt2", "threshold", "k_per_split", "n_splits"])
def _dropout_project_kernel(
    src0_ptr, src1_ptr, a0_ptr, a1_ptr, a2_ptr, out_ptr, seed_ptr, salt0, salt1, salt2,
    n_rows, n_cols, k_per_split, n_splits, threshold, scale,
    SOURCE: tl.constexpr, COUNT: tl.constexpr, DROP: tl.constexpr, RANK: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """``out[j, split] = dropout_j(x)[rows, split's columns] @ A_j[:, split's columns].T`` in fp32 for one row tile
    and one column split: the dropped copies are formed on the tile and never written."""
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    rows = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    ranks = tl.arange(0, RANK)
    acc0 = tl.zeros((BLOCK_M, RANK), tl.float32)
    acc1 = tl.zeros((BLOCK_M, RANK), tl.float32)
    acc2 = tl.zeros((BLOCK_M, RANK), tl.float32)
    k_start = pid_k * k_per_split
    for kk in range(0, k_per_split, BLOCK_K):
        local = kk + tl.arange(0, BLOCK_K)
        cols = k_start + local
        col_mask = (cols < n_cols) & (local < k_per_split)
        offsets = rows[:, None] * n_cols + cols[None, :]
        mask = row_mask[:, None] & col_mask[None, :]
        x = _source_tile(src0_ptr, src1_ptr, offsets, mask, SOURCE)
        # Each factor's [RANK, BLOCK_K] tile read along its rows (coalesced), transposed for the dot.
        a_offsets = ranks[:, None].to(tl.int64) * n_cols + cols[None, :]
        a0 = tl.load(a0_ptr + a_offsets, mask=col_mask[None, :], other=0.0)
        acc0 += tl.dot(_dropped_tile(x, seed_ptr, salt0, offsets, threshold, scale, DROP), tl.trans(a0))
        if COUNT > 1:
            a1 = tl.load(a1_ptr + a_offsets, mask=col_mask[None, :], other=0.0)
            acc1 += tl.dot(_dropped_tile(x, seed_ptr, salt1, offsets, threshold, scale, DROP), tl.trans(a1))
        if COUNT > 2:
            a2 = tl.load(a2_ptr + a_offsets, mask=col_mask[None, :], other=0.0)
            acc2 += tl.dot(_dropped_tile(x, seed_ptr, salt2, offsets, threshold, scale, DROP), tl.trans(a2))
    out_offsets = rows[:, None] * RANK + ranks[None, :]
    plane = n_rows * RANK
    tl.store(out_ptr + pid_k * plane + out_offsets, acc0, mask=row_mask[:, None])
    if COUNT > 1:
        tl.store(out_ptr + (n_splits + pid_k) * plane + out_offsets, acc1, mask=row_mask[:, None])
    if COUNT > 2:
        tl.store(out_ptr + (2 * n_splits + pid_k) * plane + out_offsets, acc2, mask=row_mask[:, None])


@triton.jit(do_not_specialize=["n_rows", "salt0", "salt1", "salt2", "threshold", "rows_per_split", "n_splits"])
def _dropout_project_grad_kernel(
    src0_ptr, src1_ptr, g0_ptr, g1_ptr, g2_ptr, out_ptr, seed_ptr, salt0, salt1, salt2,
    n_rows, n_cols, rows_per_split, n_splits, threshold, scale,
    SOURCE: tl.constexpr, COUNT: tl.constexpr, DROP: tl.constexpr, RANK: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """``out[j, split] = grad_j[split's rows].T @ dropout_j(x)[split's rows, column tile]`` in fp32: an adapter's
    down-factor gradient, the dropped copy formed on the tile."""
    pid_k = tl.program_id(0)
    pid_n = tl.program_id(1)
    cols = pid_k.to(tl.int64) * BLOCK_K + tl.arange(0, BLOCK_K)
    col_mask = cols < n_cols
    ranks = tl.arange(0, RANK)
    acc0 = tl.zeros((RANK, BLOCK_K), tl.float32)
    acc1 = tl.zeros((RANK, BLOCK_K), tl.float32)
    acc2 = tl.zeros((RANK, BLOCK_K), tl.float32)
    n_start = pid_n.to(tl.int64) * rows_per_split
    for nn in range(0, rows_per_split, BLOCK_N):
        local = nn + tl.arange(0, BLOCK_N)
        rows = n_start + local
        row_mask = (rows < n_rows) & (local < rows_per_split)
        offsets = rows[:, None] * n_cols + cols[None, :]
        mask = row_mask[:, None] & col_mask[None, :]
        x = _source_tile(src0_ptr, src1_ptr, offsets, mask, SOURCE)
        g_offsets = rows[:, None] * RANK + ranks[None, :]
        g0 = tl.load(g0_ptr + g_offsets, mask=row_mask[:, None], other=0.0)
        acc0 += tl.dot(tl.trans(g0), _dropped_tile(x, seed_ptr, salt0, offsets, threshold, scale, DROP))
        if COUNT > 1:
            g1 = tl.load(g1_ptr + g_offsets, mask=row_mask[:, None], other=0.0)
            acc1 += tl.dot(tl.trans(g1), _dropped_tile(x, seed_ptr, salt1, offsets, threshold, scale, DROP))
        if COUNT > 2:
            g2 = tl.load(g2_ptr + g_offsets, mask=row_mask[:, None], other=0.0)
            acc2 += tl.dot(tl.trans(g2), _dropped_tile(x, seed_ptr, salt2, offsets, threshold, scale, DROP))
    out_offsets = ranks[:, None].to(tl.int64) * n_cols + cols[None, :]
    plane = RANK * n_cols
    tl.store(out_ptr + pid_n * plane + out_offsets, acc0, mask=col_mask[None, :])
    if COUNT > 1:
        tl.store(out_ptr + (n_splits + pid_n) * plane + out_offsets, acc1, mask=col_mask[None, :])
    if COUNT > 2:
        tl.store(out_ptr + (2 * n_splits + pid_n) * plane + out_offsets, acc2, mask=col_mask[None, :])


_PROJECT_BLOCK = 64
# Programs a launch aims for (two waves of the H200's 132 SMs); a short or narrow operand is split to reach them.
_PROJECT_PROGRAMS = 264


def can_dropout_project(sources: tuple[torch.Tensor, ...], factors: tuple[torch.Tensor, ...]) -> bool:
    """Whether :func:`dropout_project` takes ``[rows, cols]`` sources and one to three ``[r, cols]`` factors."""
    x = sources[0]
    if x.dim() != 2 or not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16) or not 1 <= len(factors) <= 3:
        return False
    if x.numel() >= 2**32 or not x.numel():
        return False
    rank = factors[0].shape[0]
    if rank < 16 or rank & (rank - 1) or rank > 128:
        return False
    return all(s.shape == x.shape and s.dtype == x.dtype and s.is_contiguous() for s in sources) and all(
        f.shape == (rank, x.shape[1]) and f.dtype == x.dtype and f.is_contiguous() for f in factors
    )


def dropout_project(
    sources: tuple[torch.Tensor, ...],
    factors: tuple[torch.Tensor, ...],
    seed: torch.Tensor,
    salts: tuple[int, ...],
    p: float,
    source: int = SOURCE_PLAIN,
) -> tuple[torch.Tensor, ...]:
    """``dropout_j(x) @ factors[j].T`` for each factor (``[rows, r]`` in ``x``'s dtype, each sum rounded once), ``x``
    given by ``sources`` as ``source`` says, the masks the seeded dropout draws over ``x``'s flat index."""
    x = sources[0]
    n_rows, n_cols = x.shape
    rank, count = factors[0].shape[0], len(factors)
    # Measured on an H200 at 1024-16384 rows: 128 x 64 tiles with 8 warps beat every other tile tried.
    row_tiles = triton.cdiv(n_rows, 2 * _PROJECT_BLOCK)
    col_tiles = triton.cdiv(n_cols, _PROJECT_BLOCK)
    splits = max(1, min(col_tiles, triton.cdiv(_PROJECT_PROGRAMS, row_tiles)))
    k_per_split = triton.cdiv(col_tiles, splits) * _PROJECT_BLOCK
    splits = triton.cdiv(n_cols, k_per_split)
    partial = torch.empty((count, splits, n_rows, rank), device=x.device, dtype=torch.float32)
    padded = (*factors, *(factors[0],) * (3 - count))
    padded_salts = (*salts, *(salts[0],) * (3 - count))
    _dropout_project_kernel[(row_tiles, splits)](
        x, sources[1] if len(sources) > 1 else x, *padded, partial, seed, *padded_salts, n_rows, n_cols, k_per_split,
        splits, dropout_threshold(p), 1.0 / (1.0 - p), SOURCE=source, COUNT=count, DROP=p > 0.0, RANK=rank,
        BLOCK_M=2 * _PROJECT_BLOCK, BLOCK_K=_PROJECT_BLOCK, num_warps=8, num_stages=3,
    )
    summed = partial[:, 0] if splits == 1 else partial.sum(dim=1)
    return summed.to(x.dtype).unbind(0)


def dropout_project_grad(
    sources: tuple[torch.Tensor, ...],
    grads: tuple[torch.Tensor, ...],
    seed: torch.Tensor,
    salts: tuple[int, ...],
    p: float,
    source: int = SOURCE_PLAIN,
) -> tuple[torch.Tensor, ...]:
    """``grads[j].T @ dropout_j(x)`` for each ``[rows, r]`` gradient of a rank-r projection: the adapters' down-factor
    gradients (``[r, cols]`` in fp32), ``x`` and the masks as :func:`dropout_project` reads them."""
    x = sources[0]
    n_rows, n_cols = x.shape
    rank, count = grads[0].shape[1], len(grads)
    col_tiles = triton.cdiv(n_cols, _PROJECT_BLOCK)
    row_tiles = triton.cdiv(n_rows, _PROJECT_BLOCK)
    splits = max(1, min(row_tiles, triton.cdiv(_PROJECT_PROGRAMS, col_tiles)))
    rows_per_split = triton.cdiv(row_tiles, splits) * _PROJECT_BLOCK
    splits = triton.cdiv(n_rows, rows_per_split)
    partial = torch.empty((count, splits, rank, n_cols), device=x.device, dtype=torch.float32)
    padded = (*grads, *(grads[0],) * (3 - count))
    padded_salts = (*salts, *(salts[0],) * (3 - count))
    _dropout_project_grad_kernel[(col_tiles, splits)](
        x, sources[1] if len(sources) > 1 else x, *padded, partial, seed, *padded_salts, n_rows, n_cols,
        rows_per_split, splits, dropout_threshold(p), 1.0 / (1.0 - p), SOURCE=source, COUNT=count, DROP=p > 0.0,
        RANK=rank, BLOCK_N=_PROJECT_BLOCK, BLOCK_K=_PROJECT_BLOCK, num_warps=4, num_stages=3,
    )
    summed = partial[:, 0] if splits == 1 else partial.sum(dim=1)
    return summed.unbind(0)


# ------------------------------------------------------------------------------------------- LoRA up-projection
@triton.jit(do_not_specialize=["n_rows"])
def _lora_add_kernel(
    out_ptr, left_ptr, right_ptr, n_rows, n_cols, scaling,
    RANK: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr, ROW_AXIS: tl.constexpr,
):
    """``out = out + (left @ right.T) * scaling`` on one tile, rounded as PEFT's eager ops round it: the rank-r product,
    then its scaled copy, then the sum. ``right`` is the adapter's ``[n_cols, RANK]`` up factor."""
    rows = tl.program_id(ROW_AXIS).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1 - ROW_AXIS) * BLOCK_C + tl.arange(0, BLOCK_C)
    row_mask = rows < n_rows
    col_mask = cols < n_cols
    mask = row_mask[:, None] & col_mask[None, :]
    ranks = tl.arange(0, RANK)
    term = tl.dot(
        tl.load(left_ptr + rows[:, None] * RANK + ranks[None, :], mask=row_mask[:, None], other=0.0),
        tl.load(right_ptr + cols[None, :].to(tl.int64) * RANK + ranks[:, None], mask=col_mask[None, :], other=0.0),
    )
    dtype = out_ptr.dtype.element_ty
    term = (term.to(dtype).to(tl.float32) * scaling).to(dtype).to(tl.float32)
    offsets = rows[:, None] * n_cols + cols[None, :]
    out = tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32) + term
    tl.store(out_ptr + offsets, out.to(dtype), mask=mask)


def can_lora_add(out: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> bool:
    if out.dim() != 2 or left.dim() != 2 or right.dim() != 2 or not out.numel():
        return False
    rank = left.shape[1]
    if rank < 16 or rank & (rank - 1) or out.dtype not in (torch.bfloat16, torch.float16):
        return False
    tensors = (out, left, right)
    return (
        all(t.is_cuda and t.is_contiguous() and t.dtype == out.dtype and t.device == out.device for t in tensors)
        and left.shape == (out.shape[0], rank)
        and right.shape == (out.shape[1], rank)
    )


def lora_add_(out: torch.Tensor, left: torch.Tensor, right: torch.Tensor, scaling: float) -> torch.Tensor:
    """``out + (left @ right.T) * scaling`` in place, PEFT's rounding, in one pass over ``out``. The operands must pass
    :func:`can_lora_add`."""
    n_rows, n_cols = out.shape
    grid, row_axis = tile_grid(n_rows, n_cols, 64, 64)
    _lora_add_kernel[grid](
        out, left, right, n_rows, n_cols, float(scaling), RANK=left.shape[1], BLOCK_M=64, BLOCK_C=64,
        ROW_AXIS=row_axis, num_warps=4,
    )
    return out


# ------------------------------------------------------------------------------- softcapped head cross-entropy
_CE_BLOCK = 32768
_CE_WARPS = 32


@triton.jit
def _capped(raw, multiplier, cap, dtype: tl.constexpr):
    """``cap * tanh((raw * multiplier) / cap)`` with each eager bf16 op's rounding: ``(t, z)``, ``t`` the rounded
    tanh and ``z`` the rounded result."""
    scaled = (raw * multiplier).to(dtype).to(tl.float32)
    scaled = (scaled / cap).to(dtype).to(tl.float32)
    # tanh(x) = 1 - 2 / (exp(2x) + 1), stable at both ends in fp32.
    t = (1.0 - 2.0 / (tl.exp(2.0 * scaled) + 1.0)).to(dtype).to(tl.float32)
    z = (t * cap).to(dtype).to(tl.float32)
    return t, z


@triton.jit
def _softcap_ce_kernel(
    logits_ptr, targets_ptr, nll_ptr, entropy_ptr, correct_ptr, scale_ptr, row_stride, n_cols, multiplier, cap,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * row_stride
    target = tl.load(targets_ptr + row)
    scale = tl.load(scale_ptr)
    dtype = logits_ptr.dtype.element_ty

    running_max = float("-inf")
    sum_exp = 0.0
    sum_exp_logit = 0.0
    best_index = 0
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        _, z = _capped(raw, multiplier, cap, dtype)
        z = tl.where(mask, z, float("-inf"))
        block_max = tl.max(z, axis=0)
        best_index = tl.where(block_max > running_max, start + tl.argmax(z, axis=0), best_index)
        new_max = tl.maximum(running_max, block_max)
        rescale = tl.exp(running_max - new_max)
        exps = tl.exp(z - new_max)
        sum_exp = sum_exp * rescale + tl.sum(exps, axis=0)
        sum_exp_logit = sum_exp_logit * rescale + tl.sum(tl.where(mask, exps * z, 0.0), axis=0)
        running_max = new_max

    log_z = running_max + tl.log(sum_exp)
    raw_target = tl.load(row_ptr + target).to(tl.float32)
    _, z_target = _capped(raw_target, multiplier, cap, dtype)
    tl.store(nll_ptr + row, log_z - z_target)
    tl.store(entropy_ptr + row, log_z - sum_exp_logit / sum_exp)
    tl.store(correct_ptr + row, (best_index == target).to(tl.int32))

    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        t, z = _capped(raw, multiplier, cap, dtype)
        grad = tl.exp(z - log_z)
        grad = tl.where(cols == target, grad - 1.0, grad) * scale
        # Back through the cap and the multiplier: d z / d raw = multiplier * (1 - t^2).
        grad = grad.to(dtype).to(tl.float32) * (multiplier * (1.0 - t * t))
        tl.store(row_ptr + cols, grad.to(dtype), mask=mask)


def softcap_cross_entropy_(
    logits: torch.Tensor, targets: torch.Tensor, scale: torch.Tensor, multiplier: float, cap: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(nll, entropy, correct)`` per row of contiguous ``[rows, V]`` raw head outputs ``logits``, scored as
    ``cap * tanh(multiplier * logits / cap)`` (each step rounded to the logits' dtype, as the eager head rounds it);
    ``logits`` is overwritten with ``scale * d loss / d logits`` in its own dtype. ``scale`` is a one-element fp32
    device tensor."""
    rows, vocab = logits.shape
    device = logits.device
    nll = torch.empty(rows, device=device, dtype=torch.float32)
    entropy = torch.empty(rows, device=device, dtype=torch.float32)
    correct = torch.empty(rows, device=device, dtype=torch.int32)
    if rows:
        block = min(_CE_BLOCK, triton.next_power_of_2(vocab))
        _softcap_ce_kernel[(rows,)](
            logits, targets, nll, entropy, correct, scale.reshape(1), logits.stride(0), vocab, float(multiplier),
            float(cap), BLOCK=block, num_warps=_CE_WARPS,
        )
    return nll, entropy, correct
