"""The input gradient of an RMSNorm with a frozen weight, written over the output's gradient:
``dx = rstd * (m - rstd**2 * mean(m * x) * x)`` with ``m = dy * (weight + offset)``, per row, in fp32."""

# Liger's backward also reduces the weight's gradient, for which it runs one program per SM over a share of the rows and
# then sums and casts a ``[SMs, cols]`` plane. With the weight frozen there is nothing to reduce, so here every program
# takes its own rows (several narrow rows at once, for a per-head norm) and the launch is the whole op.

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Elements one program holds: one row of a hidden-wide norm, or this many elements' worth of per-head rows.
_PROGRAM_ELEMENTS = 4096
_NUM_WARPS = 8


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_backward_kernel(
    grad_ptr,
    x_ptr,
    weight_ptr,
    rstd_ptr,
    skip_ptr,
    n_rows,
    n_cols,
    offset,
    HAS_SKIP: tl.constexpr,
    ROWS: tl.constexpr,
    COLS: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    row_mask = rows < n_rows
    col_mask = cols < n_cols
    mask = row_mask[:, None] & col_mask[None, :]
    offsets = rows[:, None] * n_cols + cols[None, :]
    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + cols, mask=col_mask, other=0.0).to(tl.float32) + offset
    rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
    scaled = grad * weight[None, :]
    dot = tl.sum(scaled * x, axis=1)
    out = rstd[:, None] * (scaled - (rstd * rstd * dot / n_cols)[:, None] * x)
    if HAS_SKIP:
        # The gradient arriving over the residual connection around the norm's branch: rounded with the branch's as
        # the sum that follows it in the eager chain rounds them, each first to the output dtype.
        out = out.to(grad_ptr.dtype.element_ty).to(tl.float32)
        out += tl.load(skip_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(grad_ptr + offsets, out.to(grad_ptr.dtype.element_ty), mask=mask)


def rms_norm_backward_(
    grad: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    offset: float = 0.0,
    skip: torch.Tensor | None = None,
) -> torch.Tensor:
    """``grad`` (``[rows, cols]``, the gradient of ``norm(x)``) overwritten with the gradient of ``x``. ``rstd`` is
    the norm's ``rsqrt(mean(x**2) + eps)`` per row, as its forward computed it. ``skip``, a gradient of ``x`` arriving
    by another path (the residual connection around the branch the norm heads), is added in the same pass."""
    n_rows, n_cols = grad.shape
    if x.shape != grad.shape or rstd.numel() != n_rows or weight.numel() != n_cols:
        raise ValueError(
            f"rms_norm_backward_ got a {tuple(grad.shape)} gradient for a {tuple(x.shape)} input, {rstd.numel()} "
            f"row scales and {weight.numel()} weights"
        )
    if not (grad.is_contiguous() and x.is_contiguous() and rstd.is_contiguous()):
        raise ValueError("rms_norm_backward_ takes contiguous tensors")
    if skip is not None and (skip.shape != grad.shape or not skip.is_contiguous() or skip.dtype != grad.dtype):
        raise ValueError("rms_norm_backward_ adds a contiguous gradient of the input's shape and the output's dtype")
    if n_rows == 0:
        return grad
    cols = triton.next_power_of_2(n_cols)
    rows = max(1, _PROGRAM_ELEMENTS // cols)
    _rms_norm_backward_kernel[(triton.cdiv(n_rows, rows),)](
        grad,
        x,
        weight,
        rstd,
        skip if skip is not None else grad,
        n_rows,
        n_cols,
        float(offset),
        HAS_SKIP=skip is not None,
        ROWS=rows,
        COLS=cols,
        num_warps=_NUM_WARPS,
    )
    return grad
