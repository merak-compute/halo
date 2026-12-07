"""The SiLU-mul of a gated MLP (``silu(gate) * up``) joined with the seeded dropout of a LoRA adapter that reads its
product, so that the product is not passed over twice."""
# The SiLU-mul of a gated MLP (``silu(gate) * up``) joined with the seeded dropout of a LoRA adapter that reads its
# product, so that the product is not passed over twice:
#
# - :func:`swiglu_dropout` writes the product and its dropped copy from one read of ``gate`` and ``up``.
# - :func:`lora_swiglu_dropout_` first completes ``gate`` and ``up`` with their adapters' rank-r terms.
# - :func:`low_rank_dropout_add_swiglu_backward_` takes the product's gradient as the frozen projection's GEMM left it,
#   adds the adapter's share through the dropout's backward and writes the gradients of ``gate`` and ``up`` over them.
#
# Each value is the one the separate eager ops give: ``silu`` in fp32, rounded, times ``up`` (``ACT2FN['silu'](gate) *
# up`` on bf16 tensors), the dropped copy from the rounded product.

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

_BACKWARD_TILE_ROWS = 32
_BACKWARD_TILE_COLS = 128
_BACKWARD_TILE_WARPS = 8


@triton.jit(do_not_specialize=["salt", "n_elements", "threshold"])
def _swiglu_dropout_kernel(
    gate_ptr,
    up_ptr,
    product_ptr,
    dropped_ptr,
    seed_ptr,
    salt,
    n_elements,
    threshold,
    scale,
    WITH_PRODUCT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    QUARTER: tl.constexpr = BLOCK // 4
    pid = tl.program_id(0)
    lane = tl.arange(0, QUARTER)
    offsets = pid.to(tl.int64) * BLOCK + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
    mask = offsets < n_elements
    keep = _keep(seed_ptr, salt, offsets, threshold)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask, other=0)
    product = (gate * tl.sigmoid(gate)).cast(up.dtype) * up
    if WITH_PRODUCT:
        tl.store(product_ptr + offsets, product, mask=mask)
    dropped = tl.where(keep, product.to(tl.float32) * scale, 0.0)
    tl.store(dropped_ptr + offsets, dropped.to(dropped_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["salt", "n_rows", "threshold"])
def _low_rank_dropout_add_swiglu_backward_kernel(
    acc_ptr,
    left_ptr,
    right_ptr,
    gate_ptr,
    up_ptr,
    seed_ptr,
    salt,
    n_rows,
    n_cols,
    threshold,
    scale,
    HAS_TERM: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ROW_AXIS: tl.constexpr,
):
    rows = tl.program_id(ROW_AXIS).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    first_col = tl.program_id(1 - ROW_AXIS) * BLOCK_C
    cols = first_col + tl.arange(0, BLOCK_C)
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
    grad = acc.to(acc_ptr.dtype.element_ty).to(tl.float32)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask, other=0).to(tl.float32)
    sig = tl.sigmoid(gate)
    silu = gate * sig
    grad_up = grad * silu
    grad_gate = grad * up * (sig * (1.0 + gate * (1.0 - sig)))
    tl.store(gate_ptr + offsets, grad_gate.to(gate_ptr.dtype.element_ty), mask=mask)
    tl.store(up_ptr + offsets, grad_up.to(up_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["salt", "n_rows", "threshold"])
def _lora_swiglu_dropout_kernel(
    gate_ptr,
    up_ptr,
    gate_left_ptr,
    up_left_ptr,
    gate_right_ptr,
    up_right_ptr,
    product_ptr,
    dropped_ptr,
    seed_ptr,
    salt,
    n_rows,
    n_cols,
    gate_scaling,
    up_scaling,
    threshold,
    scale,
    WITH_PRODUCT: tl.constexpr,
    WITH_DROPPED: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ROW_AXIS: tl.constexpr,
):
    """On one tile: each projection's adapter term ``scaling * left @ right.T`` rounded and added to its rounded base
    product (PEFT's ``base + lora_B(lora_A(x)) * scaling``) and written back over it, then the SiLU product and its
    dropped copy from the two sums. ``right`` is the adapter's ``[n_cols, RANK]`` up factor."""
    rows = tl.program_id(ROW_AXIS).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    first_col = tl.program_id(1 - ROW_AXIS) * BLOCK_C
    cols = first_col + tl.arange(0, BLOCK_C)
    row_mask = rows < n_rows
    col_mask = cols < n_cols
    mask = row_mask[:, None] & col_mask[None, :]
    ranks = tl.arange(0, RANK)
    offsets = rows[:, None] * n_cols + cols[None, :]
    left_offsets = rows[:, None] * RANK + ranks[None, :]
    right_offsets = cols[None, :].to(tl.int64) * RANK + ranks[:, None]
    gate_term = tl.dot(
        tl.load(gate_left_ptr + left_offsets, mask=row_mask[:, None], other=0.0),
        tl.load(gate_right_ptr + right_offsets, mask=col_mask[None, :], other=0.0),
    )
    up_term = tl.dot(
        tl.load(up_left_ptr + left_offsets, mask=row_mask[:, None], other=0.0),
        tl.load(up_right_ptr + right_offsets, mask=col_mask[None, :], other=0.0),
    )
    dtype = gate_ptr.dtype.element_ty
    gate_term = (gate_scaling * gate_term.to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    up_term = (up_scaling * up_term.to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
    gate = (tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32) + gate_term).to(dtype)
    up = (tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32) + up_term).to(dtype)
    tl.store(gate_ptr + offsets, gate, mask=mask)
    tl.store(up_ptr + offsets, up, mask=mask)
    gate = gate.to(tl.float32)
    product = (gate * tl.sigmoid(gate)).cast(up.dtype) * up
    if WITH_PRODUCT:
        tl.store(product_ptr + offsets, product, mask=mask)
    if WITH_DROPPED:
        keep = _keep(seed_ptr, salt, offsets, threshold)
        dropped = tl.where(keep, product.to(tl.float32) * scale, 0.0)
        tl.store(dropped_ptr + offsets, dropped.to(dropped_ptr.dtype.element_ty), mask=mask)


_LORA_FORWARD_TILE_ROWS = 32
_LORA_FORWARD_TILE_COLS = 128
_LORA_FORWARD_TILE_WARPS = 8


def can_fuse_swiglu(gate: torch.Tensor, up: torch.Tensor) -> bool:
    """Whether the kernels here take ``gate`` and ``up``: contiguous CUDA tensors of one shape and one half dtype."""
    return (
        gate.is_cuda
        and gate.shape == up.shape
        and gate.dtype == up.dtype
        and gate.dtype in (torch.bfloat16, torch.float16)
        and gate.is_contiguous()
        and up.is_contiguous()
        and gate.device == up.device
        and gate.numel() > 0
    )


def can_fuse_lora_swiglu(
    gate: torch.Tensor, up: torch.Tensor, lefts: tuple[torch.Tensor, ...], rights: tuple[torch.Tensor, ...]
) -> bool:
    """Whether :func:`lora_swiglu_dropout_` takes these operands."""
    if not can_fuse_swiglu(gate, up) or gate.dim() != 2 or len(lefts) != 2 or len(rights) != 2:
        return False
    n_rows, n_cols = gate.shape
    rank = lefts[0].shape[-1]
    if rank < 16 or rank & (rank - 1) or n_cols % 4 or gate.numel() >= 2**32:
        return False
    return all(
        left.shape == (n_rows, rank)
        and right.shape == (n_cols, rank)
        and left.dtype == right.dtype == gate.dtype
        and left.is_contiguous()
        and right.is_contiguous()
        and left.device == right.device == gate.device
        for left, right in zip(lefts, rights, strict=True)
    )


def lora_swiglu_dropout_(
    gate: torch.Tensor,
    up: torch.Tensor,
    lefts: tuple[torch.Tensor, torch.Tensor],
    rights: tuple[torch.Tensor, torch.Tensor],
    scalings: tuple[float, float],
    seed: torch.Tensor,
    salt: int,
    p: float,
    with_product: bool = True,
    complete_only: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """``gate`` and ``up`` (the base projections, rounded) completed in place with their adapters' terms, then the
    SiLU product and (where ``p > 0``) its dropped copy, in one pass. Returns ``(product, dropped)``; ``dropped`` is
    ``None`` at ``p == 0`` (the adapter then reads the product). ``complete_only`` writes the completed ``gate`` and
    ``up`` alone. The operands must pass :func:`can_fuse_lora_swiglu`."""
    _check(gate, seed)
    if not can_fuse_lora_swiglu(gate, up, lefts, rights):
        raise ValueError("lora_swiglu_dropout_ got operands can_fuse_lora_swiglu refuses")
    n_rows, n_cols = gate.shape
    with_dropped = p > 0.0 and not complete_only
    dropped = torch.empty_like(gate) if with_dropped else None
    product = torch.empty_like(gate) if (not complete_only and (with_product or not with_dropped)) else None
    grid, row_axis = tile_grid(n_rows, n_cols, _LORA_FORWARD_TILE_ROWS, _LORA_FORWARD_TILE_COLS)
    _lora_swiglu_dropout_kernel[grid](
        gate,
        up,
        *lefts,
        *rights,
        product if product is not None else (dropped if dropped is not None else gate),
        dropped if dropped is not None else (product if product is not None else gate),
        seed,
        salt,
        n_rows,
        n_cols,
        float(scalings[0]),
        float(scalings[1]),
        dropout_threshold(p),
        1.0 / (1.0 - p),
        WITH_PRODUCT=product is not None,
        WITH_DROPPED=with_dropped,
        RANK=lefts[0].shape[-1],
        BLOCK_M=_LORA_FORWARD_TILE_ROWS,
        BLOCK_C=_LORA_FORWARD_TILE_COLS,
        ROW_AXIS=row_axis,
        num_warps=_LORA_FORWARD_TILE_WARPS,
    )
    return product, dropped


def swiglu_dropout(
    gate: torch.Tensor, up: torch.Tensor, seed: torch.Tensor, salt: int, p: float, with_product: bool = True
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """``(silu(gate) * up, seeded_dropout(silu(gate) * up, seed, salt, p))``, the product ``None`` without
    ``with_product``. The operands must pass :func:`can_fuse_swiglu`."""
    count = _check(gate, seed)
    if not can_fuse_swiglu(gate, up):
        raise ValueError("swiglu_dropout got operands can_fuse_swiglu refuses")
    dropped = torch.empty_like(gate)
    product = torch.empty_like(gate) if with_product else None
    _swiglu_dropout_kernel[(triton.cdiv(count, _BLOCK),)](
        gate,
        up,
        product if with_product else dropped,
        dropped,
        seed,
        salt,
        count,
        dropout_threshold(p),
        1.0 / (1.0 - p),
        WITH_PRODUCT=with_product,
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )
    return product, dropped


def swiglu_backward_(
    acc: torch.Tensor,
    left: torch.Tensor | None,
    right: torch.Tensor | None,
    gate: torch.Tensor,
    up: torch.Tensor,
    seed: torch.Tensor,
    salt: int,
    p: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradients of ``gate`` and ``up``, written over them, from the gradient of ``silu(gate) * up`` given as
    ``acc`` plus, with ``left``/``right``, ``(left @ right) * mask / (1 - p)`` (the down adapter's share through its
    dropout; at ``p == 0`` the mask keeps everything). ``acc`` is left as it was."""
    has_term = left is not None
    if has_term and not can_add_low_rank_dropouts(acc, (left,), (right,)):
        raise ValueError("swiglu_backward_ got a low-rank term can_add_low_rank_dropouts refuses")
    if not (can_fuse_swiglu(gate, up) and gate.shape == acc.shape and gate.dtype == acc.dtype and acc.is_contiguous()):
        raise ValueError("swiglu_backward_ got operands it refuses")
    n_rows, n_cols = acc.shape
    grid, row_axis = tile_grid(n_rows, n_cols, _BACKWARD_TILE_ROWS, _BACKWARD_TILE_COLS)
    rank = left.shape[-1] if has_term else 16
    _low_rank_dropout_add_swiglu_backward_kernel[grid](
        acc,
        left if has_term else acc,
        right if has_term else acc,
        gate,
        up,
        seed,
        salt,
        n_rows,
        n_cols,
        dropout_threshold(p),
        1.0 / (1.0 - p),
        HAS_TERM=has_term,
        RANK=rank,
        BLOCK_M=_BACKWARD_TILE_ROWS,
        BLOCK_C=_BACKWARD_TILE_COLS,
        ROW_AXIS=row_axis,
        num_warps=_BACKWARD_TILE_WARPS,
    )
    return gate, up
