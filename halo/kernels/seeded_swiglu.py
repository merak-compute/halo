"""The SiLU-mul of a gated MLP (``silu(gate) * up``) joined with the seeded dropout of a LoRA adapter that reads its
product, so that the product is not passed over twice:

- :func:`swiglu_dropout` writes the product and its dropped copy from one read of ``gate`` and ``up``.
- :func:`low_rank_dropout_add_swiglu_backward_` takes the product's gradient as the frozen projection's GEMM left it,
  adds the adapter's share through the dropout's backward (:mod:`halo.kernels.seeded_dropout`'s low-rank term) and
  writes the gradients of ``gate`` and ``up`` over them: the summed gradient is never stored.

Each value is the one the separate kernels give: the product is rounded as Liger's ``swiglu_forward`` rounds it
(``silu`` in fp32, rounded, times ``up``), the dropped copy from the rounded product, and the backward reads the summed
gradient rounded to the activations' dtype, as ``swiglu_backward`` would read it back from memory."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.seeded_dropout import (
    _BLOCK,
    _NUM_WARPS,
    _check,
    _keep_lanes,
    _masked_low_rank_term,
    can_add_low_rank_dropouts,
    dropout_threshold,
    tile_grid,
)

# The backward's tile, measured on an H100 at [65536, 9728] bf16: 2.56 ms at 32 x 128 with 8 warps and column tiles on
# the grid's fast axis, against 3.34 ms for the two kernels it replaces and 3.5-3.9 ms at 64 x 64 with 4 warps (the
# SiLU's exponential makes it the one tile kernel that more warps help).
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
    keep = _keep_lanes(seed_ptr, salt, pid * QUARTER + lane, threshold, QUARTER)
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask, other=0)
    # Liger's expression, rounding included: silu in fp32, cast to the activations' dtype, times up in that dtype.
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
    lanes = ((rows[:, None] * n_cols + first_col) // 4 + tl.arange(0, BLOCK_C // 4)[None, :]).to(tl.int32)
    term = _masked_low_rank_term(
        left_ptr, right_ptr, seed_ptr, salt, rows, cols, row_mask, col_mask, n_cols, threshold, lanes,
        RANK, BLOCK_M, BLOCK_C,
    )
    offsets = rows[:, None] * n_cols + cols[None, :]
    mask = row_mask[:, None] & col_mask[None, :]
    acc = tl.load(acc_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    # The product's gradient as the separate add stores it and the separate backward loads it.
    grad = (acc + term * scale).to(acc_ptr.dtype.element_ty)
    # Liger's swiglu backward from here, expression for expression.
    gate = tl.load(gate_ptr + offsets, mask=mask, other=0).to(tl.float32)
    up = tl.load(up_ptr + offsets, mask=mask, other=0)
    sig = tl.sigmoid(gate)
    silu = gate * sig
    grad_up = grad * silu
    grad_gate = grad * (silu * (1 - sig) + sig) * up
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
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ROW_AXIS: tl.constexpr,
):
    """On one ``[BLOCK_M, BLOCK_C]`` tile: each projection's adapter term ``scaling * left @ right.T`` added to its
    rounded base product as ``addmm_`` adds it (fp32 sum, rounded once) and written back over it, then
    :func:`_swiglu_dropout_kernel`'s product and dropped copy from the two sums. ``right`` is the adapter's
    ``[n_cols, RANK]`` up factor."""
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
    # The scaled term rounded to the activations' dtype before the add, as cuBLAS's bf16 addmm_ epilogue rounds it
    # (and PEFT's ``base + lora_B(...) * scaling``): bit-equal to addmm_ on every element measured, 79% without.
    gate_term = (gate_scaling * gate_term).to(dtype).to(tl.float32)
    up_term = (up_scaling * up_term).to(dtype).to(tl.float32)
    gate =(tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32) + gate_term).to(dtype)
    up = (tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32) + up_term).to(dtype)
    tl.store(gate_ptr + offsets, gate, mask=mask)
    tl.store(up_ptr + offsets, up, mask=mask)
    lanes = ((rows[:, None] * n_cols + first_col) // 4 + tl.arange(0, BLOCK_C // 4)[None, :]).to(tl.int32)
    seed = tl.load(seed_ptr) + salt
    r0, r1, r2, r3 = tl.randint4x(seed, lanes)
    bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (BLOCK_M, BLOCK_C)).to(tl.uint32, bitcast=True)
    gate = gate.to(tl.float32)
    # Liger's expression, rounding included: silu in fp32, cast to the activations' dtype, times up in that dtype.
    product = (gate * tl.sigmoid(gate)).cast(up.dtype) * up
    if WITH_PRODUCT:
        tl.store(product_ptr + offsets, product, mask=mask)
    dropped = tl.where(bits >= threshold.to(tl.uint32), product.to(tl.float32) * scale, 0.0)
    tl.store(dropped_ptr + offsets, dropped.to(dropped_ptr.dtype.element_ty), mask=mask)


# The forward's tile: an exponential and two rank-r dots per element, like the backward's.
_LORA_FORWARD_TILE_ROWS = 32
_LORA_FORWARD_TILE_COLS = 128
_LORA_FORWARD_TILE_WARPS = 8


def can_fuse_lora_swiglu(
    gate: torch.Tensor, up: torch.Tensor, lefts: tuple[torch.Tensor, ...], rights: tuple[torch.Tensor, ...]
) -> bool:
    """Whether :func:`lora_swiglu_dropout_` takes these operands: ``gate`` and ``up`` as :func:`can_fuse_swiglu`
    takes them, each adapter's ``[rows, r]`` projection and ``[cols, r]`` up factor of one rank (a power of two from
    16) and dtype, contiguous, and a column count the Philox lanes divide."""
    if not can_fuse_swiglu(gate, up) or gate.dim() != 2 or len(lefts) != 2 or len(rights) != 2:
        return False
    n_rows, n_cols = gate.shape
    rank = lefts[0].shape[-1]
    if rank < 16 or rank & (rank - 1) or n_cols % 4:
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
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """``gate`` and ``up`` (the base projections, rounded) completed in place with their adapters' terms
    (``x.addmm_(lefts[j], rights[j].t(), alpha=scalings[j])``), then :func:`swiglu_dropout` of the two, in one pass.
    The operands must pass :func:`can_fuse_lora_swiglu`."""
    count = _check(gate, seed)
    if not can_fuse_lora_swiglu(gate, up, lefts, rights):
        raise ValueError("lora_swiglu_dropout_ got operands can_fuse_lora_swiglu refuses")
    n_rows, n_cols = gate.shape
    dropped = torch.empty_like(gate)
    product = torch.empty_like(gate) if with_product else None
    if count:
        grid, row_axis = tile_grid(n_rows, n_cols, _LORA_FORWARD_TILE_ROWS, _LORA_FORWARD_TILE_COLS)
        _lora_swiglu_dropout_kernel[grid](
            gate,
            up,
            *lefts,
            *rights,
            product if with_product else dropped,
            dropped,
            seed,
            salt,
            n_rows,
            n_cols,
            float(scalings[0]),
            float(scalings[1]),
            dropout_threshold(p),
            1.0 / (1.0 - p),
            WITH_PRODUCT=with_product,
            RANK=lefts[0].shape[-1],
            BLOCK_M=_LORA_FORWARD_TILE_ROWS,
            BLOCK_C=_LORA_FORWARD_TILE_COLS,
            ROW_AXIS=row_axis,
            num_warps=_LORA_FORWARD_TILE_WARPS,
        )
    return product, dropped


def can_fuse_swiglu(gate: torch.Tensor, up: torch.Tensor) -> bool:
    """Whether the kernels here take ``gate`` and ``up``: contiguous CUDA tensors of one shape and one floating dtype
    under fp32 (the dtypes whose product Liger's kernel rounds the way these reproduce)."""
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


def can_add_low_rank_dropout_into_swiglu_backward(
    acc: torch.Tensor, left: torch.Tensor, right: torch.Tensor, gate: torch.Tensor, up: torch.Tensor
) -> bool:
    """Whether :func:`low_rank_dropout_add_swiglu_backward_` takes these operands."""
    return (
        can_fuse_swiglu(gate, up)
        and can_add_low_rank_dropouts(acc, (left,), (right,))
        and gate.shape == acc.shape
        and gate.dtype == acc.dtype
        and gate.device == acc.device
    )


def low_rank_dropout_add_swiglu_backward_(
    acc: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    gate: torch.Tensor,
    up: torch.Tensor,
    seed: torch.Tensor,
    salt: int,
    p: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradients of ``gate`` and ``up``, written over them, from the gradient of ``silu(gate) * up`` given as
    ``acc + (left @ right) * mask / (1 - p)``: ``low_rank_dropouts_add_(acc, (left,), (right,), ...)`` then Liger's
    ``swiglu_backward(gate, up, acc)`` in one pass that leaves ``acc`` as it was. The operands must pass
    :func:`can_add_low_rank_dropout_into_swiglu_backward`."""
    if not can_add_low_rank_dropout_into_swiglu_backward(acc, left, right, gate, up):
        raise ValueError("low_rank_dropout_add_swiglu_backward_ got operands it refuses")
    if seed.dtype != torch.int64 or seed.numel() != 1 or seed.device != acc.device:
        raise ValueError("a seeded dropout reads its seed from a one-element int64 tensor on the input's device")
    n_rows, n_cols = acc.shape
    grid, row_axis = tile_grid(n_rows, n_cols, _BACKWARD_TILE_ROWS, _BACKWARD_TILE_COLS)
    _low_rank_dropout_add_swiglu_backward_kernel[grid](
        acc,
        left,
        right,
        gate,
        up,
        seed,
        salt,
        n_rows,
        n_cols,
        dropout_threshold(p),
        1.0 / (1.0 - p),
        RANK=left.shape[-1],
        BLOCK_M=_BACKWARD_TILE_ROWS,
        BLOCK_C=_BACKWARD_TILE_COLS,
        ROW_AXIS=row_axis,
        num_warps=_BACKWARD_TILE_WARPS,
    )
    return gate, up
