"""Dropout whose mask is a function of a seed and the element's index, so that a backward (or a checkpoint's
recompute) draws the mask its forward drew without anyone keeping it: Philox-4x32 keyed by ``seed + salt``, one call
per lane of four elements, each element kept when its 32-bit draw is at least ``p * 2**32``. The seed is read on the
device, so a kernel captured in a CUDA graph draws a new mask at every replay once the seed tensor is advanced.

torch's dropout keeps a byte mask and its consumer the dropped copy, 3 bytes an element between them, for the backward;
these keep nothing. :func:`seeded_dropout` writes ``x * mask / (1 - p)`` rounded once from fp32, as torch's fused
dropout does; :func:`seeded_dropout_add_` adds ``t * mask / (1 - p)`` into an accumulator, the dropout's backward and
the sum that follows it in one pass."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Elements one program draws and writes: 256 Philox lanes.
_BLOCK = 1024
_NUM_WARPS = 8
# A salt sits above the seed's 32 bits, so two salts never share a Philox key at any seed.
SALT_SHIFT = 32
_MAX_ELEMENTS = 1 << 33


@triton.jit
def _keep_lanes(seed_ptr, salt, lane_index, threshold, QUARTER: tl.constexpr):
    """``[QUARTER, 4]`` booleans, true where the element is kept."""
    seed = tl.load(seed_ptr) + salt
    r0, r1, r2, r3 = tl.randint4x(seed, lane_index)
    bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (QUARTER, 4)).to(tl.uint32, bitcast=True)
    return bits >= threshold.to(tl.uint32)


@triton.jit(do_not_specialize=["salt", "n_elements", "threshold"])
def _seeded_dropout_kernel(x_ptr, out_ptr, seed_ptr, salt, n_elements, threshold, scale, BLOCK: tl.constexpr):
    QUARTER: tl.constexpr = BLOCK // 4
    pid = tl.program_id(0)
    lane = tl.arange(0, QUARTER)
    offsets = pid.to(tl.int64) * BLOCK + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
    mask = offsets < n_elements
    keep = _keep_lanes(seed_ptr, salt, pid * QUARTER + lane, threshold, QUARTER)
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    out = tl.where(keep, x * scale, 0.0)
    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["salt", "n_elements", "threshold"])
def _seeded_dropout_add_kernel(acc_ptr, t_ptr, seed_ptr, salt, n_elements, threshold, scale, BLOCK: tl.constexpr):
    QUARTER: tl.constexpr = BLOCK // 4
    pid = tl.program_id(0)
    lane = tl.arange(0, QUARTER)
    offsets = pid.to(tl.int64) * BLOCK + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
    mask = offsets < n_elements
    keep = _keep_lanes(seed_ptr, salt, pid * QUARTER + lane, threshold, QUARTER)
    acc = tl.load(acc_ptr + offsets, mask=mask).to(tl.float32)
    t = tl.load(t_ptr + offsets, mask=mask).to(tl.float32)
    out = acc + tl.where(keep, t * scale, 0.0)
    tl.store(acc_ptr + offsets, out.to(acc_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["salt0", "salt1", "salt2", "n_elements", "threshold"])
def _seeded_dropout_many_kernel(
    x_ptr,
    out0_ptr,
    out1_ptr,
    out2_ptr,
    seed_ptr,
    salt0,
    salt1,
    salt2,
    n_elements,
    threshold,
    scale,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``COUNT`` dropouts of one tensor, each under its own salt, from one read of it."""
    QUARTER: tl.constexpr = BLOCK // 4
    pid = tl.program_id(0)
    lane = tl.arange(0, QUARTER)
    offsets = pid.to(tl.int64) * BLOCK + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
    mask = offsets < n_elements
    lanes = pid * QUARTER + lane
    scaled = tl.load(x_ptr + offsets, mask=mask).to(tl.float32) * scale
    keep = _keep_lanes(seed_ptr, salt0, lanes, threshold, QUARTER)
    tl.store(out0_ptr + offsets, tl.where(keep, scaled, 0.0).to(out0_ptr.dtype.element_ty), mask=mask)
    if COUNT > 1:
        keep = _keep_lanes(seed_ptr, salt1, lanes, threshold, QUARTER)
        tl.store(out1_ptr + offsets, tl.where(keep, scaled, 0.0).to(out1_ptr.dtype.element_ty), mask=mask)
    if COUNT > 2:
        keep = _keep_lanes(seed_ptr, salt2, lanes, threshold, QUARTER)
        tl.store(out2_ptr + offsets, tl.where(keep, scaled, 0.0).to(out2_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["salt0", "salt1", "salt2", "n_elements", "threshold"])
def _seeded_dropout_add_many_kernel(
    acc_ptr,
    t0_ptr,
    t1_ptr,
    t2_ptr,
    seed_ptr,
    salt0,
    salt1,
    salt2,
    n_elements,
    threshold,
    scale,
    COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """``acc += sum_j t_j * mask_j * scale`` over ``COUNT`` addends, each under its own salt's mask."""
    QUARTER: tl.constexpr = BLOCK // 4
    pid = tl.program_id(0)
    lane = tl.arange(0, QUARTER)
    offsets = pid.to(tl.int64) * BLOCK + (lane[:, None] * 4 + tl.arange(0, 4)[None, :])
    mask = offsets < n_elements
    lanes = pid * QUARTER + lane
    keep = _keep_lanes(seed_ptr, salt0, lanes, threshold, QUARTER)
    total = tl.where(keep, tl.load(t0_ptr + offsets, mask=mask).to(tl.float32), 0.0)
    if COUNT > 1:
        keep = _keep_lanes(seed_ptr, salt1, lanes, threshold, QUARTER)
        total += tl.where(keep, tl.load(t1_ptr + offsets, mask=mask).to(tl.float32), 0.0)
    if COUNT > 2:
        keep = _keep_lanes(seed_ptr, salt2, lanes, threshold, QUARTER)
        total += tl.where(keep, tl.load(t2_ptr + offsets, mask=mask).to(tl.float32), 0.0)
    acc = tl.load(acc_ptr + offsets, mask=mask).to(tl.float32)
    tl.store(acc_ptr + offsets, (acc + total * scale).to(acc_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _masked_low_rank_term(
    left_ptr, right_ptr, seed_ptr, salt, rows, cols, row_mask, col_mask, n_cols, threshold, lanes,
    RANK: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """``(left @ right)[rows, cols]`` in fp32, zero where the dropout under ``salt`` drops the element."""
    ranks = tl.arange(0, RANK)
    left = tl.load(left_ptr + rows[:, None] * RANK + ranks[None, :], mask=row_mask[:, None], other=0.0)
    right = tl.load(right_ptr + ranks[:, None].to(tl.int64) * n_cols + cols[None, :], mask=col_mask[None, :], other=0.0)
    term = tl.dot(left, right)
    seed = tl.load(seed_ptr) + salt
    r0, r1, r2, r3 = tl.randint4x(seed, lanes)
    bits = tl.reshape(tl.join(tl.join(r0, r1), tl.join(r2, r3)), (BLOCK_M, BLOCK_C)).to(tl.uint32, bitcast=True)
    return tl.where(bits >= threshold.to(tl.uint32), term, 0.0)


@triton.jit(do_not_specialize=["salt0", "salt1", "salt2", "n_rows", "threshold"])
def _low_rank_dropout_add_kernel(
    acc_ptr,
    left0_ptr,
    left1_ptr,
    left2_ptr,
    right0_ptr,
    right1_ptr,
    right2_ptr,
    seed_ptr,
    salt0,
    salt1,
    salt2,
    n_rows,
    n_cols,
    threshold,
    scale,
    COUNT: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ROW_AXIS: tl.constexpr,
):
    """``acc += sum_j (left_j @ right_j) * mask_j * scale`` on one ``[BLOCK_M, BLOCK_C]`` tile: the rank-``RANK``
    products are formed in the kernel and never written. The grid's axis ``ROW_AXIS`` counts row tiles."""
    rows = tl.program_id(ROW_AXIS).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    first_col = tl.program_id(1 - ROW_AXIS) * BLOCK_C
    cols = first_col + tl.arange(0, BLOCK_C)
    row_mask = rows < n_rows
    col_mask = cols < n_cols
    # The lane of four elements each element's draw comes from, by its flat index, as the elementwise kernels key it.
    lanes = ((rows[:, None] * n_cols + first_col) // 4 + tl.arange(0, BLOCK_C // 4)[None, :]).to(tl.int32)
    total = _masked_low_rank_term(
        left0_ptr, right0_ptr, seed_ptr, salt0, rows, cols, row_mask, col_mask, n_cols, threshold, lanes,
        RANK, BLOCK_M, BLOCK_C,
    )
    if COUNT > 1:
        total += _masked_low_rank_term(
            left1_ptr, right1_ptr, seed_ptr, salt1, rows, cols, row_mask, col_mask, n_cols, threshold, lanes,
            RANK, BLOCK_M, BLOCK_C,
        )
    if COUNT > 2:
        total += _masked_low_rank_term(
            left2_ptr, right2_ptr, seed_ptr, salt2, rows, cols, row_mask, col_mask, n_cols, threshold, lanes,
            RANK, BLOCK_M, BLOCK_C,
        )
    offsets = rows[:, None] * n_cols + cols[None, :]
    mask = row_mask[:, None] & col_mask[None, :]
    acc = tl.load(acc_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(acc_ptr + offsets, (acc + total * scale).to(acc_ptr.dtype.element_ty), mask=mask)


def dropout_threshold(p: float) -> int:
    """The 32-bit draw below which an element is dropped, for a drop probability ``p`` in ``[0, 1)``."""
    if not 0.0 <= p < 1.0:
        raise ValueError(f"a seeded dropout takes a drop probability in [0, 1), got {p}")
    return min(round(p * 2**32), 2**32 - 1)


def salt_of(index: int) -> int:
    """The salt of the ``index``-th dropout of a model (``index >= 0``)."""
    return (index + 1) << SALT_SHIFT


def _check(x: torch.Tensor, seed: torch.Tensor) -> int:
    count = x.numel()
    if not x.is_cuda or not x.is_contiguous() or count >= _MAX_ELEMENTS:
        raise ValueError(f"a seeded dropout takes a contiguous CUDA tensor under 2**33 elements, got {tuple(x.shape)}")
    if seed.dtype != torch.int64 or seed.numel() != 1 or seed.device != x.device:
        raise ValueError("a seeded dropout reads its seed from a one-element int64 tensor on the input's device")
    return count


def seeded_dropout(x: torch.Tensor, seed: torch.Tensor, salt: int, p: float) -> torch.Tensor:
    """``x * mask / (1 - p)`` in ``x``'s dtype, the mask drawn from ``(seed, salt)`` over ``x``'s flat index."""
    count = _check(x, seed)
    out = torch.empty_like(x)
    if count:
        _seeded_dropout_kernel[(triton.cdiv(count, _BLOCK),)](
            x, out, seed, salt, count, dropout_threshold(p), 1.0 / (1.0 - p), BLOCK=_BLOCK, num_warps=_NUM_WARPS
        )
    return out


_MOST_AT_ONCE = 3


def seeded_dropouts(x: torch.Tensor, seed: torch.Tensor, salts: tuple[int, ...], p: float) -> tuple[torch.Tensor, ...]:
    """``seeded_dropout(x, seed, salt, p)`` for each of ``salts`` (three at most), from one read of ``x``. The outputs
    are the slices of one ``[len(salts), *x.shape]`` buffer, so a batched GEMM takes them together."""
    count = _check(x, seed)
    if not 1 <= len(salts) <= _MOST_AT_ONCE:
        raise ValueError(f"seeded_dropouts draws one to {_MOST_AT_ONCE} masks at once, got {len(salts)} salts")
    outs = x.new_empty((len(salts), *x.shape)).unbind(0)
    if count:
        # A pointer and a salt the kernel does not reach at this COUNT repeat the first.
        pointers = (*outs, *(outs[0],) * (_MOST_AT_ONCE - len(outs)))
        padded = (*salts, *(salts[0],) * (_MOST_AT_ONCE - len(salts)))
        _seeded_dropout_many_kernel[(triton.cdiv(count, _BLOCK),)](
            x,
            *pointers,
            seed,
            *padded,
            count,
            dropout_threshold(p),
            1.0 / (1.0 - p),
            COUNT=len(salts),
            BLOCK=_BLOCK,
            num_warps=_NUM_WARPS,
        )
    return outs


def seeded_dropouts_add_(
    acc: torch.Tensor, addends: tuple[torch.Tensor, ...], seed: torch.Tensor, salts: tuple[int, ...], p: float
) -> torch.Tensor:
    """``acc += sum_j addends[j] * mask_j / (1 - p)`` in place, ``mask_j`` the one drawn under ``salts[j]`` (three
    addends at most). The sum is taken in fp32 and rounded to ``acc``'s dtype once."""
    if not 1 <= len(addends) <= _MOST_AT_ONCE or len(addends) != len(salts):
        raise ValueError(f"seeded_dropouts_add_ takes one to {_MOST_AT_ONCE} addends and as many salts")
    count = _check(addends[0], seed)
    tensors = (acc, *addends)
    if any(t.numel() != count or not t.is_contiguous() or t.device != acc.device for t in tensors):
        raise ValueError("the accumulator and its addends must be contiguous tensors of one element count")
    if count:
        pointers = (*addends, *(addends[0],) * (_MOST_AT_ONCE - len(addends)))
        padded = (*salts, *(salts[0],) * (_MOST_AT_ONCE - len(salts)))
        _seeded_dropout_add_many_kernel[(triton.cdiv(count, _BLOCK),)](
            acc,
            *pointers,
            seed,
            *padded,
            count,
            dropout_threshold(p),
            1.0 / (1.0 - p),
            COUNT=len(addends),
            BLOCK=_BLOCK,
            num_warps=_NUM_WARPS,
        )
    return acc


_TILE = 64
_TILE_WARPS = 4
# The most programs a launch takes along its second and third axes.
_MAX_SLOW_AXIS = 65535


def tile_grid(n_rows: int, n_cols: int, tile_rows: int, tile_cols: int) -> tuple[tuple[int, int], int]:
    """``(grid, row axis)`` of a tile kernel over ``[n_rows, n_cols]``: column tiles on the grid's fast axis, so
    that consecutive programs walk along the same rows (5-9% faster on an H100 than row tiles first, at every shape
    the lean blocks use), unless the row tiles outnumber what the slow axis takes."""
    row_tiles, col_tiles = triton.cdiv(n_rows, tile_rows), triton.cdiv(n_cols, tile_cols)
    if row_tiles <= _MAX_SLOW_AXIS:
        return (col_tiles, row_tiles), 1
    return (row_tiles, col_tiles), 0


def can_add_low_rank_dropouts(acc: torch.Tensor, lefts: tuple[torch.Tensor, ...], rights: tuple[torch.Tensor, ...]) -> bool:
    """Whether :func:`low_rank_dropouts_add_` takes these operands: one to three ``[rows, r] @ [r, cols]`` products
    of one rank, a power of two from 16 up (the kernel's dot runs on tensor cores at those shapes), and a column
    count the four-element Philox lanes divide."""
    if not 1 <= len(lefts) <= _MOST_AT_ONCE or len(lefts) != len(rights) or acc.dim() != 2:
        return False
    n_rows, n_cols = acc.shape
    rank = lefts[0].shape[-1]
    if rank < 16 or rank & (rank - 1) or n_cols % 4 or acc.numel() >= _MAX_ELEMENTS or not acc.numel():
        return False
    tensors = (acc, *lefts, *rights)
    if any(not t.is_cuda or not t.is_contiguous() or t.dtype != acc.dtype or t.device != acc.device for t in tensors):
        return False
    return all(
        left.shape == (n_rows, rank) and right.shape == (rank, n_cols) for left, right in zip(lefts, rights, strict=True)
    )


def low_rank_dropouts_add_(
    acc: torch.Tensor,
    lefts: tuple[torch.Tensor, ...],
    rights: tuple[torch.Tensor, ...],
    seed: torch.Tensor,
    salts: tuple[int, ...],
    p: float,
) -> torch.Tensor:
    """``acc += sum_j (lefts[j] @ rights[j]) * mask_j / (1 - p)`` in place, ``mask_j`` the one
    :func:`seeded_dropout` draws under ``salts[j]`` over a tensor of ``acc``'s shape: a LoRA adapter's input gradient
    through its dropout, for up to three adapters reading one tensor, without writing the ``[rows, cols]`` products.
    The operands must pass :func:`can_add_low_rank_dropouts`."""
    if not can_add_low_rank_dropouts(acc, lefts, rights) or len(salts) != len(lefts):
        raise ValueError("low_rank_dropouts_add_ got operands can_add_low_rank_dropouts refuses")
    if seed.dtype != torch.int64 or seed.numel() != 1 or seed.device != acc.device:
        raise ValueError("a seeded dropout reads its seed from a one-element int64 tensor on the input's device")
    n_rows, n_cols = acc.shape
    padded_lefts = (*lefts, *(lefts[0],) * (_MOST_AT_ONCE - len(lefts)))
    padded_rights = (*rights, *(rights[0],) * (_MOST_AT_ONCE - len(rights)))
    padded_salts = (*salts, *(salts[0],) * (_MOST_AT_ONCE - len(salts)))
    grid, row_axis = tile_grid(n_rows, n_cols, _TILE, _TILE)
    _low_rank_dropout_add_kernel[grid](
        acc,
        *padded_lefts,
        *padded_rights,
        seed,
        *padded_salts,
        n_rows,
        n_cols,
        dropout_threshold(p),
        1.0 / (1.0 - p),
        COUNT=len(lefts),
        RANK=lefts[0].shape[-1],
        BLOCK_M=_TILE,
        BLOCK_C=_TILE,
        ROW_AXIS=row_axis,
        num_warps=_TILE_WARPS,
    )
    return acc


@triton.jit(do_not_specialize=["n_rows"])
def _lora_residual_add_kernel(
    out_ptr,
    left_ptr,
    right_ptr,
    residual_ptr,
    n_rows,
    n_cols,
    scaling,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
    ROW_AXIS: tl.constexpr,
):
    """``out = (out + scaling * left @ right.T) + residual`` on one tile, rounded where ``addmm_`` and the ``add_``
    after it round: the scaled term, the first sum and the second, each to the output's dtype. ``right`` is the
    adapter's ``[n_cols, RANK]`` up factor."""
    rows = tl.program_id(ROW_AXIS).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1 - ROW_AXIS) * BLOCK_C + tl.arange(0, BLOCK_C)
    row_mask = rows < n_rows
    col_mask = cols < n_cols
    mask = row_mask[:, None] & col_mask[None, :]
    ranks = tl.arange(0, RANK)
    offsets = rows[:, None] * n_cols + cols[None, :]
    term = tl.dot(
        tl.load(left_ptr + rows[:, None] * RANK + ranks[None, :], mask=row_mask[:, None], other=0.0),
        tl.load(right_ptr + cols[None, :].to(tl.int64) * RANK + ranks[:, None], mask=col_mask[None, :], other=0.0),
    )
    dtype = out_ptr.dtype.element_ty
    term = (scaling * term).to(dtype).to(tl.float32)
    out = (tl.load(out_ptr + offsets, mask=mask, other=0.0).to(tl.float32) + term).to(dtype).to(tl.float32)
    out += tl.load(residual_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offsets, out.to(dtype), mask=mask)


def can_add_lora_residual(out: torch.Tensor, left: torch.Tensor, right: torch.Tensor, residual: torch.Tensor) -> bool:
    """Whether :func:`lora_residual_add_` takes these operands: contiguous half-precision CUDA tensors, ``left``
    ``[rows, r]`` and ``right`` ``[cols, r]`` of a power-of-two rank from 16, ``residual`` of ``out``'s shape."""
    if out.dim() != 2 or not out.numel() or out.dtype not in (torch.bfloat16, torch.float16):
        return False
    rank = left.shape[-1]
    tensors = (out, left, right, residual)
    if any(not t.is_cuda or not t.is_contiguous() or t.dtype != out.dtype or t.device != out.device for t in tensors):
        return False
    return (
        rank >= 16
        and not rank & (rank - 1)
        and left.shape == (out.shape[0], rank)
        and right.shape == (out.shape[1], rank)
        and residual.shape == out.shape
    )


def lora_residual_add_(
    out: torch.Tensor, left: torch.Tensor, right: torch.Tensor, scaling: float, residual: torch.Tensor
) -> torch.Tensor:
    """``out.addmm_(left, right.t(), alpha=scaling).add_(residual)`` in one pass over ``out``, the same bits. The
    operands must pass :func:`can_add_lora_residual`."""
    n_rows, n_cols = out.shape
    grid, row_axis = tile_grid(n_rows, n_cols, _TILE, _TILE)
    _lora_residual_add_kernel[grid](
        out,
        left,
        right,
        residual,
        n_rows,
        n_cols,
        float(scaling),
        RANK=left.shape[-1],
        BLOCK_M=_TILE,
        BLOCK_C=_TILE,
        ROW_AXIS=row_axis,
        num_warps=_TILE_WARPS,
    )
    return out


def seeded_dropout_add_(acc: torch.Tensor, t: torch.Tensor, seed: torch.Tensor, salt: int, p: float) -> torch.Tensor:
    """``acc += t * mask / (1 - p)`` in place, the mask the one :func:`seeded_dropout` draws from ``(seed, salt)`` over
    a tensor of ``t``'s element count. The sum is rounded to ``acc``'s dtype once."""
    count = _check(t, seed)
    if acc.numel() != count or not acc.is_contiguous() or acc.device != t.device:
        raise ValueError(f"the accumulator {tuple(acc.shape)} does not match the addend {tuple(t.shape)}")
    if count:
        _seeded_dropout_add_kernel[(triton.cdiv(count, _BLOCK),)](
            acc, t, seed, salt, count, dropout_threshold(p), 1.0 / (1.0 - p), BLOCK=_BLOCK, num_warps=_NUM_WARPS
        )
    return acc
