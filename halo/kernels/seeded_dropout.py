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
