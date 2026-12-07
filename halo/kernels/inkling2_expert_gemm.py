"""Grouped GEMMs over a frozen bf16 expert bank for steps with few routed rows per expert."""
# At a few dozen to a few hundred rows per expert a grouped expert GEMM streams its whole bank (Inkling-2-Mini's
# gate/up bank is 1.36 GB) and the device's read rate bounds it; torch's grouped GEMM (CUTLASS) reads it at ~3.1 TB/s.
# Here one program takes one row tile of one expert (found from the group ends) and one column tile, the row tiles of
# an expert launched next to each other so they share its weight tile in L2. Each output is accumulated in fp32 over
# the reduction dim in order, as CUTLASS does: the outputs are bit for bit F.grouped_mm's (checked at every shape and
# tile they run).

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _row_tile(Offs, t, E: tl.constexpr, BM: tl.constexpr, BASED: tl.constexpr):
    """``(expert, first row, end row)`` of the ``t``-th row tile over all experts (``BM`` rows of one expert); the
    expert is ``E`` past the last tile. ``BASED`` 1: ``Offs`` holds the first group's first row ahead of the ends;
    2: every group's first row, then every group's end (groups in any order of rows)."""
    ex = tl.arange(0, E)
    if BASED == 2:
        ends = tl.load(Offs + ex + E)
        starts = tl.load(Offs + ex)
    elif BASED == 1:
        ends = tl.load(Offs + ex + 1)
        starts = tl.load(Offs + ex)
    else:
        ends = tl.load(Offs + ex)
        starts = tl.load(Offs + ex - 1, mask=ex > 0, other=0)
    tiles = (ends - starts + BM - 1) // BM
    cum = tl.cumsum(tiles, 0)
    e = tl.sum((cum <= t).to(tl.int32), 0)
    pick = ex == e
    first_tile = tl.sum(tl.where(pick, cum - tiles, 0), 0)
    m0 = tl.sum(tl.where(pick, starts, 0), 0) + (t - first_tile) * BM
    return e, m0, tl.sum(tl.where(pick, ends, 0), 0)


# K and N are runtime values (Mini's gate/up and down shapes share one binary per kernel).
@triton.jit
def _gmm_kernel(X, W, Offs, Y, Idx, N, K, E: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                CHUNK: tl.constexpr, GATHER: tl.constexpr, BASED: tl.constexpr):
    """``Y[rows of e] = X[rows of e] @ W[e]``: ``X`` ``[rows, K]``, ``W`` ``[E, K, N]``, ``Y`` ``[rows, N]``; a
    program takes up to ``CHUNK`` row tiles of one expert in turn (the later ones read the weight tile from L2).
    ``GATHER``: row ``r`` of the product is row ``Idx[r]`` of ``X`` (the routed rows read where they are, with no
    permuted copy)."""
    e, m_first, end = _row_tile(Offs, tl.program_id(1), E, BM * CHUNK, BASED)
    if e < E:
        w_base = W + e.to(tl.int64) * K * N
        cols = tl.program_id(0) * BN + tl.arange(0, BN)
        for m0 in range(m_first, tl.minimum(m_first + BM * CHUNK, end), BM):
            rows = m0 + tl.arange(0, BM)
            ok = rows < end
            r64 = rows.to(tl.int64)
            if GATHER:
                src = tl.load(Idx + r64, mask=ok, other=0).to(tl.int64)
            else:
                src = r64
            acc = tl.zeros([BM, BN], tl.float32)
            for k0 in range(0, K, BK):
                k = k0 + tl.arange(0, BK)
                x = tl.load(X + src[:, None] * K + k[None, :], mask=ok[:, None], other=0.0)
                w = tl.load(w_base + k[:, None] * N + cols[None, :])
                acc = tl.dot(x, w, acc)
            tl.store(Y + r64[:, None] * N + cols[None, :], acc.to(Y.dtype.element_ty), mask=ok[:, None])


@triton.jit
def _gmm_t_kernel(X, W, Offs, Y, N, K, E: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
                  CHUNK: tl.constexpr, BASED: tl.constexpr):
    """``Y[rows of e] = X[rows of e] @ W[e].T``: ``X`` ``[rows, N]``, ``W`` ``[E, K, N]``, ``Y`` ``[rows, K]``."""
    e, m_first, end = _row_tile(Offs, tl.program_id(1), E, BM * CHUNK, BASED)
    if e < E:
        w_base = W + e.to(tl.int64) * K * N
        cols = tl.program_id(0) * BK + tl.arange(0, BK)
        for m0 in range(m_first, tl.minimum(m_first + BM * CHUNK, end), BM):
            rows = m0 + tl.arange(0, BM)
            ok = rows < end
            r64 = rows.to(tl.int64)
            acc = tl.zeros([BM, BK], tl.float32)
            for n0 in range(0, N, BN):
                n = n0 + tl.arange(0, BN)
                x = tl.load(X + r64[:, None] * N + n[None, :], mask=ok[:, None], other=0.0)
                w = tl.load(w_base + cols[None, :] * N + n[:, None])
                acc = tl.dot(x, w, acc)
            tl.store(Y + r64[:, None] * K + cols[None, :], acc.to(Y.dtype.element_ty), mask=ok[:, None])


# (BM, BN, BK, num_warps, num_stages, CHUNK); for the transposed product (BM, BK out, BN reduced, ...). Gate/up
# (2304 x 2304) and down (1152 x 2304) banks, skewed top-8 routing, ms against torch's:
#   1,024 tokens: forward 0.352 / 0.213 (0.473 / 0.281), transposed 0.388 / 0.213 (0.467 / 0.260)
#   2,048 tokens: forward 0.433 / 0.250 (0.604 / 0.325), transposed 0.505 / 0.269 (0.604 / 0.309)
#   4,096 tokens: forward 0.745 / 0.406 (0.822 / 0.434), transposed 0.912 / 0.436 (0.808 / 0.450)
FWD_CONFIG = (128, 256, 64, 8, 4, 1)
BWD_CONFIG = (128, 128, 64, 8, 3, 1)
# The transposed product up to BWD_WIDE_MAX_ROWS rows where 256 divides K (gate/up at 1,024 tokens: 0.396 -> 0.374 ms,
# same bits; at 2,048 tokens 0.566 -> 0.580, so not there).
BWD_CONFIG_WIDE = (128, 256, 64, 8, 4, 1)
BWD_WIDE_MAX_ROWS = 8192
# The same rows where 256 does not divide K (down at 1,024 tokens: 0.223 -> 0.201 ms, same bits).
BWD_CONFIG_SMALL = (64, 128, 64, 4, 3, 1)
# Routed rows up to which the forward runs here (4,096 tokens at top-8), torch's grouped GEMM above; the transposed
# product up to rows x output width of 2,048 tokens of gate/up (4,096 of down: 0.402 vs 0.459 ms, j000048).
FWD_MAX_ROWS = 32768
BWD_MAX_WORK = 16384 * 2304


def covers(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """bf16 CUDA operands, a contiguous ``[E, K, N]`` weight of a power-of-two expert count, and K, N divided by both
    kernels' tiles."""
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16 or weight.dim() != 3 or x.dim() != 2:
        return False
    if not (x.is_cuda and weight.is_cuda and weight.is_contiguous()):
        return False
    experts, k, n = weight.shape
    if experts & (experts - 1) or experts > 1024:
        return False
    return n % FWD_CONFIG[1] == 0 and k % FWD_CONFIG[2] == 0 and k % BWD_CONFIG[1] == 0 and n % BWD_CONFIG[2] == 0


def _row_tiles(rows: int, experts: int, tile: int, small: bool) -> int:
    """An upper bound of the row tiles (programs past the last one return at once): every expert's last tile may be
    partial; a split sort's small experts each hold fewer than ``SPLIT_BELOW`` rows."""
    tiles = triton.cdiv(rows, tile) + experts
    return min(tiles, experts * triton.cdiv(SPLIT_BELOW - 1, tile)) if small else tiles


def gmm(
    x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor, config=None, index=None, out=None, pairs=False
) -> torch.Tensor:
    """``F.grouped_mm(x, weight, offs=offs)`` for ``x`` ``[rows, K]``, ``weight`` ``[E, K, N]``, int32 ``offs``; with
    ``index`` (int64 ``[rows]``), ``F.grouped_mm(x[index], weight, offs=offs)`` without the gathered copy. With
    ``out`` (``[rows, N]``), ``offs`` is a split sort's small ends (moe_route_sort.SMALL_ENDS_ATTR) and only the
    small experts' rows of ``out`` are written. With ``pairs``, ``offs`` is every group's first row, then every
    group's end (``[2 * E]``, a split sort's): all rows, both parts."""
    bm, bn, bk, warps, stages, chunk = config or FWD_CONFIG
    experts, k, n = weight.shape
    x = x.contiguous()
    rows = x.shape[0] if index is None else index.shape[0]
    y = torch.empty((rows, n), device=x.device, dtype=x.dtype) if out is None else out
    if rows:
        # Column tiles fastest: the programs running together read whole rows of one expert's weight.
        grid = (n // bn, _row_tiles(rows, experts, bm * chunk, out is not None))
        _gmm_kernel[grid](x, weight, offs, y, index.contiguous() if index is not None else offs, n, k, E=experts,
                          BM=bm, BN=bn, BK=bk, CHUNK=chunk, GATHER=index is not None,
                          BASED=2 if pairs else int(out is not None), num_warps=warps, num_stages=stages)
    return y


def gmm_t(x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor, config=None, out=None) -> torch.Tensor:
    """``F.grouped_mm(x, weight.transpose(-2, -1), offs=offs)`` for ``x`` ``[rows, N]``, ``weight`` ``[E, K, N]``;
    ``out`` as in :func:`gmm`."""
    bm, bk, bn, warps, stages, chunk = config or BWD_CONFIG
    experts, k, n = weight.shape
    x = x.contiguous()
    y = torch.empty((x.shape[0], k), device=x.device, dtype=x.dtype) if out is None else out
    if x.shape[0]:
        grid = (k // bk, _row_tiles(x.shape[0], experts, bm * chunk, out is not None))
        _gmm_t_kernel[grid](x, weight, offs, y, n, k, E=experts, BM=bm, BK=bk, BN=bn, CHUNK=chunk,
                            BASED=int(out is not None), num_warps=warps, num_stages=stages)
    return y


def _enabled() -> bool:
    from halo.env import inkling2_expert_gemm_enabled, inkling2_fused_enabled  # noqa: PLC0415

    return inkling2_fused_enabled() and inkling2_expert_gemm_enabled()


# Above FWD_MAX_ROWS routed rows torch's grouped GEMM takes the experts with at least this many rows and the kernels
# here the others, over a sort in that order (moe_route_sort.SPLIT_BELOW): torch's spends ~1.3 us on a group of a
# few rows, and a third of Mini's experts hold 2.5% of a 16,384-token call's rows. Per call at 16,384 tokens (gate/up
# forward, transposed, down forward, transposed; medians of alternating rounds, sbx/gmm8.py): 2.475 -> 2.436, 2.468
# -> 2.438, 1.288 -> 1.276, 1.393 -> 1.350 ms; 3-4% at 8,192 tokens. Each row's product is the one it was.
SPLIT_BELOW = 256
# Whether the one GEMM that reads the routed rows (gate/up, forward) of a split sort runs wholly in the kernel here,
# reading them in place through the sort's index (see forward_mm), instead of over a gathered copy. Per call, gather
# included (sbx/gathmm.py): 16,384 tokens 2.648 -> 2.576 ms in the plain order (2.615 as two launches over the split
# order's parts), 8,192 tokens 1.525 -> 1.370 (1.397), 20,480 tokens no change. Same bits.
SPLIT_READS_IN_PLACE = True


def small_ends(offs: torch.Tensor):
    """The small experts' ends of a split sort's ``offs`` (see moe_route_sort.SMALL_ENDS_ATTR), else None."""
    from halo.kernels.moe_route_sort import SMALL_ENDS_ATTR  # noqa: PLC0415

    return getattr(offs, SMALL_ENDS_ATTR, None)


def splits(tokens: torch.Tensor, slots: int, weights) -> bool:
    """Whether a call routing ``slots`` rows of ``tokens`` through these frozen banks sorts them in the split order:
    every grouped GEMM of the call must be one of this module's (the caller sees to it)."""
    from halo.env import inkling2_split_expert_gemm_enabled  # noqa: PLC0415

    return (
        slots > FWD_MAX_ROWS
        and _enabled()
        and inkling2_split_expert_gemm_enabled()
        and tokens.is_cuda
        and tokens.dim() == 2
        and tokens.dtype == torch.bfloat16
        and all(
            isinstance(weight, torch.Tensor) and not weight.requires_grad and covers(tokens, weight)
            for weight in weights
        )
    )


def forward_mm(x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor, source=None, small=None) -> torch.Tensor:
    """``F.grouped_mm(x, weight, offs=offs)``, here where it is faster. ``source`` (``(rows, index)``): ``x`` is the
    unwritten ``rows[index]`` of a deferred gather (halo.kernels.moe_permute), read in place by the kernel here and
    written first for torch's. ``small``: the small ends of a split sort, whose large groups ``offs`` ends."""
    if small is not None:
        if SPLIT_READS_IN_PLACE and source is not None and source[0].dim() == 2 and source[0].dtype == x.dtype:
            # Both parts in one launch of the kernel here, each row tile read where the routed rows are: no
            # gathered copy.
            return gmm(source[0], weight, small[weight.shape[0] + 1 :], index=source[1], pairs=True)
        if source is not None:
            _write_gather(x, source)
        y = torch.nn.functional.grouped_mm(x, weight, offs=offs)
        return gmm(x, weight, small, out=y)
    if x.shape[0] <= FWD_MAX_ROWS and _enabled() and covers(x, weight):
        if source is not None and source[0].dim() == 2 and source[0].dtype == x.dtype:
            return gmm(source[0], weight, offs, index=source[1])
        if source is not None:
            _write_gather(x, source)
        return gmm(x, weight, offs)
    if source is not None:
        _write_gather(x, source)
    return torch.nn.functional.grouped_mm(x, weight, offs=offs)


def _write_gather(x: torch.Tensor, source) -> None:
    from halo.kernels.moe_permute import gather_rows  # noqa: PLC0415

    gather_rows(source[0], source[1], out=x)


def backward_mm(grad: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor, small=None) -> torch.Tensor:
    """``F.grouped_mm(grad, weight.transpose(-2, -1), offs=offs)``, here where it is faster; ``small`` as in
    :func:`forward_mm`."""
    if small is not None:
        grad = grad.contiguous()
        y = torch.nn.functional.grouped_mm(grad, weight.transpose(-2, -1), offs=offs)
        config = BWD_CONFIG_WIDE if weight.shape[1] % BWD_CONFIG_WIDE[1] == 0 else BWD_CONFIG_SMALL
        return gmm_t(grad, weight, small, config, out=y)
    if grad.shape[0] * weight.shape[1] <= BWD_MAX_WORK and _enabled() and covers(grad, weight):
        config = None
        if grad.shape[0] <= BWD_WIDE_MAX_ROWS:
            config = BWD_CONFIG_WIDE if weight.shape[1] % BWD_CONFIG_WIDE[1] == 0 else BWD_CONFIG_SMALL
        return gmm_t(grad, weight, offs, config)
    return torch.nn.functional.grouped_mm(grad.contiguous(), weight.transpose(-2, -1), offs=offs)


class _FrozenGroupedMM(torch.autograd.Function):
    """``x @ weight[expert]`` with a frozen ``weight``: no weight gradient, nothing but ``offs`` held."""

    @staticmethod
    def forward(ctx, x, weight, offs, source, small):
        ctx.save_for_backward(weight, offs)
        ctx.small = small
        return forward_mm(x, weight, offs, source, small)

    @staticmethod
    def backward(ctx, grad):
        weight, offs = ctx.saved_tensors
        return backward_mm(grad, weight, offs, ctx.small), None, None, None, None


def frozen_grouped_mm(x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor, source=None) -> torch.Tensor:
    """``source``: see :func:`forward_mm`. A split sort's ``offs`` carries its small ends."""
    return _FrozenGroupedMM.apply(x, weight, offs.to(torch.int32), source, small_ends(offs))
