"""Atomic-free token permute/unpermute and per-expert bias gather for grouped-GEMM MoE expert compute. Both directions
reduce through ``inv_map`` in fp32 instead of the bf16 CAS-loop ``index_add_`` that serializes under high ``top_k``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels.histogram import sync_free_bincount

_BLOCK_H = 1024
# index_select reads an index of up to this many rows with a kernel of its own, and a longer one through gather's.
_SMALL_INDEX_ROWS = 16


# ``n_src`` (the dispatch's sorted-row count) changes every step; see ``fused_glu._glu_fwd_kernel``.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    tl.store(out_ptr + row * hidden + cols, acc, mask=col_mask)


# ``weight_grad`` is a runtime branch, so the one binary the EP warm-up compiles serves both cases.
# (``grad_out_stride`` is specialized: its divisibility by 16 lets the gradient rows load as vectors.)
@triton.jit(do_not_specialize=["weight_grad"])
def _weighted_unpermute_bwd_kernel(
    grad_out_ptr,
    expert_out_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    weight_grad,
    BLOCK_H: tl.constexpr,
):
    # One program per sorted row j: grad_expert[j] = w[j] * grad_out[tok[j]], grad_w[j] = <grad_out[tok[j]], y[j]>.
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
        if weight_grad:
            y = tl.load(expert_out_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
            dot += grad * y
    if weight_grad:
        tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


# ``hidden`` stays specialized: only with its divisibility by 16 known are a row's loads and stores vector ones (the
# unspecialized kernel took 0.34 ms where this takes 0.20).
@triton.jit(do_not_specialize=["n_rows"])
def _gather_rows_kernel(
    src_ptr,
    idx_ptr,
    weight_ptr,
    out_ptr,
    n_rows,
    hidden,
    WEIGHTED: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    row_ok = rows < n_rows
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = row_ok[:, None] & (cols < hidden)[None, :]
    src_rows = tl.load(idx_ptr + rows, mask=row_ok, other=0).to(tl.int64)
    values = tl.load(src_ptr + src_rows[:, None] * hidden + cols[None, :], mask=mask, other=0.0)
    if WEIGHTED:
        weight = tl.load(weight_ptr + rows, mask=row_ok, other=0.0).to(tl.float32)
        values = (values.to(tl.float32) * weight[:, None]).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + rows[:, None] * hidden + cols[None, :], values, mask=mask)


# Rows a program and columns a tile of the row gather: at 131,072 rows of 2,304 bf16 values, 0.197 ms (32, 128) and
# 0.203 (16, 256) against 0.359 for index_select and 0.321 for one row a program in 1,024-column tiles.
_GATHER_ROWS = 16
_GATHER_BLOCK_H = 256


def gather_rows(
    src: torch.Tensor, index: torch.Tensor, weight: torch.Tensor | None = None, out: torch.Tensor | None = None
) -> torch.Tensor:
    """``src.index_select(0, index)`` for a 2-D CUDA ``src``, or with ``weight`` (one per output row)
    ``(src[index].float() * weight.float())`` rounded to ``src``'s dtype: the same values, in a tiled kernel."""
    hidden = src.shape[-1]
    n_rows = index.shape[0]
    if out is None:
        out = torch.empty((n_rows, hidden), device=src.device, dtype=src.dtype)
    if n_rows and hidden:
        grid = (triton.cdiv(n_rows, _GATHER_ROWS), triton.cdiv(hidden, _GATHER_BLOCK_H))
        _gather_rows_kernel[grid](
            src.contiguous(),
            index.contiguous(),
            weight.contiguous() if weight is not None else src,
            out,
            n_rows,
            hidden,
            WEIGHTED=weight is not None,
            ROWS=_GATHER_ROWS,
            BLOCK_H=_GATHER_BLOCK_H,
            num_warps=4,
        )
    return out


def build_inv_map(sorted_token_idx: torch.Tensor, recv_N: int, width: int) -> torch.Tensor:
    """``inv_map[r, j]`` = the j-th sorted position whose recv token is ``r``, padded to ``width`` cols with sentinel
    ``N_sorted``. Sync-free (stable argsort + cumulative counts, no host round-trip)."""
    device = sorted_token_idx.device
    n_sorted = sorted_token_idx.shape[0]
    inv_map = torch.full((recv_N, width), n_sorted, dtype=torch.long, device=device)
    if n_sorted == 0:
        return inv_map
    order = torch.argsort(sorted_token_idx, stable=True)
    rp = sorted_token_idx.index_select(0, order)  # recv positions, grouped & contiguous
    counts = sync_free_bincount(sorted_token_idx, recv_N, dtype=torch.long)
    starts = torch.cumsum(counts, 0) - counts
    slot = torch.arange(n_sorted, device=device) - starts.index_select(0, rp)
    inv_map[rp, slot] = order
    return inv_map


def _gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    """``out[r] = sum_k w[j] * src[j]`` over ``j = inv_map[r, k] < len(src)``; ``w = 1`` without a weight."""
    n_out, top_k = inv_map.shape
    hidden = src.shape[-1]
    out = torch.empty((n_out, hidden), device=src.device, dtype=src.dtype)
    if n_out == 0:
        return out
    src = src.contiguous()
    grid = (n_out, triton.cdiv(hidden, _BLOCK_H))
    _gather_reduce_kernel[grid](
        src,
        weight.contiguous() if weight is not None else src,
        inv_map.contiguous(),
        out,
        src.shape[0],
        hidden,
        TOP_K=top_k,
        HAS_WEIGHT=weight is not None,
        BLOCK_H=_BLOCK_H,
    )
    return out


def padded_gather_reduce(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """The CPU path, and the eager baseline the kernel replaces."""
    if weight is not None:
        src = src * weight.unsqueeze(-1).to(src.dtype)
    pad = src.new_zeros(1, src.shape[1])
    return torch.cat([src, pad], 0)[inv_map].sum(dim=1)


def gather_reduce_rows(src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    """Sum each output row's ``top_k`` source rows (optionally weighted) through ``inv_map``."""
    if src.is_cuda:
        return _gather_reduce(src, inv_map, weight)
    return padded_gather_reduce(src, inv_map, weight)


# A caller whose one reader of the sorted rows can read ``tokens`` through ``sorted_token_idx`` itself (a grouped GEMM
# kernel that gathers its row tiles) sets DEFER_GATHER[0] around the sort: the node then returns its output unwritten
# and leaves ``(output, tokens, sorted_token_idx)`` here for that reader (:func:`deferred_gather`).
DEFER_GATHER = [False]
_DEFERRED: list = []


def deferred_gather(rows: torch.Tensor):
    """``(tokens, sorted_token_idx)`` when ``rows`` is the unwritten output of a deferred gather, else None."""
    if _DEFERRED:
        out = _DEFERRED[0][0]
        if out is rows or (out.shape == rows.shape and out.dtype == rows.dtype and out.data_ptr() == rows.data_ptr()):
            return _DEFERRED[0][1], _DEFERRED[0][2]
    return None


def materialize_gather(rows: torch.Tensor | None) -> None:
    """Write a deferred gather's output after all (its reader could not gather in place) and forget it; ``None``
    only forgets it (its reader did)."""
    source = deferred_gather(rows) if rows is not None else None
    _DEFERRED.clear()
    if source is not None:
        gather_rows(source[0], source[1], out=rows)


class SharedGradient:
    """One tensor's gradient from two nodes that both run in every backward of their graph: the first to run leaves
    its gradient here and returns none, the second adds it to its own (in its kernel where it has one), instead of
    autograd summing the two in a pass of its own."""

    def __init__(self):
        self.value = None

    def take(self):
        value, self.value = self.value, None
        return value

    def leave(self, grad) -> None:
        self.value = grad


# Set by a caller around the sort for the gather node about to be built: the link it shares with the other reader
# of ``tokens`` (see :class:`SharedGradient`). Taken by the node, so the caller sees whether one was built.
GATHER_LINK: list = [None]


class MoEGatherPermute(torch.autograd.Function):
    """``sorted = tokens[sorted_token_idx]`` with an atomic-free gather-reduce backward over ``inv_map``."""

    @staticmethod
    def forward(ctx, tokens: torch.Tensor, sorted_token_idx: torch.Tensor, inv_map: torch.Tensor):
        ctx.save_for_backward(inv_map)
        ctx.link, GATHER_LINK[0] = GATHER_LINK[0], None
        _DEFERRED.clear()
        if tokens.is_cuda and tokens.dim() == 2 and tokens.is_floating_point() and sorted_token_idx.dtype == torch.long:
            if DEFER_GATHER[0]:
                out = torch.empty((sorted_token_idx.shape[0], tokens.shape[-1]), device=tokens.device, dtype=tokens.dtype)
                _DEFERRED.append((out, tokens.detach(), sorted_token_idx))
                return out
            return gather_rows(tokens, sorted_token_idx)
        return tokens.index_select(0, sorted_token_idx)

    @staticmethod
    def backward(ctx, grad_sorted):
        (inv_map,) = ctx.saved_tensors
        grad = gather_reduce_rows(grad_sorted, inv_map)
        link = ctx.link
        if link is not None:
            other = link.take()
            if other is None:
                link.leave(grad)
                return None, None, None
            grad = grad.add_(other)
        return grad, None, None


class MoEWeightedUnpermute(torch.autograd.Function):
    """``out[r] = sum_k w[j] * expert_out[j]`` for ``j = inv_map[r, k]``. Numerically the eager ``expert_out * w`` then
    padded gather-sum, without the intermediate bf16 rounding of each weighted row. ``expert_out`` is saved only when
    ``weights`` needs a gradient, the one gradient that reads it."""

    @staticmethod
    def forward(ctx, expert_out, weights, sorted_token_idx, inv_map):
        # The backward kernel indexes both by row with unit strides.
        expert_out, weights = expert_out.contiguous(), weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[1]
        ctx.save_for_backward(expert_out if ctx.weight_grad else None, weights, sorted_token_idx.contiguous())
        return gather_reduce_rows(expert_out, inv_map, weights)

    @staticmethod
    def backward(ctx, grad_out):
        expert_out, weights, sorted_token_idx = ctx.saved_tensors
        if not grad_out.is_cuda:
            gathered = grad_out.index_select(0, sorted_token_idx)
            grad_expert = gathered * weights.unsqueeze(-1).to(gathered.dtype)
            if not ctx.weight_grad:
                return grad_expert, None, None, None
            accumulate = torch.promote_types(expert_out.dtype, torch.float32)  # fp32 at least, fp64 kept
            grad_weights = (gathered.to(accumulate) * expert_out.to(accumulate)).sum(-1)
            return grad_expert, grad_weights.to(weights.dtype), None, None
        # Autograd casts the incoming gradient to the forward output's dtype, which is expert_out's.
        n_sorted, hidden = sorted_token_idx.shape[0], grad_out.shape[-1]
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        grad_expert = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if ctx.weight_grad else 0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            _weighted_unpermute_bwd_kernel[(n_sorted,)](
                grad_out,
                # Unread without the weight gradient; grad_expert has expert_out's dtype, so the binary is the same.
                expert_out if ctx.weight_grad else grad_expert,
                weights,
                sorted_token_idx,
                grad_expert,
                grad_weights,
                hidden,
                grad_out.stride(0),
                int(ctx.weight_grad),
                BLOCK_H=_BLOCK_H,
            )
        return grad_expert, grad_weights.to(weights.dtype) if ctx.weight_grad else None, None, None


class MoEExpertBiasGather(torch.autograd.Function):
    """``bias[eids]`` to expert-sorted tokens. The default index_add_ backward is a bf16 atomic scatter that
    serializes, as all of an expert's tokens hit one bias row; here ``grad_bias`` is the one GEMM
    ``onehot(eids)ᵀ @ grad_out``, accumulated in fp32 (on the tensor cores for a bf16 bias)."""

    @staticmethod
    def forward(ctx, bias: torch.Tensor, eids: torch.Tensor):
        ctx.save_for_backward(eids)
        ctx.num_experts = bias.shape[0]
        return bias.index_select(0, eids)

    @staticmethod
    def backward(ctx, grad_out):
        (eids,) = ctx.saved_tensors
        # onehot[e, t] = 1 where token t routed to expert e; ([E, N] @ [N, I]) sums grad per expert.
        onehot = (torch.arange(ctx.num_experts, device=eids.device).unsqueeze(1) == eids).to(grad_out.dtype)
        return onehot @ grad_out, None


def warm_permute_kernels(num_tokens: int, hidden: int, top_k: int, device: torch.device, dtype: torch.dtype) -> None:
    """Call with grad enabled. The operands are zeros, drawn from no generator, so a call inside a recompute region
    leaves the RNG where the recompute expects it; the kernels compile on shape and dtype alone."""
    sorted_token_idx = torch.arange(num_tokens, device=device).repeat_interleave(top_k)
    inv_map = build_inv_map(sorted_token_idx, num_tokens, top_k)
    n_sorted = sorted_token_idx.numel()
    tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
    expert_out = torch.zeros((n_sorted, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros((n_sorted,), device=device, dtype=dtype, requires_grad=True)
    permuted = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    unpermuted = MoEWeightedUnpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
    torch.autograd.grad(permuted.sum() + unpermuted.sum(), (tokens, expert_out, weights))
    _warm_index_select(hidden, device, dtype)


def _warm_index_select(width: int, device: torch.device, dtype: torch.dtype) -> None:
    """At ``dtype`` and fp32, as expert biases are fp32 masters under ``fp32_experts``. Which of the two kernels a
    gather takes follows the routing, and CUDA loads a kernel on its first launch, which mid-step blocks the host while
    every peer waits in the next combine."""
    for value_dtype in dict.fromkeys((dtype, torch.float32)):
        rows = torch.zeros((1, width), device=device, dtype=value_dtype)
        for count in (1, _SMALL_INDEX_ROWS + 1):
            rows.index_select(0, torch.zeros(count, dtype=torch.long, device=device))
