"""Cross-entropy of a plain output head over the supervised rows alone, with no fp32 logit plane.

The eager head this replaces projects every position to the vocabulary in the half dtype, copies the plane to fp32, runs
a cross-entropy kernel over every position (ignored ones included) and, for the trainer's metrics, an arg-max and a
chunked entropy over the half-precision plane again. Here the head GEMM covers only the rows whose shifted label is
supervised and leaves the eager head's half-precision logits; one row kernel reads them once for the row's loss,
log-sum-exp, arg-max and entropy; and the backward's row kernel overwrites them in place with the gradient the eager
path hands the head's GEMMs: ``(softmax - onehot) * incoming`` in fp32, rounded once to the half dtype. The backward is
then the two GEMMs the eager head's ``F.linear`` backward runs, over those rows (the rows left out carry a zero
gradient in the eager path, so they add nothing to either product)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Columns a row program takes per iteration, per-lane accumulators included, and its warps: the softcapped head
# kernel's tuning on an H200 (halo's Gemma 4 line), whose loop this one shares.
_BLOCK = 512
_NUM_WARPS = 4


@triton.jit(do_not_specialize=["n_cols", "stride"])
def _head_ce_fwd_kernel(LOGITS, stride, TARGET, LOSS, LSE, ENTROPY, PRED, n_cols, BLOCK: tl.constexpr):
    """One supervised row, one pass. Each lane keeps a running max, the exp-sum and the exp-weighted sum of the logits
    under it (one ``exp`` per element: the smaller of the new value and the running max is scaled by the other) and its
    first arg-max; the lanes are combined once at the end."""
    row = tl.program_id(0).to(tl.int64)
    ptr = LOGITS + row * stride
    target = tl.load(TARGET + row).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    z_target = tl.load(ptr + target).to(tl.float32)

    # Finite: the first real value of a lane always takes over.
    m = tl.full([BLOCK], -3.0e38, tl.float32)
    total = tl.zeros([BLOCK], tl.float32)
    weighted = tl.zeros([BLOCK], tl.float32)
    best = tl.full([BLOCK], float("-inf"), tl.float32)
    best_idx = tl.zeros([BLOCK], tl.int32)
    for start in range(0, n_cols, BLOCK):
        c = start + cols
        inside = c < n_cols
        z = tl.load(ptr + c, mask=inside, other=0.0).to(tl.float32)
        d = z - m
        e = tl.exp(-tl.abs(d))
        up = d > 0
        total = tl.where(inside, tl.where(up, total * e + 1.0, total + e), total)
        weighted = tl.where(inside, tl.where(up, weighted * e + z, weighted + e * z), weighted)
        m = tl.where(inside & up, z, m)
        # Strictly greater: a lane keeps its first column of a tie.
        better = inside & (z > best)
        best_idx = tl.where(better, c, best_idx)
        best = tl.where(better, z, best)
    top = tl.max(m, 0)
    rescale = tl.exp(m - top)
    total_all = tl.sum(total * rescale, 0)
    lse = top + tl.log(total_all)
    tl.store(LOSS + row, lse - z_target)
    tl.store(LSE + row, lse)
    tl.store(ENTROPY + row, lse - tl.sum(weighted * rescale, 0) / total_all)
    best_all = tl.max(best, 0)
    # The first column holding the row's max, as torch's argmax returns.
    tl.store(PRED + row, tl.min(tl.where(best == best_all, best_idx, 2147483647), 0).to(tl.int64))


@triton.jit(do_not_specialize=["n_cols", "stride"])
def _head_ce_bwd_kernel(LOGITS, stride, TARGET, LSE, SCALE, n_cols, BLOCK: tl.constexpr):
    """One supervised row: its logits overwritten with ``(softmax - onehot) * scale``, computed in fp32 and rounded to
    the logits' dtype. ``scale`` (the loss's incoming gradient) is read on the device, so the backward reads nothing
    back to the host."""
    row = tl.program_id(0).to(tl.int64)
    ptr = LOGITS + row * stride
    target = tl.load(TARGET + row).to(tl.int64)
    lse = tl.load(LSE + row)
    scale = tl.load(SCALE)
    cols = tl.arange(0, BLOCK)
    for start in range(0, n_cols, BLOCK):
        c = start + cols
        inside = c < n_cols
        z = tl.load(ptr + c, mask=inside, other=0.0).to(tl.float32)
        p = tl.exp(z - lse)
        g = (p - tl.where(c == target, 1.0, 0.0)) * scale
        tl.store(ptr + c, g.to(LOGITS.dtype.element_ty), mask=inside)


class _HeadCELoss(torch.autograd.Function):
    """``hidden [N, H]``, ``weight [V, H]``, the supervised rows ``rows [n]`` (None: every row, in order) and their
    targets ``[n]``; returns the cross-entropy summed over the ``n`` rows and, without gradient, the per-row arg-max
    ``[n]`` and the entropy sum."""

    @staticmethod
    def forward(ctx, hidden, weight, rows, targets):
        count = targets.numel()
        selected = hidden if rows is None else hidden.index_select(0, rows)
        # The supervised row count changes every step; the plane is sized by every row instead, so the allocator serves
        # the same block each step rather than splitting its cache over a new plane size each time.
        logits = hidden.new_empty((hidden.shape[0], weight.shape[0]))[:count]
        torch.mm(selected, weight.t(), out=logits)
        loss_rows = torch.empty(count, device=hidden.device, dtype=torch.float32)
        lse = torch.empty_like(loss_rows)
        entropy = torch.empty_like(loss_rows)
        predicted = torch.empty(count, device=hidden.device, dtype=torch.int64)
        _head_ce_fwd_kernel[(count,)](
            logits,
            logits.stride(0),
            targets,
            loss_rows,
            lse,
            entropy,
            predicted,
            logits.shape[1],
            BLOCK=_BLOCK,
            num_warps=_NUM_WARPS,
        )
        ctx.save_for_backward(selected, weight, rows, logits, targets, lse)
        ctx.num_rows = hidden.shape[0]
        entropy_sum = entropy.sum()
        ctx.mark_non_differentiable(predicted, entropy_sum)
        return loss_rows.sum(), predicted, entropy_sum

    @staticmethod
    def backward(ctx, grad_loss, _grad_predicted, _grad_entropy):
        selected, weight, rows, logits, targets, lse = ctx.saved_tensors
        count = targets.numel()
        scale = grad_loss.detach().to(torch.float32).reshape(1)
        # In place: the plane holds the gradient with respect to the half-precision logits from here on.
        _head_ce_bwd_kernel[(count,)](
            logits, logits.stride(0), targets, lse, scale, logits.shape[1], BLOCK=_BLOCK, num_warps=_NUM_WARPS
        )
        grad_hidden = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_selected = torch.mm(logits, weight)
            if rows is None:
                grad_hidden = grad_selected
            else:
                grad_hidden = selected.new_zeros((ctx.num_rows, selected.shape[1]))
                grad_hidden.index_copy_(0, rows, grad_selected)
        if ctx.needs_input_grad[1]:
            grad_weight = torch.mm(logits.t(), selected)
        return grad_hidden, grad_weight, None, None


def head_ce_loss_supported(hidden: torch.Tensor, weight: torch.Tensor) -> bool:
    """16-bit CUDA rows and a same-dtype contiguous ``[V, H]`` weight."""
    return (
        hidden.is_cuda
        and hidden.dim() == 2
        and hidden.dtype in (torch.bfloat16, torch.float16)
        and weight.dtype == hidden.dtype
        and weight.dim() == 2
        and weight.shape[1] == hidden.shape[1]
        and weight.is_contiguous()
    )


def head_ce_loss(
    hidden: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor | None, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(loss sum, arg-max [n], entropy sum)`` of the head ``weight`` over ``hidden[rows]`` (``hidden`` is ``[N, H]``,
    contiguous) against ``targets [n]``; ``rows`` None scores every row."""
    return _HeadCELoss.apply(hidden, weight, rows, targets)
