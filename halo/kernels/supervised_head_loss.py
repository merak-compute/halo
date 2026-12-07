"""Summed cross-entropy of a plain (bias-free, uncapped) output head over the supervised rows alone, with no fp32 logit
plane."""
# The eager path this replaces projects every position to the vocabulary in bf16, copies the plane to fp32, runs a
# cross-entropy over every position (ignored ones included) and, through the trainer's metrics, scans the plane again
# for the arg-max and the entropy. Here the head GEMM covers only the rows whose shifted label is supervised: an
# ignored row contributes nothing to the loss and its logits' gradient is zero, so the hidden-state gradient of those
# rows is zero and the head's weight gradient sums over the supervised rows alone. One row kernel computes each row's
# log-sum-exp, loss, arg-max and entropy from the bf16 logits in fp32 (the values the eager fp32 copy holds); the
# backward rewrites the logits in place with ``bf16((softmax - onehot) * grad)``, which is what the eager chain rounds
# to (fp32 gradient scaled by the incoming gradient, cast back to the logits' dtype), then runs the two GEMMs of the
# head's backward.

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK = 1024
_NUM_WARPS = 4


@triton.jit(do_not_specialize=["n_cols", "stride"])
def _ce_forward_kernel(LOGITS, stride, TARGET, LSE, LOSS, ENTROPY, PRED, n_cols, BLOCK: tl.constexpr):
    """One supervised row: per-lane running max, exp-sum and exp-weighted logit sum (one ``exp`` per element: the
    smaller of the new value and the running max is scaled by the other), and the lane's first arg-max, combined across
    lanes at the end."""
    row = tl.program_id(0).to(tl.int64)
    ptr = LOGITS + row * stride
    target = tl.load(TARGET + row).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = tl.full([BLOCK], -3.0e38, tl.float32)
    total = tl.zeros([BLOCK], tl.float32)
    weighted = tl.zeros([BLOCK], tl.float32)
    best = tl.full([BLOCK], float("-inf"), tl.float32)
    best_idx = tl.zeros([BLOCK], tl.int32)
    for start in range(0, n_cols, BLOCK):
        c = start + cols
        inside = c < n_cols
        x = tl.load(ptr + c, mask=inside, other=float("-inf")).to(tl.float32)
        d = x - m
        e = tl.exp(-tl.abs(d))
        up = d > 0
        total = tl.where(inside, tl.where(up, total * e + 1.0, total + e), total)
        weighted = tl.where(inside, tl.where(up, weighted * e + x, weighted + e * x), weighted)
        m = tl.where(inside & up, x, m)
        # Strictly greater: a lane keeps its first column of a tie.
        better = inside & (x > best)
        best_idx = tl.where(better, c, best_idx)
        best = tl.where(better, x, best)
    top = tl.max(m, 0)
    rescale = tl.exp(m - top)
    total_all = tl.sum(total * rescale, 0)
    lse = top + tl.log(total_all)
    x_target = tl.load(ptr + target).to(tl.float32)
    tl.store(LSE + row, lse)
    tl.store(LOSS + row, lse - x_target)
    tl.store(ENTROPY + row, lse - tl.sum(weighted * rescale, 0) / total_all)
    best_all = tl.max(best, 0)
    # The first column holding the row's max, as torch's argmax returns.
    tl.store(PRED + row, tl.min(tl.where(best == best_all, best_idx, 2147483647), 0).to(tl.int64))


@triton.jit(do_not_specialize=["n_cols", "stride"])
def _ce_backward_kernel(LOGITS, stride, TARGET, LSE, GRAD_SCALE, n_cols, BLOCK: tl.constexpr):
    """``logits <- bf16((exp(x - lse) - onehot) * grad)`` in place, ``grad`` read on the device."""
    row = tl.program_id(0).to(tl.int64)
    ptr = LOGITS + row * stride
    target = tl.load(TARGET + row).to(tl.int64)
    lse = tl.load(LSE + row)
    scale = tl.load(GRAD_SCALE).to(tl.float32)
    cols = tl.arange(0, BLOCK)
    for start in range(0, n_cols, BLOCK):
        c = start + cols
        inside = c < n_cols
        x = tl.load(ptr + c, mask=inside, other=0.0).to(tl.float32)
        p = tl.exp(x - lse)
        g = (p - tl.where(c == target, 1.0, 0.0)) * scale
        tl.store(ptr + c, g.to(LOGITS.dtype.element_ty), mask=inside)


class _SupervisedHeadLoss(torch.autograd.Function):
    """``hidden [N, H]``, ``weight [V, H]``, the supervised rows ``rows [n]`` and their targets ``[n]``; returns the
    fp32 cross-entropy summed over the ``n`` rows and, without gradient, the per-row arg-max ``[n]`` and entropy sum."""

    @staticmethod
    def forward(ctx, hidden, weight, rows, targets):
        count = rows.numel()
        # The supervised row count changes every step; the buffers are sized by every row instead, so the allocator
        # serves the same blocks each step rather than splitting its cache over a new plane size each time.
        selected = hidden.new_empty(hidden.shape)[:count]
        torch.index_select(hidden, 0, rows, out=selected)
        logits = hidden.new_empty((hidden.shape[0], weight.shape[0]))[:count]
        torch.mm(selected, weight.t(), out=logits)
        lse = torch.empty(count, device=hidden.device, dtype=torch.float32)
        loss_rows = torch.empty_like(lse)
        entropy = torch.empty_like(lse)
        predicted = torch.empty(count, device=hidden.device, dtype=torch.int64)
        if count:
            _ce_forward_kernel[(count,)](
                logits, logits.stride(0), targets, lse, loss_rows, entropy, predicted, logits.shape[1],
                BLOCK=_BLOCK, num_warps=_NUM_WARPS,
            )
        ctx.save_for_backward(selected, weight, rows, targets, logits, lse)
        ctx.num_rows = hidden.shape[0]
        ctx.mark_non_differentiable(predicted, entropy)
        return loss_rows.sum(), predicted, entropy.sum()

    @staticmethod
    def backward(ctx, grad_loss, _grad_predicted, _grad_entropy):
        selected, weight, rows, targets, logits, lse = ctx.saved_tensors
        grad_hidden = grad_weight = None
        if grad_loss is None:
            grad_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
        count = rows.numel()
        if count:
            _ce_backward_kernel[(count,)](
                logits, logits.stride(0), targets, lse, grad_loss.detach().reshape(1), logits.shape[1],
                BLOCK=_BLOCK, num_warps=_NUM_WARPS,
            )
        if ctx.needs_input_grad[0]:
            grad_hidden = selected.new_zeros((ctx.num_rows, selected.shape[1]))
            if count:
                grad_hidden.index_copy_(0, rows, torch.mm(logits, weight))
        if ctx.needs_input_grad[1]:
            grad_weight = torch.mm(logits.t(), selected)
        return grad_hidden, grad_weight, None, None


def supervised_head_loss(
    hidden: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(fp32 CE sum, arg-max [n], entropy sum)`` of the head ``weight`` over ``hidden[rows]`` (``[N, H]``) against
    ``targets [n]``."""
    return _SupervisedHeadLoss.apply(hidden, weight, rows, targets)


def warm_supervised_head_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile both row kernels so no rank compiles them mid-step."""
    with torch.enable_grad():
        hidden = torch.zeros((4, 64), device=device, dtype=dtype, requires_grad=True)
        weight = torch.zeros((_BLOCK + 64, 64), device=device, dtype=dtype, requires_grad=True)
        rows = torch.tensor([0, 2], device=device)
        targets = torch.tensor([1, 5], device=device)
        loss, _, _ = supervised_head_loss(hidden, weight, rows, targets)
        loss.backward()
