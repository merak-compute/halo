"""Cross-entropy of a plain linear output head over the supervised rows alone, with no fp32 logit plane.

The eager head this replaces computes ``logits = h @ W.T`` in the half dtype over every position, copies the plane to
fp32, runs a cross-entropy kernel over it (ignored positions included) that writes the fp32 gradient in place,
multiplies that plane by the loss's incoming gradient and casts it back to the half dtype; the trainer then reads the
half-precision plane twice more for the token accuracy (an arg-max) and the entropy (a chunked log-softmax). At a
201,088-token vocabulary and 16,384 positions that is a 6.6 GB plane written once and read or rewritten about ten
times as 6.6 or 13 GB.

Here the head GEMM covers only the rows whose shifted label is supervised. One row kernel reads each row's
half-precision logits once, in fp32, for the row's loss, log-sum-exp, arg-max and entropy; the backward's row kernel
reads them once more and overwrites them with ``(softmax - onehot) * dloss`` rounded to the half dtype, the value the
eager chain's fp32 gradient is cast to. The backward is then the two GEMMs ``F.linear``'s backward runs, over those
rows. An ignored row's eager gradient is exactly zero, so leaving it out changes no sum."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Columns a row program takes per iteration, each lane with its own running max and sums.
_BLOCK = 512
_NUM_WARPS = 4


@triton.jit(do_not_specialize=["n_cols", "stride"])
def _head_ce_fwd_kernel(LOGITS, stride, TARGET, LOSS, LSE, ENTROPY, PRED, n_cols, BLOCK: tl.constexpr):
    """One supervised row. Each lane keeps a running max, the exp-sum and the exp-weighted sum of its logits under it
    (one ``exp`` per element: the smaller of the new value and the running max is scaled by the other) and its first
    arg-max; the lanes are combined once at the end."""
    row = tl.program_id(0).to(tl.int64)
    ptr = LOGITS + row * stride
    target = tl.load(TARGET + row).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    z_target = tl.load(ptr + target).to(tl.float32)

    # Finite, so the first real value always takes a lane over with no inf - inf.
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
    tl.store(LSE + row, lse)
    tl.store(LOSS + row, lse - z_target)
    tl.store(ENTROPY + row, lse - tl.sum(weighted * rescale, 0) / total_all)
    best_all = tl.max(best, 0)
    # The first column holding the row's max, as torch's argmax returns.
    tl.store(PRED + row, tl.min(tl.where(best == best_all, best_idx, 2147483647), 0).to(tl.int64))


@triton.jit(do_not_specialize=["n_cols", "stride"])
def _head_ce_bwd_kernel(LOGITS, stride, TARGET, LSE, SCALE, n_cols, BLOCK: tl.constexpr):
    """One supervised row: its logits overwritten by ``(softmax - onehot) * scale``, computed in fp32 and rounded to
    the logits' dtype. ``scale`` (the loss's incoming gradient) is read on the device."""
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
    """``hidden [N, H]``, ``weight [V, H]``, the supervised rows ``rows [n]`` and their targets ``[n]``; returns the
    summed cross-entropy over the ``n`` rows and, without gradient, the per-row arg-max ``[n]`` and entropy sum."""

    @staticmethod
    def forward(ctx, hidden, weight, rows, targets):
        count = rows.numel()
        # The supervised row count changes every step; the buffers are sized by every row instead, so the allocator
        # serves the same blocks each step rather than splitting its cache over a new plane size each time.
        selected = hidden.new_empty(hidden.shape)[:count]
        torch.index_select(hidden, 0, rows, out=selected)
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
        ctx.save_for_backward(weight, rows, targets)
        # Made here and never handed out: the backward overwrites the logits with their gradient.
        ctx.selected, ctx.logits, ctx.lse = selected, logits, lse
        ctx.num_rows = hidden.shape[0]
        entropy_sum = entropy.sum()
        ctx.mark_non_differentiable(predicted, entropy_sum)
        return loss_rows.sum(), predicted, entropy_sum

    @staticmethod
    def backward(ctx, grad_loss, _grad_predicted, _grad_entropy):
        weight, rows, targets = ctx.saved_tensors
        selected, logits, lse = ctx.selected, ctx.logits, ctx.lse
        if logits is None:
            raise RuntimeError("the fused head loss overwrites its logits in backward and cannot run it twice")
        ctx.selected = ctx.logits = ctx.lse = None
        scale = grad_loss.detach().to(torch.float32).reshape(1).contiguous()
        _head_ce_bwd_kernel[(rows.numel(),)](
            logits, logits.stride(0), targets, lse, scale, logits.shape[1], BLOCK=_BLOCK, num_warps=_NUM_WARPS
        )
        grad_hidden = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_hidden = selected.new_zeros((ctx.num_rows, selected.shape[1]))
            grad_hidden.index_copy_(0, rows, torch.mm(logits, weight))
        if ctx.needs_input_grad[1]:
            grad_weight = torch.mm(logits.t(), selected)
        return grad_hidden, grad_weight, None, None


def head_ce_loss(
    hidden: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor, targets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(loss sum, arg-max [n], entropy sum)`` of the head ``weight`` over ``hidden[rows]`` (``[N, H]``) against
    ``targets [n]``."""
    return _HeadCELoss.apply(hidden, weight, rows, targets)


def head_ce_loss_supported(hidden: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        hidden.is_cuda
        and hidden.dim() == 2
        and hidden.dtype in (torch.bfloat16, torch.float16)
        and weight.dtype == hidden.dtype
        and weight.dim() == 2
        and weight.shape[1] == hidden.shape[1]
        and weight.shape[0] >= _BLOCK
    )


def warm_head_ce_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile both row kernels so no rank compiles one mid-step."""
    with torch.enable_grad():
        hidden = torch.zeros((4, 64), device=device, dtype=dtype, requires_grad=True)
        weight = torch.zeros((_BLOCK + 64, 64), device=device, dtype=dtype, requires_grad=True)
        rows = torch.tensor([0, 2], device=device)
        targets = torch.tensor([1, 5], device=device)
        loss, _, _ = head_ce_loss(hidden, weight, rows, targets)
        loss.backward()
