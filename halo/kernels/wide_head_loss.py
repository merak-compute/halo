"""The causal-LM head and its summed cross-entropy in a few wide chunks, the gradients written in the forward."""
# Liger's fused linear cross-entropy sizes its chunks so the logits plane stays near the head weight's size, which for
# a 131,072-token vocabulary over a 2,688-wide hidden state is about 32 chunks however short the batch: each ends in a
# GEMM that reads and rewrites the whole ``[vocab, hidden]`` weight gradient, about 24 ms a step on an H100 before any
# row's own work. Here a chunk is up to :data:`CHUNK_ROWS` rows, so a short batch writes that plane once.
#
# Per row the kernel is an online softmax in fp32 over the logits in their own dtype, as Liger's: the negative
# log-likelihood, whether the arg-max is the target, and in place of the logits ``softmax - onehot`` (zeros for an
# ignored row), Liger's gradient under ``reduction="sum"``. The weight gradient accumulates over chunks in the weight's
# dtype, as Liger's does, over a handful of chunks instead of about 32.

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Rows of logits one chunk holds: 512 MiB of bf16 logits at a 131,072-token vocabulary.
CHUNK_ROWS = 2048
# Logits one program folds per loop iteration; a row wider than this takes several.
_MAX_BLOCK = 32768
_NUM_WARPS = 32
_SCALE_BLOCK = 4096


@triton.jit
def _row_cross_entropy_kernel(
    logits_ptr, targets_ptr, nll_ptr, correct_ptr, row_stride, n_cols, ignore_index, BLOCK: tl.constexpr
):
    # int64, as row * stride passes 2**31 on a few thousand rows of a large vocabulary.
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * row_stride
    target = tl.load(targets_ptr + row)
    ignored = target == ignore_index
    safe_target = tl.where(ignored, 0, target)

    running_max = float("-inf")
    sum_exp = 0.0
    best_index = 0
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        logits = tl.load(row_ptr + cols, mask=mask, other=float("-inf")).to(tl.float32)
        block_max = tl.max(logits, axis=0)
        # The first maximum of the row, as an earlier block keeps the index on a tie.
        best_index = tl.where(block_max > running_max, start + tl.argmax(logits, axis=0), best_index)
        new_max = tl.maximum(running_max, block_max)
        sum_exp = sum_exp * tl.exp(running_max - new_max) + tl.sum(tl.exp(logits - new_max), axis=0)
        running_max = new_max

    log_z = running_max + tl.log(sum_exp)
    target_logit = tl.load(row_ptr + safe_target).to(tl.float32)
    tl.store(nll_ptr + row, tl.where(ignored, 0.0, log_z - target_logit))
    tl.store(correct_ptr + row, tl.where(ignored, 0, (best_index == safe_target).to(tl.int32)))

    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        logits = tl.load(row_ptr + cols, mask=mask, other=float("-inf")).to(tl.float32)
        grad = tl.exp(logits - log_z)
        grad = tl.where(cols == safe_target, grad - 1.0, grad)
        grad = tl.where(ignored, 0.0, grad)
        tl.store(row_ptr + cols, grad.to(logits_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n"])
def _scale_kernel(x_ptr, scale_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr).to(tl.float32)
    tl.store(out_ptr + offsets, (x * scale).to(out_ptr.dtype.element_ty), mask=mask)


def _scaled(grad: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """``grad * scale`` with the fp32 scalar applied in fp32 and the product rounded once to ``dtype``, as Liger's
    backward kernel scales its stored gradients."""
    grad = grad.contiguous()
    out = torch.empty(grad.shape, device=grad.device, dtype=dtype)
    n = grad.numel()
    if n:
        scale = scale.detach().to(device=grad.device, dtype=torch.float32).reshape(1)
        _scale_kernel[(triton.cdiv(n, _SCALE_BLOCK),)](grad, scale, out, n, BLOCK=_SCALE_BLOCK)
    return out


class WideHeadCrossEntropy(torch.autograd.Function):
    """``(sum of the rows' cross-entropy, count of rows whose arg-max is the target)`` for ``hidden [rows, H]`` under
    the bias-free head ``weight [V, H]`` and int64 ``targets [rows]``. Both gradients are computed in the forward and
    scaled in the backward."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, ignore_index: int, chunk_rows: int):
        rows = hidden.shape[0]
        vocab = weight.shape[0]
        device = hidden.device
        hidden = hidden.contiguous()
        targets = targets.contiguous()
        nll = torch.empty(rows, dtype=torch.float32, device=device)
        correct = torch.empty(rows, dtype=torch.int32, device=device)
        need_hidden, need_weight = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_hidden = torch.empty_like(hidden) if need_hidden else None
        grad_weight = None
        block = min(_MAX_BLOCK, triton.next_power_of_2(vocab))
        weight_t = weight.t()
        for start in range(0, rows, chunk_rows):
            end = min(start + chunk_rows, rows)
            chunk = hidden[start:end]
            logits = chunk @ weight_t
            _row_cross_entropy_kernel[(end - start,)](
                logits, targets[start:end], nll[start:end], correct[start:end], logits.stride(0), vocab,
                ignore_index, BLOCK=block, num_warps=_NUM_WARPS,
            )  # fmt: skip
            if need_hidden:
                torch.mm(logits, weight, out=grad_hidden[start:end])
            if need_weight:
                # In the weight's dtype across chunks, as Liger's addmm accumulates it.
                if grad_weight is None:
                    grad_weight = logits.t() @ chunk
                else:
                    grad_weight.addmm_(logits.t(), chunk)
            del logits
        ctx.grads = (grad_hidden, grad_weight)
        ctx.weight_dtype = weight.dtype
        return nll.sum(), correct.sum()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss, _grad_correct):
        grad_hidden, grad_weight = ctx.grads
        ctx.grads = None
        return (
            None if grad_hidden is None else _scaled(grad_hidden, grad_loss, grad_hidden.dtype),
            None if grad_weight is None else _scaled(grad_weight, grad_loss, ctx.weight_dtype),
            None,
            None,
            None,
        )


def wide_head_cross_entropy(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100
) -> tuple[torch.Tensor, torch.Tensor]:
    """See :class:`WideHeadCrossEntropy`. The head projects in ``hidden``'s dtype."""
    return WideHeadCrossEntropy.apply(hidden, weight.to(hidden.dtype), targets, ignore_index, CHUNK_ROWS)
