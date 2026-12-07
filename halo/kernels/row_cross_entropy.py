"""Row-wise cross-entropy, entropy, accuracy and scaled logit gradients in one kernel."""

# Cross-entropy of ``[rows, V]`` logits against one target per row, in one kernel that reads each row twice and
# rewrites it with the scaled gradient: per row the negative log-likelihood, the entropy of the predicted distribution
# and whether its arg-max is the target, and in place of the logits ``scale * (softmax - onehot)``. The sums run in fp32
# over an online softmax, whatever the logits' dtype, so a bf16 row is read at 2 bytes per logit where the eager chain
# (``float``, ``log_softmax``, ``exp``, the entropy product, the scatter, the scale, the cast back) reads and writes
# fp32 planes seven times over.

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Logits one program folds per loop iteration; a row wider than this takes several.
_MAX_BLOCK = 32768
_NUM_WARPS = 32


@triton.jit
def _row_cross_entropy_kernel(
    logits_ptr,
    targets_ptr,
    nll_ptr,
    entropy_ptr,
    correct_ptr,
    scale_ptr,
    row_stride,
    n_cols,
    BLOCK: tl.constexpr,
):
    # int64, as row * stride passes 2**31 on a few thousand rows of a large vocabulary.
    row = tl.program_id(0).to(tl.int64)
    row_ptr = logits_ptr + row * row_stride
    target = tl.load(targets_ptr + row)
    scale = tl.load(scale_ptr)

    running_max = float("-inf")
    sum_exp = 0.0
    sum_exp_logit = 0.0
    best_index = 0
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        logits = tl.load(row_ptr + cols, mask=mask, other=float("-inf")).to(tl.float32)
        block_max = tl.max(logits, axis=0)
        # The first maximum of the row, as an earlier block keeps the index on a tie.
        best_index = tl.where(block_max > running_max, start + tl.argmax(logits, axis=0), best_index)
        new_max = tl.maximum(running_max, block_max)
        rescale = tl.exp(running_max - new_max)
        exps = tl.exp(logits - new_max)
        sum_exp = sum_exp * rescale + tl.sum(exps, axis=0)
        sum_exp_logit = sum_exp_logit * rescale + tl.sum(tl.where(mask, exps * logits, 0.0), axis=0)
        running_max = new_max

    log_z = running_max + tl.log(sum_exp)
    target_logit = tl.load(row_ptr + target).to(tl.float32)
    tl.store(nll_ptr + row, log_z - target_logit)
    # -sum(p * log p) = log Z - sum(p * logit)
    tl.store(entropy_ptr + row, log_z - sum_exp_logit / sum_exp)
    tl.store(correct_ptr + row, (best_index == target).to(tl.int32))

    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        logits = tl.load(row_ptr + cols, mask=mask, other=float("-inf")).to(tl.float32)
        grad = tl.exp(logits - log_z)
        grad = tl.where(cols == target, grad - 1.0, grad) * scale
        tl.store(row_ptr + cols, grad, mask=mask)


def row_cross_entropy_(
    logits: torch.Tensor, targets: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(nll, entropy, correct)`` per row of contiguous CUDA ``[rows, V]`` ``logits`` (fp32 and fp32 and int32), with
    ``logits`` overwritten by ``scale * (softmax - onehot(targets))`` in its own dtype. ``targets`` is int64 ``[rows]``,
    every id inside ``[0, V)``; ``scale`` a one-element fp32 device tensor, read on the device."""
    rows, vocab = logits.shape
    device = logits.device
    nll = torch.empty(rows, device=device, dtype=torch.float32)
    entropy = torch.empty(rows, device=device, dtype=torch.float32)
    correct = torch.empty(rows, device=device, dtype=torch.int32)
    block = min(_MAX_BLOCK, triton.next_power_of_2(vocab))
    _row_cross_entropy_kernel[(rows,)](
        logits,
        targets,
        nll,
        entropy,
        correct,
        scale.reshape(1),
        logits.stride(0),
        vocab,
        BLOCK=block,
        num_warps=_NUM_WARPS,
    )
    return nll, entropy, correct
