"""The cross-entropy of head rows against one target each, in one kernel that rewrites the rows with their gradient:
``softcap(logits)`` in fp32 (Inkling 2's head upcasts its logits before the cap), the log-normalizer, the target's
negative log-likelihood, the row's entropy and arg-max, then ``scale * d loss / d logits`` rounded to the logits'
dtype, which is the dtype the eager head's backward hands the output embedding."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import lean_step_head_block

# Columns per tile (``HALO_LEAN_STEP_HEAD_BLOCK``), 1024 of them per warp.
_CE_BLOCK = lean_step_head_block()
_CE_WARPS = max(4, min(32, _CE_BLOCK // 1024))


@triton.jit
def _softcap_ce_kernel(
    logits_ptr, targets_ptr, nll_ptr, entropy_ptr, correct_ptr, scale_ptr, row_stride, n_cols, cap,
    HAS_CAP: tl.constexpr, BLOCK: tl.constexpr,
):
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
        z = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_CAP:
            z = tanh(z / cap) * cap
        z = tl.where(mask, z, float("-inf"))
        block_max = tl.max(z, axis=0)
        best_index = tl.where(block_max > running_max, start + tl.argmax(z, axis=0), best_index)
        new_max = tl.maximum(running_max, block_max)
        rescale = tl.exp(running_max - new_max)
        exps = tl.exp(z - new_max)
        sum_exp = sum_exp * rescale + tl.sum(exps, axis=0)
        sum_exp_logit = sum_exp_logit * rescale + tl.sum(tl.where(mask, exps * z, 0.0), axis=0)
        running_max = new_max

    log_z = running_max + tl.log(sum_exp)
    z_target = tl.load(row_ptr + target).to(tl.float32)
    if HAS_CAP:
        z_target = tanh(z_target / cap) * cap
    tl.store(nll_ptr + row, log_z - z_target)
    tl.store(entropy_ptr + row, log_z - sum_exp_logit / sum_exp)
    tl.store(correct_ptr + row, (best_index == target).to(tl.int32))

    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        raw = tl.load(row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_CAP:
            capped = tanh(raw / cap)
            grad = tl.exp(capped * cap - log_z)
        else:
            grad = tl.exp(raw - log_z)
        grad = tl.where(cols == target, grad - 1.0, grad) * scale
        if HAS_CAP:
            # Back through the cap: d (cap * tanh(raw / cap)) / d raw = 1 - tanh^2.
            grad = grad * (1.0 - capped * capped)
        tl.store(row_ptr + cols, grad, mask=mask)


def softcap_cross_entropy_(
    logits: torch.Tensor, targets: torch.Tensor, scale: torch.Tensor, cap: float | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(nll, entropy, correct)`` per row of ``[rows, V]`` head outputs ``logits`` (unit column stride), scored as
    ``cap * tanh(logits / cap)`` in fp32 (as they are, without a ``cap``); ``logits`` is overwritten with
    ``scale * d loss / d logits`` in its own dtype. ``targets`` is int64 ``[rows]``, ``scale`` a one-element fp32
    device tensor."""
    rows, vocab = logits.shape
    device = logits.device
    nll = torch.empty(rows, device=device, dtype=torch.float32)
    entropy = torch.empty(rows, device=device, dtype=torch.float32)
    correct = torch.empty(rows, device=device, dtype=torch.int32)
    if rows:
        block = min(_CE_BLOCK, triton.next_power_of_2(vocab))
        _softcap_ce_kernel[(rows,)](
            logits, targets, nll, entropy, correct, scale.reshape(1), logits.stride(0), vocab,
            float(cap) if cap is not None else 1.0, HAS_CAP=cap is not None, BLOCK=block, num_warps=_CE_WARPS,
        )
    return nll, entropy, correct
