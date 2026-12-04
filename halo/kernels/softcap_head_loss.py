"""Cross-entropy of a softcapped output head over the supervised rows alone, with no fp32 logit plane.

The eager head this replaces computes, in the half dtype, ``logits = h @ W.T``, ``a = logits / cap``, ``t = tanh(a)``,
``z = t * cap`` (each op rounding to the half dtype), copies ``z`` to fp32 and runs a cross-entropy over every
position, ignored ones included. Here the head GEMM covers only the rows whose shifted label is supervised, one row
kernel reproduces that rounding chain and computes the row's loss, log-sum-exp, arg-max and entropy, and writes the
gradient of the loss with respect to the half-precision logits in place, through the same rounding chain the eager
backward takes (fp32 -> half cast, ``* cap``, ``tanh`` backward over the saved half output, ``/ cap``). The backward is
the two GEMMs the eager head's ``F.linear`` backward runs, over those rows."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_BLOCK = 4096


@triton.jit
def _round(x, DT: tl.constexpr):
    """``x`` rounded to ``DT`` and back. bf16 rounds on the bits (nearest, ties to even): the compiler folds a
    ``to(bf16).to(fp32)`` pair away, which would skip the eager ops' roundings. Finite inputs only."""
    if DT == tl.bfloat16:
        bits = x.to(tl.uint32, bitcast=True)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        return bits.to(tl.float32, bitcast=True)
    return x.to(DT).to(tl.float32)


@triton.jit
def _softcapped(x, inv_cap, cap, DT: tl.constexpr):
    """``(t, z)``: the eager head's ``tanh(x / cap)`` and ``t * cap``, each rounded to ``DT`` as the eager ops round."""
    a = _round(x * inv_cap, DT)
    t = _round(libdevice.tanh(a), DT)
    z = _round(t * cap, DT)
    return t, z


@triton.jit(do_not_specialize=["n_cols", "stride"])
def _softcap_ce_kernel(
    LOGITS,
    stride,
    TARGET,
    LOSS,
    ENTROPY,
    PRED,
    n_cols,
    cap,
    inv_cap,
    grad_scale,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    ptr = LOGITS + row * stride
    DT: tl.constexpr = LOGITS.dtype.element_ty
    target = tl.load(TARGET + row).to(tl.int64)
    cols = tl.arange(0, BLOCK)

    m = tl.full([], float("-inf"), tl.float32)
    total = tl.zeros([], tl.float32)
    weighted = tl.zeros([], tl.float32)
    best = tl.full([], float("-inf"), tl.float32)
    best_idx = tl.zeros([], tl.int64)
    for start in range(0, n_cols, BLOCK):
        c = start + cols
        inside = c < n_cols
        x = tl.load(ptr + c, mask=inside, other=0.0).to(tl.float32)
        _, z = _softcapped(x, inv_cap, cap, DT)
        z = tl.where(inside, z, float("-inf"))
        block_max = tl.max(z, 0)
        block_arg = tl.argmax(z, 0)
        better = block_max > best
        best_idx = tl.where(better, start + block_arg.to(tl.int64), best_idx)
        best = tl.where(better, block_max, best)
        m_new = tl.maximum(m, block_max)
        rescale = tl.exp(m - m_new)
        e = tl.exp(z - m_new)
        total = total * rescale + tl.sum(e, 0)
        weighted = weighted * rescale + tl.sum(tl.where(inside, e * z, 0.0), 0)
        m = m_new
    lse = m + tl.log(total)
    _, z_target = _softcapped(tl.load(ptr + target).to(tl.float32), inv_cap, cap, DT)
    tl.store(LOSS + row, lse - z_target)
    tl.store(ENTROPY + row, lse - weighted / total)
    tl.store(PRED + row, best_idx)

    for start in range(0, n_cols, BLOCK):
        c = start + cols
        inside = c < n_cols
        x = tl.load(ptr + c, mask=inside, other=0.0).to(tl.float32)
        t, z = _softcapped(x, inv_cap, cap, DT)
        p = tl.exp(z - lse)
        g = (p - tl.where(c == target, 1.0, 0.0)) * grad_scale
        g = _round(g, DT)  # the fp32 logits' cast back
        g = _round(g * cap, DT)  # ``* cap``
        g = _round(g * (1.0 - t * t), DT)  # tanh backward over its saved output
        g = _round(g * inv_cap, DT)  # ``/ cap``
        tl.store(ptr + c, g.to(DT), mask=inside)


@triton.jit
def _scale_unless_one_kernel(G, SCALE, n, BLOCK: tl.constexpr):
    """``G *= scale`` in place, rounded to G's dtype, unless ``scale`` is exactly one (then nothing is read or written):
    the loss's incoming gradient decides on the device, so the backward reads nothing back to the host."""
    scale = tl.load(SCALE).to(tl.float32)
    if scale != 1.0:
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        g = tl.load(G + offs, mask=mask).to(tl.float32)
        tl.store(G + offs, (g * scale).to(G.dtype.element_ty), mask=mask)


class _SoftcapHeadLoss(torch.autograd.Function):
    """``hidden [N, H]``, ``weight [V, H]``, the supervised rows ``rows [n]`` and their targets ``[n]``; returns the mean
    cross-entropy over the ``n`` rows and, without gradient, the per-row arg-max ``[n]`` and entropy sum."""

    @staticmethod
    def forward(ctx, hidden, weight, rows, targets, cap: float):
        count = rows.numel()
        # The supervised row count changes every step; the buffers are sized by every row instead, so the allocator
        # serves the same blocks each step rather than splitting its cache over a new plane size each time.
        selected = hidden.new_empty(hidden.shape)[:count]
        torch.index_select(hidden, 0, rows, out=selected)
        logits = hidden.new_empty((hidden.shape[0], weight.shape[0]))[:count]
        torch.mm(selected, weight.t(), out=logits)
        loss_rows = torch.empty(count, device=hidden.device, dtype=torch.float32)
        entropy = torch.empty_like(loss_rows)
        predicted = torch.empty(count, device=hidden.device, dtype=torch.int64)
        _softcap_ce_kernel[(count,)](
            logits,
            logits.stride(0),
            targets,
            loss_rows,
            entropy,
            predicted,
            logits.shape[1],
            float(cap),
            1.0 / float(cap),
            1.0 / count,
            BLOCK=_BLOCK,
            num_warps=8,
        )
        ctx.save_for_backward(selected, weight, rows, logits)
        ctx.num_rows = hidden.shape[0]
        ctx.mark_non_differentiable(predicted, entropy)
        return loss_rows.sum() / count, predicted, entropy.sum()

    @staticmethod
    def backward(ctx, grad_loss, _grad_predicted, _grad_entropy):
        selected, weight, rows, grad_logits = ctx.saved_tensors
        if grad_loss is not None and grad_logits.numel():
            block = 4096
            _scale_unless_one_kernel[(triton.cdiv(grad_logits.numel(), block),)](
                grad_logits, grad_loss.detach().reshape(1), grad_logits.numel(), BLOCK=block
            )
        grad_hidden = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_hidden = selected.new_zeros((ctx.num_rows, selected.shape[1]))
            grad_hidden.index_copy_(0, rows, torch.mm(grad_logits, weight))
        if ctx.needs_input_grad[1]:
            grad_weight = torch.mm(grad_logits.t(), selected)
        return grad_hidden, grad_weight, None, None, None


def softcap_head_loss(
    hidden: torch.Tensor, weight: torch.Tensor, rows: torch.Tensor, targets: torch.Tensor, cap: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(mean loss, arg-max [n], entropy sum)`` of the softcapped head ``weight`` over ``hidden[rows]`` (``[N, H]``)
    against ``targets [n]``."""
    return _SoftcapHeadLoss.apply(hidden, weight, rows, targets, cap)


def warm_softcap_head_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile the row kernel so no rank compiles it mid-step."""
    with torch.enable_grad():
        hidden = torch.zeros((4, 64), device=device, dtype=dtype, requires_grad=True)
        weight = torch.zeros((_BLOCK + 64, 64), device=device, dtype=dtype, requires_grad=True)
        rows = torch.tensor([0, 2], device=device)
        targets = torch.tensor([1, 5], device=device)
        loss, _, _ = softcap_head_loss(hidden, weight, rows, targets, 30.0)
        loss.backward()
