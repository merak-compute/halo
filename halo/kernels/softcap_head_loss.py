"""Cross-entropy of a softcapped output head over the supervised rows alone, with no fp32 logit plane."""

# The eager head this replaces computes, in the half dtype, ``logits = h @ W.T``, ``a = logits / cap``, ``t =
# tanh(a)``, ``z = t * cap`` (each op rounding to the half dtype), copies ``z`` to fp32 and runs a cross-entropy over
# every position, ignored ones included. Here the head GEMM covers only the rows whose shifted label is supervised, one
# row kernel reproduces that rounding chain and computes the row's loss, log-sum-exp, arg-max and entropy, and writes
# the gradient of the loss with respect to the half-precision logits in place, through the same rounding chain the
# eager backward takes (fp32 -> half cast, ``* cap``, ``tanh`` backward over the saved half output, ``/ cap``). The
# backward is the two GEMMs the eager head's ``F.linear`` backward runs, over those rows.

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

# Columns a row program takes per iteration, per-lane accumulators included (8x H200, 5,734 rows of 262,144: 6.6 ms
# against 7.0 at 1,024/8 warps and 10.4 for the block-reducing kernel this replaced).
_BLOCK = 512
_NUM_WARPS = 4


@triton.jit
def _round(x, DT: tl.constexpr):
    """``x`` rounded to ``DT`` and back. bf16 rounds with the hardware conversion (nearest, ties to even) behind inline
    assembly: the compiler folds a ``to(bf16).to(fp32)`` pair away, which would skip the eager ops' roundings, and
    emulating it on the bits costs five integer ops a rounding in a compute-bound kernel."""
    if DT == tl.bfloat16:
        half = tl.inline_asm_elementwise(
            "cvt.rn.bf16.f32 $0, $1;", "=h,f", [x], dtype=tl.bfloat16, is_pure=True, pack=1
        )
        return half.to(tl.float32)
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
    """One supervised row. The first pass keeps, per lane, a running max, the exp-sum and the exp-weighted sum of the
    softcapped logits under it (one ``exp`` per element: the smaller of the new value and the running max is scaled by
    the other) and the lane's first arg-max, combined across lanes once at the end; it overwrites each logit with its
    ``tanh`` output ``t`` (exact in the half dtype), from which the second pass rebuilds ``z`` without another
    ``tanh`` and writes the gradient."""
    row = tl.program_id(0).to(tl.int64)
    ptr = LOGITS + row * stride
    DT: tl.constexpr = LOGITS.dtype.element_ty
    target = tl.load(TARGET + row).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    # Before the first pass overwrites it.
    _, z_target = _softcapped(tl.load(ptr + target).to(tl.float32), inv_cap, cap, DT)

    # Finite: the first real value always takes over (softcapped logits are within +-cap).
    m = tl.full([BLOCK], -3.0e38, tl.float32)
    total = tl.zeros([BLOCK], tl.float32)
    weighted = tl.zeros([BLOCK], tl.float32)
    best = tl.full([BLOCK], float("-inf"), tl.float32)
    best_idx = tl.zeros([BLOCK], tl.int32)
    for start in range(0, n_cols, BLOCK):
        c = start + cols
        inside = c < n_cols
        x = tl.load(ptr + c, mask=inside, other=0.0).to(tl.float32)
        t, z = _softcapped(x, inv_cap, cap, DT)
        tl.store(ptr + c, t.to(DT), mask=inside)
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
    tl.store(ENTROPY + row, lse - tl.sum(weighted * rescale, 0) / total_all)
    best_all = tl.max(best, 0)
    # The first column holding the row's max, as torch's argmax returns.
    tl.store(PRED + row, tl.min(tl.where(best == best_all, best_idx, 2147483647), 0).to(tl.int64))

    # Every thread's ``t`` stores visible to the whole program before they are read back.
    tl.debug_barrier()
    for start in range(0, n_cols, BLOCK):
        c = start + cols
        inside = c < n_cols
        t = tl.load(ptr + c, mask=inside, other=0.0).to(tl.float32)
        z = _round(t * cap, DT)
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
            num_warps=_NUM_WARPS,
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
