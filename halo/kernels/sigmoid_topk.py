"""DeepSeek-V3 style routing after the router's fp32 logits, as one Triton kernel each way: ``sigmoid``, the
selection-only biases, top-k, the gather of the unbiased scores at the picks, their renormalization and the routed
scaling. The eager chain is about eight kernels forward and as many backward per MoE layer, which at short rows is
mostly launch time."""
# The values are the eager ones: ``sigmoid`` as ``1 / (1 + exp(-x))`` with an IEEE divide, the biases added in the
# eager order, the renormalizing sum over the picks, an IEEE divide and the scaling; the backward is autograd's chain
# in its order of operations. The picks come out in descending order of their biased score, the lowest expert index
# first on a tie, where ``torch.topk`` (unsorted) hands the same set in an order of its own: only the order the later
# sums over a token's experts add in can differ.

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_ROWS = 16


@triton.jit(do_not_specialize=["T"])
def _sigmoid_topk_fwd(
    LOGITS, B1, B2, IDX, W, SEL, T, scale, eps,
    E: tl.constexpr, K: tl.constexpr, KP: tl.constexpr, HAS_B1: tl.constexpr, HAS_B2: tl.constexpr,
    NORM: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = rows < T
    e = tl.arange(0, E)
    x = tl.load(LOGITS + rows[:, None].to(tl.int64) * E + e[None, :], mask=rmask[:, None], other=0.0)
    s = tl.math.div_rn(tl.full(x.shape, 1.0, tl.float32), 1.0 + libdevice.exp(-x))
    sel = s
    if HAS_B1:
        sel = sel + tl.load(B1 + e)[None, :]
    if HAS_B2:
        sel = sel + tl.load(B2 + e)[None, :]
    total = tl.zeros((ROWS,), dtype=tl.float32)
    k_idx = tl.arange(0, KP)
    picks = tl.zeros((ROWS, KP), dtype=tl.int32)
    vals = tl.zeros((ROWS, KP), dtype=tl.float32)
    for k in tl.static_range(K):
        best = tl.max(sel, axis=1)
        # The lowest index holding the maximum.
        idx = tl.min(tl.where(sel == best[:, None], e[None, :], E), axis=1)
        hit = e[None, :] == idx[:, None]
        v = tl.sum(tl.where(hit, s, 0.0), axis=1)
        sel = tl.where(hit, float("-inf"), sel)
        picks = tl.where(k_idx[None, :] == k, idx[:, None], picks)
        vals = tl.where(k_idx[None, :] == k, v[:, None], vals)
        total = total + v
    if NORM:
        w = tl.math.div_rn(vals, (total + eps)[:, None])
    else:
        w = vals
    w = w * scale
    out = rows[:, None].to(tl.int64) * K + k_idx[None, :]
    omask = rmask[:, None] & (k_idx[None, :] < K)
    tl.store(IDX + out, picks.to(tl.int64), mask=omask)
    tl.store(W + out, w, mask=omask)
    tl.store(SEL + out, vals, mask=omask)


@triton.jit(do_not_specialize=["T"])
def _sigmoid_topk_bwd(
    GW, IDX, SEL, DLOGITS, T, scale, eps,
    E: tl.constexpr, K: tl.constexpr, KP: tl.constexpr, NORM: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    """The eager backward: the scaling's, the divide's (numerator, and the denominator summed back over the picks),
    the gather's scatter into zeros, and ``sigmoid``'s ``grad * (1 - y) * y``, written as the logits' dense
    gradient."""
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    rmask = rows < T
    k_idx = tl.arange(0, KP)
    kmask = rmask[:, None] & (k_idx[None, :] < K)
    off = rows[:, None].to(tl.int64) * K + k_idx[None, :]
    g = tl.load(GW + off, mask=kmask, other=0.0) * scale
    s = tl.load(SEL + off, mask=kmask, other=0.0)
    idx = tl.load(IDX + off, mask=kmask, other=0).to(tl.int32)
    if NORM:
        total = tl.zeros((ROWS,), dtype=tl.float32)
        for k in tl.static_range(K):
            total = total + tl.sum(tl.where(k_idx[None, :] == k, s, 0.0), axis=1)
        den = (total + eps)[:, None]
        ds = tl.math.div_rn(g, den)
        dden = tl.sum(tl.where(kmask, tl.math.div_rn(-g * s, den * den), 0.0), axis=1)
        ds = ds + dden[:, None]
    else:
        ds = g
    dl = ds * (1.0 - s) * s
    e = tl.arange(0, E)
    dense = tl.zeros((ROWS, E), dtype=tl.float32)
    for k in tl.static_range(K):
        pick = tl.sum(tl.where(k_idx[None, :] == k, idx, 0), axis=1)
        val = tl.sum(tl.where(k_idx[None, :] == k, dl, 0.0), axis=1)
        dense = tl.where(e[None, :] == pick[:, None], val[:, None], dense)
    tl.store(DLOGITS + rows[:, None].to(tl.int64) * E + e[None, :], dense, mask=rmask[:, None])


class SigmoidTopK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, bias1, bias2, top_k, norm, scale, eps):
        logits = logits.contiguous()
        rows, experts = logits.shape
        idx = torch.empty(rows, top_k, device=logits.device, dtype=torch.int64)
        weights = torch.empty(rows, top_k, device=logits.device, dtype=torch.float32)
        picked = torch.empty_like(weights)
        kp = triton.next_power_of_2(top_k)
        if rows:
            _sigmoid_topk_fwd[(triton.cdiv(rows, _ROWS),)](
                logits, bias1 if bias1 is not None else logits, bias2 if bias2 is not None else logits,
                idx, weights, picked, rows, float(scale), float(eps),
                E=experts, K=top_k, KP=kp, HAS_B1=bias1 is not None, HAS_B2=bias2 is not None, NORM=bool(norm),
                ROWS=_ROWS, num_warps=4,
            )  # fmt: skip
        ctx.save_for_backward(idx, picked)
        ctx.args = (rows, experts, top_k, kp, bool(norm), float(scale), float(eps))
        ctx.mark_non_differentiable(idx)
        return idx, weights

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, _grad_idx, grad_weights):
        idx, picked = ctx.saved_tensors
        rows, experts, top_k, kp, norm, scale, eps = ctx.args
        dlogits = torch.empty(rows, experts, device=picked.device, dtype=torch.float32)
        if rows:
            _sigmoid_topk_bwd[(triton.cdiv(rows, _ROWS),)](
                grad_weights.contiguous().float(), idx, picked, dlogits, rows, scale, eps,
                E=experts, K=top_k, KP=kp, NORM=norm, ROWS=_ROWS, num_warps=4,
            )  # fmt: skip
        return dlogits, None, None, None, None, None, None


class RouterLogits(torch.autograd.Function):
    """``F.linear(x.float(), weight.float())`` for bf16 ``x`` [T, H] and ``weight`` [E, H], the forward on the bf16
    tensor cores with an fp32 output (the products of two bf16 values are exact in fp32; only the order of the fp32
    sum differs from the fp32 GEMM). The backward is the eager one's two fp32 GEMMs, cast back as its casts do."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        return torch.mm(x, weight.t(), out_dtype=torch.float32)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        grad_x = grad.mm(weight.float()).to(x.dtype) if ctx.needs_input_grad[0] else None
        grad_w = grad.t().mm(x.float()).to(weight.dtype) if ctx.needs_input_grad[1] else None
        return grad_x, grad_w


def router_logits(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return RouterLogits.apply(x, weight)


def supports(logits: torch.Tensor, top_k: int) -> bool:
    experts = logits.shape[-1]
    return (
        logits.is_cuda
        and logits.dim() == 2
        and logits.dtype == torch.float32
        and 16 <= experts <= 512
        and experts & (experts - 1) == 0
        and 1 <= top_k <= 16
    )


def sigmoid_topk(logits, bias1, bias2, top_k: int, norm: bool, scale: float, eps: float):
    """``(indices int64 [T, k], weights fp32 [T, k])``; only ``weights`` carries a gradient (to ``logits``)."""
    return SigmoidTopK.apply(logits, bias1, bias2, top_k, norm, scale, eps)
