"""Fused Triton kernels for Inkling-2-Mini's per-token elementwise chains, forward and backward.

Each op computes what the upstream module chain computes, in the same precision (fp32 math, the same bf16 roundings
at the same places), as one kernel instead of a dozen eager ones:

- :func:`softcapped_swiglu_packed`: ``Inkling2LoopSoftcappedSwiGLU`` over a fused ``[gate | up]`` expert output.
- :func:`block_residual`: ``Inkling2LoopBlockAttentionResidual`` / ``Inkling2LoopMessageAttentionResidual`` (the
  normalized block states attended by learned queries), without materializing the concatenated stack.
- :func:`conv_residual_fp32` / :func:`conv_residual_out`: a frozen ``Inkling2LoopShortConvolution`` fused with the
  decoder layer's residual add before and after it.
- :func:`head_norm`: the per-head L2 clip / scaled L2 clip / log-scaled clip / unweighted RMS norm of the attention
  projections, optionally after the K/V short convolution.
- :func:`gated_output`: ``sigmoid(gate) * attn`` of ``Inkling2LoopGatedOutputProjection``.
- :func:`message_norm_cat` / :func:`message_combine`: the elementwise halves of ``Inkling2LoopMessageGate``.

Every frozen weight (conv taps, scales, queries) takes no gradient here; callers fall back to the eager modules when one
requires it."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from halo.kernels import inkling2_br_cuda as _br_cuda

# ----------------------------------------------------------------------------------------------------------------------
# Softcapped SwiGLU
# ----------------------------------------------------------------------------------------------------------------------


@triton.jit
def _swiglu_fwd_kernel(gu_ptr, out_ptr, total, M, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    row = idx // M
    col = idx - row * M
    src = row * (2 * M) + col
    g = tl.load(gu_ptr + src, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + src + M, mask=mask, other=0.0).to(tl.float32)
    a = libdevice.tanh(g / GATE_CAP) * GATE_CAP
    s = tl.sigmoid(g)
    b = libdevice.tanh(u / UP_CAP) * UP_CAP
    tl.store(out_ptr + idx, (a * s * b).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _swiglu_bwd_kernel(
    gu_ptr, dout_ptr, dgu_ptr, total, M, GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr, BLOCK: tl.constexpr
):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    row = idx // M
    col = idx - row * M
    src = row * (2 * M) + col
    g = tl.load(gu_ptr + src, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + src + M, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(dout_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    ta = libdevice.tanh(g / GATE_CAP)
    a = ta * GATE_CAP
    s = tl.sigmoid(g)
    tb = libdevice.tanh(u / UP_CAP)
    b = tb * UP_CAP
    db_ = d * b
    dg = db_ * s * (1.0 - ta * ta) + db_ * a * (s * (1.0 - s))
    du = d * (a * s) * (1.0 - tb * tb)
    tl.store(dgu_ptr + src, dg.to(dgu_ptr.dtype.element_ty), mask=mask)
    tl.store(dgu_ptr + src + M, du.to(dgu_ptr.dtype.element_ty), mask=mask)


_ELEMENTWISE_BLOCK = 1024


class _SoftcappedSwiGLUPacked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        two_m = gate_up.shape[-1]
        m = two_m // 2
        flat = gate_up.reshape(-1, two_m)
        if not flat.is_contiguous():
            flat = flat.contiguous()
        out = torch.empty((flat.shape[0], m), device=flat.device, dtype=flat.dtype)
        total = out.numel()
        if total:
            grid = (triton.cdiv(total, _ELEMENTWISE_BLOCK),)
            _swiglu_fwd_kernel[grid](flat, out, total, m, gate_cap, up_cap, BLOCK=_ELEMENTWISE_BLOCK, num_warps=4)
        ctx.save_for_backward(flat)
        ctx.caps = (gate_cap, up_cap)
        ctx.in_shape = gate_up.shape
        return out.view(*gate_up.shape[:-1], m)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        (flat,) = ctx.saved_tensors
        gate_cap, up_cap = ctx.caps
        m = flat.shape[-1] // 2
        dout = dout.reshape(-1, m)
        if not dout.is_contiguous():
            dout = dout.contiguous()
        dgu = torch.empty_like(flat)
        total = dout.numel()
        if total:
            grid = (triton.cdiv(total, _ELEMENTWISE_BLOCK),)
            _swiglu_bwd_kernel[grid](
                flat, dout, dgu, total, m, gate_cap, up_cap, BLOCK=_ELEMENTWISE_BLOCK, num_warps=4
            )
        return dgu.view(ctx.in_shape), None, None


def softcapped_swiglu_packed(gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """``(tanh(g / gate_cap) * gate_cap * sigmoid(g) * tanh(u / up_cap) * up_cap)`` in fp32, at ``gate_up``'s dtype,
    for ``gate_up = [g | u]`` along the last axis."""
    return _SoftcappedSwiGLUPacked.apply(gate_up, float(gate_cap), float(up_cap))


# ----------------------------------------------------------------------------------------------------------------------
# The MoE tail over frozen experts: SwiGLU, down projection, weighted combine, as one node
# ----------------------------------------------------------------------------------------------------------------------


@triton.jit(do_not_specialize=["rows_total"])
def _moe_tail_bwd_kernel(
    gu_ptr,
    gact_ptr,
    w_ptr,
    dgu_ptr,
    dw_ptr,
    rows_total,
    M: tl.constexpr,
    GATE_CAP: tl.constexpr,
    UP_CAP: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Per routed row j, with d = gact[j] the gradient of its activation (from the weighted row gradient, as the
    separate nodes take it): the SwiGLU's input gradient, as the separate SwiGLU backward computes it, and
    d_w[j] = <d, activation[j]> / w[j] (the activation as the forward rounded it), which is <grad_out[token], y[j]>."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    row_ok = rows < rows_total
    w = tl.load(w_ptr + rows, mask=row_ok, other=1.0).to(tl.float32)
    dot = tl.zeros([ROWS], tl.float32)
    for start in range(0, M, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = row_ok[:, None] & (cols < M)[None, :]
        src = rows[:, None] * (2 * M) + cols[None, :]
        g = tl.load(gu_ptr + src, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_ptr + src + M, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(gact_ptr + rows[:, None] * M + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        ta = libdevice.tanh(g / GATE_CAP)
        a = ta * GATE_CAP
        s = tl.sigmoid(g)
        tb = libdevice.tanh(u / UP_CAP)
        b = tb * UP_CAP
        activation = (a * s * b).to(gu_ptr.dtype.element_ty).to(tl.float32)
        dot += tl.sum(d * activation, axis=1)
        db_ = d * b
        dg = db_ * s * (1.0 - ta * ta) + db_ * a * (s * (1.0 - s))
        du = d * (a * s) * (1.0 - tb * tb)
        tl.store(dgu_ptr + src, dg.to(dgu_ptr.dtype.element_ty), mask=mask)
        tl.store(dgu_ptr + src + M, du.to(dgu_ptr.dtype.element_ty), mask=mask)
    tl.store(dw_ptr + rows, tl.where(w != 0.0, dot / w, 0.0), mask=row_ok)


@triton.jit(do_not_specialize=["rows_total"])
def _weighted_gather_kernel(g_ptr, idx_ptr, w_ptr, out_ptr, rows_total, H: tl.constexpr, BLOCK: tl.constexpr):
    """``out[j] = (g[idx[j]].float() * w[j].float())`` rounded to ``out``'s dtype."""
    j = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < H
    src = tl.load(idx_ptr + j).to(tl.int64)
    w = tl.load(w_ptr + j).to(tl.float32)
    g = tl.load(g_ptr + src * H + cols, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + j * H + cols, (g * w).to(out_ptr.dtype.element_ty), mask=mask)


class _FrozenMoETail(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up, down, offs, weights, sorted_token_idx, inv_map, gate_cap, up_cap, stash, small):
        from halo.kernels.inkling2_expert_gemm import forward_mm  # noqa: PLC0415
        from halo.kernels.moe_permute import gather_reduce_rows  # noqa: PLC0415

        offs = offs.to(torch.int32)
        # A split sort's small ends (halo.kernels.inkling2_expert_gemm.small_ends), for both grouped GEMMs.
        ctx.small = small
        weights = weights.contiguous()
        recorded = stash.pop("moe", None) if stash is not None else None
        if recorded is not None:
            out = recorded
        else:
            m = gate_up.shape[-1] // 2
            activation = torch.empty((gate_up.shape[0], m), device=gate_up.device, dtype=gate_up.dtype)
            total = activation.numel()
            if total:
                _swiglu_fwd_kernel[(triton.cdiv(total, _ELEMENTWISE_BLOCK),)](
                    gate_up, activation, total, m, gate_cap, up_cap, BLOCK=_ELEMENTWISE_BLOCK, num_warps=4
                )
            out = gather_reduce_rows(forward_mm(activation, down, offs, small=small).contiguous(), inv_map, weights)
            if stash is not None and not torch.is_grad_enabled():
                stash["moe"] = out
        ctx.save_for_backward(gate_up, down, offs, weights, sorted_token_idx.contiguous())
        ctx.caps = (gate_cap, up_cap)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        from halo.kernels.inkling2_expert_gemm import backward_mm  # noqa: PLC0415
        from halo.kernels.moe_permute import gather_rows  # noqa: PLC0415

        gate_up, down, offs, weights, sorted_token_idx = ctx.saved_tensors
        gate_cap, up_cap = ctx.caps
        rows, m = gate_up.shape[0], gate_up.shape[1] // 2
        d_gate_up = torch.empty_like(gate_up)
        d_weights = torch.empty(rows, device=gate_up.device, dtype=torch.float32)
        if rows:
            # Each routed row's gradient weighted and rounded as the weighted unpermute's backward writes it, then the
            # transposed down projection as the grouped GEMM's backward runs it: the SwiGLU sees the same gradient.
            grad_out = grad_out.contiguous()
            if grad_out.dtype == down.dtype and sorted_token_idx.dtype == torch.long:
                weighted = gather_rows(grad_out, sorted_token_idx, weights)
            else:
                hidden = grad_out.shape[-1]
                weighted = torch.empty((rows, hidden), device=grad_out.device, dtype=down.dtype)
                _weighted_gather_kernel[(rows, triton.cdiv(hidden, 1024))](
                    grad_out, sorted_token_idx, weights, weighted, rows, H=hidden, BLOCK=1024, num_warps=4
                )
            grad_activation = backward_mm(weighted, down, offs, ctx.small)
            del weighted
            _moe_tail_bwd_kernel[(triton.cdiv(rows, 8),)](
                gate_up, grad_activation, weights, d_gate_up, d_weights, rows, M=m, GATE_CAP=gate_cap,
                UP_CAP=up_cap, ROWS=8, BLOCK=128, num_warps=4,
            )
        return d_gate_up, None, None, d_weights.to(weights.dtype), None, None, None, None, None, None


def frozen_moe_tail(gate_up, down, offs, weights, sorted_token_idx, inv_map, gate_cap, up_cap, stash=None):
    """``out[token] = sum_k w[j] * (swiglu(gate_up[j]) @ down[expert(j)])`` over the token's routed rows ``j`` (sorted by
    expert, ``offs`` their int32 group ends, ``inv_map`` each token's rows): the forward of the SwiGLU, grouped GEMM
    and weighted unpermute it replaces, bit for bit. Holds only ``gate_up`` for the backward, which takes the routing
    weights' gradient ``<grad_out @ down.T, activation>`` from the transposed GEMM it runs anyway. ``down`` frozen.
    ``stash``: a checkpointed call's slot; the recompute takes the first pass's output and runs none of the three."""
    from halo.kernels.inkling2_expert_gemm import small_ends  # noqa: PLC0415

    return _FrozenMoETail.apply(
        gate_up, down, offs, weights, sorted_token_idx, inv_map, float(gate_cap), float(up_cap), stash,
        small_ends(offs),
    )


# ----------------------------------------------------------------------------------------------------------------------
# Router logits: fp32 linear with a backward over the selected experts only
# ----------------------------------------------------------------------------------------------------------------------


@triton.jit
def _router_bwd_kernel(
    dl_ptr, idx_ptr, w_ptr, out_ptr, add_ptr, H, E: tl.constexpr, K: tl.constexpr, BT: tl.constexpr, BH: tl.constexpr,
    PADD: tl.constexpr,
):
    """``out[t] = sum_k dl[t, idx[t, k]] * w[idx[t, k]]`` in fp32, the token's ``K`` (distinct) experts taken in
    ascending order, rounded to ``out``'s dtype: the rows of ``dl @ w`` for a ``dl`` that is zero outside its listed
    columns, bit for bit as the fp32 GEMM adds them (it meets the non-zero terms in that order; the zero ones leave
    its sums as they are). Tokens a multiple of BT. ``PADD``: plus ``add`` (the same tensor's other gradient, in
    ``out``'s dtype), as autograd adds the two rounded gradients."""
    t = (tl.program_id(0) * BT + tl.arange(0, BT)).to(tl.int64)
    lanes = tl.program_id(1) * BH + tl.arange(0, BH)
    listed = tl.load(idx_ptr + t[:, None] * K + tl.arange(0, K)[None, :])
    # Each listed expert's rank among the token's: how many of the others are below it.
    rank = tl.sum((listed[:, None, :] < listed[:, :, None]).to(tl.int32), axis=2)
    acc = tl.zeros([BT, BH], tl.float32)
    for k in tl.static_range(K):
        e = tl.sum(tl.where(rank == k, listed, 0), axis=1)
        dl = tl.load(dl_ptr + t * E + e)
        w = tl.load(w_ptr + e[:, None] * H + lanes[None, :])
        acc += dl[:, None] * w
    out = acc.to(out_ptr.dtype.element_ty)
    if PADD:
        other = tl.load(add_ptr + t[:, None] * H + lanes[None, :])
        out = (out.to(tl.float32) + other.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + t[:, None] * H + lanes[None, :], out)


@triton.jit
def _top_k_kernel(x_ptr, idx_ptr, rows_total, E: tl.constexpr, K: tl.constexpr, BT: tl.constexpr):
    """Each row's ``K`` largest of ``E`` values as ``torch.topk(x, K, sorted=False)`` lists their indices: the ones
    above the K-th largest value in index order, then the ones equal to it in index order."""
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    ok = rows < rows_total
    lanes = tl.arange(0, E)
    r64 = rows.to(tl.int64)
    x = tl.load(x_ptr + r64[:, None] * E + lanes[None, :], mask=ok[:, None], other=0.0)
    # The K-th largest value with multiplicity: the distinct values from the top, until K elements are covered.
    below = tl.full([BT], float("inf"), tl.float32)
    kth = tl.full([BT], float("-inf"), tl.float32)
    left = tl.full([BT], K, tl.int32)
    for i in tl.static_range(K):
        value = tl.max(tl.where(x < below[:, None], x, float("-inf")), axis=1)
        count = tl.sum((x == value[:, None]).to(tl.int32), axis=1)
        open_ = left > 0
        kth = tl.where(open_, value, kth)
        left = left - tl.where(open_, count, 0)
        below = value
    above = x > kth[:, None]
    equal = x == kth[:, None]
    n_above = tl.sum(above.to(tl.int32), axis=1)
    slot = tl.where(
        above, tl.cumsum(above.to(tl.int32), axis=1) - 1, n_above[:, None] + tl.cumsum(equal.to(tl.int32), axis=1) - 1
    )
    chosen = (above | (equal & (slot < K))) & ok[:, None]
    picked = lanes[None, :].to(tl.int64) + tl.zeros([BT, E], tl.int64)
    tl.store(idx_ptr + r64[:, None] * K + slot, picked, mask=chosen)


def top_k_indices(x: torch.Tensor, k: int) -> torch.Tensor:
    """``torch.topk(x, k, dim=-1, sorted=False)[1]`` for a contiguous fp32 ``[rows, E]`` (E a power of two up to
    1024) with no NaN: the same indices in the same order (sbx/topkb.py), in one small kernel."""
    rows, experts = x.shape
    out = torch.empty((rows, k), device=x.device, dtype=torch.int64)
    if rows:
        _top_k_kernel[(triton.cdiv(rows, TOP_K_ROWS),)](x, out, rows, E=experts, K=k, BT=TOP_K_ROWS, num_warps=4)
    return out


TOP_K_ROWS = 16


@triton.jit
def _widen_kernel(x_ptr, out_ptr, total, BLOCK: tl.constexpr):
    """``out = x.float()`` over ``total`` contiguous elements."""
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    tl.store(out_ptr + idx, tl.load(x_ptr + idx, mask=mask, other=0.0).to(tl.float32), mask=mask)


_WIDEN_BLOCK = 1024
_WIDEN_MIN_ELEMENTS = 4096 * 2304


# Tokens a program, lanes a program, num_warps. Against the fp32 GEMM and the cast after it (sbx/routerb.py): 0.253 +
# 0.055 -> 0.099 ms at 16,384 tokens, 0.072 + 0.015 -> 0.028 at 4,096, 0.022 + 0.008 -> 0.014 at 1,024; the same
# bits at each.
ROUTER_BWD_CONFIG = (16, 256, 4)


@triton.jit
def _router_fwd_kernel(X, W, Y, M, K: tl.constexpr, N: tl.constexpr, PARTS: tl.constexpr, BM: tl.constexpr,
                       BN: tl.constexpr, BK: tl.constexpr):
    """``Y[M, N]`` fp32 = ``X[M, K]`` (bf16) times the sum of ``PARTS`` bf16 weights ``[N, K]`` transposed, on the
    tensor cores with fp32 accumulation: each product of a bf16 input and a bf16 part is exact in fp32. (agent-1's
    kernel, j000260.)"""
    rows = (tl.program_id(0) * BM + tl.arange(0, BM)).to(tl.int64)
    ok = rows < M
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros([BM, BN], tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * K + k[None, :], mask=ok[:, None], other=0.0)
        for p in tl.static_range(PARTS):
            w = tl.load(W + p * N * K + cols[None, :] * K + k[:, None])
            acc = tl.dot(x, w, acc)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, mask=ok[:, None])


# Tokens per step above which the router logits run on the tensor cores (agent-1, j000260: [16384, 2304] x [128]:
# the fp32 GEMM and the input's fp32 copy 0.305 ms, this 0.040; logits within ~7e-6 of the largest). At and below
# it, the fp32 GEMM: 4096x1's five-step trajectory is as chaotic as 1024x1's, and with these logits its mean loss
# left the band (0.9113 against the base's 0.9056).
ROUTER_FAST_MIN_TOKENS = 4096
# The fp32 weight as a sum of this many bf16 parts (the residual after two: 2^-17 of each weight).
ROUTER_PARTS = 2
_ROUTER_PARTS_CACHE: dict = {}


def _router_parts(weight: torch.Tensor) -> torch.Tensor:
    """``[ROUTER_PARTS, N, K]`` bf16 parts summing to ``weight`` (frozen), cached by identity and version."""
    hit = _ROUTER_PARTS_CACHE.get(id(weight))
    if hit is not None and hit[0] is weight and hit[1] == weight._version:
        return hit[2]
    with torch.no_grad():
        parts, rest = [], weight.detach().float()
        for _ in range(ROUTER_PARTS):
            part = rest.to(torch.bfloat16)
            parts.append(part)
            rest = rest - part.float()
        stacked = torch.stack(parts).contiguous()
    if len(_ROUTER_PARTS_CACHE) >= 256:
        _ROUTER_PARTS_CACHE.clear()
    _ROUTER_PARTS_CACHE[id(weight)] = (weight, weight._version, stacked)
    return stacked


_FP32_WEIGHTS: dict = {}


def _fp32_weight(weight: torch.Tensor) -> torch.Tensor:
    """``weight.float()`` of a frozen weight, converted once per tensor (cached by identity and version) instead of in
    every call's forward and backward: the same values, so the same products (two [E, H] copies a decoder call:
    0.4 ms a step at 1024x1, where a launch costs 4 us whatever it moves)."""
    if weight.dtype == torch.float32:
        return weight
    # By storage address: an entry holds the tensor it was made from, so the address stays that tensor's.
    key = (weight.data_ptr(), tuple(weight.shape), weight.dtype)
    hit = _FP32_WEIGHTS.get(key)
    if hit is not None and hit[1] == weight._version:
        return hit[2]
    if len(_FP32_WEIGHTS) >= 256:
        _FP32_WEIGHTS.clear()
    wide = weight.detach().float().contiguous()
    _FP32_WEIGHTS[key] = (weight, weight._version, wide)
    return wide


def fp32_weights() -> list:
    """The cached fp32 copies: a CUDA graph captured over them reads their addresses on every replay, so whoever
    keeps the graph keeps this list with it."""
    return [entry[2] for entry in _FP32_WEIGHTS.values()]


def _router_fast_covers(x: torch.Tensor, weight: torch.Tensor) -> bool:
    from halo.env import inkling2_fast_router_enabled  # noqa: PLC0415

    return (
        inkling2_fast_router_enabled()
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.is_cuda
        and x.shape[0] > ROUTER_FAST_MIN_TOKENS
        and weight.dim() == 2
        and weight.shape[0] % 64 == 0
        and weight.shape[1] % 64 == 0
        and weight.shape[1] == x.shape[1]
    )


def router_fast(x: torch.Tensor, weight: torch.Tensor, large: bool | None = None) -> torch.Tensor:
    """See _router_fwd_kernel; ``large`` (default: above 8,192 rows) picks the tile."""
    parts = _router_parts(weight)
    x = x.contiguous()
    rows, width = x.shape
    experts = weight.shape[0]
    if large is None:
        large = rows > 8192
    bm, warps, stages = (128, 8, 3) if large else (64, 4, 4)
    bn = 128 if experts % 128 == 0 else 64
    y = torch.empty((rows, experts), device=x.device, dtype=torch.float32)
    _router_fwd_kernel[(triton.cdiv(rows, bm), experts // bn)](
        x, parts, y, rows, K=width, N=experts, PARTS=parts.shape[0], BM=bm, BN=bn, BK=64, num_warps=warps,
        num_stages=stages,
    )
    return y


class _RouterLogits(torch.autograd.Function):
    """``F.linear(x.float(), weight.float())`` (``weight`` ``[E, H]`` frozen). The caller sets ``indices`` (int64
    ``[tokens, k]``) on the node when the logits' gradient can only be non-zero at those experts (a top-k router
    whose weights are gathered from them): the backward then adds each token's ``k`` weight rows instead of running
    the dense fp32 GEMM (40 TFLOP/s on a ``[tokens, E] x [E, H]`` product) and casting its output."""

    @staticmethod
    def forward(ctx, x, weight, fast):
        ctx.save_for_backward(weight)
        ctx.indices = None
        ctx.link = None
        ctx.meta = (x.dtype, x.shape)
        # The fp32 weight both passes multiply by (None for a weight that may change under the node).
        wide_weight = ctx.wide_weight = None if weight.requires_grad else _fp32_weight(weight)
        if fast and _router_fast_covers(x, weight):
            return router_fast(x, weight)
        if x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and x.numel() >= _WIDEN_MIN_ELEMENTS:
            # ``x.float()`` in one vectorized pass: 0.109 -> 0.058 ms on [16384, 2304], 0.030 -> 0.016 on [4096,
            # 2304] (sbx/castb.py; at 1,024 rows torch's is the faster).
            wide = torch.empty(x.shape, device=x.device, dtype=torch.float32)
            total = x.numel()
            _widen_kernel[(triton.cdiv(total, _WIDEN_BLOCK),)](x, wide, total, BLOCK=_WIDEN_BLOCK, num_warps=4)
        else:
            wide = x.float()
        with torch.amp.autocast("cuda", enabled=False):
            return torch.nn.functional.linear(wide, weight.float() if wide_weight is None else wide_weight)

    @staticmethod
    def backward(ctx, d_logits):
        (weight,) = ctx.saved_tensors
        if ctx.wide_weight is not None:
            weight = ctx.wide_weight
        dtype, shape = ctx.meta
        indices, ctx.indices = ctx.indices, None
        # ``link`` (moe_permute.SharedGradient, set by the caller): ``x``'s other gradient, if its node ran first.
        link = ctx.link
        other = link.take() if link is not None else None
        if other is not None and (other.dtype != dtype or other.shape != shape or not other.is_contiguous()):
            other = other.to(dtype).reshape(shape).contiguous()
        weight = weight.float()
        tokens, experts = d_logits.shape
        hidden = weight.shape[1]
        bt, bh, warps = ROUTER_BWD_CONFIG
        if (
            indices is None
            or indices.dtype != torch.int64
            or indices.shape[0] != tokens
            or tokens % bt
            or hidden % bh
            or d_logits.dtype != torch.float32
            or not weight.is_contiguous()
        ):
            # As autograd runs it: the fp32 product, then the cast of ``x.float()``'s backward.
            out = d_logits.mm(weight).to(dtype).view(shape)
            if other is not None:
                out = out.add_(other)
        else:
            out = torch.empty((tokens, hidden), device=d_logits.device, dtype=dtype)
            _router_bwd_kernel[(tokens // bt, hidden // bh)](
                d_logits.contiguous(), indices.contiguous(), weight, out, other if other is not None else out, hidden,
                E=experts, K=indices.shape[1], BT=bt, BH=bh, PADD=other is not None, num_warps=warps,
            )
            out = out.view(shape)
        if link is not None and other is None:
            # This node ran first: the other adds this gradient to its own.
            link.leave(out)
            return None, None, None
        return out, None, None


def router_logits(x: torch.Tensor, weight: torch.Tensor, fast: bool = False) -> torch.Tensor:
    """``F.linear(x.float(), weight.float())`` for ``x`` ``[tokens, H]``; see :class:`_RouterLogits`. ``fast``: the
    tensor-core logits where they apply (:func:`router_fast`; the caller decides by the step's shape)."""
    return _RouterLogits.apply(x, weight, bool(fast))


# ----------------------------------------------------------------------------------------------------------------------
# Block / message attention residual
# ----------------------------------------------------------------------------------------------------------------------


# (out_st and out_sk stay specialized: the stores vectorize only with their divisibility by 16 known.)
@triton.jit(do_not_specialize=["n_blocks"])
def _br_fwd_kernel(
    blk_ptr,
    stride_bt,
    stride_bn,
    n_blocks,
    ext_ptr,
    stride_et,
    par_ptr,
    stride_pt,
    q_ptr,
    out_ptr,
    out_st,
    out_sk,
    H,
    eps,
    scale,
    MAXB: tl.constexpr,
    HAS_EXT: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    rb = tl.arange(0, MAXB)
    kk = tl.arange(0, KP)
    hh = tl.arange(0, BLOCK_H)
    bm = rb < n_blocks
    km = kk < K
    blk_row = blk_ptr + t * stride_bt + rb[:, None] * stride_bn
    par_row = par_ptr + t * stride_pt
    ext_row = ext_ptr + t * stride_et
    ss_b = tl.zeros([MAXB], tl.float32)
    dq_b = tl.zeros([MAXB, KP], tl.float32)
    ss_p = tl.zeros([1], tl.float32)
    dq_p = tl.zeros([KP], tl.float32)
    ss_e = tl.zeros([1], tl.float32)
    dq_e = tl.zeros([KP], tl.float32)
    for h0 in range(0, H, BLOCK_H):
        h = h0 + hh
        hm = h < H
        q = tl.load(q_ptr + kk[:, None] * H + h[None, :], mask=km[:, None] & hm[None, :], other=0.0).to(tl.float32)
        xb = tl.load(blk_row + h[None, :], mask=bm[:, None] & hm[None, :], other=0.0).to(tl.float32)
        ss_b += tl.sum(xb * xb, axis=1)
        dq_b += tl.sum(xb[:, None, :] * q[None, :, :], axis=2)
        xp = tl.load(par_row + h, mask=hm, other=0.0).to(tl.float32)
        ss_p += tl.sum(xp * xp, axis=0)
        dq_p += tl.sum(xp[None, :] * q, axis=1)
        if HAS_EXT:
            xe = tl.load(ext_row + h, mask=hm, other=0.0).to(tl.float32)
            ss_e += tl.sum(xe * xe, axis=0)
            dq_e += tl.sum(xe[None, :] * q, axis=1)
    r_b = tl.rsqrt(ss_b / H + eps)
    r_p = tl.rsqrt(ss_p / H + eps)
    lg_b = tl.where(bm[:, None], dq_b * (r_b * scale)[:, None], float("-inf"))
    lg_p = dq_p * (r_p * scale)
    mx = tl.maximum(tl.max(lg_b, axis=0), lg_p)
    if HAS_EXT:
        r_e = tl.rsqrt(ss_e / H + eps)
        lg_e = dq_e * (r_e * scale)
        mx = tl.maximum(mx, lg_e)
    e_b = tl.exp(lg_b - mx[None, :])
    e_p = tl.exp(lg_p - mx)
    den = tl.sum(e_b, axis=0) + e_p
    if HAS_EXT:
        e_e = tl.exp(lg_e - mx)
        den += e_e
        c_e = e_e / den * r_e
    c_b = e_b / den[None, :] * r_b[:, None]
    c_p = e_p / den * r_p
    # Token stride and row stride of the output: [tokens, K, H], or [K, tokens, H] (each row a tensor of its own).
    out_row = out_ptr + t * out_st
    for h0 in range(0, H, BLOCK_H):
        h = h0 + hh
        hm = h < H
        xb = tl.load(blk_row + h[None, :], mask=bm[:, None] & hm[None, :], other=0.0).to(tl.float32)
        xp = tl.load(par_row + h, mask=hm, other=0.0).to(tl.float32)
        o = tl.sum(c_b[:, :, None] * xb[:, None, :], axis=0) + c_p[:, None] * xp[None, :]
        if HAS_EXT:
            xe = tl.load(ext_row + h, mask=hm, other=0.0).to(tl.float32)
            o += c_e[:, None] * xe[None, :]
        tl.store(out_row + kk[:, None].to(tl.int64) * out_sk + h[None, :], o, mask=km[:, None] & hm[None, :])


@triton.jit
def _br_dout(
    dout_ptr, d1_ptr, d2_ptr, d3_ptr, t, kk, h, hm, m2, H, K: tl.constexpr, SPLIT_D: tl.constexpr
):
    """The output gradient's ``[K, BLOCK_H]`` tile of token ``t``: from one ``[tokens, K, H]`` tensor, or
    (``SPLIT_D``) from one ``[tokens, H]`` tensor per row (at most four), selected row by row."""
    if SPLIT_D:
        d = tl.where(kk[:, None] == 0, tl.load(dout_ptr + t * H + h, mask=hm, other=0.0).to(tl.float32)[None, :], 0.0)
        if K > 1:
            d = tl.where(kk[:, None] == 1, tl.load(d1_ptr + t * H + h, mask=hm, other=0.0).to(tl.float32)[None, :], d)
        if K > 2:
            d = tl.where(kk[:, None] == 2, tl.load(d2_ptr + t * H + h, mask=hm, other=0.0).to(tl.float32)[None, :], d)
        if K > 3:
            d = tl.where(kk[:, None] == 3, tl.load(d3_ptr + t * H + h, mask=hm, other=0.0).to(tl.float32)[None, :], d)
    else:
        d = tl.load(dout_ptr + t * (K * H) + kk[:, None] * H + h[None, :], mask=m2, other=0.0).to(tl.float32)
    return d


@triton.jit(do_not_specialize=["n_blocks"])
def _br_bwd_kernel(
    blk_ptr,
    stride_bt,
    stride_bn,
    n_blocks,
    ext_ptr,
    stride_et,
    par_ptr,
    stride_pt,
    q_ptr,
    dout_ptr,
    d1_ptr,
    d2_ptr,
    d3_ptr,
    padd_ptr,
    dblk_ptr,
    dext_ptr,
    dpar_ptr,
    H,
    eps,
    scale,
    MAXB: tl.constexpr,
    HAS_EXT: tl.constexpr,
    K: tl.constexpr,
    KP: tl.constexpr,
    BLOCK_H: tl.constexpr,
    SPLIT_D: tl.constexpr = False,
    PADD: tl.constexpr = False,
    BACC: tl.constexpr = False,
):
    t = tl.program_id(0).to(tl.int64)
    rb = tl.arange(0, MAXB)
    kk = tl.arange(0, KP)
    hh = tl.arange(0, BLOCK_H)
    bm = rb < n_blocks
    km = kk < K
    blk_row = blk_ptr + t * stride_bt + rb[:, None] * stride_bn
    par_row = par_ptr + t * stride_pt
    ext_row = ext_ptr + t * stride_et
    ss_b = tl.zeros([MAXB], tl.float32)
    dq_b = tl.zeros([MAXB, KP], tl.float32)
    dw_b = tl.zeros([MAXB, KP], tl.float32)
    ss_p = tl.zeros([1], tl.float32)
    dq_p = tl.zeros([KP], tl.float32)
    dw_p = tl.zeros([KP], tl.float32)
    ss_e = tl.zeros([1], tl.float32)
    dq_e = tl.zeros([KP], tl.float32)
    dw_e = tl.zeros([KP], tl.float32)
    for h0 in range(0, H, BLOCK_H):
        h = h0 + hh
        hm = h < H
        m2 = km[:, None] & hm[None, :]
        q = tl.load(q_ptr + kk[:, None] * H + h[None, :], mask=m2, other=0.0).to(tl.float32)
        d = _br_dout(dout_ptr, d1_ptr, d2_ptr, d3_ptr, t, kk, h, hm, m2, H, K, SPLIT_D)
        xb = tl.load(blk_row + h[None, :], mask=bm[:, None] & hm[None, :], other=0.0).to(tl.float32)
        ss_b += tl.sum(xb * xb, axis=1)
        dq_b += tl.sum(xb[:, None, :] * q[None, :, :], axis=2)
        dw_b += tl.sum(xb[:, None, :] * d[None, :, :], axis=2)
        xp = tl.load(par_row + h, mask=hm, other=0.0).to(tl.float32)
        ss_p += tl.sum(xp * xp, axis=0)
        dq_p += tl.sum(xp[None, :] * q, axis=1)
        dw_p += tl.sum(xp[None, :] * d, axis=1)
        if HAS_EXT:
            xe = tl.load(ext_row + h, mask=hm, other=0.0).to(tl.float32)
            ss_e += tl.sum(xe * xe, axis=0)
            dq_e += tl.sum(xe[None, :] * q, axis=1)
            dw_e += tl.sum(xe[None, :] * d, axis=1)
    r_b = tl.rsqrt(ss_b / H + eps)
    r_p = tl.rsqrt(ss_p / H + eps)
    lg_b = tl.where(bm[:, None], dq_b * (r_b * scale)[:, None], float("-inf"))
    lg_p = dq_p * (r_p * scale)
    mx = tl.maximum(tl.max(lg_b, axis=0), lg_p)
    if HAS_EXT:
        r_e = tl.rsqrt(ss_e / H + eps)
        lg_e = dq_e * (r_e * scale)
        mx = tl.maximum(mx, lg_e)
    e_b = tl.exp(lg_b - mx[None, :])
    e_p = tl.exp(lg_p - mx)
    den = tl.sum(e_b, axis=0) + e_p
    if HAS_EXT:
        e_e = tl.exp(lg_e - mx)
        den += e_e
        w_e = e_e / den
        dW_e = dw_e * r_e
    w_b = e_b / den[None, :]
    w_p = e_p / den
    dW_b = dw_b * r_b[:, None]
    dW_p = dw_p * r_p
    tk = tl.sum(w_b * dW_b, axis=0) + w_p * dW_p
    if HAS_EXT:
        tk += w_e * dW_e
        dS_e = w_e * (dW_e - tk)
        m_e = tl.sum(w_e * dW_e + dS_e * lg_e, axis=0) / H
    dS_b = w_b * (dW_b - tk[None, :])
    dS_p = w_p * (dW_p - tk)
    lg_b_safe = tl.where(bm[:, None], lg_b, 0.0)
    m_b = tl.sum(w_b * dW_b + dS_b * lg_b_safe, axis=1) / H
    m_p = tl.sum(w_p * dW_p + dS_p * lg_p, axis=0) / H
    dblk_row = dblk_ptr + t * (n_blocks * H) + rb[:, None] * H
    for h0 in range(0, H, BLOCK_H):
        h = h0 + hh
        hm = h < H
        m2 = km[:, None] & hm[None, :]
        q = tl.load(q_ptr + kk[:, None] * H + h[None, :], mask=m2, other=0.0).to(tl.float32)
        d = _br_dout(dout_ptr, d1_ptr, d2_ptr, d3_ptr, t, kk, h, hm, m2, H, K, SPLIT_D)
        bmask = bm[:, None] & hm[None, :]
        xb = tl.load(blk_row + h[None, :], mask=bmask, other=0.0).to(tl.float32)
        dy_b = tl.sum(w_b[:, :, None] * d[None, :, :], axis=1) + scale * tl.sum(dS_b[:, :, None] * q[None, :, :], axis=1)
        dx_b = r_b[:, None] * dy_b - xb * (r_b * r_b * m_b)[:, None]
        if BACC:
            # Onto the block states' gradient so far (their earlier readers'), as autograd's in-place sum adds it.
            previous = tl.load(dblk_row + h[None, :], mask=bmask, other=0.0).to(tl.float32)
            dx_b = dx_b.to(dblk_ptr.dtype.element_ty).to(tl.float32) + previous
        tl.store(dblk_row + h[None, :], dx_b.to(dblk_ptr.dtype.element_ty), mask=bmask)
        xp = tl.load(par_row + h, mask=hm, other=0.0).to(tl.float32)
        dy_p = tl.sum(w_p[:, None] * d, axis=0) + scale * tl.sum(dS_p[:, None] * q, axis=0)
        dx_p = r_p * dy_p - xp * (r_p * r_p * m_p)
        if PADD:
            # The partial state's other gradient (its second consumer's), as autograd would add the two.
            other = tl.load(padd_ptr + t * H + h, mask=hm, other=0.0).to(tl.float32)
            dx_p = dx_p.to(dpar_ptr.dtype.element_ty).to(tl.float32) + other
        tl.store(dpar_ptr + t * H + h, dx_p.to(dpar_ptr.dtype.element_ty), mask=hm)
        if HAS_EXT:
            xe = tl.load(ext_row + h, mask=hm, other=0.0).to(tl.float32)
            dy_e = tl.sum(w_e[:, None] * d, axis=0) + scale * tl.sum(dS_e[:, None] * q, axis=0)
            dx_e = r_e * dy_e - xe * (r_e * r_e * m_e)
            tl.store(dext_ptr + t * H + h, dx_e.to(dext_ptr.dtype.element_ty), mask=hm)


def _token_rows(x: torch.Tensor, tokens: int) -> tuple[torch.Tensor, int]:
    """``x`` (``[*lead, H]`` over ``tokens`` leading positions) and the stride between consecutive tokens, contiguous
    where the leading axes do not step uniformly."""
    if x.stride(-1) != 1:
        x = x.contiguous()
    lead = x.shape[:-1]
    if len(lead) == 0 or tokens <= 1:
        return x, x.shape[-1]
    stride = x.stride(len(lead) - 1)
    expected = stride
    for dim in range(len(lead) - 1, -1, -1):
        if lead[dim] != 1 and x.stride(dim) != expected:
            return _token_rows(x.contiguous(), tokens)
        expected *= lead[dim]
    return x, stride


def _block_rows(blocks: torch.Tensor, tokens: int) -> tuple[torch.Tensor, int, int]:
    """``blocks`` ``[*lead, n, H]``: the tensor, its token stride and its block stride."""
    if blocks.stride(-1) != 1:
        blocks = blocks.contiguous()
    lead = blocks.shape[:-2]
    if tokens <= 1 or len(lead) == 0:
        return blocks, blocks.stride(-2) * max(blocks.shape[-2], 1), blocks.stride(-2)
    stride = blocks.stride(len(lead) - 1)
    expected = stride
    for dim in range(len(lead) - 1, -1, -1):
        if lead[dim] != 1 and blocks.stride(dim) != expected:
            return _block_rows(blocks.contiguous(), tokens)
        expected *= lead[dim]
    return blocks, stride, blocks.stride(-2)


# (BLOCK_H, num_warps) of the block-residual kernels, measured at 16k tokens on H200: the forward at any query count,
# the backward with one query and with several (whose [blocks, queries, BLOCK_H] products need the smaller tile).
BR_FWD_CONFIG = (256, 1)
BR_BWD_CONFIG = (512, 1)
BR_BWD_MULTI_CONFIG = (256, 1)
# For a ``relaxed`` read (a step that need not keep the reduction order of the tiles above). 512-wide tiles are 3-10%
# faster per call in a microbench at 16,384 tokens (forward 0.276 -> 0.267 ms with one query, 0.329 -> 0.306 with
# four; several-query backward 0.811 -> 0.759), but in the trainer the step did not move (1.26 s) and the 16384x1
# mean loss of steps 2-5 rose 0.29% (0.8947 -> 0.8973, band +-0.5%): left at the exact tiles.
BR_FWD_CONFIG_LARGE = BR_FWD_CONFIG
BR_BWD_MULTI_CONFIG_LARGE = BR_BWD_MULTI_CONFIG


def _pow2(n: int, floor: int = 2) -> int:
    return max(floor, triton.next_power_of_2(max(n, 1)))


class _BlockResidual(torch.autograd.Function):
    """``link`` (a list): the node that also reads ``partial`` leaves its gradient there instead of returning it, and
    this backward adds it in the kernel (where autograd would cast it and add the two in passes of their own).
    ``split``: the ``K`` rows as ``K`` tensors ``[*lead, H]`` (one ``[K, *lead, H]`` buffer), whose gradients the
    backward reads as they come, where ``unbind`` would stack them into one ``[*lead, K, H]`` gradient first."""

    @staticmethod
    def forward(ctx, blocks, extra, partial, query, eps, link, split, sink, relaxed, partial_sink):
        ctx.sink = sink
        ctx.partial_sink = partial_sink
        ctx.relaxed = relaxed
        H = partial.shape[-1]
        lead = partial.shape[:-1]
        tokens = partial.numel() // H
        n = blocks.shape[-2]
        k = query.shape[0]
        par, stride_p = _token_rows(partial, tokens)
        if extra is not None:
            ext, stride_e = _token_rows(extra, tokens)
        else:
            ext, stride_e = par, 0
        if n:
            blk, stride_bt, stride_bn = _block_rows(blocks, tokens)
        else:
            # Never read; at the blocks' dtype, so the kernel compiles one variant for both.
            blk, stride_bt, stride_bn = (ext if extra is not None and ext.dtype == blocks.dtype else blocks), 0, 0
        q = query.contiguous()
        split = bool(split) and 1 < k <= 4 and tokens > 0
        shape = (k, *lead, H) if split else (*lead, k, H)
        out = torch.empty(shape, device=partial.device, dtype=torch.float32)
        block_h, warps = BR_FWD_CONFIG_LARGE if relaxed else BR_FWD_CONFIG
        done = False
        # Each token's rows read once (another reduction order; see inkling2_br_cuda): the relaxed steps.
        ctx.cuda = (
            relaxed and tokens > _br_cuda.MIN_TOKENS and partial.dim() >= 2 and lead[-1] >= _br_cuda.MIN_LENGTH
        )
        if ctx.cuda:
            done = _br_cuda.forward(
                blk, stride_bt, stride_bn, n, ext, stride_e, extra is not None, par, stride_p, q, out,
                H if split else k * H, tokens * H if split else H, tokens, H, eps,
            )
        if tokens and not done:
            _br_fwd_kernel[(tokens,)](
                blk,
                stride_bt,
                stride_bn,
                n,
                ext,
                stride_e,
                par,
                stride_p,
                q,
                out,
                H if split else k * H,
                tokens * H if split else H,
                H,
                eps,
                H**-0.5,
                MAXB=_pow2(n),
                HAS_EXT=extra is not None,
                K=k,
                KP=_pow2(k),
                BLOCK_H=block_h,
                num_warps=warps,
            )
        ctx.save_for_backward(blk, ext, par, q)
        ctx.meta = (n, k, H, tokens, eps, stride_bt, stride_bn, stride_e, stride_p, extra is not None)
        ctx.shapes = (blocks.shape, blocks.dtype, None if extra is None else (extra.shape, extra.dtype), partial.shape)
        ctx.link, ctx.split = link, split
        if split:
            # Tensors of their own on the one buffer (not views of it: nothing ties a row's gradient to the others').
            storage, row = out.untyped_storage(), tokens * H
            return tuple(
                torch.empty(0, device=out.device, dtype=out.dtype).set_(storage, index * row, (*lead, H))
                for index in range(k)
            )
        return out

    @staticmethod
    def backward(ctx, *douts):
        blk, ext, par, q = ctx.saved_tensors
        n, k, H, tokens, eps, stride_bt, stride_bn, stride_e, stride_p, has_ext = ctx.meta
        blocks_shape, blocks_dtype, extra_meta, partial_shape = ctx.shapes
        douts = [dout.contiguous() for dout in douts]
        douts += [douts[0]] * (4 - len(douts))
        device = douts[0].device
        sink, ctx.sink = ctx.sink if n else None, None
        accumulate = sink is not None and sink.buffer is not None
        if accumulate:
            dblk = sink.buffer
        else:
            dblk = torch.empty((*blocks_shape[:-2], n, H), device=device, dtype=blocks_dtype) if n else None
        dpar = torch.empty(partial_shape, device=device, dtype=par.dtype)
        dext = torch.empty(extra_meta[0], device=device, dtype=extra_meta[1]) if has_ext else None
        if k == 1:
            block_h, warps = BR_BWD_CONFIG
        else:
            block_h, warps = BR_BWD_MULTI_CONFIG_LARGE if ctx.relaxed else BR_BWD_MULTI_CONFIG
        link, ctx.link = ctx.link, None
        padd = link.pop() if link else None
        # ``partial``'s gradient from the residuals of the same partial state that ran before this one (RowSink).
        partial_sink = ctx.partial_sink if padd is None and tokens else None
        if partial_sink is not None:
            padd = partial_sink.take()
            if padd is not None and (padd.shape != dpar.shape or padd.dtype != dpar.dtype):
                padd = padd.to(dpar.dtype).reshape(dpar.shape)
        done = False
        if ctx.cuda:
            # Each token's rows and output gradients read once (another reduction order; see inkling2_br_cuda).
            done = _br_cuda.backward(
                blk, stride_bt, stride_bn, n, ext, stride_e, has_ext, par, stride_p, q, douts[:4], ctx.split, padd,
                dblk, accumulate, dext, dpar, tokens, H, eps,
            )
        if tokens and not done:
            _br_bwd_kernel[(tokens,)](
                blk,
                stride_bt,
                stride_bn,
                n,
                ext,
                stride_e,
                par,
                stride_p,
                q,
                *douts[:4],
                padd if padd is not None else dpar,
                dblk if dblk is not None else (dext if dext is not None else dpar),
                dext if dext is not None else dpar,
                dpar,
                H,
                eps,
                H**-0.5,
                MAXB=_pow2(n),
                HAS_EXT=has_ext,
                K=k,
                KP=_pow2(k),
                BLOCK_H=block_h,
                SPLIT_D=ctx.split,
                PADD=padd is not None,
                BACC=accumulate,
                num_warps=warps,
            )
        if dblk is None:
            dblk = torch.zeros(blocks_shape, device=device, dtype=blocks_dtype)
        if sink is not None:
            # The block states' gradient goes on with their last reader to run; the others return none.
            sink.buffer, sink.uses = dblk, sink.uses - 1
            if sink.uses > 0:
                dblk = None
            else:
                sink.buffer = None
        if partial_sink is not None and partial_sink.leave(dpar):
            dpar = None
        return dblk, dext, dpar, None, None, None, None, None, None, None


class GradSink:
    """The gradient of a tensor several :func:`block_residual` nodes read as their block states, summed by their
    backward kernels as they run instead of by autograd (a pass per reader over ``[tokens, n, H]``): ``uses`` counts
    the nodes still to run, ``buffer`` the sum so far. Its other readers' gradients reach autograd as they did, so
    the order of the whole sum is not the plain one."""

    def __init__(self):
        self.uses = 0
        self.buffer = None

    def register(self) -> "GradSink":
        self.uses += 1
        return self


def block_residual(
    blocks: torch.Tensor,
    extra: torch.Tensor | None,
    partial: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-6,
    link: list | None = None,
    split: bool = False,
    sink: "GradSink | None" = None,
    relaxed: bool = False,
    partial_sink: "RowSink | None" = None,
):
    """``[*lead, K, H]`` fp32: each of ``query``'s ``K`` rows attends, softmax over the stack, to the unweighted-RMS-
    normalized fp32 stack ``[blocks..., extra, partial]`` (``blocks`` ``[*lead, n, H]``, ``extra`` and ``partial``
    ``[*lead, H]``), with logits scaled by ``H ** -0.5``. ``query`` is frozen. ``split`` (for 2 to 4 queries): a tuple
    of the ``K`` rows ``[*lead, H]`` instead. ``link``: see :class:`_BlockResidual`. ``sink``: ``blocks``'
    :class:`GradSink`, registered for this node. ``relaxed``: the faster tiles (another reduction order).
    ``partial_sink``: a :class:`RowSink` shared by the residuals that read this ``partial``."""
    query = query.reshape(-1, partial.shape[-1])
    return _BlockResidual.apply(
        blocks, extra, partial, query, float(eps), link, split, sink, bool(relaxed),
        partial_sink.register() if partial_sink is not None else None,
    )


class _BlockResidualNorm(torch.autograd.Function):
    """A one-query :func:`block_residual` read followed by :func:`rms_norm_cast`, as one node on the CUDA kernels of
    ``inkling2_br_cuda``: the read's fp32 row and its gradient stay in shared memory (the two nodes write the row,
    read it back, and write and read its gradient), and nothing but the read's inputs is held. ``link`` / ``sink`` /
    ``partial_sink``: the read's (see :class:`_BlockResidual`). Where the library does not take a call, the two
    nodes' Triton kernels run in its place."""

    @staticmethod
    def forward(ctx, blocks, extra, partial, query, eps, link, sink, partial_sink, weight, norm_eps, out_dtype):
        ctx.sink = sink
        ctx.partial_sink = partial_sink
        H = partial.shape[-1]
        lead = partial.shape[:-1]
        tokens = partial.numel() // H
        n = blocks.shape[-2]
        par, stride_p = _token_rows(partial, tokens)
        if extra is not None:
            ext, stride_e = _token_rows(extra, tokens)
        else:
            ext, stride_e = par, 0
        if n:
            blk, stride_bt, stride_bn = _block_rows(blocks, tokens)
        else:
            blk, stride_bt, stride_bn = (ext if extra is not None and ext.dtype == blocks.dtype else blocks), 0, 0
        q = query.contiguous()
        wide = ctx.wide = _fp32_weight(weight)
        out = torch.empty((*lead, H), device=partial.device, dtype=out_dtype)
        done = tokens > 0 and _br_cuda.norm_forward(
            blk, stride_bt, stride_bn, n, ext, stride_e, extra is not None, par, stride_p, q, wide, out, tokens, H, eps,
            norm_eps,
        )
        if tokens and not done:
            row = torch.empty((tokens, 1, H), device=partial.device, dtype=torch.float32)
            _br_fwd_kernel[(tokens,)](
                blk, stride_bt, stride_bn, n, ext, stride_e, par, stride_p, q, row, H, H, H, eps, H**-0.5,
                MAXB=_pow2(n), HAS_EXT=extra is not None, K=1, KP=_pow2(1), BLOCK_H=BR_FWD_CONFIG[0],
                num_warps=BR_FWD_CONFIG[1],
            )
            _rms_cast_fwd_kernel[(tokens,)](
                row, H, weight, out, H, norm_eps, out, BLOCK_H=triton.next_power_of_2(H), STORE_R=False, num_warps=4
            )
        ctx.save_for_backward(blk, ext, par, q, weight)
        ctx.meta = (n, H, tokens, eps, norm_eps, stride_bt, stride_bn, stride_e, stride_p, extra is not None)
        ctx.shapes = (blocks.shape, blocks.dtype, None if extra is None else (extra.shape, extra.dtype), partial.shape)
        ctx.link = link
        return out

    @staticmethod
    def backward(ctx, dout):
        blk, ext, par, q, weight = ctx.saved_tensors
        n, H, tokens, eps, norm_eps, stride_bt, stride_bn, stride_e, stride_p, has_ext = ctx.meta
        blocks_shape, blocks_dtype, extra_meta, partial_shape = ctx.shapes
        dout = dout.contiguous()
        device = dout.device
        sink, ctx.sink = ctx.sink if n else None, None
        accumulate = sink is not None and sink.buffer is not None
        if accumulate:
            dblk = sink.buffer
        else:
            dblk = torch.empty((*blocks_shape[:-2], n, H), device=device, dtype=blocks_dtype) if n else None
        dpar = torch.empty(partial_shape, device=device, dtype=par.dtype)
        dext = torch.empty(extra_meta[0], device=device, dtype=extra_meta[1]) if has_ext else None
        link, ctx.link = ctx.link, None
        padd = link.pop() if link else None
        partial_sink = ctx.partial_sink if padd is None and tokens else None
        if partial_sink is not None:
            padd = partial_sink.take()
            if padd is not None and (padd.shape != dpar.shape or padd.dtype != dpar.dtype):
                padd = padd.to(dpar.dtype).reshape(dpar.shape)
        if padd is not None:
            padd = padd.contiguous()
        wide, ctx.wide = ctx.wide, None
        done = tokens > 0 and _br_cuda.norm_backward(
            blk, stride_bt, stride_bn, n, ext, stride_e, has_ext, par, stride_p, q, wide, dout, padd, dblk, accumulate,
            dext, dpar, tokens, H, eps, norm_eps,
        )
        if tokens and not done:
            # The row again, the norm's backward from it, the read's backward.
            row = torch.empty((tokens, 1, H), device=device, dtype=torch.float32)
            _br_fwd_kernel[(tokens,)](
                blk, stride_bt, stride_bn, n, ext, stride_e, par, stride_p, q, row, H, H, H, eps, H**-0.5,
                MAXB=_pow2(n), HAS_EXT=has_ext, K=1, KP=_pow2(1), BLOCK_H=BR_FWD_CONFIG[0], num_warps=BR_FWD_CONFIG[1],
            )
            d = torch.empty((tokens, 1, H), device=device, dtype=torch.float32)
            _rms_cast_bwd_kernel[(tokens,)](
                row, H, weight, dout, d, H, norm_eps, BLOCK_H=triton.next_power_of_2(H), num_warps=4
            )
            _br_bwd_kernel[(tokens,)](
                blk, stride_bt, stride_bn, n, ext, stride_e, par, stride_p, q, d, d, d, d,
                padd if padd is not None else dpar,
                dblk if dblk is not None else (dext if dext is not None else dpar),
                dext if dext is not None else dpar,
                dpar, H, eps, H**-0.5,
                MAXB=_pow2(n), HAS_EXT=has_ext, K=1, KP=_pow2(1), BLOCK_H=BR_BWD_CONFIG[0], SPLIT_D=False,
                PADD=padd is not None, BACC=accumulate, num_warps=BR_BWD_CONFIG[1],
            )
        if dblk is None:
            dblk = torch.zeros(blocks_shape, device=device, dtype=blocks_dtype)
        if sink is not None:
            sink.buffer, sink.uses = dblk, sink.uses - 1
            if sink.uses > 0:
                dblk = None
            else:
                sink.buffer = None
        if partial_sink is not None and partial_sink.leave(dpar):
            dpar = None
        return dblk, dext, dpar, None, None, None, None, None, None, None, None


def block_residual_norm_covers(blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, weight: torch.Tensor,
                               out_dtype: torch.dtype) -> bool:
    """Whether :func:`block_residual_norm` serves this read and norm: the steps and rows the CUDA residuals take, one
    query, a frozen ``[H]`` norm weight, a bf16 result."""
    H = partial.shape[-1]
    return (
        partial.is_cuda
        and partial.dim() >= 2
        and partial.numel() // H > _br_cuda.MIN_TOKENS
        and partial.shape[-2] >= _br_cuda.MIN_LENGTH
        and query.numel() == H
        and out_dtype == torch.bfloat16
        and weight.numel() == H
        and not weight.requires_grad
        and _br_cuda.norm_ready(blocks.shape[-2])
    )


def read_norm_serves(hidden: torch.Tensor) -> bool:
    """Whether steps of ``hidden``'s shape (``[B, S, H]``) run their one-query reads with a norm as one node."""
    return (
        hidden.dim() == 3
        and hidden.shape[0] * hidden.shape[1] > _br_cuda.MIN_TOKENS
        and hidden.shape[1] >= _br_cuda.MIN_LENGTH
        and _br_cuda.norm_ready(2)
    )


def block_residual_norm(
    blocks: torch.Tensor,
    extra: torch.Tensor | None,
    partial: torch.Tensor,
    query: torch.Tensor,
    weight: torch.Tensor,
    norm_eps: float,
    out_dtype: torch.dtype,
    eps: float = 1e-6,
    link: list | None = None,
    sink: "GradSink | None" = None,
    partial_sink: "RowSink | None" = None,
) -> torch.Tensor:
    """``rms_norm_cast(block_residual(blocks, extra, partial, query)[..., 0, :], weight, norm_eps, out_dtype)`` for one
    query, as one node (see :class:`_BlockResidualNorm`); for the cases :func:`block_residual_norm_covers` admits."""
    query = query.reshape(-1, partial.shape[-1])
    return _BlockResidualNorm.apply(
        blocks, extra, partial, query, float(eps), link, sink,
        partial_sink.register() if partial_sink is not None else None, weight, float(norm_eps), out_dtype,
    )


# ----------------------------------------------------------------------------------------------------------------------
# Frozen short convolution fused with the residual adds around it
# ----------------------------------------------------------------------------------------------------------------------


@triton.jit
def _conv_res_fwd_kernel(
    x_ptr,
    w_ptr,
    add_ptr,
    out_ptr,
    N,
    S,
    C,
    INV: tl.constexpr,
    K: tl.constexpr,
    MODE: tl.constexpr,
    HAS_ADD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    tm = t < N
    cm = c < C
    s = t % S
    t64 = t.to(tl.int64)
    acc = tl.zeros([BLOCK_T, BLOCK_C], tl.float32)
    for k in tl.static_range(K):
        shift = K - 1 - k
        valid = tm & (s >= shift)
        xv = tl.load(
            x_ptr + (t64 - shift)[:, None] * C + c[None, :], mask=valid[:, None] & cm[None, :], other=0.0
        ).to(tl.float32)
        wv = tl.load(w_ptr + c * K + k, mask=cm, other=0.0).to(tl.float32)
        acc += xv * wv[None, :]
    m2 = tm[:, None] & cm[None, :]
    offs = t64[:, None] * C + c[None, :]
    x0 = tl.load(x_ptr + offs, mask=m2, other=0.0).to(tl.float32)
    y = ((acc + x0) / INV).to(tl.bfloat16).to(tl.float32)
    if MODE == 0:
        if HAS_ADD:
            y = tl.load(add_ptr + offs, mask=m2, other=0.0).to(tl.float32) + y
        tl.store(out_ptr + offs, y, mask=m2)
    else:
        r = tl.load(add_ptr + offs, mask=m2, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs, (r + y).to(out_ptr.dtype.element_ty), mask=m2)


@triton.jit
def _conv_res_bwd_kernel(
    g_ptr,
    w_ptr,
    dx_ptr,
    gb_ptr,
    N,
    S,
    C,
    INV: tl.constexpr,
    K: tl.constexpr,
    ROUND_G: tl.constexpr,
    STORE_GB: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    tm = t < N
    cm = c < C
    s = t % S
    t64 = t.to(tl.int64)
    m2 = tm[:, None] & cm[None, :]
    offs = t64[:, None] * C + c[None, :]
    g0 = tl.load(g_ptr + offs, mask=m2, other=0.0)
    if ROUND_G:
        g0 = g0.to(tl.bfloat16)
    if STORE_GB:
        tl.store(gb_ptr + offs, g0.to(gb_ptr.dtype.element_ty), mask=m2)
    acc = g0.to(tl.float32) / INV
    for k in tl.static_range(K):
        shift = K - 1 - k
        valid = tm & (s + shift < S)
        gv = tl.load(g_ptr + (t64 + shift)[:, None] * C + c[None, :], mask=valid[:, None] & cm[None, :], other=0.0)
        if ROUND_G:
            gv = gv.to(tl.bfloat16)
        wv = tl.load(w_ptr + c * K + k, mask=cm, other=0.0).to(tl.float32)
        acc += (gv.to(tl.float32) / INV) * wv[None, :]
    tl.store(dx_ptr + offs, acc.to(dx_ptr.dtype.element_ty), mask=m2)


_CONV_BLOCK_T = 16
_CONV_BLOCK_C = 256


def _conv_grid(n: int, c: int) -> tuple[int, int]:
    return (triton.cdiv(n, _CONV_BLOCK_T), triton.cdiv(c, _CONV_BLOCK_C))


def _conv_backward(g: torch.Tensor, w: torch.Tensor, seq: int, round_g: bool, store_gb: bool, x_dtype):
    n, c = g.shape
    dx = torch.empty((n, c), device=g.device, dtype=x_dtype)
    gb = torch.empty((n, c), device=g.device, dtype=x_dtype) if store_gb else dx
    if n:
        _conv_res_bwd_kernel[_conv_grid(n, c)](
            g,
            w,
            dx,
            gb,
            n,
            seq,
            c,
            INV=math.sqrt(w.shape[-1] + 1),
            K=w.shape[-1],
            ROUND_G=round_g,
            STORE_GB=store_gb,
            BLOCK_T=_CONV_BLOCK_T,
            BLOCK_C=_CONV_BLOCK_C,
            num_warps=4,
        )
    return dx, gb


class _ConvResidualFp32(torch.autograd.Function):
    """``block_residual.float() + ShortConvolution(x).float()`` (or the latter alone), fp32."""

    @staticmethod
    def forward(ctx, x, weight, add, link):
        ctx.link = link
        b, seq, c = x.shape
        x2 = x.reshape(-1, c)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        add2 = None
        if add is not None:
            add2 = add.reshape(-1, c)
            if not add2.is_contiguous():
                add2 = add2.contiguous()
        out = torch.empty((b * seq, c), device=x.device, dtype=torch.float32)
        if out.numel():
            _conv_res_fwd_kernel[_conv_grid(b * seq, c)](
                x2,
                weight,
                add2 if add2 is not None else x2,
                out,
                b * seq,
                seq,
                c,
                INV=math.sqrt(weight.shape[-1] + 1),
                K=weight.shape[-1],
                MODE=0,
                HAS_ADD=add is not None,
                BLOCK_T=_CONV_BLOCK_T,
                BLOCK_C=_CONV_BLOCK_C,
                num_warps=4,
            )
        ctx.save_for_backward(weight)
        ctx.meta = (b, seq, c, x.dtype, add is not None, None if add is None else add.dtype)
        return out.view(b, seq, c)

    @staticmethod
    def backward(ctx, dout):
        (weight,) = ctx.saved_tensors
        b, seq, c, x_dtype, has_add, add_dtype = ctx.meta
        g = dout.reshape(-1, c)
        if not g.is_contiguous():
            g = g.contiguous()
        dx, gb = _conv_backward(g, weight, seq, True, has_add, x_dtype)
        link, ctx.link = ctx.link, None
        if link is not None and has_add and add_dtype == x_dtype:
            # As in _ConvResidualOut: the added state's other reader adds this gradient in its backward kernel.
            link.append(gb)
            return dx.view(b, seq, c), None, None, None
        dadd = gb.view(b, seq, c).to(add_dtype) if has_add else None
        return dx.view(b, seq, c), None, dadd, None


class _ConvResidualOut(torch.autograd.Function):
    """``(residual + ShortConvolution(x).float()).to(x.dtype)``."""

    @staticmethod
    def forward(ctx, x, weight, residual, link):
        ctx.link = link
        b, seq, c = x.shape
        x2 = x.reshape(-1, c)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        r2 = residual.reshape(-1, c)
        if not r2.is_contiguous():
            r2 = r2.contiguous()
        out = torch.empty((b * seq, c), device=x.device, dtype=x.dtype)
        if out.numel():
            _conv_res_fwd_kernel[_conv_grid(b * seq, c)](
                x2,
                weight,
                r2,
                out,
                b * seq,
                seq,
                c,
                INV=math.sqrt(weight.shape[-1] + 1),
                K=weight.shape[-1],
                MODE=1,
                HAS_ADD=True,
                BLOCK_T=_CONV_BLOCK_T,
                BLOCK_C=_CONV_BLOCK_C,
                num_warps=4,
            )
        ctx.save_for_backward(weight)
        ctx.meta = (b, seq, c, x.dtype, residual.dtype)
        return out.view(b, seq, c)

    @staticmethod
    def backward(ctx, dout):
        (weight,) = ctx.saved_tensors
        b, seq, c, x_dtype, r_dtype = ctx.meta
        g = dout.reshape(-1, c)
        if not g.is_contiguous():
            g = g.contiguous()
        dx, _ = _conv_backward(g, weight, seq, False, False, x_dtype)
        link, ctx.link = ctx.link, None
        if link is not None:
            # The residual's gradient is this node's own, uncast: left for the residual's other reader (the MLP
            # input's block residual, whose backward runs after this one) to add in its kernel.
            link.append(g)
            return dx.view(b, seq, c), None, None, None
        return dx.view(b, seq, c), None, g.view(b, seq, c).to(r_dtype), None


def conv_residual_fp32(
    x: torch.Tensor, weight: torch.Tensor, add: torch.Tensor | None, link: list | None = None
) -> torch.Tensor:
    """``x`` ``[B, S, C]``, ``weight`` ``[C, K]`` (frozen): fp32 ``add.float() + y.float()`` where ``y`` is the short
    convolution's output at ``x``'s dtype, ``((conv(x) + x) / sqrt(K + 1))``; ``y.float()`` alone without ``add``.
    ``link``: as :func:`conv_residual_out`'s, for ``add`` (the partial state of the attention input's residual)."""
    return _ConvResidualFp32.apply(x, weight, add, link)


def conv_residual_out(
    x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor, link: list | None = None
) -> torch.Tensor:
    """``(residual + y.float()).to(x.dtype)`` for the short convolution's output ``y`` at ``x``. ``link``: the list
    also given to the :func:`block_residual` that reads ``residual`` as its partial state, which then carries the
    residual's whole gradient (this node returns none for it)."""
    return _ConvResidualOut.apply(x, weight, residual, link)


# ----------------------------------------------------------------------------------------------------------------------
# Per-head norms of the attention projections (optionally after the frozen K/V short convolution)
# ----------------------------------------------------------------------------------------------------------------------

NORM_L2_CLIP = 0
NORM_RMS = 1


@triton.jit
def _dyn_conv_acc(
    x_ptr, w_ptr, dyn_ptr, base, col, tok, hd_, rm, s, heads, C, K: tl.constexpr, BLOCK_R: tl.constexpr, HD: tl.constexpr
):
    """``sum_j x[t - j] * (static[j] + dyn[t, head, j])`` over the lags ``j < K`` (the dynamic short convolution's
    taps, ``static`` ``[K, C]``, ``dyn`` ``[T, heads * K]``)."""
    acc = tl.zeros([BLOCK_R, HD], tl.float32)
    dyn_row = dyn_ptr + tok.to(tl.int64) * (heads * K) + hd_ * K
    for j in tl.static_range(K):
        valid = rm & (s >= j)
        xv = tl.load(x_ptr + base - j * C, mask=valid[:, None], other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + j * C + col).to(tl.float32) + tl.load(dyn_row + j, mask=rm, other=0.0).to(tl.float32)[:, None]
        acc += xv * wv
    return acc


@triton.jit
def _head_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    dyn_ptr,
    scale_ptr,
    ps_ptr,
    out_ptr,
    stat_ptr,
    R,
    heads,
    S,
    thr,
    eps,
    HD: tl.constexpr,
    NORM: tl.constexpr,
    HAS_CONV: tl.constexpr,
    DYN: tl.constexpr,
    K: tl.constexpr,
    INV: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_PS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    STATS: tl.constexpr = False,
):
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = r < R
    d = tl.arange(0, HD)
    tok = r // heads
    hd_ = r - tok * heads
    C = heads * HD
    col = hd_[:, None] * HD + d[None, :]
    base = tok.to(tl.int64)[:, None] * C + col
    m2 = rm[:, None]
    x = tl.load(x_ptr + base, mask=m2, other=0.0).to(tl.float32)
    if DYN:
        acc = _dyn_conv_acc(x_ptr, w_ptr, dyn_ptr, base, col, tok, hd_, rm, tok % S, heads, C, K, BLOCK_R, HD)
        v = ((acc + x) / INV).to(tl.bfloat16).to(tl.float32)
    elif HAS_CONV:
        s = tok % S
        acc = tl.zeros([BLOCK_R, HD], tl.float32)
        for k in tl.static_range(K):
            shift = K - 1 - k
            valid = rm & (s >= shift)
            xv = tl.load(x_ptr + base - shift * C, mask=valid[:, None], other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + col * K + k).to(tl.float32)
            acc += xv * wv
        v = ((acc + x) / INV).to(tl.bfloat16).to(tl.float32)
    else:
        v = x
    if HAS_SCALE:
        v = v * tl.load(scale_ptr + col).to(tl.float32)
    if NORM == 0:
        nrm = tl.sqrt(tl.sum(v * v, axis=1))
        fac = tl.minimum(thr / (nrm + 1e-6), 1.0)
        y = v * fac[:, None]
        if STATS:
            tl.store(stat_ptr + r, nrm, mask=rm)
    else:
        rr = tl.rsqrt(tl.sum(v * v, axis=1) / HD + eps)
        y = v * rr[:, None]
        if STATS:
            tl.store(stat_ptr + r, rr, mask=rm)
    if HAS_PS:
        ps = tl.load(ps_ptr + tok, mask=rm, other=1.0)
        y = y.to(tl.bfloat16).to(tl.float32) * ps[:, None]
    tl.store(out_ptr + base, y.to(out_ptr.dtype.element_ty), mask=m2)


@triton.jit
def _head_norm_bwd_out_kernel(
    y_ptr, stat_ptr, scale_ptr, dout_ptr, dx_ptr, R, heads, thr,
    HD: tl.constexpr, NORM: tl.constexpr, HAS_SCALE: tl.constexpr, BLOCK_R: tl.constexpr,
):
    """_head_norm_bwd_kernel's gradient at the normed vector ``v`` (before the scale, after a convolution) without
    the kernel's input: ``v`` is taken back from the rounded output, ``y / fac`` after the clip and ``y / rr`` after
    the RMS norm, with the row's stored L2 norm or reciprocal RMS (``v`` a bf16 step off per element)."""
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = r < R
    d = tl.arange(0, HD)
    tok = r // heads
    hd_ = r - tok * heads
    C = heads * HD
    col = hd_[:, None] * HD + d[None, :]
    base = tok.to(tl.int64)[:, None] * C + col
    m2 = rm[:, None]
    y = tl.load(y_ptr + base, mask=m2, other=0.0).to(tl.float32)
    dy = tl.load(dout_ptr + base, mask=m2, other=0.0).to(tl.float32)
    stat = tl.load(stat_ptr + r, mask=rm, other=1.0)
    if NORM == 0:
        den = stat + 1e-6
        ratio = thr / den
        fac = tl.minimum(ratio, 1.0)
        v = y / fac[:, None]
        g = tl.sum(dy * v, axis=1)
        safe = tl.where(stat > 0, stat, 1.0)
        coef = tl.where((ratio <= 1.0) & (stat > 0), g * (-thr / (den * den)) / safe, 0.0)
        dv = dy * fac[:, None] + v * coef[:, None]
    else:
        v = y / stat[:, None]
        dv = stat[:, None] * dy - v * (stat * stat * stat * tl.sum(dy * v, axis=1) / HD)[:, None]
    if HAS_SCALE:
        dv = dv * tl.load(scale_ptr + col).to(tl.float32)
    tl.store(dx_ptr + base, dv.to(dx_ptr.dtype.element_ty), mask=m2)


@triton.jit
def _head_norm_bwd_kernel(
    x_ptr,
    w_ptr,
    dyn_ptr,
    scale_ptr,
    ps_ptr,
    dout_ptr,
    dx_ptr,
    R,
    heads,
    S,
    thr,
    eps,
    HD: tl.constexpr,
    NORM: tl.constexpr,
    HAS_CONV: tl.constexpr,
    DYN: tl.constexpr,
    K: tl.constexpr,
    INV: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_PS: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = r < R
    d = tl.arange(0, HD)
    tok = r // heads
    hd_ = r - tok * heads
    C = heads * HD
    col = hd_[:, None] * HD + d[None, :]
    base = tok.to(tl.int64)[:, None] * C + col
    m2 = rm[:, None]
    x = tl.load(x_ptr + base, mask=m2, other=0.0).to(tl.float32)
    if DYN:
        acc = _dyn_conv_acc(x_ptr, w_ptr, dyn_ptr, base, col, tok, hd_, rm, tok % S, heads, C, K, BLOCK_R, HD)
        v = ((acc + x) / INV).to(tl.bfloat16).to(tl.float32)
    elif HAS_CONV:
        s = tok % S
        acc = tl.zeros([BLOCK_R, HD], tl.float32)
        for k in tl.static_range(K):
            shift = K - 1 - k
            valid = rm & (s >= shift)
            xv = tl.load(x_ptr + base - shift * C, mask=valid[:, None], other=0.0).to(tl.float32)
            wv = tl.load(w_ptr + col * K + k).to(tl.float32)
            acc += xv * wv
        v = ((acc + x) / INV).to(tl.bfloat16).to(tl.float32)
    else:
        v = x
    if HAS_SCALE:
        sc = tl.load(scale_ptr + col).to(tl.float32)
        v = v * sc
    dy = tl.load(dout_ptr + base, mask=m2, other=0.0).to(tl.float32)
    if HAS_PS:
        ps = tl.load(ps_ptr + tok, mask=rm, other=1.0)
        dy = (dy * ps[:, None]).to(tl.bfloat16).to(tl.float32)
    if NORM == 0:
        nrm = tl.sqrt(tl.sum(v * v, axis=1))
        den = nrm + 1e-6
        ratio = thr / den
        fac = tl.minimum(ratio, 1.0)
        g = tl.sum(dy * v, axis=1)
        safe = tl.where(nrm > 0, nrm, 1.0)
        coef = tl.where((ratio <= 1.0) & (nrm > 0), g * (-thr / (den * den)) / safe, 0.0)
        dv = dy * fac[:, None] + v * coef[:, None]
    else:
        rr = tl.rsqrt(tl.sum(v * v, axis=1) / HD + eps)
        dv = rr[:, None] * dy - v * (rr * rr * rr * tl.sum(dy * v, axis=1) / HD)[:, None]
    if HAS_SCALE:
        dv = dv * sc
    tl.store(dx_ptr + base, dv.to(dx_ptr.dtype.element_ty), mask=m2)


@triton.jit
def _dyn_conv_bwd_kernel(
    dv_ptr, x_ptr, w_ptr, dyn_ptr, dx_ptr, ddyn_ptr, R, heads, S, HD: tl.constexpr, K: tl.constexpr,
    INV: tl.constexpr, BLOCK_R: tl.constexpr,
):
    """The dynamic short convolution's backward from ``dv`` (the gradient at its rounded output): ``dx[t]`` (the
    residual and every later output ``t + j`` reading ``t`` at lag ``j``) and ``ddyn[t, head, j]`` (the head's
    channels of ``dv[t] * x[t - j]``)."""
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = r < R
    d = tl.arange(0, HD)
    tok = r // heads
    hd_ = r - tok * heads
    C = heads * HD
    col = hd_[:, None] * HD + d[None, :]
    tok64 = tok.to(tl.int64)
    base = tok64[:, None] * C + col
    s = tok % S
    g0 = tl.load(dv_ptr + base, mask=rm[:, None], other=0.0).to(tl.float32) / INV
    dx = g0
    for j in tl.static_range(K):
        later = rm & (s + j < S)
        gj = tl.load(dv_ptr + base + j * C, mask=later[:, None], other=0.0).to(tl.float32) / INV
        dyn_j = tl.load(dyn_ptr + (tok64 + j) * (heads * K) + hd_ * K + j, mask=later, other=0.0).to(tl.float32)
        dx += gj * (tl.load(w_ptr + j * C + col).to(tl.float32) + dyn_j[:, None])
        earlier = rm & (s >= j)
        xj = tl.load(x_ptr + base - j * C, mask=earlier[:, None], other=0.0).to(tl.float32)
        tl.store(ddyn_ptr + tok64 * (heads * K) + hd_ * K + j, tl.sum(g0 * xj, axis=1).to(ddyn_ptr.dtype.element_ty), mask=rm)
    tl.store(dx_ptr + base, dx.to(dx_ptr.dtype.element_ty), mask=rm[:, None])


@triton.jit
def _rms_cast_fwd_kernel(x_ptr, sx, w_ptr, out_ptr, H, eps, r_ptr, BLOCK_H: tl.constexpr, STORE_R: tl.constexpr = False):
    t = tl.program_id(0).to(tl.int64)
    hh = tl.arange(0, BLOCK_H)
    hm = hh < H
    x = tl.load(x_ptr + t * sx + hh, mask=hm, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + hh, mask=hm, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    if STORE_R:
        tl.store(r_ptr + t, r)
    tl.store(out_ptr + t * H + hh, (w * (x * r)).to(out_ptr.dtype.element_ty), mask=hm)


@triton.jit
def _rms_cast_bwd_out_kernel(y_ptr, r_ptr, w_ptr, d_ptr, dx_ptr, H, BLOCK_H: tl.constexpr):
    """_rms_cast_bwd_kernel without the input: its normalized rows ``x * r`` taken back from the rounded output as
    ``y / w`` (a bf16 step off per element, in the term that removes the gradient's radial part), ``r`` as stored."""
    t = tl.program_id(0).to(tl.int64)
    hh = tl.arange(0, BLOCK_H)
    hm = hh < H
    w = tl.load(w_ptr + hh, mask=hm, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + t * H + hh, mask=hm, other=0.0).to(tl.float32)
    n = tl.where(w != 0.0, y / tl.where(w != 0.0, w, 1.0), 0.0)
    dy = tl.load(d_ptr + t * H + hh, mask=hm, other=0.0).to(tl.float32) * w
    dx = tl.load(r_ptr + t) * (dy - n * (tl.sum(dy * n, axis=0) / H))
    tl.store(dx_ptr + t * H + hh, dx.to(dx_ptr.dtype.element_ty), mask=hm)


@triton.jit
def _rms_cast_bwd_kernel(x_ptr, sx, w_ptr, d_ptr, dx_ptr, H, eps, BLOCK_H: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    hh = tl.arange(0, BLOCK_H)
    hm = hh < H
    x = tl.load(x_ptr + t * sx + hh, mask=hm, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + hh, mask=hm, other=0.0).to(tl.float32)
    dy = tl.load(d_ptr + t * H + hh, mask=hm, other=0.0).to(tl.float32) * w
    r = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    dx = r * dy - x * (r * r * r * tl.sum(dy * x, axis=0) / H)
    tl.store(dx_ptr + t * H + hh, dx.to(dx_ptr.dtype.element_ty), mask=hm)


class _RmsNormCast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, out_dtype, lazy):
        H = x.shape[-1]
        tokens = x.numel() // H
        x2, sx = _token_rows(x, tokens)
        out = torch.empty((*x.shape[:-1], H), device=x.device, dtype=out_dtype)
        from_out = lazy == "out"
        rs = torch.empty(tokens, device=x.device, dtype=torch.float32) if from_out else out
        if tokens:
            _rms_cast_fwd_kernel[(tokens,)](
                x2, sx, weight, out, H, eps, rs, BLOCK_H=triton.next_power_of_2(H), STORE_R=from_out, num_warps=4
            )
        if from_out:
            ctx.save_for_backward(out, weight, rs)
        else:
            ctx.save_for_backward(x2 if lazy is None else None, weight)
        ctx.lazy = lazy
        ctx.meta = (sx, H, tokens, eps, x.shape, x.dtype)
        return out

    @staticmethod
    def backward(ctx, dout):
        x2, weight, *rs = ctx.saved_tensors
        sx, H, tokens, eps, shape, dtype = ctx.meta
        lazy, ctx.lazy = ctx.lazy, None
        dout = dout.contiguous()
        dx = torch.empty(shape, device=dout.device, dtype=dtype)
        block = triton.next_power_of_2(H)
        if rs:
            if tokens:
                _rms_cast_bwd_out_kernel[(tokens,)](x2, rs[0], weight, dout, dx, H, BLOCK_H=block, num_warps=4)
            return dx, None, None, None, None
        if lazy is not None:
            x2, sx = _lazy_rows(lazy, tokens)
        if tokens:
            _rms_cast_bwd_kernel[(tokens,)](x2, sx, weight, dout, dx, H, eps, BLOCK_H=block, num_warps=4)
        return dx, None, None, None, None


def rms_norm_cast(
    x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype, lazy: tuple | None = None
) -> torch.Tensor:
    """``(weight * (x.float() * rsqrt(mean(x.float() ** 2) + eps))).to(out_dtype)`` (the weighted RMS norm then the
    cast, one pass each way); ``weight`` frozen. ``lazy`` (``(LazyResidual, row)``): ``x`` is that row, rebuilt in the
    backward instead of held; ``"out"``: ``x`` is not held and the backward works from the output (a lean call's)."""
    return _RmsNormCast.apply(x, weight, float(eps), out_dtype, lazy)


def _head_block_rows(hd: int) -> int:
    return max(1, 2048 // hd)


class _HeadNorm(torch.autograd.Function):
    """``from_out`` (a lean call's static norms): the input is not held; the backward takes the normed vector back
    from the output and each row's stored norm (see _head_norm_bwd_out_kernel). Not with dynamic taps or a position
    scale."""

    @staticmethod
    def forward(ctx, x, conv_w, dyn, scale, pscale, heads, norm, thr, eps, from_out):
        b, seq, c = x.shape
        hd = c // heads
        x2 = x.reshape(-1, c)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        if dyn is not None:
            dyn = dyn.reshape(b * seq, -1)
            if not dyn.is_contiguous():
                dyn = dyn.contiguous()
            conv_w = conv_w.contiguous()
        out = torch.empty_like(x2)
        rows = b * seq * heads
        if conv_w is None:
            k = 1
        else:
            k = conv_w.shape[0] if dyn is not None else conv_w.shape[-1]
        block_r = _head_block_rows(hd)
        meta = dict(
            HD=hd,
            NORM=norm,
            HAS_CONV=conv_w is not None,
            DYN=dyn is not None,
            K=k,
            INV=math.sqrt(2 * k + 1) if dyn is not None else math.sqrt(k + 1),
            HAS_SCALE=scale is not None,
            HAS_PS=pscale is not None,
            BLOCK_R=block_r,
        )
        from_out = bool(from_out) and dyn is None and pscale is None and rows > 0
        stats = torch.empty(rows, device=x.device, dtype=torch.float32) if from_out else out
        if rows:
            _head_norm_fwd_kernel[(triton.cdiv(rows, block_r),)](
                x2,
                conv_w if conv_w is not None else x2,
                dyn if dyn is not None else x2,
                scale if scale is not None else x2,
                pscale if pscale is not None else x2,
                out,
                stats,
                rows,
                heads,
                seq,
                float(thr),
                float(eps),
                **meta,
                STATS=from_out,
                num_warps=4,
            )
        if from_out:
            ctx.save_for_backward(out, conv_w, None, scale, stats)
        else:
            ctx.save_for_backward(x2, conv_w, dyn, scale, pscale)
        ctx.meta = (b, seq, c, heads, float(thr), float(eps), meta)
        ctx.from_out = from_out
        return out.view(b, seq, heads, hd)

    @staticmethod
    def backward(ctx, dout):
        x2, conv_w, dyn, scale, pscale = ctx.saved_tensors
        b, seq, c, heads, thr, eps, meta = ctx.meta
        dout = dout.reshape(-1, c)
        if not dout.is_contiguous():
            dout = dout.contiguous()
        dv = torch.empty_like(x2)
        rows = b * seq * heads
        if ctx.from_out:
            # x2 is the output here and pscale the rows' stored norms.
            _head_norm_bwd_out_kernel[(triton.cdiv(rows, meta["BLOCK_R"]),)](
                x2, pscale, scale if scale is not None else x2, dout, dv, rows, heads, thr, HD=meta["HD"],
                NORM=meta["NORM"], HAS_SCALE=meta["HAS_SCALE"], BLOCK_R=meta["BLOCK_R"], num_warps=4,
            )
        elif rows:
            _head_norm_bwd_kernel[(triton.cdiv(rows, meta["BLOCK_R"]),)](
                x2,
                conv_w if conv_w is not None else x2,
                dyn if dyn is not None else x2,
                scale if scale is not None else x2,
                pscale if pscale is not None else x2,
                dout,
                dv,
                rows,
                heads,
                seq,
                thr,
                eps,
                **meta,
                num_warps=4,
            )
        d_dyn = None
        if dyn is not None:
            dx = torch.empty_like(x2)
            d_dyn = torch.empty_like(dyn)
            if rows:
                _dyn_conv_bwd_kernel[(triton.cdiv(rows, meta["BLOCK_R"]),)](
                    dv, x2, conv_w, dyn, dx, d_dyn, rows, heads, seq, HD=meta["HD"], K=meta["K"], INV=meta["INV"],
                    BLOCK_R=meta["BLOCK_R"], num_warps=4,
                )
            d_dyn = d_dyn.view(b, seq, -1) if ctx.needs_input_grad[2] else None
        elif conv_w is not None:
            dx, _ = _conv_backward(dv, conv_w, seq, False, False, x2.dtype)
        else:
            dx = dv
        return dx.view(b, seq, c), None, d_dyn, None, None, None, None, None, None, None


def head_norm(
    x: torch.Tensor,
    heads: int,
    norm: int,
    *,
    conv_weight: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    position_scale: torch.Tensor | None = None,
    threshold: float = 0.0,
    eps: float = 1e-6,
    dynamic_weight: torch.Tensor | None = None,
    from_out: bool = False,
) -> torch.Tensor:
    """``[B, S, heads, C / heads]`` at ``x``'s dtype: ``x`` ``[B, S, C]`` through the frozen K/V short convolution
    (``conv_weight`` ``[C, K]``), rounded to ``x``'s dtype, then per head ``* scale`` and the L2 clip at ``threshold``
    (``NORM_L2_CLIP``) or the unweighted RMS norm (``NORM_RMS``), then, rounded, ``* position_scale`` per token
    (``[B * S]`` fp32, the log scaling).

    With ``dynamic_weight`` (``[B, S, heads * K]``, the dynamic short convolution's per-token taps), ``conv_weight``
    is its static ``[K, C]`` weight and the convolution is ``(sum_j x[t - j] * (static[j] + dynamic[t, head, j]) +
    x[t]) / sqrt(2K + 1)``; the dynamic taps get their gradient. ``from_out``: see :class:`_HeadNorm`."""
    return _HeadNorm.apply(
        x, conv_weight, dynamic_weight, scale, position_scale, int(heads), int(norm), threshold, eps, from_out
    )


# ----------------------------------------------------------------------------------------------------------------------
# Gated output projection
# ----------------------------------------------------------------------------------------------------------------------


@triton.jit(do_not_specialize=["stride_g"])
def _gate_fwd_kernel(a_ptr, g_ptr, out_ptr, total, C, stride_g, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    row = idx // C
    g_idx = row * stride_g + (idx - row * C)
    a = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + g_idx, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + idx, (a * tl.sigmoid(g)).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["stride_g"])
def _gate_bwd_kernel(a_ptr, g_ptr, d_ptr, da_ptr, dg_ptr, total, C, stride_g, BLOCK: tl.constexpr):
    idx = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < total
    row = idx // C
    g_idx = row * stride_g + (idx - row * C)
    a = tl.load(a_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + g_idx, mask=mask, other=0.0).to(tl.float32)
    d = tl.load(d_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    tl.store(da_ptr + idx, (d * s).to(da_ptr.dtype.element_ty), mask=mask)
    tl.store(dg_ptr + idx, ((d * a) * (s * (1.0 - s))).to(dg_ptr.dtype.element_ty), mask=mask)


class _GatedOutput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn, gate):
        attn_c = attn.contiguous()
        width = attn_c.shape[-1]
        gate_c, stride_g = _token_rows(gate, gate.numel() // max(width, 1))
        out = torch.empty_like(attn_c)
        total = out.numel()
        if total:
            _gate_fwd_kernel[(triton.cdiv(total, _ELEMENTWISE_BLOCK),)](
                attn_c, gate_c, out, total, width, stride_g, BLOCK=_ELEMENTWISE_BLOCK, num_warps=4
            )
        ctx.save_for_backward(attn_c, gate_c)
        ctx.meta = (width, stride_g, gate.shape)
        return out

    @staticmethod
    def backward(ctx, dout):
        attn_c, gate_c = ctx.saved_tensors
        width, stride_g, gate_shape = ctx.meta
        dout = dout.contiguous()
        da = torch.empty_like(attn_c)
        dg = torch.empty(gate_shape, device=dout.device, dtype=gate_c.dtype)
        total = dout.numel()
        if total:
            _gate_bwd_kernel[(triton.cdiv(total, _ELEMENTWISE_BLOCK),)](
                attn_c, gate_c, dout, da, dg, total, width, stride_g, BLOCK=_ELEMENTWISE_BLOCK, num_warps=4
            )
        return da, dg


def gated_output(attn: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``(attn.float() * sigmoid(gate.float())).to(attn.dtype)``."""
    return _GatedOutput.apply(attn, gate)


# ----------------------------------------------------------------------------------------------------------------------
# Message gate: [norm(h) | norm(m)] and (1 - tanh(f)) * h + tanh(g) * m
# ----------------------------------------------------------------------------------------------------------------------


@triton.jit
def _msg_normcat_fwd_kernel(h_ptr, sh, m_ptr, sm, out_ptr, H, eps, BLOCK_H: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    hh = tl.arange(0, BLOCK_H)
    hm = hh < H
    h = tl.load(h_ptr + t * sh + hh, mask=hm, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + t * sm + hh, mask=hm, other=0.0).to(tl.float32)
    yh = h * tl.rsqrt(tl.sum(h * h, axis=0) / H + eps)
    ym = m * tl.rsqrt(tl.sum(m * m, axis=0) / H + eps)
    row = out_ptr + t * (2 * H)
    tl.store(row + hh, yh.to(out_ptr.dtype.element_ty), mask=hm)
    tl.store(row + H + hh, ym.to(out_ptr.dtype.element_ty), mask=hm)


@triton.jit
def _msg_normcat_bwd_kernel(
    h_ptr, sh, m_ptr, sm, d_ptr, dh_ptr, dm_ptr, hadd_ptr, H, eps, BLOCK_H: tl.constexpr, ACC: tl.constexpr = False,
    HADD: tl.constexpr = False,
):
    t = tl.program_id(0).to(tl.int64)
    hh = tl.arange(0, BLOCK_H)
    hm = hh < H
    h = tl.load(h_ptr + t * sh + hh, mask=hm, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + t * sm + hh, mask=hm, other=0.0).to(tl.float32)
    row = d_ptr + t * (2 * H)
    dh = tl.load(row + hh, mask=hm, other=0.0).to(tl.float32)
    dm = tl.load(row + H + hh, mask=hm, other=0.0).to(tl.float32)
    rh = tl.rsqrt(tl.sum(h * h, axis=0) / H + eps)
    rm = tl.rsqrt(tl.sum(m * m, axis=0) / H + eps)
    gh = rh * dh - h * (rh * rh * rh * tl.sum(dh * h, axis=0) / H)
    gm = rm * dm - m * (rm * rm * rm * tl.sum(dm * m, axis=0) / H)
    if ACC:
        # Onto the other branch's gradient of the same inputs (fp32 addition, as autograd would sum the two).
        gh += tl.load(dh_ptr + t * H + hh, mask=hm, other=0.0)
        gm += tl.load(dm_ptr + t * H + hh, mask=hm, other=0.0)
    if HADD:
        # The gradient of ``h`` from its other readers so far (gates of the same hidden row), as autograd would add it.
        gh += tl.load(hadd_ptr + t * H + hh, mask=hm, other=0.0)
    tl.store(dh_ptr + t * H + hh, gh, mask=hm)
    tl.store(dm_ptr + t * H + hh, gm, mask=hm)


class _MessageNormCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, m, eps, out_dtype):
        H = h.shape[-1]
        tokens = h.numel() // H
        h2, sh = _token_rows(h, tokens)
        m2, sm = _token_rows(m, tokens)
        out = torch.empty((*h.shape[:-1], 2 * H), device=h.device, dtype=out_dtype)
        if tokens:
            _msg_normcat_fwd_kernel[(tokens,)](
                h2, sh, m2, sm, out, H, eps, BLOCK_H=triton.next_power_of_2(H), num_warps=8
            )
        ctx.save_for_backward(h2, m2)
        ctx.meta = (sh, sm, H, tokens, eps, h.shape, h.dtype, m.dtype)
        return out

    @staticmethod
    def backward(ctx, dout):
        h2, m2 = ctx.saved_tensors
        sh, sm, H, tokens, eps, shape, h_dtype, m_dtype = ctx.meta
        dout = dout.contiguous()
        dh = torch.empty(shape, device=dout.device, dtype=torch.float32)
        dm = torch.empty(shape, device=dout.device, dtype=torch.float32)
        if tokens:
            _msg_normcat_bwd_kernel[(tokens,)](
                h2, sh, m2, sm, dout, dh, dm, dh, H, eps, BLOCK_H=triton.next_power_of_2(H), num_warps=8
            )
        return dh.to(h_dtype), dm.to(m_dtype), None, None


def message_norm_cat(h: torch.Tensor, m: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """``cat([rms(h.float()), rms(m.float())], -1).to(out_dtype)`` (unweighted RMS norms)."""
    return _MessageNormCat.apply(h, m, float(eps), out_dtype)


@triton.jit
def _msg_combine_fwd_kernel(fg_ptr, h_ptr, sh, m_ptr, sm, out_ptr, H, BLOCK_H: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    hh = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    hm = hh < H
    f = tl.load(fg_ptr + t * (2 * H) + hh, mask=hm, other=0.0).to(tl.float32)
    g = tl.load(fg_ptr + t * (2 * H) + H + hh, mask=hm, other=0.0).to(tl.float32)
    h = tl.load(h_ptr + t * sh + hh, mask=hm, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + t * sm + hh, mask=hm, other=0.0).to(tl.float32)
    tf = libdevice.tanh(f)
    tg = libdevice.tanh(g)
    tl.store(out_ptr + t * H + hh, (1.0 - tf) * h + tg * m, mask=hm)


@triton.jit
def _msg_combine_bwd_kernel(fg_ptr, h_ptr, sh, m_ptr, sm, d_ptr, dfg_ptr, dh_ptr, dm_ptr, H, BLOCK_H: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    hh = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    hm = hh < H
    f = tl.load(fg_ptr + t * (2 * H) + hh, mask=hm, other=0.0).to(tl.float32)
    g = tl.load(fg_ptr + t * (2 * H) + H + hh, mask=hm, other=0.0).to(tl.float32)
    h = tl.load(h_ptr + t * sh + hh, mask=hm, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + t * sm + hh, mask=hm, other=0.0).to(tl.float32)
    d = tl.load(d_ptr + t * H + hh, mask=hm, other=0.0).to(tl.float32)
    tf = libdevice.tanh(f)
    tg = libdevice.tanh(g)
    tl.store(dh_ptr + t * H + hh, d * (1.0 - tf), mask=hm)
    tl.store(dm_ptr + t * H + hh, d * tg, mask=hm)
    df = -(d * h) * (1.0 - tf * tf)
    dg = (d * m) * (1.0 - tg * tg)
    tl.store(dfg_ptr + t * (2 * H) + hh, df.to(dfg_ptr.dtype.element_ty), mask=hm)
    tl.store(dfg_ptr + t * (2 * H) + H + hh, dg.to(dfg_ptr.dtype.element_ty), mask=hm)


_COMBINE_BLOCK = 1024


@triton.jit
def _gate_norm_bwd_kernel(
    fg_ptr, h_ptr, sh, m_ptr, sm, w_ptr, d_ptr, dfg_ptr, dh_ptr, dm_ptr, H, eps, BLOCK_H: tl.constexpr
):
    """One row of the message gate's combine, rebuilt, then the weighted norm's backward and the combine's backward,
    as _msg_combine_fwd_kernel, _rms_cast_bwd_kernel and _msg_combine_bwd_kernel compute them in turn (same
    expressions, same row reductions), without the two fp32 intermediates between them."""
    t = tl.program_id(0).to(tl.int64)
    hh = tl.arange(0, BLOCK_H)
    hm = hh < H
    f = tl.load(fg_ptr + t * (2 * H) + hh, mask=hm, other=0.0).to(tl.float32)
    g = tl.load(fg_ptr + t * (2 * H) + H + hh, mask=hm, other=0.0).to(tl.float32)
    h = tl.load(h_ptr + t * sh + hh, mask=hm, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + t * sm + hh, mask=hm, other=0.0).to(tl.float32)
    tf = libdevice.tanh(f)
    tg = libdevice.tanh(g)
    x = (1.0 - tf) * h + tg * m
    w = tl.load(w_ptr + hh, mask=hm, other=0.0).to(tl.float32)
    dy = tl.load(d_ptr + t * H + hh, mask=hm, other=0.0).to(tl.float32) * w
    r = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    d = r * dy - x * (r * r * r * tl.sum(dy * x, axis=0) / H)
    tl.store(dh_ptr + t * H + hh, d * (1.0 - tf), mask=hm)
    tl.store(dm_ptr + t * H + hh, d * tg, mask=hm)
    df = -(d * h) * (1.0 - tf * tf)
    dg = (d * m) * (1.0 - tg * tg)
    tl.store(dfg_ptr + t * (2 * H) + hh, df.to(dfg_ptr.dtype.element_ty), mask=hm)
    tl.store(dfg_ptr + t * (2 * H) + H + hh, dg.to(dfg_ptr.dtype.element_ty), mask=hm)


@triton.jit
def _gate_norm_fwd_part(fg_ptr, h_ptr, m_ptr, t, sh, sm, H, first, N: tl.constexpr):
    hh = first + tl.arange(0, N)
    f = tl.load(fg_ptr + t * (2 * H) + hh).to(tl.float32)
    g = tl.load(fg_ptr + t * (2 * H) + H + hh).to(tl.float32)
    h = tl.load(h_ptr + t * sh + hh).to(tl.float32)
    m = tl.load(m_ptr + t * sm + hh).to(tl.float32)
    return hh, (1.0 - libdevice.tanh(f)) * h + libdevice.tanh(g) * m


@triton.jit
def _gate_norm_fwd_split_kernel(
    fg_ptr, h_ptr, sh, m_ptr, sm, w_ptr, out_ptr, H, eps, MAIN: tl.constexpr, TAIL: tl.constexpr
):
    """One row of the message gate's combine, then the weighted norm and the cast, without the fp32 row that
    _msg_combine_fwd_kernel writes for _rms_cast_fwd_kernel to read: exactly ``H = MAIN + TAIL`` lanes in two
    blocks (see _gate_norm_bwd_split_kernel), the row sum adding the two blocks', so for relaxed steps."""
    t = tl.program_id(0).to(tl.int64)
    hh1, x1 = _gate_norm_fwd_part(fg_ptr, h_ptr, m_ptr, t, sh, sm, H, 0, MAIN)
    hh2, x2 = _gate_norm_fwd_part(fg_ptr, h_ptr, m_ptr, t, sh, sm, H, MAIN, TAIL)
    r = tl.rsqrt((tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / H + eps)
    tl.store(out_ptr + t * H + hh1, (tl.load(w_ptr + hh1).to(tl.float32) * (x1 * r)).to(out_ptr.dtype.element_ty))
    tl.store(out_ptr + t * H + hh2, (tl.load(w_ptr + hh2).to(tl.float32) * (x2 * r)).to(out_ptr.dtype.element_ty))


@triton.jit
def _gate_norm_part(fg_ptr, h_ptr, m_ptr, w_ptr, d_ptr, t, sh, sm, H, first, N: tl.constexpr):
    hh = first + tl.arange(0, N)
    f = tl.load(fg_ptr + t * (2 * H) + hh).to(tl.float32)
    g = tl.load(fg_ptr + t * (2 * H) + H + hh).to(tl.float32)
    h = tl.load(h_ptr + t * sh + hh).to(tl.float32)
    m = tl.load(m_ptr + t * sm + hh).to(tl.float32)
    tf = libdevice.tanh(f)
    tg = libdevice.tanh(g)
    x = (1.0 - tf) * h + tg * m
    dy = tl.load(d_ptr + t * H + hh).to(tl.float32) * tl.load(w_ptr + hh).to(tl.float32)
    return hh, h, m, tf, tg, x, dy


@triton.jit
def _gate_norm_finish(dfg_ptr, dh_ptr, dm_ptr, t, H, hh, h, m, tf, tg, x, dy, r, c):
    d = r * dy - x * c
    tl.store(dh_ptr + t * H + hh, d * (1.0 - tf))
    tl.store(dm_ptr + t * H + hh, d * tg)
    df = -(d * h) * (1.0 - tf * tf)
    dg = (d * m) * (1.0 - tg * tg)
    tl.store(dfg_ptr + t * (2 * H) + hh, df.to(dfg_ptr.dtype.element_ty))
    tl.store(dfg_ptr + t * (2 * H) + H + hh, dg.to(dfg_ptr.dtype.element_ty))


@triton.jit
def _gate_norm_bwd_split_kernel(
    fg_ptr, h_ptr, sh, m_ptr, sm, w_ptr, d_ptr, dfg_ptr, dh_ptr, dm_ptr, H, eps, MAIN: tl.constexpr, TAIL: tl.constexpr
):
    """_gate_norm_bwd_kernel over exactly ``H = MAIN + TAIL`` lanes (two power-of-two blocks, no masks), where that
    kernel's one block is ``next_power_of_2(H)`` lanes wide and computes its masked lanes too (4,096 for 2,304: 0.457
    -> 0.272 ms a call at 16,384 tokens). The row sums add the two blocks': another order, so only for relaxed steps."""
    t = tl.program_id(0).to(tl.int64)
    hh1, h1, m1, tf1, tg1, x1, dy1 = _gate_norm_part(fg_ptr, h_ptr, m_ptr, w_ptr, d_ptr, t, sh, sm, H, 0, MAIN)
    hh2, h2, m2, tf2, tg2, x2, dy2 = _gate_norm_part(fg_ptr, h_ptr, m_ptr, w_ptr, d_ptr, t, sh, sm, H, MAIN, TAIL)
    r = tl.rsqrt((tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / H + eps)
    c = r * r * r * (tl.sum(dy1 * x1, axis=0) + tl.sum(dy2 * x2, axis=0)) / H
    _gate_norm_finish(dfg_ptr, dh_ptr, dm_ptr, t, H, hh1, h1, m1, tf1, tg1, x1, dy1, r, c)
    _gate_norm_finish(dfg_ptr, dh_ptr, dm_ptr, t, H, hh2, h2, m2, tf2, tg2, x2, dy2, r, c)


class _MessageCombine(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fg, h, m):
        H = h.shape[-1]
        tokens = h.numel() // H
        fg2 = fg.reshape(-1, 2 * H)
        if not fg2.is_contiguous():
            fg2 = fg2.contiguous()
        h2, sh = _token_rows(h, tokens)
        m2, sm = _token_rows(m, tokens)
        out = torch.empty(h.shape, device=h.device, dtype=torch.float32)
        if tokens:
            grid = (tokens, triton.cdiv(H, _COMBINE_BLOCK))
            _msg_combine_fwd_kernel[grid](fg2, h2, sh, m2, sm, out, H, BLOCK_H=_COMBINE_BLOCK, num_warps=4)
        ctx.save_for_backward(fg2, h2, m2)
        ctx.meta = (sh, sm, H, tokens, fg.shape, h.shape, h.dtype, m.dtype)
        return out

    @staticmethod
    def backward(ctx, dout):
        fg2, h2, m2 = ctx.saved_tensors
        sh, sm, H, tokens, fg_shape, shape, h_dtype, m_dtype = ctx.meta
        dout = dout.contiguous()
        dfg = torch.empty_like(fg2)
        dh = torch.empty(shape, device=dout.device, dtype=torch.float32)
        dm = torch.empty(shape, device=dout.device, dtype=torch.float32)
        if tokens:
            grid = (tokens, triton.cdiv(H, _COMBINE_BLOCK))
            _msg_combine_bwd_kernel[grid](
                fg2, h2, sh, m2, sm, dout, dfg, dh, dm, H, BLOCK_H=_COMBINE_BLOCK, num_warps=4
            )
        return dfg.view(fg_shape), dh.to(h_dtype), dm.to(m_dtype)


def message_combine(fg: torch.Tensor, h: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """fp32 ``(1 - tanh(f)) * h + tanh(g) * m`` for ``fg = [f | g]`` (``[*lead, 2H]``)."""
    return _MessageCombine.apply(fg, h, m)


class LazyResidual:
    """A :func:`block_residual` output that the nodes reading it do not hold from the forward: each consumer's backward
    takes its row from :meth:`rows`, which rebuilds the output once from the residual's own inputs (held anyway, by the
    residual's node) with the same kernel, so bit for bit, and drops it after the last of ``uses`` reads."""

    def __init__(self, blocks, extra, partial, query, eps, relaxed=False):
        self.args = (blocks, extra, partial, query, float(eps))
        self.relaxed = relaxed
        self.uses = 0
        self.value = None

    def register(self, index: int) -> tuple:
        """A consumer node that will read row ``index`` in its backward: ``(self, index)``, the node's lazy argument."""
        self.uses += 1
        return (self, index)

    def rows(self, index: int) -> torch.Tensor:
        if self.value is None:
            with torch.no_grad():
                self.value = block_residual(*self.args, relaxed=self.relaxed)
        row = self.value.select(-2, index)
        self.uses -= 1
        if self.uses <= 0:
            self.value = None
        return row


def _lazy_rows(lazy, tokens: int):
    residual, index = lazy
    return _token_rows(residual.rows(index), tokens)


class _MessageGateNorm(torch.autograd.Function):
    """The message gate (unweighted norms and cat, the frozen down and stacked [forget | message] projections, the
    tanh combine) followed by the weighted RMS norm and the cast, as one node holding the gate's inputs and its
    [forget | message] logits: the combined fp32 state the norm reads is recomputed in the backward instead of held,
    and each input's two gradients (through the norms and through the combine) are summed in the norm kernel.

    ``lean``: the logits are not held either but expanded again in the backward from their rank-``r`` bottleneck (one
    GEMM; holding the bottleneck, 128 B a token, instead of rebuilding it saves the norm kernel and the [2H] -> r
    GEMM: ~0.15 ms a gate at 16,384 tokens); ``h_lazy`` / ``m_lazy`` (``(LazyResidual, row)``): that input is not held
    but rebuilt. Bit for bit either way."""

    @staticmethod
    def forward(ctx, h, m, down, stacked, weight, gate_eps, norm_eps, out_dtype, lean, h_lazy, m_lazy, relaxed, h_sink):
        ctx.relaxed = relaxed
        ctx.h_sink = h_sink
        H = h.shape[-1]
        tokens = h.numel() // H
        h2, sh = _token_rows(h, tokens)
        m2, sm = _token_rows(m, tokens)
        block = triton.next_power_of_2(H)
        main = block // 2
        out = torch.empty((*h.shape[:-1], H), device=h.device, dtype=out_dtype)
        low = _gate_low(h2, sh, m2, sm, H, tokens, down, gate_eps)
        fg = _gate_logits(low, stacked)
        if tokens and relaxed and 0 < H - main == triton.next_power_of_2(H - main):
            # Combine and norm in one kernel, no fp32 row between them (0.208 -> 0.127 ms at 16,384 tokens); its row
            # sum is in another order (and one output in 60,000 moves a bf16 step even in the one-block form).
            _gate_norm_fwd_split_kernel[(tokens,)](
                fg, h2, sh, m2, sm, weight, out, H, norm_eps, MAIN=main, TAIL=H - main, num_warps=8
            )
        elif tokens:
            combined = torch.empty((tokens, H), device=h.device, dtype=torch.float32)
            grid = (tokens, triton.cdiv(H, _COMBINE_BLOCK))
            _msg_combine_fwd_kernel[grid](fg, h2, sh, m2, sm, combined, H, BLOCK_H=_COMBINE_BLOCK, num_warps=4)
            _rms_cast_fwd_kernel[(tokens,)](combined, H, weight, out, H, norm_eps, out, BLOCK_H=block, num_warps=4)
        # Lean: the rank-r bottleneck (r values per token) stands in for the [2H] logits it expands to.
        ctx.save_for_backward(
            h2 if h_lazy is None else None,
            m2 if m_lazy is None else None,
            low if lean else fg,
            down,
            stacked,
            weight,
        )
        ctx.lean = lean
        ctx.lazy = (h_lazy, m_lazy)
        ctx.meta = (sh, sm, H, tokens, gate_eps, norm_eps, h.shape, h.dtype, m.dtype)
        return out

    @staticmethod
    def backward(ctx, dout):
        h2, m2, fg, down, stacked, weight = ctx.saved_tensors
        sh, sm, H, tokens, gate_eps, norm_eps, shape, h_dtype, m_dtype = ctx.meta
        h_lazy, m_lazy = ctx.lazy
        ctx.lazy = None
        if h_lazy is not None:
            h2, sh = _lazy_rows(h_lazy, tokens)
        if m_lazy is not None:
            m2, sm = _lazy_rows(m_lazy, tokens)
        if ctx.lean:
            fg = _gate_logits(fg, stacked)
        dout = dout.contiguous()
        block = triton.next_power_of_2(H)
        dh = torch.empty(shape, device=dout.device, dtype=torch.float32)
        dm = torch.empty(shape, device=dout.device, dtype=torch.float32)
        if tokens:
            d_fg = torch.empty_like(fg)
            main = block // 2
            if ctx.relaxed and 0 < H - main == triton.next_power_of_2(H - main):
                _gate_norm_bwd_split_kernel[(tokens,)](
                    fg, h2, sh, m2, sm, weight, dout, d_fg, dh, dm, H, norm_eps, MAIN=main, TAIL=H - main, num_warps=8
                )
            else:
                _gate_norm_bwd_kernel[(tokens,)](
                    fg, h2, sh, m2, sm, weight, dout, d_fg, dh, dm, H, norm_eps, BLOCK_H=block, num_warps=4
                )
            d_gate_in = torch.mm(torch.mm(d_fg, stacked), down)
            del d_fg
            # ``h``'s gradient from the gates of the same row that ran before this one (see RowSink).
            sink = ctx.h_sink
            earlier = sink.take() if sink is not None else None
            if earlier is not None and (earlier.shape != dh.shape or earlier.dtype != dh.dtype):
                earlier = earlier.to(dh.dtype).reshape(dh.shape)
            _msg_normcat_bwd_kernel[(tokens,)](
                h2, sh, m2, sm, d_gate_in, dh, dm, earlier if earlier is not None else dh, H, gate_eps, BLOCK_H=block,
                ACC=True, HADD=earlier is not None, num_warps=8,
            )
            if sink is not None and sink.leave(dh):
                return None, dm.to(m_dtype), None, None, None, None, None, None, None, None, None, None, None
        return dh.to(h_dtype), dm.to(m_dtype), None, None, None, None, None, None, None, None, None, None, None


def _gate_low(h2, sh, m2, sm, H, tokens, down, gate_eps):
    """``F.linear(message_norm_cat(h, m), down)``, the gate's ``[tokens, r]`` bottleneck."""
    import torch.nn.functional as F  # noqa: PLC0415

    gate_in = torch.empty((tokens, 2 * H), device=h2.device, dtype=down.dtype)
    if tokens:
        _msg_normcat_fwd_kernel[(tokens,)](
            h2, sh, m2, sm, gate_in, H, gate_eps, BLOCK_H=triton.next_power_of_2(H), num_warps=8
        )
    return F.linear(gate_in, down)


def _gate_logits(low, stacked):
    """The ``[tokens, 2H]`` [forget | message] logits of a gate's bottleneck: ``F.linear(low, stacked)``."""
    import torch.nn.functional as F  # noqa: PLC0415

    return F.linear(low.to(stacked.dtype), stacked)


def message_gate_norm(
    h: torch.Tensor,
    m: torch.Tensor,
    down: torch.Tensor,
    stacked: torch.Tensor,
    weight: torch.Tensor,
    gate_eps: float,
    norm_eps: float,
    out_dtype: torch.dtype,
    lean: bool = False,
    h_lazy: tuple | None = None,
    m_lazy: tuple | None = None,
    relaxed: bool = False,
    h_sink: "RowSink | None" = None,
) -> torch.Tensor:
    """``rms_norm_cast(message_combine(F.linear(F.linear(message_norm_cat(h, m), down), stacked), h, m))``: the message
    gate (``down`` ``[r, 2H]``, ``stacked`` ``[2H, r]``, frozen) and the weighted norm after it (``weight`` frozen).
    ``lean`` / ``h_lazy`` / ``m_lazy``: see :class:`_MessageGateNorm`. ``relaxed``: the forward and the backward may
    sum their rows in another order (the split kernels). ``h_sink``: a :class:`RowSink` shared by the gates that
    read this ``h``."""
    return _MessageGateNorm.apply(
        h, m, down, stacked, weight, float(gate_eps), float(norm_eps), out_dtype, bool(lean), h_lazy, m_lazy, relaxed,
        h_sink.register() if h_sink is not None else None,
    )


class RowSink:
    """The gradient of one hidden row read by several gate nodes that all run in every backward: each adds the sum
    its predecessors left to its own in its kernel and leaves the result for the next; the last returns it. Where
    autograd would add the gates' gradients pairwise in passes of its own."""

    def __init__(self):
        self.readers = 0
        self.pending = 0
        self.value = None

    def register(self) -> "RowSink":
        self.readers += 1
        self.pending = self.readers
        return self

    def take(self):
        value, self.value = self.value, None
        return value

    def leave(self, grad) -> bool:
        """Whether ``grad`` (the sum so far) stays here for a later reader; False for the last, which returns it."""
        self.pending -= 1
        if self.pending > 0:
            self.value = grad
            return True
        self.pending = self.readers
        return False
