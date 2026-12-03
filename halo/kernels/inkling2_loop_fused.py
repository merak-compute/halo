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


class _FrozenMoETail(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up, down, offs, weights, sorted_token_idx, inv_map, gate_cap, up_cap, stash):
        import torch.nn.functional as F  # noqa: PLC0415

        from halo.kernels.moe_permute import gather_reduce_rows  # noqa: PLC0415

        offs = offs.to(torch.int32)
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
            out = gather_reduce_rows(F.grouped_mm(activation, down, offs=offs).contiguous(), inv_map, weights)
            if stash is not None and not torch.is_grad_enabled():
                stash["moe"] = out
        ctx.save_for_backward(gate_up, down, offs, weights, sorted_token_idx.contiguous())
        ctx.caps = (gate_cap, up_cap)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        import torch.nn.functional as F  # noqa: PLC0415

        gate_up, down, offs, weights, sorted_token_idx = ctx.saved_tensors
        gate_cap, up_cap = ctx.caps
        rows, m = gate_up.shape[0], gate_up.shape[1] // 2
        d_gate_up = torch.empty_like(gate_up)
        d_weights = torch.empty(rows, device=gate_up.device, dtype=torch.float32)
        if rows:
            from halo.kernels.moe_permute import _BLOCK_H, _weighted_unpermute_bwd_kernel  # noqa: PLC0415

            # Each routed row's gradient weighted and rounded as the weighted unpermute's backward writes it (its own
            # kernel, without the weight gradient that reads the expert output), then the transposed down projection as
            # the grouped GEMM's backward runs it: the SwiGLU sees the same gradient.
            hidden = grad_out.shape[-1]
            if grad_out.stride(-1) != 1:
                grad_out = grad_out.contiguous()
            weighted = torch.empty((rows, hidden), device=gate_up.device, dtype=down.dtype)
            unread = torch.empty(0, device=gate_up.device, dtype=torch.float32)
            _weighted_unpermute_bwd_kernel[(rows,)](
                grad_out, weighted, weights, sorted_token_idx, weighted, unread, hidden, grad_out.stride(0), 0,
                BLOCK_H=_BLOCK_H,
            )
            grad_activation = F.grouped_mm(weighted, down.transpose(-2, -1), offs=offs)
            del weighted
            _moe_tail_bwd_kernel[(triton.cdiv(rows, 8),)](
                gate_up, grad_activation, weights, d_gate_up, d_weights, rows, M=m, GATE_CAP=gate_cap,
                UP_CAP=up_cap, ROWS=8, BLOCK=128, num_warps=4,
            )
        return d_gate_up, None, None, d_weights.to(weights.dtype), None, None, None, None, None


def frozen_moe_tail(gate_up, down, offs, weights, sorted_token_idx, inv_map, gate_cap, up_cap, stash=None):
    """``out[token] = sum_k w[j] * (swiglu(gate_up[j]) @ down[expert(j)])`` over the token's routed rows ``j`` (sorted by
    expert, ``offs`` their int32 group ends, ``inv_map`` each token's rows): the forward of the SwiGLU, grouped GEMM
    and weighted unpermute it replaces, bit for bit. Holds only ``gate_up`` for the backward, which takes the routing
    weights' gradient ``<grad_out @ down.T, activation>`` from the transposed GEMM it runs anyway. ``down`` frozen.
    ``stash``: a checkpointed call's slot; the recompute takes the first pass's output and runs none of the three."""
    return _FrozenMoETail.apply(
        gate_up, down, offs, weights, sorted_token_idx, inv_map, float(gate_cap), float(up_cap), stash
    )


# ----------------------------------------------------------------------------------------------------------------------
# Block / message attention residual
# ----------------------------------------------------------------------------------------------------------------------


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
    out_row = out_ptr + t * (K * H)
    for h0 in range(0, H, BLOCK_H):
        h = h0 + hh
        hm = h < H
        xb = tl.load(blk_row + h[None, :], mask=bm[:, None] & hm[None, :], other=0.0).to(tl.float32)
        xp = tl.load(par_row + h, mask=hm, other=0.0).to(tl.float32)
        o = tl.sum(c_b[:, :, None] * xb[:, None, :], axis=0) + c_p[:, None] * xp[None, :]
        if HAS_EXT:
            xe = tl.load(ext_row + h, mask=hm, other=0.0).to(tl.float32)
            o += c_e[:, None] * xe[None, :]
        tl.store(out_row + kk[:, None] * H + h[None, :], o, mask=km[:, None] & hm[None, :])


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
    dout_row = dout_ptr + t * (K * H)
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
        d = tl.load(dout_row + kk[:, None] * H + h[None, :], mask=m2, other=0.0).to(tl.float32)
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
        d = tl.load(dout_row + kk[:, None] * H + h[None, :], mask=m2, other=0.0).to(tl.float32)
        bmask = bm[:, None] & hm[None, :]
        xb = tl.load(blk_row + h[None, :], mask=bmask, other=0.0).to(tl.float32)
        dy_b = tl.sum(w_b[:, :, None] * d[None, :, :], axis=1) + scale * tl.sum(dS_b[:, :, None] * q[None, :, :], axis=1)
        dx_b = r_b[:, None] * dy_b - xb * (r_b * r_b * m_b)[:, None]
        tl.store(dblk_row + h[None, :], dx_b.to(dblk_ptr.dtype.element_ty), mask=bmask)
        xp = tl.load(par_row + h, mask=hm, other=0.0).to(tl.float32)
        dy_p = tl.sum(w_p[:, None] * d, axis=0) + scale * tl.sum(dS_p[:, None] * q, axis=0)
        dx_p = r_p * dy_p - xp * (r_p * r_p * m_p)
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


def _pow2(n: int, floor: int = 2) -> int:
    return max(floor, triton.next_power_of_2(max(n, 1)))


class _BlockResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, blocks, extra, partial, query, eps):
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
        out = torch.empty((*lead, k, H), device=partial.device, dtype=torch.float32)
        if tokens:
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
                H,
                eps,
                H**-0.5,
                MAXB=_pow2(n),
                HAS_EXT=extra is not None,
                K=k,
                KP=_pow2(k),
                BLOCK_H=BR_FWD_CONFIG[0],
                num_warps=BR_FWD_CONFIG[1],
            )
        ctx.save_for_backward(blk, ext, par, q)
        ctx.meta = (n, k, H, tokens, eps, stride_bt, stride_bn, stride_e, stride_p, extra is not None)
        ctx.shapes = (blocks.shape, blocks.dtype, None if extra is None else (extra.shape, extra.dtype), partial.shape)
        return out

    @staticmethod
    def backward(ctx, dout):
        blk, ext, par, q = ctx.saved_tensors
        n, k, H, tokens, eps, stride_bt, stride_bn, stride_e, stride_p, has_ext = ctx.meta
        blocks_shape, blocks_dtype, extra_meta, partial_shape = ctx.shapes
        dout = dout.contiguous()
        device = dout.device
        dblk = torch.empty((*blocks_shape[:-2], n, H), device=device, dtype=blocks_dtype) if n else None
        dpar = torch.empty(partial_shape, device=device, dtype=par.dtype)
        dext = torch.empty(extra_meta[0], device=device, dtype=extra_meta[1]) if has_ext else None
        block_h, warps = BR_BWD_CONFIG if k == 1 else BR_BWD_MULTI_CONFIG
        if tokens:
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
                dout,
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
                num_warps=warps,
            )
        if dblk is None:
            dblk = torch.zeros(blocks_shape, device=device, dtype=blocks_dtype)
        return dblk, dext, dpar, None, None


def block_residual(
    blocks: torch.Tensor,
    extra: torch.Tensor | None,
    partial: torch.Tensor,
    query: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """``[*lead, K, H]`` fp32: each of ``query``'s ``K`` rows attends, softmax over the stack, to the unweighted-RMS-
    normalized fp32 stack ``[blocks..., extra, partial]`` (``blocks`` ``[*lead, n, H]``, ``extra`` and ``partial``
    ``[*lead, H]``), with logits scaled by ``H ** -0.5``. ``query`` is frozen."""
    query = query.reshape(-1, partial.shape[-1])
    return _BlockResidual.apply(blocks, extra, partial, query, float(eps))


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
    def forward(ctx, x, weight, add):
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
        dadd = gb.view(b, seq, c).to(add_dtype) if has_add else None
        return dx.view(b, seq, c), None, dadd


class _ConvResidualOut(torch.autograd.Function):
    """``(residual + ShortConvolution(x).float()).to(x.dtype)``."""

    @staticmethod
    def forward(ctx, x, weight, residual):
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
        return dx.view(b, seq, c), None, g.view(b, seq, c).to(r_dtype)


def conv_residual_fp32(x: torch.Tensor, weight: torch.Tensor, add: torch.Tensor | None) -> torch.Tensor:
    """``x`` ``[B, S, C]``, ``weight`` ``[C, K]`` (frozen): fp32 ``add.float() + y.float()`` where ``y`` is the short
    convolution's output at ``x``'s dtype, ``((conv(x) + x) / sqrt(K + 1))``; ``y.float()`` alone without ``add``."""
    return _ConvResidualFp32.apply(x, weight, add)


def conv_residual_out(x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    """``(residual + y.float()).to(x.dtype)`` for the short convolution's output ``y`` at ``x``."""
    return _ConvResidualOut.apply(x, weight, residual)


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
    STATS: tl.constexpr,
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
    else:
        y = v * tl.rsqrt(tl.sum(v * v, axis=1) / HD + eps)[:, None]
    if STATS:
        # What a lean backward rebuilds the normed vector from, with the output: the L2 norm, or the reciprocal RMS.
        if NORM == 0:
            tl.store(stat_ptr + r, tl.sqrt(tl.sum(v * v, axis=1)), mask=rm)
        else:
            tl.store(stat_ptr + r, tl.rsqrt(tl.sum(v * v, axis=1) / HD + eps), mask=rm)
    if HAS_PS:
        ps = tl.load(ps_ptr + tok, mask=rm, other=1.0)
        y = y.to(tl.bfloat16).to(tl.float32) * ps[:, None]
    tl.store(out_ptr + base, y.to(out_ptr.dtype.element_ty), mask=m2)


@triton.jit
def _head_norm_bwd_kernel(
    x_ptr,
    w_ptr,
    dyn_ptr,
    scale_ptr,
    ps_ptr,
    dout_ptr,
    dx_ptr,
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
    FROM_OUT: tl.constexpr,
):
    """``FROM_OUT`` (a lean node, no convolution): ``x_ptr`` is the forward's output and ``stat_ptr`` its per-row L2
    norm (the L2 clip): the scaled vector the norm read is rebuilt as output / factor instead of from the input."""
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
    if FROM_OUT:
        stat = tl.load(stat_ptr + r, mask=rm, other=1.0)
        v = x / tl.minimum(thr / (stat + 1e-6), 1.0)[:, None]
        if HAS_PS:
            ps0 = tl.load(ps_ptr + tok, mask=rm, other=1.0)
            v = v / tl.where(ps0 != 0.0, ps0, 1.0)[:, None]
    elif DYN:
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
        if FROM_OUT:
            v = v + 0.0  # already the scaled vector
        else:
            v = v * sc
    dy = tl.load(dout_ptr + base, mask=m2, other=0.0).to(tl.float32)
    if HAS_PS:
        ps = tl.load(ps_ptr + tok, mask=rm, other=1.0)
        dy = (dy * ps[:, None]).to(tl.bfloat16).to(tl.float32)
    if NORM == 0:
        if FROM_OUT:
            nrm = stat
        else:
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
def _rms_cast_fwd_kernel(x_ptr, sx, w_ptr, out_ptr, H, eps, BLOCK_H: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    hh = tl.arange(0, BLOCK_H)
    hm = hh < H
    x = tl.load(x_ptr + t * sx + hh, mask=hm, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + hh, mask=hm, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    tl.store(out_ptr + t * H + hh, (w * (x * r)).to(out_ptr.dtype.element_ty), mask=hm)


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
    def forward(ctx, x, weight, eps, out_dtype):
        H = x.shape[-1]
        tokens = x.numel() // H
        x2, sx = _token_rows(x, tokens)
        out = torch.empty((*x.shape[:-1], H), device=x.device, dtype=out_dtype)
        if tokens:
            _rms_cast_fwd_kernel[(tokens,)](x2, sx, weight, out, H, eps, BLOCK_H=triton.next_power_of_2(H), num_warps=4)
        ctx.save_for_backward(x2, weight)
        ctx.meta = (sx, H, tokens, eps, x.shape, x.dtype)
        return out

    @staticmethod
    def backward(ctx, dout):
        x2, weight = ctx.saved_tensors
        sx, H, tokens, eps, shape, dtype = ctx.meta
        dout = dout.contiguous()
        dx = torch.empty(shape, device=dout.device, dtype=dtype)
        if tokens:
            _rms_cast_bwd_kernel[(tokens,)](
                x2, sx, weight, dout, dx, H, eps, BLOCK_H=triton.next_power_of_2(H), num_warps=4
            )
        return dx, None, None, None


def rms_norm_cast(x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """``(weight * (x.float() * rsqrt(mean(x.float() ** 2) + eps))).to(out_dtype)`` (the weighted RMS norm then the
    cast, one pass each way); ``weight`` frozen."""
    return _RmsNormCast.apply(x, weight, float(eps), out_dtype)


def _head_block_rows(hd: int) -> int:
    return max(1, 2048 // hd)


class _HeadNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, conv_w, dyn, scale, pscale, heads, norm, thr, eps, lean):
        b, seq, c = x.shape
        hd = c // heads
        x2 = x.reshape(-1, c)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        # Lean (a kept call of a memory-tight shape): the node holds its output, which the attention holds anyway,
        # and each row's L2 norm instead of its input, and its backward rebuilds the scaled vector from them.
        lean = bool(lean) and conv_w is None and dyn is None and norm == NORM_L2_CLIP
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
        stat = torch.empty(rows, device=x.device, dtype=torch.float32) if lean else None
        if rows:
            _head_norm_fwd_kernel[(triton.cdiv(rows, block_r),)](
                x2,
                conv_w if conv_w is not None else x2,
                dyn if dyn is not None else x2,
                scale if scale is not None else x2,
                pscale if pscale is not None else x2,
                out,
                stat if lean else x2,
                rows,
                heads,
                seq,
                float(thr),
                float(eps),
                **meta,
                STATS=lean,
                num_warps=4,
            )
        result = out.view(b, seq, heads, hd)
        if lean:
            ctx.save_for_backward(result, conv_w, dyn, scale, pscale, stat)
        else:
            ctx.save_for_backward(x2, conv_w, dyn, scale, pscale)
        ctx.meta = (b, seq, c, heads, float(thr), float(eps), meta, lean)
        return result

    @staticmethod
    def backward(ctx, dout):
        b, seq, c, heads, thr, eps, meta, lean = ctx.meta
        if lean:
            result, conv_w, dyn, scale, pscale, stat = ctx.saved_tensors
            x2 = result.reshape(-1, c)
        else:
            x2, conv_w, dyn, scale, pscale = ctx.saved_tensors
            stat = None
        dout = dout.reshape(-1, c)
        if not dout.is_contiguous():
            dout = dout.contiguous()
        dv = torch.empty_like(x2)
        rows = b * seq * heads
        if rows:
            _head_norm_bwd_kernel[(triton.cdiv(rows, meta["BLOCK_R"]),)](
                x2,
                conv_w if conv_w is not None else x2,
                dyn if dyn is not None else x2,
                scale if scale is not None else x2,
                pscale if pscale is not None else x2,
                dout,
                dv,
                stat if lean else x2,
                rows,
                heads,
                seq,
                thr,
                eps,
                **meta,
                FROM_OUT=lean,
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
    lean: bool = False,
) -> torch.Tensor:
    """``[B, S, heads, C / heads]`` at ``x``'s dtype: ``x`` ``[B, S, C]`` through the frozen K/V short convolution
    (``conv_weight`` ``[C, K]``), rounded to ``x``'s dtype, then per head ``* scale`` and the L2 clip at ``threshold``
    (``NORM_L2_CLIP``) or the unweighted RMS norm (``NORM_RMS``), then, rounded, ``* position_scale`` per token
    (``[B * S]`` fp32, the log scaling).

    With ``dynamic_weight`` (``[B, S, heads * K]``, the dynamic short convolution's per-token taps), ``conv_weight``
    is its static ``[K, C]`` weight and the convolution is ``(sum_j x[t - j] * (static[j] + dynamic[t, head, j]) +
    x[t]) / sqrt(2K + 1)``; the dynamic taps get their gradient. ``lean`` (the L2 clip without a convolution): the
    node holds its output and the rows' norms instead of ``x`` (the gradient's rounding differs)."""
    return _HeadNorm.apply(
        x, conv_weight, dynamic_weight, scale, position_scale, int(heads), int(norm), threshold, eps, bool(lean)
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
def _msg_normcat_bwd_kernel(h_ptr, sh, m_ptr, sm, d_ptr, dh_ptr, dm_ptr, H, eps, BLOCK_H: tl.constexpr):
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
                h2, sh, m2, sm, dout, dh, dm, H, eps, BLOCK_H=triton.next_power_of_2(H), num_warps=8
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


# ----------------------------------------------------------------------------------------------------------------------
# The whole message gate with the weighted norm and cast after it, as one node that holds only its inputs
# ----------------------------------------------------------------------------------------------------------------------


def _message_combined(low, stacked, h2, sh, m2, sm, H: int, tokens: int):
    """``(fg, combined)``: the gate projections ``low @ stacked.T`` (``[tokens, 2H]``) and the fp32 combine of them
    with ``h`` and ``m``, as :func:`message_combine` computes it."""
    fg = torch.mm(low, stacked.t())
    combined = torch.empty((tokens, H), device=low.device, dtype=torch.float32)
    grid = (tokens, triton.cdiv(H, _COMBINE_BLOCK))
    _msg_combine_fwd_kernel[grid](fg, h2, sh, m2, sm, combined, H, BLOCK_H=_COMBINE_BLOCK, num_warps=4)
    return fg, combined


class LazyResidual:
    """A :func:`block_residual` output that its consumers do not hold from the forward: the first of ``uses``
    consumers to run its backward rebuilds it from the inputs (which the residual's own node holds anyway), the same
    kernel on the same values, and the last one drops it. ``rows(row, tokens)`` is one query's ``[*lead, H]`` states
    as :func:`_token_rows` hands them to a kernel."""

    __slots__ = ("_inputs", "_uses", "_left", "_value")

    def __init__(self, blocks, extra, partial, query, eps, uses: int):
        self._inputs = (blocks, extra, partial, query, eps)
        self._uses = uses
        self._left = 0
        self._value = None

    def rows(self, row: int, tokens: int) -> tuple[torch.Tensor, int]:
        if self._value is None:
            blocks, extra, partial, query, eps = self._inputs
            with torch.no_grad():
                self._value = block_residual(
                    blocks.detach(), None if extra is None else extra.detach(), partial.detach(), query.detach(), eps
                )
            self._left = self._uses
        value = self._value
        self._left -= 1
        if self._left <= 0:
            self._value = None
        return _token_rows(value.select(-2, row), tokens)


@triton.jit
def _msg_normcat_bwd_acc_kernel(h_ptr, sh, m_ptr, sm, d_ptr, dh_ptr, dm_ptr, H, eps, BLOCK_H: tl.constexpr):
    """:func:`_msg_normcat_bwd_kernel` adding its gradients to the ones already at ``dh`` and ``dm`` (the combine's):
    the sum autograd makes of the two, without its two passes over each."""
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
    tl.store(dh_ptr + t * H + hh, tl.load(dh_ptr + t * H + hh, mask=hm, other=0.0) + gh, mask=hm)
    tl.store(dm_ptr + t * H + hh, tl.load(dm_ptr + t * H + hh, mask=hm, other=0.0) + gm, mask=hm)


class _LeanMessageGate(torch.autograd.Function):
    """``rms_norm_cast(message_combine(stacked(down(message_norm_cat(h, m))), h, m))`` through the same kernels and
    GEMMs in the same order, as one node whose backward sums each input's two gradients (the combine's and the norm's)
    in the norm kernel. ``lean``: it holds ``h``, ``m`` and the rank-``r`` gate activations alone and rebuilds the
    ``[tokens, 2H]`` gate projections and the fp32 combined state in the backward (one GEMM and one kernel) instead of
    holding both from the forward: 18.4 kB a token and gate less in a decoder call that keeps its activations.
    ``h_lazy`` / ``m_lazy`` (``(LazyResidual, row)`` or None): ``h`` / ``m`` is that residual's row and is rebuilt in
    the backward too instead of held."""

    @staticmethod
    def forward(ctx, h, m, down, stacked, norm_weight, gate_eps, norm_eps, out_dtype, lean, h_lazy, m_lazy):
        H = h.shape[-1]
        tokens = h.numel() // H
        h2, sh = _token_rows(h, tokens)
        m2, sm = _token_rows(m, tokens)
        block = triton.next_power_of_2(H)
        out = torch.empty((*h.shape[:-1], H), device=h.device, dtype=out_dtype)
        low = torch.empty((tokens, down.shape[0]), device=h.device, dtype=stacked.dtype)
        fg = combined = None
        if tokens:
            gate_in = torch.empty((tokens, 2 * H), device=h.device, dtype=down.dtype)
            _msg_normcat_fwd_kernel[(tokens,)](h2, sh, m2, sm, gate_in, H, gate_eps, BLOCK_H=block, num_warps=8)
            low = torch.mm(gate_in, down.t()).to(stacked.dtype)
            del gate_in
            fg, combined = _message_combined(low, stacked, h2, sh, m2, sm, H, tokens)
            _rms_cast_fwd_kernel[(tokens,)](combined, H, norm_weight, out, H, norm_eps, BLOCK_H=block, num_warps=4)
        ctx.save_for_backward(
            h2 if h_lazy is None else None,
            m2 if m_lazy is None else None,
            low,
            down,
            stacked,
            norm_weight,
            None if lean else fg,
            None if lean else combined,
        )
        ctx.lazy = (h_lazy, m_lazy)
        ctx.meta = (sh, sm, H, tokens, gate_eps, norm_eps, h.shape, h.dtype, m.dtype)
        return out

    @staticmethod
    def backward(ctx, d_out):
        h2, m2, low, down, stacked, norm_weight, fg, combined = ctx.saved_tensors
        sh, sm, H, tokens, gate_eps, norm_eps, shape, h_dtype, m_dtype = ctx.meta
        h_lazy, m_lazy = ctx.lazy
        if h_lazy is not None:
            h2, sh = h_lazy[0].rows(h_lazy[1], tokens)
        if m_lazy is not None:
            m2, sm = m_lazy[0].rows(m_lazy[1], tokens)
        device = d_out.device
        dh = torch.empty(shape, device=device, dtype=torch.float32)
        dm = torch.empty(shape, device=device, dtype=torch.float32)
        if tokens:
            block = triton.next_power_of_2(H)
            d_out = d_out.contiguous()
            if fg is None:
                fg, combined = _message_combined(low, stacked, h2, sh, m2, sm, H, tokens)
            d_combined = torch.empty((tokens, H), device=device, dtype=torch.float32)
            _rms_cast_bwd_kernel[(tokens,)](
                combined, H, norm_weight, d_out, d_combined, H, norm_eps, BLOCK_H=block, num_warps=4
            )
            del combined
            dfg = torch.empty_like(fg)
            grid = (tokens, triton.cdiv(H, _COMBINE_BLOCK))
            _msg_combine_bwd_kernel[grid](
                fg, h2, sh, m2, sm, d_combined, dfg, dh, dm, H, BLOCK_H=_COMBINE_BLOCK, num_warps=4
            )
            del fg, d_combined
            d_low = torch.mm(dfg, stacked).to(down.dtype)
            del dfg
            d_gate_in = torch.mm(d_low, down)
            # The norm's gradients added to the combine's, as autograd adds the two consumers' gradients of h (and
            # of m) in that order, here in the norm's own kernel.
            _msg_normcat_bwd_acc_kernel[(tokens,)](
                h2, sh, m2, sm, d_gate_in, dh, dm, H, gate_eps, BLOCK_H=block, num_warps=8
            )
        return dh.to(h_dtype), dm.to(m_dtype), None, None, None, None, None, None, None, None, None


def lean_message_gate(
    h: torch.Tensor,
    m: torch.Tensor,
    down: torch.Tensor,
    stacked: torch.Tensor,
    norm_weight: torch.Tensor,
    gate_eps: float,
    norm_eps: float,
    out_dtype: torch.dtype,
    lean: bool = True,
    h_lazy: tuple | None = None,
    m_lazy: tuple | None = None,
) -> torch.Tensor:
    """``(norm_weight * rms(c)).to(out_dtype)`` for the message gate's ``c = (1 - tanh(F g)) * h + tanh(M g) * m`` with
    ``g = down([rms(h) | rms(m)])`` and ``stacked = [F; M]``: the gate, the weighted RMS norm and the cast as one node
    (:class:`_LeanMessageGate`). ``down``, ``stacked`` and ``norm_weight`` frozen."""
    return _LeanMessageGate.apply(
        h, m, down, stacked, norm_weight, float(gate_eps), float(norm_eps), out_dtype, bool(lean), h_lazy, m_lazy
    )


class _LeanRmsNormCast(torch.autograd.Function):
    """:func:`rms_norm_cast` of one row of a :class:`LazyResidual`, which the backward rebuilds instead of holding
    its fp32 input from the forward."""

    @staticmethod
    def forward(ctx, x, weight, eps, out_dtype, lazy):
        H = x.shape[-1]
        tokens = x.numel() // H
        x2, sx = _token_rows(x, tokens)
        out = torch.empty((*x.shape[:-1], H), device=x.device, dtype=out_dtype)
        if tokens:
            _rms_cast_fwd_kernel[(tokens,)](x2, sx, weight, out, H, eps, BLOCK_H=triton.next_power_of_2(H), num_warps=4)
        ctx.save_for_backward(weight)
        ctx.lazy = lazy
        ctx.meta = (H, tokens, eps, x.shape, x.dtype)
        return out

    @staticmethod
    def backward(ctx, dout):
        (weight,) = ctx.saved_tensors
        H, tokens, eps, shape, dtype = ctx.meta
        dout = dout.contiguous()
        dx = torch.empty(shape, device=dout.device, dtype=dtype)
        if tokens:
            x2, sx = ctx.lazy[0].rows(ctx.lazy[1], tokens)
            _rms_cast_bwd_kernel[(tokens,)](
                x2, sx, weight, dout, dx, H, eps, BLOCK_H=triton.next_power_of_2(H), num_warps=4
            )
        return dx, None, None, None, None


def lean_rms_norm_cast(
    x: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype, lazy: tuple
) -> torch.Tensor:
    """:func:`rms_norm_cast` where ``x`` is row ``lazy[1]`` of the :class:`LazyResidual` ``lazy[0]``."""
    return _LeanRmsNormCast.apply(x, weight, float(eps), out_dtype, lazy)
