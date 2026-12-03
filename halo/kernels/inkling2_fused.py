"""Fused kernels for the elementwise and reduction chains of Inkling 2's and Inkling-2-Mini's decoder layers, each a
forward and a hand-written backward in one launch apiece, computing in fp32 what the eager modules compute in fp32 and
rounding where they round:

- :func:`block_residual`: ``Inkling2BlockAttentionResidual`` / ``Inkling2LoopMessageAttentionResidual``, the unweighted
  RMS norm of the stacked block states, the learned-query logits, the softmax over the blocks and the weighted sum.
- :func:`norm_cat` and :func:`gate_blend`: the two ends of ``Inkling2LoopMessageGate`` around its three projections.
- :func:`short_conv`: ``Inkling2ShortConvolution`` on a row holding one document, the depthwise causal taps, the
  residual and the scale.

A backward keeps no intermediate: it reads the forward's inputs again. Every kernel takes frozen parameters only
(queries, convolution taps), so no parameter gradient is formed."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.env import inkling2_row_block

FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
# Columns a per-token program reads per tile (``HALO_INKLING2_ROW_BLOCK``).
_ROW_BLOCK = inkling2_row_block()
# Rows of the stacked tile: up to seven finished blocks and the partial one.
_MAX_STACKED = 8
_MAX_QUERIES = 4
_FLAT_BLOCK = 1024
_CONV_BLOCK_T = 16
_CONV_BLOCK_C = 256


# ------------------------------------------------------------------------------------- block / message residual
@triton.jit
def _stacked_rows(blocks_ptr, partial_ptr, tok, blocks_stride, hidden, n_blocks, start, NBP: tl.constexpr,
                  BLOCK: tl.constexpr):
    """One column tile of a token's stacked states in fp32: its ``n_blocks`` block rows, then the partial row; rows
    past it are zero."""
    rows = tl.arange(0, NBP)
    cols = start + tl.arange(0, BLOCK)
    cmask = cols < hidden
    block_mask = (rows < n_blocks)[:, None] & cmask[None, :]
    xb = tl.load(
        blocks_ptr + tok * blocks_stride + rows[:, None] * hidden + cols[None, :], mask=block_mask, other=0.0
    ).to(tl.float32)
    xp = tl.load(partial_ptr + tok * hidden + cols, mask=cmask, other=0.0).to(tl.float32)
    x = tl.where((rows == n_blocks)[:, None], xp[None, :], xb)
    return x, cols, cmask


@triton.jit
def _softmax_over_rows(logits, valid):
    logits = tl.where(valid, logits, float("-inf"))
    e = tl.exp(logits - tl.max(logits, axis=0))
    return e / tl.sum(e, axis=0)


@triton.jit(do_not_specialize=["blocks_stride", "n_blocks"])
def _block_residual_fwd_kernel(
    blocks_ptr, partial_ptr, query_ptr, out_ptr, blocks_stride, hidden, n_blocks, inv_hidden, eps, scale,
    NBP: tl.constexpr, NQ: tl.constexpr, BLOCK: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, NBP)
    valid = rows <= n_blocks
    ss = tl.zeros((NBP,), dtype=tl.float32)
    d0 = tl.zeros((NBP,), dtype=tl.float32)
    d1 = tl.zeros((NBP,), dtype=tl.float32)
    d2 = tl.zeros((NBP,), dtype=tl.float32)
    d3 = tl.zeros((NBP,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        x, cols, cmask = _stacked_rows(blocks_ptr, partial_ptr, tok, blocks_stride, hidden, n_blocks, start, NBP, BLOCK)
        ss += tl.sum(x * x, axis=1)
        d0 += tl.sum(x * tl.load(query_ptr + cols, mask=cmask, other=0.0)[None, :], axis=1)
        if NQ > 1:
            d1 += tl.sum(x * tl.load(query_ptr + hidden + cols, mask=cmask, other=0.0)[None, :], axis=1)
        if NQ > 2:
            d2 += tl.sum(x * tl.load(query_ptr + 2 * hidden + cols, mask=cmask, other=0.0)[None, :], axis=1)
        if NQ > 3:
            d3 += tl.sum(x * tl.load(query_ptr + 3 * hidden + cols, mask=cmask, other=0.0)[None, :], axis=1)
    # n_j = x_j * r_j; logit_jq = <n_j, query_q> * scale; out_q = sum_j softmax_j(logit_jq) * n_j.
    r = tl.rsqrt(ss * inv_hidden + eps)
    c0 = _softmax_over_rows(d0 * r * scale, valid) * r
    c1 = _softmax_over_rows(d1 * r * scale, valid) * r
    c2 = _softmax_over_rows(d2 * r * scale, valid) * r
    c3 = _softmax_over_rows(d3 * r * scale, valid) * r
    for start in range(0, hidden, BLOCK):
        x, cols, cmask = _stacked_rows(blocks_ptr, partial_ptr, tok, blocks_stride, hidden, n_blocks, start, NBP, BLOCK)
        base = out_ptr + tok * (NQ * hidden) + cols
        tl.store(base, tl.sum(x * c0[:, None], axis=0), mask=cmask)
        if NQ > 1:
            tl.store(base + hidden, tl.sum(x * c1[:, None], axis=0), mask=cmask)
        if NQ > 2:
            tl.store(base + 2 * hidden, tl.sum(x * c2[:, None], axis=0), mask=cmask)
        if NQ > 3:
            tl.store(base + 3 * hidden, tl.sum(x * c3[:, None], axis=0), mask=cmask)


@triton.jit(do_not_specialize=["blocks_stride", "n_blocks", "with_blocks", "with_partial"])
def _block_residual_bwd_kernel(
    blocks_ptr, partial_ptr, query_ptr, grad_ptr, gblocks_ptr, gpartial_ptr, blocks_stride, hidden, n_blocks,
    inv_hidden, eps, scale, with_blocks, with_partial,
    NBP: tl.constexpr, NQ: tl.constexpr, BLOCK: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    rows = tl.arange(0, NBP)
    valid = rows <= n_blocks
    gbase = grad_ptr + tok * (NQ * hidden)
    ss = tl.zeros((NBP,), dtype=tl.float32)
    d0 = tl.zeros((NBP,), dtype=tl.float32)
    d1 = tl.zeros((NBP,), dtype=tl.float32)
    d2 = tl.zeros((NBP,), dtype=tl.float32)
    d3 = tl.zeros((NBP,), dtype=tl.float32)
    a0 = tl.zeros((NBP,), dtype=tl.float32)
    a1 = tl.zeros((NBP,), dtype=tl.float32)
    a2 = tl.zeros((NBP,), dtype=tl.float32)
    a3 = tl.zeros((NBP,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        x, cols, cmask = _stacked_rows(blocks_ptr, partial_ptr, tok, blocks_stride, hidden, n_blocks, start, NBP, BLOCK)
        ss += tl.sum(x * x, axis=1)
        d0 += tl.sum(x * tl.load(query_ptr + cols, mask=cmask, other=0.0)[None, :], axis=1)
        a0 += tl.sum(x * tl.load(gbase + cols, mask=cmask, other=0.0)[None, :], axis=1)
        if NQ > 1:
            d1 += tl.sum(x * tl.load(query_ptr + hidden + cols, mask=cmask, other=0.0)[None, :], axis=1)
            a1 += tl.sum(x * tl.load(gbase + hidden + cols, mask=cmask, other=0.0)[None, :], axis=1)
        if NQ > 2:
            d2 += tl.sum(x * tl.load(query_ptr + 2 * hidden + cols, mask=cmask, other=0.0)[None, :], axis=1)
            a2 += tl.sum(x * tl.load(gbase + 2 * hidden + cols, mask=cmask, other=0.0)[None, :], axis=1)
        if NQ > 3:
            d3 += tl.sum(x * tl.load(query_ptr + 3 * hidden + cols, mask=cmask, other=0.0)[None, :], axis=1)
            a3 += tl.sum(x * tl.load(gbase + 3 * hidden + cols, mask=cmask, other=0.0)[None, :], axis=1)
    r = tl.rsqrt(ss * inv_hidden + eps)
    # Per query q: w_j the softmax weights, <g_q, n_j> = a_j * r_j, and the logits' gradient
    # dl_j = w_j * (<g_q, n_j> - sum_i w_i <g_q, n_i>), here times ``scale`` (its coefficient on the query).
    w0 = _softmax_over_rows(d0 * r * scale, valid)
    an0 = a0 * r
    dl0 = w0 * (an0 - tl.sum(w0 * an0, axis=0)) * scale
    xdn = w0 * a0 + dl0 * d0
    w1 = _softmax_over_rows(d1 * r * scale, valid)
    an1 = a1 * r
    dl1 = w1 * (an1 - tl.sum(w1 * an1, axis=0)) * scale
    w2 = _softmax_over_rows(d2 * r * scale, valid)
    an2 = a2 * r
    dl2 = w2 * (an2 - tl.sum(w2 * an2, axis=0)) * scale
    w3 = _softmax_over_rows(d3 * r * scale, valid)
    an3 = a3 * r
    dl3 = w3 * (an3 - tl.sum(w3 * an3, axis=0)) * scale
    if NQ > 1:
        xdn += w1 * a1 + dl1 * d1
    if NQ > 2:
        xdn += w2 * a2 + dl2 * d2
    if NQ > 3:
        xdn += w3 * a3 + dl3 * d3
    # dn_j = sum_q (w_jq g_q + dl_jq query_q); dx_j = r_j dn_j - x_j r_j^3 <x_j, dn_j> / hidden.
    coef = r * r * r * inv_hidden * xdn
    for start in range(0, hidden, BLOCK):
        x, cols, cmask = _stacked_rows(blocks_ptr, partial_ptr, tok, blocks_stride, hidden, n_blocks, start, NBP, BLOCK)
        q0 = tl.load(query_ptr + cols, mask=cmask, other=0.0)
        g0 = tl.load(gbase + cols, mask=cmask, other=0.0)
        dn = w0[:, None] * g0[None, :] + dl0[:, None] * q0[None, :]
        if NQ > 1:
            q1 = tl.load(query_ptr + hidden + cols, mask=cmask, other=0.0)
            g1 = tl.load(gbase + hidden + cols, mask=cmask, other=0.0)
            dn += w1[:, None] * g1[None, :] + dl1[:, None] * q1[None, :]
        if NQ > 2:
            q2 = tl.load(query_ptr + 2 * hidden + cols, mask=cmask, other=0.0)
            g2 = tl.load(gbase + 2 * hidden + cols, mask=cmask, other=0.0)
            dn += w2[:, None] * g2[None, :] + dl2[:, None] * q2[None, :]
        if NQ > 3:
            q3 = tl.load(query_ptr + 3 * hidden + cols, mask=cmask, other=0.0)
            g3 = tl.load(gbase + 3 * hidden + cols, mask=cmask, other=0.0)
            dn += w3[:, None] * g3[None, :] + dl3[:, None] * q3[None, :]
        dx = r[:, None] * dn - x * coef[:, None]
        if with_blocks:
            tl.store(
                gblocks_ptr + tok * (n_blocks * hidden) + rows[:, None] * hidden + cols[None, :],
                dx,
                mask=(rows < n_blocks)[:, None] & cmask[None, :],
            )
        if with_partial:
            partial_row = tl.sum(tl.where((rows == n_blocks)[:, None], dx, 0.0), axis=0)
            tl.store(gpartial_ptr + tok * hidden + cols, partial_row, mask=cmask)


def _token_rows(blocks: torch.Tensor) -> tuple[torch.Tensor, int]:
    """``blocks`` ``[..., n_blocks, hidden]`` as ``[tokens, n_blocks, hidden]`` with each token's rows contiguous, and
    the elements between two tokens: a slice along the block axis is read in place."""
    n_blocks, hidden = blocks.shape[-2:]
    try:
        flat = blocks.view(-1, n_blocks, hidden)
    except RuntimeError:
        flat = blocks.reshape(-1, n_blocks, hidden)
    if flat.stride(2) != 1 or flat.stride(1) != hidden or (flat.shape[0] > 1 and flat.stride(0) < n_blocks * hidden):
        flat = flat.contiguous()
    return flat, flat.stride(0) if flat.shape[0] > 1 else n_blocks * hidden


def _rows(tensor: torch.Tensor, width: int) -> torch.Tensor:
    flat = tensor.reshape(-1, width)
    return flat if flat.is_contiguous() else flat.contiguous()


def can_fuse_block_residual(blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor) -> bool:
    """Whether :func:`block_residual` takes ``[..., n_blocks, hidden]`` block states, the ``[..., hidden]`` partial
    state and ``[queries, hidden]`` frozen fp32 queries."""
    return (
        blocks.is_cuda
        and blocks.dim() >= 3
        and 1 <= blocks.shape[-2] < _MAX_STACKED
        and blocks.numel() > 0
        and blocks.dtype in FLOAT_DTYPES
        and partial.dtype in FLOAT_DTYPES
        and partial.shape == (*blocks.shape[:-2], blocks.shape[-1])
        and query.dim() == 2
        and 1 <= query.shape[0] <= _MAX_QUERIES
        and query.shape[1] == blocks.shape[-1]
        and query.dtype == torch.float32
        and not query.requires_grad
    )


class _BlockResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, blocks, partial, query, eps):
        n_blocks, hidden = blocks.shape[-2:]
        queries = query.shape[0]
        flat, stride = _token_rows(blocks)
        part = _rows(partial, hidden)
        query = query.contiguous()
        tokens = part.shape[0]
        out = torch.empty((tokens, queries, hidden), device=blocks.device, dtype=torch.float32)
        _block_residual_fwd_kernel[(tokens,)](
            flat, part, query, out, stride, hidden, n_blocks, 1.0 / hidden, float(eps), hidden**-0.5,
            NBP=_MAX_STACKED, NQ=queries, BLOCK=_ROW_BLOCK, num_warps=4,
        )
        ctx.save_for_backward(blocks, partial, query)
        ctx.eps = float(eps)
        return out.view(*partial.shape[:-1], queries, hidden)

    @staticmethod
    def backward(ctx, grad_out):
        blocks, partial, query = ctx.saved_tensors
        n_blocks, hidden = blocks.shape[-2:]
        queries = query.shape[0]
        flat, stride = _token_rows(blocks)
        part = _rows(partial, hidden)
        tokens = part.shape[0]
        grad = grad_out.reshape(tokens, queries, hidden)
        if grad.dtype != torch.float32 or not grad.is_contiguous():
            grad = grad.to(torch.float32).contiguous()
        with_blocks, with_partial = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        gblocks = gpartial = None
        if with_blocks:
            gblocks = torch.empty((tokens, n_blocks, hidden), device=blocks.device, dtype=blocks.dtype)
        if with_partial:
            gpartial = torch.empty((tokens, hidden), device=blocks.device, dtype=partial.dtype)
        if with_blocks or with_partial:
            _block_residual_bwd_kernel[(tokens,)](
                flat, part, query, grad, gblocks if with_blocks else flat, gpartial if with_partial else part,
                stride, hidden, n_blocks, 1.0 / hidden, ctx.eps, hidden**-0.5, int(with_blocks), int(with_partial),
                NBP=_MAX_STACKED, NQ=queries, BLOCK=_ROW_BLOCK, num_warps=4,
            )
        return (
            gblocks.view(blocks.shape) if with_blocks else None,
            gpartial.view(partial.shape) if with_partial else None,
            None,
            None,
        )


def block_residual(blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float) -> torch.Tensor:
    """``[..., queries, hidden]`` fp32: each query's attention over the unweighted-RMS-normed block states and partial
    state, ``softmax_j(<n_j, q> / sqrt(hidden))``-weighted. The operands must pass :func:`can_fuse_block_residual`."""
    return _BlockResidual.apply(blocks, partial, query, eps)


# ------------------------------------------------------------------------------------------------- message gate
@triton.jit
def _norm_cat_fwd_kernel(h_ptr, m_ptr, out_ptr, hidden, inv_hidden, eps, BLOCK: tl.constexpr):
    tok = tl.program_id(0).to(tl.int64)
    acc_h = tl.zeros((BLOCK,), dtype=tl.float32)
    acc_m = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        cmask = cols < hidden
        h = tl.load(h_ptr + tok * hidden + cols, mask=cmask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + tok * hidden + cols, mask=cmask, other=0.0).to(tl.float32)
        acc_h += h * h
        acc_m += m * m
    rh = tl.rsqrt(tl.sum(acc_h, axis=0) * inv_hidden + eps)
    rm = tl.rsqrt(tl.sum(acc_m, axis=0) * inv_hidden + eps)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        cmask = cols < hidden
        h = tl.load(h_ptr + tok * hidden + cols, mask=cmask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + tok * hidden + cols, mask=cmask, other=0.0).to(tl.float32)
        tl.store(out_ptr + tok * (2 * hidden) + cols, h * rh, mask=cmask)
        tl.store(out_ptr + tok * (2 * hidden) + hidden + cols, m * rm, mask=cmask)


@triton.jit
def _norm_cat_bwd_kernel(h_ptr, m_ptr, grad_ptr, dh_ptr, dm_ptr, hidden, inv_hidden, eps, BLOCK: tl.constexpr):
    tok = tl.program_id(0).to(tl.int64)
    acc_h = tl.zeros((BLOCK,), dtype=tl.float32)
    acc_m = tl.zeros((BLOCK,), dtype=tl.float32)
    dot_h = tl.zeros((BLOCK,), dtype=tl.float32)
    dot_m = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        cmask = cols < hidden
        h = tl.load(h_ptr + tok * hidden + cols, mask=cmask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + tok * hidden + cols, mask=cmask, other=0.0).to(tl.float32)
        gh = tl.load(grad_ptr + tok * (2 * hidden) + cols, mask=cmask, other=0.0).to(tl.float32)
        gm = tl.load(grad_ptr + tok * (2 * hidden) + hidden + cols, mask=cmask, other=0.0).to(tl.float32)
        acc_h += h * h
        acc_m += m * m
        dot_h += h * gh
        dot_m += m * gm
    rh = tl.rsqrt(tl.sum(acc_h, axis=0) * inv_hidden + eps)
    rm = tl.rsqrt(tl.sum(acc_m, axis=0) * inv_hidden + eps)
    ch = rh * rh * rh * inv_hidden * tl.sum(dot_h, axis=0)
    cm = rm * rm * rm * inv_hidden * tl.sum(dot_m, axis=0)
    for start in range(0, hidden, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        cmask = cols < hidden
        h = tl.load(h_ptr + tok * hidden + cols, mask=cmask, other=0.0).to(tl.float32)
        m = tl.load(m_ptr + tok * hidden + cols, mask=cmask, other=0.0).to(tl.float32)
        gh = tl.load(grad_ptr + tok * (2 * hidden) + cols, mask=cmask, other=0.0).to(tl.float32)
        gm = tl.load(grad_ptr + tok * (2 * hidden) + hidden + cols, mask=cmask, other=0.0).to(tl.float32)
        tl.store(dh_ptr + tok * hidden + cols, rh * gh - h * ch, mask=cmask)
        tl.store(dm_ptr + tok * hidden + cols, rm * gm - m * cm, mask=cmask)


class _NormCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, message, eps, out_dtype):
        hidden = hidden_states.shape[-1]
        h, m = _rows(hidden_states, hidden), _rows(message, hidden)
        tokens = h.shape[0]
        out = torch.empty((tokens, 2 * hidden), device=h.device, dtype=out_dtype)
        if tokens:
            _norm_cat_fwd_kernel[(tokens,)](h, m, out, hidden, 1.0 / hidden, float(eps), BLOCK=_ROW_BLOCK, num_warps=4)
        ctx.save_for_backward(hidden_states, message)
        ctx.eps = float(eps)
        return out.view(*hidden_states.shape[:-1], 2 * hidden)

    @staticmethod
    def backward(ctx, grad_out):
        hidden_states, message = ctx.saved_tensors
        hidden = hidden_states.shape[-1]
        h, m = _rows(hidden_states, hidden), _rows(message, hidden)
        tokens = h.shape[0]
        grad = _rows(grad_out, 2 * hidden)
        dh = torch.empty((tokens, hidden), device=h.device, dtype=hidden_states.dtype)
        dm = torch.empty((tokens, hidden), device=h.device, dtype=message.dtype)
        if tokens:
            _norm_cat_bwd_kernel[(tokens,)](
                h, m, grad, dh, dm, hidden, 1.0 / hidden, ctx.eps, BLOCK=_ROW_BLOCK, num_warps=4
            )
        return dh.view(hidden_states.shape), dm.view(message.shape), None, None


def norm_cat(hidden_states: torch.Tensor, message: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    """``cat([rms_norm(hidden_states), rms_norm(message)], -1)`` in ``out_dtype``, both norms unweighted and in
    fp32."""
    return _NormCat.apply(hidden_states, message, eps, out_dtype)


@triton.jit(do_not_specialize=["n"])
def _gate_blend_fwd_kernel(zf_ptr, zm_ptr, h_ptr, m_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    f = tanh(tl.load(zf_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    g = tanh(tl.load(zm_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (1.0 - f) * h + g * m, mask=mask)


@triton.jit(do_not_specialize=["n"])
def _gate_blend_bwd_kernel(
    zf_ptr, zm_ptr, h_ptr, m_ptr, grad_ptr, dzf_ptr, dzm_ptr, dh_ptr, dm_ptr, n, BLOCK: tl.constexpr
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    f = tanh(tl.load(zf_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    g = tanh(tl.load(zm_ptr + offs, mask=mask, other=0.0).to(tl.float32))
    h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    go = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(dzf_ptr + offs, -(go * h) * (1.0 - f * f), mask=mask)
    tl.store(dzm_ptr + offs, (go * m) * (1.0 - g * g), mask=mask)
    tl.store(dh_ptr + offs, go * (1.0 - f), mask=mask)
    tl.store(dm_ptr + offs, go * g, mask=mask)


class _GateBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, forget_logits, message_logits, hidden_states, message):
        operands = [t if t.is_contiguous() else t.contiguous() for t in (forget_logits, message_logits, hidden_states,
                                                                           message)]
        out = torch.empty(hidden_states.shape, device=hidden_states.device, dtype=torch.float32)
        count = out.numel()
        if count:
            _gate_blend_fwd_kernel[(triton.cdiv(count, _FLAT_BLOCK),)](
                *operands, out, count, BLOCK=_FLAT_BLOCK, num_warps=4
            )
        ctx.save_for_backward(*operands)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        zf, zm, h, m = ctx.saved_tensors
        grad = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        dzf, dzm, dh, dm = (torch.empty_like(t) for t in (zf, zm, h, m))
        count = grad.numel()
        if count:
            _gate_blend_bwd_kernel[(triton.cdiv(count, _FLAT_BLOCK),)](
                zf, zm, h, m, grad, dzf, dzm, dh, dm, count, BLOCK=_FLAT_BLOCK, num_warps=4
            )
        return dzf, dzm, dh, dm


def gate_blend(
    forget_logits: torch.Tensor, message_logits: torch.Tensor, hidden_states: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """``(1 - tanh(forget_logits)) * hidden_states + tanh(message_logits) * message`` in fp32, four tensors of one
    shape."""
    return _GateBlend.apply(forget_logits, message_logits, hidden_states, message)


def can_fuse_message_gate(hidden_states: torch.Tensor, message: torch.Tensor) -> bool:
    return (
        hidden_states.is_cuda
        and hidden_states.shape == message.shape
        and hidden_states.dim() >= 2
        and hidden_states.numel() > 0
        and hidden_states.dtype in FLOAT_DTYPES
        and message.dtype in FLOAT_DTYPES
    )


# ------------------------------------------------------------------------- per-head clips and norms, gated output
NORM_L2_CLIP = 0
NORM_RMS = 1
_HEAD_TILE = 2048


@triton.jit(do_not_specialize=["n_rows"])
def _head_norm_fwd_kernel(
    x_ptr, scale_ptr, ps_ptr, out_ptr, n_rows, heads, threshold, eps,
    HD: tl.constexpr, NORM: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_PS: tl.constexpr, BLOCK_R: tl.constexpr,
):
    """One ``[heads, HD]`` row group per token: ``x * scale`` (per head and column), then the L2 clip at ``threshold``
    or the unweighted RMS norm, then (the log scale) rounded and times the token's ``ps``."""
    r = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = r < n_rows
    d = tl.arange(0, HD)
    offs = r[:, None] * HD + d[None, :]
    mask = rm[:, None]
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        x = x * tl.load(scale_ptr + (r % heads)[:, None] * HD + d[None, :], mask=mask, other=0.0).to(tl.float32)
    if NORM == 0:
        norm = tl.sqrt(tl.sum(x * x, axis=1))
        y = x * tl.minimum(threshold / (norm + 1e-6), 1.0)[:, None]
    else:
        y = x * tl.rsqrt(tl.sum(x * x, axis=1) / HD + eps)[:, None]
    if HAS_PS:
        ps = tl.load(ps_ptr + r // heads, mask=rm, other=1.0)
        y = y.to(out_ptr.dtype.element_ty).to(tl.float32) * ps[:, None]
    tl.store(out_ptr + offs, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _head_norm_bwd_kernel(
    x_ptr, scale_ptr, ps_ptr, grad_ptr, dx_ptr, n_rows, heads, threshold, eps,
    HD: tl.constexpr, NORM: tl.constexpr, HAS_SCALE: tl.constexpr, HAS_PS: tl.constexpr, BLOCK_R: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = r < n_rows
    d = tl.arange(0, HD)
    offs = r[:, None] * HD + d[None, :]
    mask = rm[:, None]
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    scale = tl.zeros((BLOCK_R, HD), dtype=tl.float32)
    if HAS_SCALE:
        scale = tl.load(scale_ptr + (r % heads)[:, None] * HD + d[None, :], mask=mask, other=0.0).to(tl.float32)
        x = x * scale
    dy = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_PS:
        ps = tl.load(ps_ptr + r // heads, mask=rm, other=1.0)
        # Back through the rounded intermediate, as the eager cast's backward rounds the gradient.
        dy = (dy * ps[:, None]).to(dx_ptr.dtype.element_ty).to(tl.float32)
    dot = tl.sum(dy * x, axis=1)
    if NORM == 0:
        norm = tl.sqrt(tl.sum(x * x, axis=1))
        den = norm + 1e-6
        ratio = threshold / den
        # d min(ratio, 1) / dx = -threshold / den^2 * x / norm while the clip is active (the bound included).
        active = (ratio <= 1.0) & (norm > 0.0)
        coef = tl.where(active, dot * (-threshold / (den * den)) / tl.where(norm > 0.0, norm, 1.0), 0.0)
        dx = dy * tl.minimum(ratio, 1.0)[:, None] + x * coef[:, None]
    else:
        rstd = tl.rsqrt(tl.sum(x * x, axis=1) / HD + eps)
        dx = rstd[:, None] * dy - x * (rstd * rstd * rstd * dot / HD)[:, None]
    if HAS_SCALE:
        dx = dx * scale
    tl.store(dx_ptr + offs, dx, mask=mask)


def can_fuse_head_norm(states: torch.Tensor, scale: torch.Tensor | None) -> bool:
    """Whether :func:`head_norm` takes ``[..., heads, head_dim]`` states and a frozen ``[heads, head_dim]`` scale."""
    if not (states.is_cuda and states.dim() >= 3 and states.numel() > 0 and states.dtype in FLOAT_DTYPES):
        return False
    head_dim = states.shape[-1]
    if head_dim < 8 or head_dim > 1024 or head_dim & (head_dim - 1):
        return False
    if scale is None:
        return True
    return scale.shape == states.shape[-2:] and scale.dtype in FLOAT_DTYPES and not scale.requires_grad


def _head_rows(states: torch.Tensor) -> torch.Tensor:
    flat = states.reshape(-1, states.shape[-1])
    return flat if flat.is_contiguous() else flat.contiguous()


class _HeadNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, scale, position_scale, norm, threshold, eps):
        heads, head_dim = states.shape[-2:]
        x = _head_rows(states)
        scale = None if scale is None else scale.contiguous()
        out = torch.empty_like(x)
        rows = x.shape[0]
        block = max(1, _HEAD_TILE // head_dim)
        _head_norm_fwd_kernel[(triton.cdiv(rows, block),)](
            x, scale if scale is not None else x, position_scale if position_scale is not None else x, out, rows,
            heads, float(threshold), float(eps), HD=head_dim, NORM=norm, HAS_SCALE=scale is not None,
            HAS_PS=position_scale is not None, BLOCK_R=block, num_warps=4,
        )
        ctx.save_for_backward(states, scale, position_scale)
        ctx.args = (norm, float(threshold), float(eps))
        return out.view(states.shape)

    @staticmethod
    def backward(ctx, grad_out):
        states, scale, position_scale = ctx.saved_tensors
        norm, threshold, eps = ctx.args
        heads, head_dim = states.shape[-2:]
        x, grad = _head_rows(states), _head_rows(grad_out)
        dx = torch.empty_like(x)
        rows = x.shape[0]
        block = max(1, _HEAD_TILE // head_dim)
        _head_norm_bwd_kernel[(triton.cdiv(rows, block),)](
            x, scale if scale is not None else x, position_scale if position_scale is not None else x, grad, dx,
            rows, heads, threshold, eps, HD=head_dim, NORM=norm, HAS_SCALE=scale is not None,
            HAS_PS=position_scale is not None, BLOCK_R=block, num_warps=4,
        )
        return dx.view(states.shape), None, None, None, None, None


def head_norm(
    states: torch.Tensor,
    norm: int,
    *,
    scale: torch.Tensor | None = None,
    position_scale: torch.Tensor | None = None,
    threshold: float = 0.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """``[..., heads, head_dim]`` at ``states``' dtype: per head ``states * scale`` in fp32, then the L2 clip at
    ``threshold`` (:data:`NORM_L2_CLIP`, ``x * min(threshold / (|x| + 1e-6), 1)``) or the unweighted RMS norm
    (:data:`NORM_RMS`); with ``position_scale`` (fp32, one per token) the result is rounded and scaled per token."""
    return _HeadNorm.apply(states, scale, position_scale, norm, threshold, eps)


@triton.jit(do_not_specialize=["n"])
def _gated_fwd_kernel(a_ptr, g_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, a * tl.sigmoid(g), mask=mask)


@triton.jit(do_not_specialize=["n"])
def _gated_bwd_kernel(a_ptr, g_ptr, grad_ptr, da_ptr, dg_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    go = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    tl.store(da_ptr + offs, go * s, mask=mask)
    tl.store(dg_ptr + offs, (go * a) * (s * (1.0 - s)), mask=mask)


class _GatedOutput(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn, gate):
        attn = attn if attn.is_contiguous() else attn.contiguous()
        gate = gate if gate.is_contiguous() else gate.contiguous()
        out = torch.empty_like(attn)
        count = out.numel()
        _gated_fwd_kernel[(triton.cdiv(count, _FLAT_BLOCK),)](attn, gate, out, count, BLOCK=_FLAT_BLOCK, num_warps=4)
        ctx.save_for_backward(attn, gate)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        attn, gate = ctx.saved_tensors
        grad = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        da, dg = torch.empty_like(attn), torch.empty_like(gate)
        count = grad.numel()
        _gated_bwd_kernel[(triton.cdiv(count, _FLAT_BLOCK),)](
            attn, gate, grad, da, dg, count, BLOCK=_FLAT_BLOCK, num_warps=4
        )
        return da, dg


def can_fuse_gated_output(attn: torch.Tensor, gate: torch.Tensor) -> bool:
    return (
        attn.is_cuda
        and attn.shape == gate.shape
        and attn.numel() > 0
        and attn.dtype in FLOAT_DTYPES
        and gate.dtype in FLOAT_DTYPES
    )


def gated_output(attn: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``(attn.float() * sigmoid(gate.float()))`` at ``attn``'s dtype, two tensors of one shape."""
    return _GatedOutput.apply(attn, gate)


# ---------------------------------------------------------------------------------------------- short convolution
@triton.jit(do_not_specialize=["n_tokens", "seq_len"])
def _short_conv_fwd_kernel(
    x_ptr, w_ptr, mask_ptr, out_ptr, n_tokens, seq_len, channels, scale,
    K: tl.constexpr, HAS_MASK: tl.constexpr, ROUND: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """``out[t, c] = (sum_lag w[c, K - 1 - lag] * mask[t - lag] * x[t - lag, c] + x[t, c]) / scale``, a tap reading
    nothing before its row's first token. With ``ROUND`` (taps held in a 16-bit dtype) the convolution's operand and
    its sum are rounded to the taps' dtype, as the eager module's ``conv1d`` at that dtype rounds them."""
    t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    tmask = t < n_tokens
    cmask = c < channels
    pos = t % seq_len
    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    res = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for lag in tl.static_range(K):
        ok = tmask & (pos >= lag)
        x = tl.load(
            x_ptr + (t - lag)[:, None] * channels + c[None, :], mask=ok[:, None] & cmask[None, :], other=0.0
        ).to(tl.float32)
        if lag == 0:
            res = x
        if HAS_MASK:
            x = x * tl.load(mask_ptr + (t - lag), mask=ok, other=0.0)[:, None]
        if ROUND:
            x = x.to(w_ptr.dtype.element_ty).to(tl.float32)
        w = tl.load(w_ptr + c * K + (K - 1 - lag), mask=cmask, other=0.0).to(tl.float32)
        acc += x * w[None, :]
    if ROUND:
        acc = acc.to(w_ptr.dtype.element_ty).to(tl.float32)
    tl.store(out_ptr + t[:, None] * channels + c[None, :], (acc + res) / scale, mask=tmask[:, None] & cmask[None, :])


@triton.jit(do_not_specialize=["n_tokens", "seq_len"])
def _short_conv_bwd_kernel(
    grad_ptr, w_ptr, mask_ptr, out_ptr, n_tokens, seq_len, channels, scale,
    K: tl.constexpr, HAS_MASK: tl.constexpr, ROUND: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr,
):
    """The input gradient of :func:`_short_conv_fwd_kernel`: the scaled output gradient through the residual, plus
    its transposed taps (rounded as the forward rounds, under ``ROUND``)."""
    t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    tmask = t < n_tokens
    cmask = c < channels
    pos = t % seq_len
    acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    res = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for lag in tl.static_range(K):
        ok = tmask & (pos + lag < seq_len)
        g = tl.load(
            grad_ptr + (t + lag)[:, None] * channels + c[None, :], mask=ok[:, None] & cmask[None, :], other=0.0
        ).to(tl.float32) / scale
        if lag == 0:
            res = g
        if ROUND:
            g = g.to(w_ptr.dtype.element_ty).to(tl.float32)
        w = tl.load(w_ptr + c * K + (K - 1 - lag), mask=cmask, other=0.0).to(tl.float32)
        acc += g * w[None, :]
    if ROUND:
        acc = acc.to(w_ptr.dtype.element_ty).to(tl.float32)
    if HAS_MASK:
        acc = acc * tl.load(mask_ptr + t, mask=tmask, other=0.0)[:, None]
    tl.store(out_ptr + t[:, None] * channels + c[None, :], acc + res, mask=tmask[:, None] & cmask[None, :])


def can_fuse_short_conv(hidden_states: torch.Tensor, weight: torch.Tensor, conv_mask: torch.Tensor | None) -> bool:
    """Whether :func:`short_conv` takes ``[batch, seq, channels]`` states, the frozen ``[channels, 1, K]`` depthwise
    taps and, where given, a ``[batch, seq]`` mask."""
    return (
        hidden_states.is_cuda
        and hidden_states.dim() == 3
        and hidden_states.numel() > 0
        and hidden_states.dtype in FLOAT_DTYPES
        and weight.dim() == 3
        and weight.shape[0] == hidden_states.shape[-1]
        and weight.shape[1] == 1
        and 1 <= weight.shape[2] <= 16
        and weight.dtype in FLOAT_DTYPES
        and not weight.requires_grad
        and (conv_mask is None or conv_mask.shape == hidden_states.shape[:2])
    )


def _conv_launch(kernel, source, weight, mask, out, seq_len: int, kernel_size: int):
    tokens, channels = source.shape
    grid = (triton.cdiv(tokens, _CONV_BLOCK_T), triton.cdiv(channels, _CONV_BLOCK_C))
    kernel[grid](
        source, weight, mask if mask is not None else weight, out, tokens, seq_len, channels,
        math.sqrt(kernel_size + 1), K=kernel_size, HAS_MASK=mask is not None, ROUND=weight.dtype != torch.float32,
        BLOCK_T=_CONV_BLOCK_T, BLOCK_C=_CONV_BLOCK_C, num_warps=4,
    )
    return out


class _ShortConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, weight, conv_mask):
        _, seq_len, channels = hidden_states.shape
        kernel_size = weight.shape[-1]
        x = _rows(hidden_states, channels)
        taps = weight.reshape(channels, kernel_size).contiguous()
        mask = None if conv_mask is None else conv_mask.to(torch.float32).reshape(-1).contiguous()
        out = _conv_launch(_short_conv_fwd_kernel, x, taps, mask, torch.empty_like(x), seq_len, kernel_size)
        ctx.save_for_backward(taps, mask)
        ctx.seq_len = seq_len
        return out.view(hidden_states.shape)

    @staticmethod
    def backward(ctx, grad_out):
        taps, mask = ctx.saved_tensors
        channels, kernel_size = taps.shape
        grad = _rows(grad_out, channels)
        out = _conv_launch(_short_conv_bwd_kernel, grad, taps, mask, torch.empty_like(grad), ctx.seq_len, kernel_size)
        return out.view(grad_out.shape), None, None


def short_conv(hidden_states: torch.Tensor, weight: torch.Tensor, conv_mask: torch.Tensor | None) -> torch.Tensor:
    """``(causal_depthwise_conv(mask * x) + x) / sqrt(K + 1)`` in fp32, rounded to ``x``'s dtype. The operands must
    pass :func:`can_fuse_short_conv`."""
    return _ShortConv.apply(hidden_states, weight, conv_mask)
