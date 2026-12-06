"""Mamba-2's chunked scan (SSD) as Triton kernels, forward and backward, in fp32 throughout.

Every packed document scans from a zero state: each token carries its document index (``seq_idx``), and a term
crosses from token ``s`` to token ``l`` only where both read the same index. That is the recurrence the per-document
PyTorch scan in ``halo/models/families/nemotron_h.py`` computes, without splitting the row: the chunks here are cut
from the row's first token, a chunk's boundary changing only the order of fp32 sums.

Letters as the upstream scan: ``b`` batch, ``T`` tokens, ``H`` heads of ``P`` channels, ``G`` groups of ``N`` state
dims. ``x`` [b, T, H, P], ``dt`` [b, T, H] after its softplus, ``B``/``C`` [b, T, G, N], ``A`` [H] < 0, ``D`` [H].
The kernels take ``acs``, the cumulative sum of ``dt * A`` inside each chunk of ``CHUNK`` tokens (zero past ``T``),
and ``decay`` [b, chunks, H], the factor a state entering a chunk keeps at its end: ``exp(acs[last])`` where the
chunk's last token reads the document of the previous chunk's last token, else 0. Both come from differentiable
PyTorch ops, so autograd carries their gradients back to ``dt`` and ``A``.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from halo.env import (
    mamba_fused_dt_prep_enabled,
    mamba_fused_state_pass_enabled,
    mamba_ssd_backward_precision,
    mamba_ssd_precision,
)
from halo.models.attention.tensor_memo import TensorMemo

CHUNK = 64
_PN_BLOCK = 1024
# Launch shapes of the two large backward kernels: the state dims one ``_chunk_bwd_bc`` program takes, and the warps.
_BC_BLOCK_N = 64
# One H100, 16,384 tokens: _chunk_bwd_bc 2.53 ms at 4 warps and Triton's default pipelining, 1.53 at 8 warps and
# one stage (the pipelined loads' shared memory held occupancy down).
_BC_WARPS = 8
_X_WARPS = 4
# Software-pipelining depths (num_stages; None keeps Triton's default) of the backward and forward chunk kernels.
_BC_STAGES = 1
_X_STAGES = None
_FWD_STAGES = None
_FWD_WARPS = 4
_PASS_WARPS = 4
# The fused state kernels (``_chunk_state_pass_fwd``, ``_dstate_pass_bwd``): one program per head and block of state
# dims walks the chunks in order, so the chunks' own states never round-trip through memory.
_FUSED_STATE_FWD = mamba_fused_state_pass_enabled()
_FUSED_STATE_BWD = _FUSED_STATE_FWD
_STATE_BLOCK_N = 32
_STATE_WARPS = 4
_STATE_STAGES = 2


def _stages(value) -> dict:
    return {} if value is None else {"num_stages": value}


@functools.cache
def _flat_scalar_sum(device_index: int) -> bool:
    """Blackwell (sm_100+): Triton 3.6's ``TritonNvidiaGPUOptimizeTMemLayoutsPass`` aborts on nested 2D->1D->0D
    reductions over TMEM-derived tensors (``SliceEncodingAttr`` requires parent rank >= 2). Single 2D->0D sums avoid
    the crash on sm_100+ while leaving Hopper (sm_90) PTX/cubin bit-identical; on sm_100+ the fp32 reduction order of
    those three scalar sums differs by rounding only."""
    return torch.cuda.get_device_capability(device_index)[0] >= 10


# torch's softplus threshold (beta 1): above it the input passes through.
_SOFTPLUS_THRESHOLD = tl.constexpr(20.0)


def _precision() -> str:
    """``split`` and ``tf32x3`` keep the products at fp32's accuracy: against the PyTorch scan, 2e-7 on the output and
    5e-5 on the gradients at 4,096 tokens, the same as ``ieee``."""
    return mamba_ssd_precision()


def _backward_precision() -> str:
    """The backward kernels' (:func:`halo.env.mamba_ssd_backward_precision`)."""
    return mamba_ssd_backward_precision()


@triton.jit
def _tf32_head(x):
    """``x`` with its mantissa cut to tf32's ten bits, so tf32 holds it exactly and ``x - head`` is exact in fp32."""
    return (x.to(tl.uint32, bitcast=True) & 0xFFFFE000).to(tl.float32, bitcast=True)


@triton.jit
def _dot(a, b, PREC: tl.constexpr, A_EXACT: tl.constexpr, B_EXACT: tl.constexpr):
    """``a @ b`` with fp32 accumulation. Under ``split`` an operand flagged exact (a bf16 value, which tf32 holds
    exactly) goes in whole and the other as its tf32 head plus the remainder: two tf32 products where ``tf32x3`` takes
    three, and one where both are exact, at the accuracy of ``tf32x3``."""
    if PREC == "split":
        if A_EXACT and B_EXACT:
            return tl.dot(a, b, input_precision="tf32")
        elif A_EXACT:
            head = _tf32_head(b)
            return tl.dot(a, b - head, acc=tl.dot(a, head, input_precision="tf32"), input_precision="tf32")
        elif B_EXACT:
            head = _tf32_head(a)
            return tl.dot(a - head, b, acc=tl.dot(head, b, input_precision="tf32"), input_precision="tf32")
        else:
            return tl.dot(a, b, input_precision="tf32x3")
    else:
        return tl.dot(a, b, input_precision=PREC)


@triton.jit
def _cb_fwd(
    C, B, CB, T, nc,
    s_cb, s_ct, s_cg, s_cn, s_bb, s_bt, s_bg, s_bn,
    G: tl.constexpr, N: tl.constexpr, Q: tl.constexpr, BN: tl.constexpr, PREC: tl.constexpr,
):  # fmt: skip
    c = tl.program_id(0)
    bg = tl.program_id(1)
    b = bg // G
    g = bg % G
    t = c * Q + tl.arange(0, Q)
    valid = t < T
    acc = tl.zeros((Q, Q), dtype=tl.float32)
    for k0 in range(0, N, BN):
        n = k0 + tl.arange(0, BN)
        cm = tl.load(C + b * s_cb + t[:, None] * s_ct + g * s_cg + n[None, :] * s_cn, mask=valid[:, None], other=0.0)
        bm = tl.load(B + b * s_bb + t[:, None] * s_bt + g * s_bg + n[None, :] * s_bn, mask=valid[:, None], other=0.0)
        acc += _dot(cm.to(tl.float32), tl.trans(bm.to(tl.float32)), PREC, True, True)
    q = tl.arange(0, Q)
    tl.store(CB + ((b * nc + c) * G + g) * Q * Q + q[:, None] * Q + q[None, :], acc)


@triton.jit
def _chunk_state_fwd(
    X, Bm, DT, ACS, SEG, ST, T, Tp, nc,
    s_xb, s_xt, s_xh, s_xp, s_bb, s_bt, s_bg, s_bn,
    H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, Q: tl.constexpr, PREC: tl.constexpr,
):  # fmt: skip
    """The state a chunk alone leaves after its last token, from that token's document only: [P, N]."""
    c = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    g = h // (H // G)
    t = c * Q + tl.arange(0, Q)
    valid = t < T
    last = tl.minimum(c * Q + Q - 1, T - 1)
    seg = tl.load(SEG + b * T + t, mask=valid, other=-2)
    seg_last = tl.load(SEG + b * T + last)
    a = tl.load(ACS + (b * Tp + t) * H + h)
    a_last = tl.load(ACS + (b * Tp + c * Q + Q - 1) * H + h)
    dt = tl.load(DT + (b * T + t) * H + h, mask=valid, other=0.0)
    w = tl.where(valid & (seg == seg_last), tl.exp(tl.minimum(a_last - a, 0.0)) * dt, 0.0)
    p = tl.arange(0, P)
    n = tl.arange(0, N)
    x = tl.load(X + b * s_xb + t[:, None] * s_xt + h * s_xh + p[None, :] * s_xp, mask=valid[:, None], other=0.0)
    bm = tl.load(Bm + b * s_bb + t[:, None] * s_bt + g * s_bg + n[None, :] * s_bn, mask=valid[:, None], other=0.0)
    s = _dot(tl.trans(x.to(tl.float32) * w[:, None]), bm.to(tl.float32), PREC, False, True)
    tl.store(ST + ((b * nc + c) * H + h) * P * N + p[:, None] * N + n[None, :], s)


@triton.jit
def _pass_load(PTR, DECAY, b, c, nc, h, offs, H: tl.constexpr, PN: tl.constexpr):
    ok = (c >= 0) & (c < nc)
    local = tl.load(PTR + ((b * nc + c) * H + h) * PN + offs, mask=(offs < PN) & ok, other=0.0)
    return local, tl.load(DECAY + (b * nc + c) * H + h, mask=ok, other=0.0)


@triton.jit
def _state_pass_fwd(ST, DECAY, nc, H: tl.constexpr, PN: tl.constexpr, BLOCK: tl.constexpr):
    """In place: each chunk's own state becomes the state entering it, carried from the chunks before. Four chunks'
    loads go out together, as the carry would wait on each one's latency otherwise."""
    bh = tl.program_id(0)
    blk = tl.program_id(1)
    b = bh // H
    h = bh % H
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    run = tl.zeros((BLOCK,), dtype=tl.float32)
    for c0 in range(0, nc, 4):
        l0, d0 = _pass_load(ST, DECAY, b, c0, nc, h, offs, H, PN)
        l1, d1 = _pass_load(ST, DECAY, b, c0 + 1, nc, h, offs, H, PN)
        l2, d2 = _pass_load(ST, DECAY, b, c0 + 2, nc, h, offs, H, PN)
        l3, d3 = _pass_load(ST, DECAY, b, c0 + 3, nc, h, offs, H, PN)
        tl.store(ST + ((b * nc + c0) * H + h) * PN + offs, run)
        run = run * d0 + l0
        tl.store(ST + ((b * nc + c0 + 1) * H + h) * PN + offs, run, mask=(offs < PN) & (c0 + 1 < nc))
        run = run * d1 + l1
        tl.store(ST + ((b * nc + c0 + 2) * H + h) * PN + offs, run, mask=(offs < PN) & (c0 + 2 < nc))
        run = run * d2 + l2
        tl.store(ST + ((b * nc + c0 + 3) * H + h) * PN + offs, run, mask=(offs < PN) & (c0 + 3 < nc))
        run = run * d3 + l3


@triton.jit
def _chunk_state_pass_fwd(
    X, Bm, DT, ACS, SEG, DECAY, ST, T, Tp, nc,
    s_xb, s_xt, s_xh, s_xp, s_bb, s_bt, s_bg, s_bn,
    H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, Q: tl.constexpr, BN: tl.constexpr,
    PREC: tl.constexpr,
):  # fmt: skip
    """:func:`_chunk_state_fwd` and :func:`_state_pass_fwd` in one pass over the chunks per head and block of state
    dims: each chunk's entering state is stored, then its own state (the same product) is formed in registers and
    carried, ``run * decay + local`` as the pass adds it. The chunks' own states never reach memory."""
    bh = tl.program_id(0)
    nb = tl.program_id(1)
    b = bh // H
    h = bh % H
    g = h // (H // G)
    p = tl.arange(0, P)
    n = nb * BN + tl.arange(0, BN)
    q = tl.arange(0, Q)
    run = tl.zeros((P, BN), dtype=tl.float32)
    for c in range(0, nc):
        tl.store(ST + ((b * nc + c) * H + h) * P * N + p[:, None] * N + n[None, :], run)
        t = c * Q + q
        valid = t < T
        last = tl.minimum(c * Q + Q - 1, T - 1)
        seg = tl.load(SEG + b * T + t, mask=valid, other=-2)
        seg_last = tl.load(SEG + b * T + last)
        a = tl.load(ACS + (b * Tp + t) * H + h)
        a_last = tl.load(ACS + (b * Tp + c * Q + Q - 1) * H + h)
        dt = tl.load(DT + (b * T + t) * H + h, mask=valid, other=0.0)
        w = tl.where(valid & (seg == seg_last), tl.exp(tl.minimum(a_last - a, 0.0)) * dt, 0.0)
        x = tl.load(X + b * s_xb + t[:, None] * s_xt + h * s_xh + p[None, :] * s_xp, mask=valid[:, None], other=0.0)
        bm = tl.load(Bm + b * s_bb + t[:, None] * s_bt + g * s_bg + n[None, :] * s_bn, mask=valid[:, None], other=0.0)
        local = _dot(tl.trans(x.to(tl.float32) * w[:, None]), bm.to(tl.float32), PREC, False, True)
        d = tl.load(DECAY + (b * nc + c) * H + h)
        run = run * d + local


@triton.jit
def _dstate_pass_bwd(
    DY, Cm, ACS, SEG, ST, DECAY, DST, DDEC, T, Tp, nc,
    s_cb, s_ct, s_cg, s_cn,
    H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, Q: tl.constexpr, BN: tl.constexpr,
    PREC: tl.constexpr, FLAT_SCALAR_SUM: tl.constexpr = False,
):  # fmt: skip
    """:func:`_dstate_local_bwd` and :func:`_state_pass_bwd` in one pass, last chunk first, per head and block of
    state dims: each chunk's slot takes the gradient of the state leaving it, ``DDEC`` [b, chunks, H, N // BN] this
    block's share of the decay's gradient, and the carry adds the chunk's own term (the same product) in registers."""
    bh = tl.program_id(0)
    nb = tl.program_id(1)
    nblk = tl.num_programs(1)
    b = bh // H
    h = bh % H
    g = h // (H // G)
    p = tl.arange(0, P)
    n = nb * BN + tl.arange(0, BN)
    q = tl.arange(0, Q)
    carry = tl.zeros((P, BN), dtype=tl.float32)
    for i in range(0, nc):
        c = nc - 1 - i
        t = c * Q + q
        valid = t < T
        seg = tl.load(SEG + b * T + t, mask=valid, other=-2)
        seg_prev = tl.load(SEG + b * T + tl.maximum(c * Q - 1, 0))
        seg_prev = tl.where(c > 0, seg_prev, -3)
        a = tl.load(ACS + (b * Tp + t) * H + h)
        scale = tl.where(seg == seg_prev, tl.exp(a), 0.0)
        dy = tl.load(DY + ((b * T + t[:, None]) * H + h) * P + p[None, :], mask=valid[:, None], other=0.0)
        cm = tl.load(Cm + b * s_cb + t[:, None] * s_ct + g * s_cg + n[None, :] * s_cn, mask=valid[:, None], other=0.0)
        local = _dot(tl.trans(dy * scale[:, None]), cm.to(tl.float32), PREC, False, True)
        slot = ((b * nc + c) * H + h) * P * N + p[:, None] * N + n[None, :]
        state = tl.load(ST + slot)
        d = tl.load(DECAY + (b * nc + c) * H + h)
        tl.store(DST + slot, carry)
        if FLAT_SCALAR_SUM:
            tl.store(DDEC + ((b * nc + c) * H + h) * nblk + nb, tl.sum(carry * state))
        else:
            tl.store(DDEC + ((b * nc + c) * H + h) * nblk + nb, tl.sum(tl.sum(carry * state, axis=1), axis=0))
        carry = local + d * carry


@triton.jit
def _chunk_scan_fwd(
    X, Cm, CB, DT, ACS, SEG, ST, Dp, Y, T, Tp, nc,
    s_xb, s_xt, s_xh, s_xp, s_cb, s_ct, s_cg, s_cn,
    H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, Q: tl.constexpr, PREC: tl.constexpr,
):  # fmt: skip
    c = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    g = h // (H // G)
    q = tl.arange(0, Q)
    t = c * Q + q
    valid = t < T
    seg = tl.load(SEG + b * T + t, mask=valid, other=-2)
    seg_prev = tl.load(SEG + b * T + tl.maximum(c * Q - 1, 0))
    seg_prev = tl.where(c > 0, seg_prev, -3)
    a = tl.load(ACS + (b * Tp + t) * H + h)
    dt = tl.load(DT + (b * T + t) * H + h, mask=valid, other=0.0)
    cb = tl.load(CB + ((b * nc + c) * G + g) * Q * Q + q[:, None] * Q + q[None, :])
    same = (q[:, None] >= q[None, :]) & (seg[:, None] == seg[None, :])
    m = tl.where(same, cb * tl.exp(tl.minimum(a[:, None] - a[None, :], 0.0)), 0.0) * dt[None, :]
    p = tl.arange(0, P)
    n = tl.arange(0, N)
    x = tl.load(X + b * s_xb + t[:, None] * s_xt + h * s_xh + p[None, :] * s_xp, mask=valid[:, None], other=0.0)
    x = x.to(tl.float32)
    y = _dot(m, x, PREC, False, True)
    cm = tl.load(Cm + b * s_cb + t[:, None] * s_ct + g * s_cg + n[None, :] * s_cn, mask=valid[:, None], other=0.0)
    r_t = tl.load(ST + ((b * nc + c) * H + h) * P * N + p[None, :] * N + n[:, None])  # [N, P]
    off = _dot(cm.to(tl.float32), r_t, PREC, True, False)
    scale = tl.where(seg == seg_prev, tl.exp(a), 0.0)
    d = tl.load(Dp + h).to(tl.float32)
    y = y + off * scale[:, None] + d * x
    tl.store(Y + ((b * T + t[:, None]) * H + h) * P + p[None, :], y, mask=valid[:, None])


@triton.jit
def _dstate_local_bwd(
    DY, Cm, ACS, SEG, DST, T, Tp, nc,
    s_cb, s_ct, s_cg, s_cn,
    H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, Q: tl.constexpr, PREC: tl.constexpr,
):  # fmt: skip
    """What a chunk's own outputs ask of the state entering it: [P, N]."""
    c = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    g = h // (H // G)
    q = tl.arange(0, Q)
    t = c * Q + q
    valid = t < T
    seg = tl.load(SEG + b * T + t, mask=valid, other=-2)
    seg_prev = tl.load(SEG + b * T + tl.maximum(c * Q - 1, 0))
    seg_prev = tl.where(c > 0, seg_prev, -3)
    a = tl.load(ACS + (b * Tp + t) * H + h)
    scale = tl.where(seg == seg_prev, tl.exp(a), 0.0)
    p = tl.arange(0, P)
    n = tl.arange(0, N)
    dy = tl.load(DY + ((b * T + t[:, None]) * H + h) * P + p[None, :], mask=valid[:, None], other=0.0)
    cm = tl.load(Cm + b * s_cb + t[:, None] * s_ct + g * s_cg + n[None, :] * s_cn, mask=valid[:, None], other=0.0)
    gs = _dot(tl.trans(dy * scale[:, None]), cm.to(tl.float32), PREC, False, True)
    tl.store(DST + ((b * nc + c) * H + h) * P * N + p[:, None] * N + n[None, :], gs)


@triton.jit
def _pass_bwd_step(DST, DDEC, carry, local, state, d, b, c, nc, h, blk, nblk, offs, H: tl.constexpr, PN: tl.constexpr):
    ok = c >= 0
    tl.store(DST + ((b * nc + c) * H + h) * PN + offs, carry, mask=(offs < PN) & ok)
    tl.store(DDEC + ((b * nc + c) * H + h) * nblk + blk, tl.sum(carry * state, axis=0), mask=ok)
    return local + d * carry


@triton.jit
def _state_pass_bwd(DST, ST, DECAY, DDEC, nc, H: tl.constexpr, PN: tl.constexpr, BLOCK: tl.constexpr):
    """In place, last chunk first: each chunk's slot becomes the gradient of the state leaving it; ``DDEC`` takes each
    block's share of the gradient of ``decay``. Four chunks' loads go out together."""
    bh = tl.program_id(0)
    blk = tl.program_id(1)
    nblk = tl.num_programs(1)
    b = bh // H
    h = bh % H
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    carry = tl.zeros((BLOCK,), dtype=tl.float32)
    for i0 in range(0, nc, 4):
        c0 = nc - 1 - i0
        l0, d0 = _pass_load(DST, DECAY, b, c0, nc, h, offs, H, PN)
        l1, d1 = _pass_load(DST, DECAY, b, c0 - 1, nc, h, offs, H, PN)
        l2, d2 = _pass_load(DST, DECAY, b, c0 - 2, nc, h, offs, H, PN)
        l3, d3 = _pass_load(DST, DECAY, b, c0 - 3, nc, h, offs, H, PN)
        s0, _ = _pass_load(ST, DECAY, b, c0, nc, h, offs, H, PN)
        s1, _ = _pass_load(ST, DECAY, b, c0 - 1, nc, h, offs, H, PN)
        s2, _ = _pass_load(ST, DECAY, b, c0 - 2, nc, h, offs, H, PN)
        s3, _ = _pass_load(ST, DECAY, b, c0 - 3, nc, h, offs, H, PN)
        carry = _pass_bwd_step(DST, DDEC, carry, l0, s0, d0, b, c0, nc, h, blk, nblk, offs, H, PN)
        carry = _pass_bwd_step(DST, DDEC, carry, l1, s1, d1, b, c0 - 1, nc, h, blk, nblk, offs, H, PN)
        carry = _pass_bwd_step(DST, DDEC, carry, l2, s2, d2, b, c0 - 2, nc, h, blk, nblk, offs, H, PN)
        carry = _pass_bwd_step(DST, DDEC, carry, l3, s3, d3, b, c0 - 3, nc, h, blk, nblk, offs, H, PN)


@triton.jit
def _chunk_bwd_x(
    X, DY, Bm, CB, DT, ACS, SEG, DST, Dp,
    DX, DDT, DACS, DD, T, Tp, nc,
    s_xb, s_xt, s_xh, s_xp, s_bb, s_bt, s_bg, s_bn,
    H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, Q: tl.constexpr, PREC: tl.constexpr,
    FLAT_SCALAR_SUM: tl.constexpr = False,
):  # fmt: skip
    """Per chunk and head: the gradients of ``x``, of ``dt`` where it scales a token's input, the chunk's share of
    ``D``'s, and of ``acs`` all but the term the state entering the chunk adds, which ``_chunk_bwd_bc`` writes from
    the product it forms for ``C``'s gradient."""
    c = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    g = h // (H // G)
    q = tl.arange(0, Q)
    t = c * Q + q
    valid = t < T
    last = tl.minimum(c * Q + Q - 1, T - 1)
    seg = tl.load(SEG + b * T + t, mask=valid, other=-2)
    seg_last = tl.load(SEG + b * T + last)
    a = tl.load(ACS + (b * Tp + t) * H + h)
    a_last = tl.load(ACS + (b * Tp + c * Q + Q - 1) * H + h)
    dt = tl.load(DT + (b * T + t) * H + h, mask=valid, other=0.0)
    p = tl.arange(0, P)
    n = tl.arange(0, N)
    x = tl.load(X + b * s_xb + t[:, None] * s_xt + h * s_xh + p[None, :] * s_xp, mask=valid[:, None], other=0.0)
    x = x.to(tl.float32)
    dy = tl.load(DY + ((b * T + t[:, None]) * H + h) * P + p[None, :], mask=valid[:, None], other=0.0)
    cb = tl.load(CB + ((b * nc + c) * G + g) * Q * Q + q[:, None] * Q + q[None, :])
    same = (q[:, None] >= q[None, :]) & (seg[:, None] == seg[None, :])
    cbd = tl.where(same, cb * tl.exp(tl.minimum(a[:, None] - a[None, :], 0.0)), 0.0)
    z = _dot(tl.trans(cbd), dy, PREC, False, False)  # [s, P], before dt_s
    m = cbd * dt[None, :]
    bm = tl.load(Bm + b * s_bb + t[:, None] * s_bt + g * s_bg + n[None, :] * s_bn, mask=valid[:, None], other=0.0)
    dso_t = tl.load(DST + ((b * nc + c) * H + h) * P * N + p[None, :] * N + n[:, None])  # [N, P]
    v = _dot(bm.to(tl.float32), dso_t, PREC, True, False)  # [s, P]
    w2 = tl.where(valid & (seg == seg_last), tl.exp(tl.minimum(a_last - a, 0.0)), 0.0)
    xv = tl.sum(x * v, axis=1)
    d = tl.load(Dp + h).to(tl.float32)
    dx = dt[:, None] * (z + w2[:, None] * v) + d * dy
    ddt = tl.sum(x * z, axis=1) + w2 * xv
    dyx = _dot(dy, tl.trans(x), PREC, False, True)  # [l, s]
    wm = m * dyx
    dacs = tl.sum(wm, axis=1) - tl.sum(wm, axis=0)
    u = dt * w2 * xv
    dacs = dacs - u
    if FLAT_SCALAR_SUM:
        dacs = dacs + tl.where(q == Q - 1, tl.sum((dt * w2)[:, None] * x * v), 0.0)
    else:
        dacs = dacs + tl.where(q == Q - 1, tl.sum(u, axis=0), 0.0)
    tl.store(DX + ((b * T + t[:, None]) * H + h) * P + p[None, :], dx.to(DX.dtype.element_ty), mask=valid[:, None])
    tl.store(DDT + (b * T + t) * H + h, ddt, mask=valid)
    tl.store(DACS + (b * Tp + t) * H + h, dacs)
    if FLAT_SCALAR_SUM:
        tl.store(DD + (b * nc + c) * H + h, tl.sum(dy * x))
    else:
        tl.store(DD + (b * nc + c) * H + h, tl.sum(tl.sum(dy * x, axis=1), axis=0))


@triton.jit(do_not_specialize=["nbatch"])
def _chunk_bwd_bc(
    X, DY, Bm, Cm, DT, ACS, SEG, ST, DST, DB, DC, DACS, T, Tp, nc, nbatch,
    s_xb, s_xt, s_xh, s_xp, s_bb, s_bt, s_bg, s_bn, s_cb, s_ct, s_cg, s_cn,
    H: tl.constexpr, G: tl.constexpr, P: tl.constexpr, N: tl.constexpr, Q: tl.constexpr, BN: tl.constexpr,
    PREC: tl.constexpr,
):  # fmt: skip
    """Per chunk, group and block of state dims: the gradients of ``B`` and ``C``, summed over the group's heads.
    The token-pair weights ``k`` are summed over the heads before they meet ``B`` and ``C``, which the group shares,
    so those two products run once a program and not once a head. ``DACS`` [blocks, b, Tp, H] takes each block's
    share of what the state entering the chunk adds to the gradient of ``acs``:
    ``scale · <dy, C @ stateᵀ> = scale · <C, dy @ state>``, the second product being ``C``'s gradient's own."""
    c = tl.program_id(0)
    bg = tl.program_id(1)
    nb = tl.program_id(2)
    b = bg // G
    g = bg % G
    q = tl.arange(0, Q)
    t = c * Q + q
    valid = t < T
    last = tl.minimum(c * Q + Q - 1, T - 1)
    seg = tl.load(SEG + b * T + t, mask=valid, other=-2)
    seg_last = tl.load(SEG + b * T + last)
    seg_prev = tl.load(SEG + b * T + tl.maximum(c * Q - 1, 0))
    seg_prev = tl.where(c > 0, seg_prev, -3)
    same = (q[:, None] >= q[None, :]) & (seg[:, None] == seg[None, :])
    p = tl.arange(0, P)
    n = nb * BN + tl.arange(0, BN)
    bm = tl.load(Bm + b * s_bb + t[:, None] * s_bt + g * s_bg + n[None, :] * s_bn, mask=valid[:, None], other=0.0)
    cm = tl.load(Cm + b * s_cb + t[:, None] * s_ct + g * s_cg + n[None, :] * s_cn, mask=valid[:, None], other=0.0)
    bm = bm.to(tl.float32)
    cm = cm.to(tl.float32)
    db = tl.zeros((Q, BN), dtype=tl.float32)
    dc = tl.zeros((Q, BN), dtype=tl.float32)
    ksum = tl.zeros((Q, Q), dtype=tl.float32)
    heads_per_group: tl.constexpr = H // G
    for hh in range(heads_per_group):
        h = g * heads_per_group + hh
        a = tl.load(ACS + (b * Tp + t) * H + h)
        a_last = tl.load(ACS + (b * Tp + c * Q + Q - 1) * H + h)
        dt = tl.load(DT + (b * T + t) * H + h, mask=valid, other=0.0)
        x = tl.load(X + b * s_xb + t[:, None] * s_xt + h * s_xh + p[None, :] * s_xp, mask=valid[:, None], other=0.0)
        x = x.to(tl.float32)
        dy = tl.load(DY + ((b * T + t[:, None]) * H + h) * P + p[None, :], mask=valid[:, None], other=0.0)
        dyx = _dot(dy, tl.trans(x), PREC, False, True)  # [l, s]
        ksum += tl.where(same, tl.exp(tl.minimum(a[:, None] - a[None, :], 0.0)), 0.0) * dt[None, :] * dyx
        base = ((b * nc + c) * H + h) * P * N
        r = tl.load(ST + base + p[:, None] * N + n[None, :])  # [P, BN]
        dso = tl.load(DST + base + p[:, None] * N + n[None, :])  # [P, BN]
        scale = tl.where(seg == seg_prev, tl.exp(a), 0.0)
        w2 = tl.where(valid & (seg == seg_last), tl.exp(tl.minimum(a_last - a, 0.0)), 0.0) * dt
        dy_state = _dot(dy, r, PREC, False, False)  # [l, BN]
        dc += scale[:, None] * dy_state
        db += w2[:, None] * _dot(x, dso, PREC, True, False)
        tl.store(DACS + ((nb * nbatch + b) * Tp + t) * H + h, scale * tl.sum(cm * dy_state, axis=1))
    dc += _dot(ksum, bm, PREC, False, True)
    db += _dot(tl.trans(ksum), cm, PREC, False, True)
    out = ((b * T + t[:, None]) * G + g) * N + n[None, :]
    tl.store(DB + out, db.to(DB.dtype.element_ty), mask=valid[:, None])
    tl.store(DC + out, dc.to(DC.dtype.element_ty), mask=valid[:, None])


@triton.jit
def _dt_prep_fwd(
    DTR, BIAS, A, SEG, Z, DT, ACS, DECAY, T, Tp, nc, lo, hi,
    s_rb, s_rt, s_rh,
    H: tl.constexpr, Q: tl.constexpr, SOFTPLUS: tl.constexpr,
):  # fmt: skip
    """Per chunk: the time-step chain of :func:`mamba2_chunk_scan_documents`'s PyTorch ops, rounded where they round.
    ``z = dt + bias`` and ``softplus(z)`` in the raw time step's dtype (``Z`` keeps ``z`` for the backward), the clamp,
    the fp32 ``DT``, ``dt * A``'s running sum over the chunk token by token (``ACS``, zero ``dt`` past ``T``, as torch's
    outer-dim scan adds), and ``DECAY``: ``exp`` of the chunk's last sum where its last token reads the document of the
    previous chunk's last token, else 0."""
    c = tl.program_id(0)
    b = tl.program_id(1)
    h = tl.arange(0, H)
    bias = tl.load(BIAS + h).to(DTR.dtype.element_ty).to(tl.float32)
    a = tl.load(A + h).to(tl.float32)
    run = tl.zeros((H,), dtype=tl.float32)
    for q in range(Q):
        t = c * Q + q
        valid = t < T
        raw = tl.load(DTR + b * s_rb + t * s_rt + h * s_rh, mask=(h < H) & valid, other=0.0).to(tl.float32)
        z = (raw + bias).to(DTR.dtype.element_ty)
        zf = z.to(tl.float32)
        if SOFTPLUS:
            sp = tl.where(zf > _SOFTPLUS_THRESHOLD, zf, libdevice.log1p(libdevice.exp(zf)))
            sp = sp.to(DTR.dtype.element_ty).to(tl.float32)
        else:
            sp = zf
        dt = tl.minimum(tl.maximum(sp, lo), hi).to(DTR.dtype.element_ty).to(tl.float32)
        dt = tl.where(valid, dt, 0.0)
        tl.store(Z + (b * T + t) * H + h, z, mask=(h < H) & valid)
        tl.store(DT + (b * T + t) * H + h, dt, mask=(h < H) & valid)
        # Rounded product, then rounded sum, as ``dt * A`` and the cumsum round them (no fused multiply-add).
        run = libdevice.add_rn(run, libdevice.mul_rn(dt, a))
        tl.store(ACS + (b * Tp + t) * H + h, run)
    seg_last = tl.load(SEG + b * T + tl.minimum(c * Q + Q - 1, T - 1))
    seg_prev = tl.load(SEG + b * T + tl.maximum(c * Q - 1, 0))
    keep = (c > 0) & (seg_last == seg_prev)
    tl.store(DECAY + (b * nc + c) * H + h, tl.where(keep, libdevice.exp(run), 0.0))


@triton.jit
def _dt_prep_bwd(
    Z, DT, A, ACS, SEG, DDT, DACS, DDEC, DZ, PART_A, PART_BIAS, T, Tp, nc, lo, hi,
    H: tl.constexpr, Q: tl.constexpr, NBLK: tl.constexpr, SOFTPLUS: tl.constexpr,
):  # fmt: skip
    """The backward of :func:`_dt_prep_fwd`, as autograd walks its PyTorch ops: the decay's gradient joins the chunk's
    last sum, the chunk cumsum's gradient is the running sum from the chunk's end, ``dt * A`` hands ``ddt`` its
    ``A``-scaled part and ``A`` its per-chunk share, then the fp32 cast, the clamp and softplus in the raw dtype. The
    bias's share of the chunk is summed in fp32 from the rounded ``dz``."""
    c = tl.program_id(0)
    b = tl.program_id(1)
    h = tl.arange(0, H)
    a = tl.load(A + h).to(tl.float32)
    ddecay = tl.zeros((H,), dtype=tl.float32)
    for k in tl.static_range(NBLK):
        ddecay += tl.load(DDEC + ((b * nc + c) * H + h) * NBLK + k)
    seg_last = tl.load(SEG + b * T + tl.minimum(c * Q + Q - 1, T - 1))
    seg_prev = tl.load(SEG + b * T + tl.maximum(c * Q - 1, 0))
    keep = (c > 0) & (seg_last == seg_prev)
    a_last = tl.load(ACS + (b * Tp + c * Q + Q - 1) * H + h)
    # exp's backward reads its output: the gradient times exp(a_last), rounded alone.
    extra = tl.where(keep, libdevice.mul_rn(ddecay, libdevice.exp(a_last)), 0.0)
    run = tl.zeros((H,), dtype=tl.float32)
    part_a = tl.zeros((H,), dtype=tl.float32)
    part_bias = tl.zeros((H,), dtype=tl.float32)
    for i in range(Q):
        q = Q - 1 - i
        t = c * Q + q
        valid = t < T
        g = tl.load(DACS + (b * Tp + t) * H + h)
        g = tl.where(i == 0, libdevice.add_rn(g, extra), g)
        # The flipped cumsum, one rounded sum per token from the chunk's end.
        run = libdevice.add_rn(run, g)
        dt = tl.load(DT + (b * T + t) * H + h, mask=(h < H) & valid, other=0.0)
        ddt = tl.load(DDT + (b * T + t) * H + h, mask=(h < H) & valid, other=0.0)
        ddt = libdevice.add_rn(ddt, libdevice.mul_rn(run, a))
        part_a += tl.where(valid, libdevice.mul_rn(run, dt), 0.0)
        zf = tl.load(Z + (b * T + t) * H + h, mask=(h < H) & valid, other=0.0).to(tl.float32)
        grad = ddt.to(DZ.dtype.element_ty).to(tl.float32)
        if SOFTPLUS:
            sp = tl.where(zf > _SOFTPLUS_THRESHOLD, zf, libdevice.log1p(libdevice.exp(zf)))
            sp = sp.to(DZ.dtype.element_ty).to(tl.float32)
        else:
            sp = zf
        grad = tl.where((sp >= lo) & (sp <= hi), grad, 0.0)
        if SOFTPLUS:
            # torch's softplus_backward: grad * z / (z + 1) with z = exp(x), each op rounded.
            e = libdevice.exp(zf)
            grad = tl.where(
                zf > _SOFTPLUS_THRESHOLD,
                grad,
                tl.math.div_rn(libdevice.mul_rn(grad, e), libdevice.add_rn(e, 1.0)),
            )
        dz = grad.to(DZ.dtype.element_ty)
        tl.store(DZ + (b * T + t) * H + h, dz, mask=(h < H) & valid)
        part_bias += tl.where(valid, dz.to(tl.float32), 0.0)
    tl.store(PART_A + (b * nc + c) * H + h, part_a)
    tl.store(PART_BIAS + (b * nc + c) * H + h, part_bias)


def _scan_forward(x, dt, acs, decay, B, C, D, seg):
    """The four forward kernels: ``(y, cb, states)``."""
    batch, length, heads, head_dim = x.shape
    groups, state = B.shape[2:]
    padded = acs.shape[1]
    chunks = padded // CHUNK
    prec = _precision()
    device = x.device
    cb = torch.empty(batch, chunks, groups, CHUNK, CHUNK, device=device, dtype=torch.float32)
    states = torch.empty(batch, chunks, heads, head_dim, state, device=device, dtype=torch.float32)
    y = torch.empty(batch, length, heads, head_dim, device=device, dtype=torch.float32)
    _cb_fwd[(chunks, batch * groups)](
        C, B, cb, length, chunks, *C.stride(), *B.stride(),
        G=groups, N=state, Q=CHUNK, BN=min(state, 64), PREC=prec, num_warps=4,
    )  # fmt: skip
    if _FUSED_STATE_FWD:
        block_n = min(state, _STATE_BLOCK_N)
        _chunk_state_pass_fwd[(batch * heads, state // block_n)](
            x, B, dt, acs, seg, decay, states, length, padded, chunks, *x.stride(), *B.stride(),
            H=heads, G=groups, P=head_dim, N=state, Q=CHUNK, BN=block_n, PREC=prec, num_warps=_STATE_WARPS,
            **_stages(_STATE_STAGES),
        )  # fmt: skip
    else:
        _chunk_state_fwd[(chunks, batch * heads)](
            x, B, dt, acs, seg, states, length, padded, chunks, *x.stride(), *B.stride(),
            H=heads, G=groups, P=head_dim, N=state, Q=CHUNK, PREC=prec, num_warps=_FWD_WARPS, **_stages(_FWD_STAGES),
        )  # fmt: skip
        pn = head_dim * state
        _state_pass_fwd[(batch * heads, pn // _PN_BLOCK)](
            states, decay, chunks, H=heads, PN=pn, BLOCK=_PN_BLOCK, num_warps=_PASS_WARPS
        )
    _chunk_scan_fwd[(chunks, batch * heads)](
        x, C, cb, dt, acs, seg, states, D, y, length, padded, chunks, *x.stride(), *C.stride(),
        H=heads, G=groups, P=head_dim, N=state, Q=CHUNK, PREC=prec, num_warps=_FWD_WARPS, **_stages(_FWD_STAGES),
    )  # fmt: skip
    return y, cb, states


def _scan_backward(dy, x, dt, acs, decay, B, C, D, seg, cb, states):
    """The five backward kernels: ``(dx, ddt, dacs, ddecay per block [b, chunks, H, blocks], db, dc, dd per chunk)``."""
    batch, length, heads, head_dim = x.shape
    groups, state = B.shape[2:]
    padded = acs.shape[1]
    chunks = padded // CHUNK
    prec = _backward_precision()
    flat_sum = _flat_scalar_sum(x.device.index if x.device.index is not None else torch.cuda.current_device())
    dy = dy.contiguous().float()
    dstates = torch.empty_like(states)
    if _FUSED_STATE_BWD:
        block_n = min(state, _STATE_BLOCK_N)
        ddecay = torch.empty(batch, chunks, heads, state // block_n, device=x.device, dtype=torch.float32)
        _dstate_pass_bwd[(batch * heads, state // block_n)](
            dy, C, acs, seg, states, decay, dstates, ddecay, length, padded, chunks, *C.stride(),
            H=heads, G=groups, P=head_dim, N=state, Q=CHUNK, BN=block_n, PREC=prec, FLAT_SCALAR_SUM=flat_sum,
            num_warps=_STATE_WARPS, **_stages(_STATE_STAGES),
        )  # fmt: skip
    else:
        _dstate_local_bwd[(chunks, batch * heads)](
            dy, C, acs, seg, dstates, length, padded, chunks, *C.stride(),
            H=heads, G=groups, P=head_dim, N=state, Q=CHUNK, PREC=prec, num_warps=_FWD_WARPS, **_stages(_FWD_STAGES),
        )  # fmt: skip
        pn = head_dim * state
        blocks = pn // _PN_BLOCK
        ddecay = torch.empty(batch, chunks, heads, blocks, device=x.device, dtype=torch.float32)
        _state_pass_bwd[(batch * heads, blocks)](
            dstates, states, decay, ddecay, chunks, H=heads, PN=pn, BLOCK=_PN_BLOCK, num_warps=_PASS_WARPS
        )
    dx = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    ddt = torch.empty_like(dt)
    dacs = torch.empty_like(acs)
    dd = torch.empty(batch, chunks, heads, device=x.device, dtype=torch.float32)
    _chunk_bwd_x[(chunks, batch * heads)](
        x, dy, B, cb, dt, acs, seg, dstates, D, dx, ddt, dacs, dd, length, padded, chunks,
        *x.stride(), *B.stride(),
        H=heads, G=groups, P=head_dim, N=state, Q=CHUNK, PREC=prec, FLAT_SCALAR_SUM=flat_sum,
        num_warps=_X_WARPS, **_stages(_X_STAGES),
    )  # fmt: skip
    db = torch.empty(B.shape, device=x.device, dtype=B.dtype)
    dc = torch.empty(C.shape, device=x.device, dtype=C.dtype)
    block_n = min(state, _BC_BLOCK_N)
    dacs_state = torch.empty(state // block_n, batch, padded, heads, device=x.device, dtype=torch.float32)
    _chunk_bwd_bc[(chunks, batch * groups, state // block_n)](
        x, dy, B, C, dt, acs, seg, states, dstates, db, dc, dacs_state, length, padded, chunks, batch,
        *x.stride(), *B.stride(), *C.stride(),
        H=heads, G=groups, P=head_dim, N=state, Q=CHUNK, BN=block_n, PREC=prec, num_warps=_BC_WARPS,
        **_stages(_BC_STAGES),
    )  # fmt: skip
    dacs = dacs + dacs_state.sum(0)
    return dx, ddt, dacs, ddecay, db, dc, dd


class _Mamba2ChunkScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dt, acs, decay, B, C, D, seg):
        y, cb, states = _scan_forward(x, dt, acs, decay, B, C, D, seg)
        ctx.save_for_backward(x, dt, acs, decay, B, C, D, seg, cb, states)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, dt, acs, decay, B, C, D, seg, cb, states = ctx.saved_tensors
        dx, ddt, dacs, ddecay, db, dc, dd = _scan_backward(dy, x, dt, acs, decay, B, C, D, seg, cb, states)
        return dx, ddt, dacs, ddecay.sum(-1), db, dc, dd.sum((0, 1)).to(D.dtype), None


class _Mamba2PreppedScan(torch.autograd.Function):
    """The scan with its time-step preparation in the same node: :func:`_dt_prep_fwd`, the four scan kernels, and
    backward the five scan kernels then :func:`_dt_prep_bwd`. Takes the raw time step and its bias, not ``dt``."""

    @staticmethod
    def forward(ctx, x, dt_raw, dt_bias, A, B, C, D, seg, lo, hi, softplus):
        batch, length, heads, _ = x.shape
        chunks = -(-length // CHUNK)
        padded = chunks * CHUNK
        device = x.device
        z = torch.empty(batch, length, heads, device=device, dtype=dt_raw.dtype)
        dt = torch.empty(batch, length, heads, device=device, dtype=torch.float32)
        acs = torch.empty(batch, padded, heads, device=device, dtype=torch.float32)
        decay = torch.empty(batch, chunks, heads, device=device, dtype=torch.float32)
        _dt_prep_fwd[(chunks, batch)](
            dt_raw, dt_bias, A, seg, z, dt, acs, decay, length, padded, chunks, lo, hi, *dt_raw.stride(),
            H=heads, Q=CHUNK, SOFTPLUS=softplus, num_warps=1,
        )  # fmt: skip
        y, cb, states = _scan_forward(x, dt, acs, decay, B, C, D, seg)
        ctx.save_for_backward(x, z, dt, A, acs, decay, B, C, D, seg, cb, states)
        ctx.prep = (lo, hi, softplus, dt_bias.dtype, dt_raw.dtype)
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, z, dt, A, acs, decay, B, C, D, seg, cb, states = ctx.saved_tensors
        lo, hi, softplus, bias_dtype, raw_dtype = ctx.prep
        dx, ddt, dacs, ddecay, db, dc, dd = _scan_backward(dy, x, dt, acs, decay, B, C, D, seg, cb, states)
        batch, length, heads, _ = x.shape
        chunks = acs.shape[1] // CHUNK
        dz = torch.empty(batch, length, heads, device=x.device, dtype=raw_dtype)
        part_a = torch.empty(batch, chunks, heads, device=x.device, dtype=torch.float32)
        part_bias = torch.empty_like(part_a)
        _dt_prep_bwd[(chunks, batch)](
            z, dt, A, acs, seg, ddt, dacs, ddecay, dz, part_a, part_bias, length, acs.shape[1], chunks, lo, hi,
            H=heads, Q=CHUNK, NBLK=ddecay.shape[-1], SOFTPLUS=softplus, num_warps=1,
        )  # fmt: skip
        d_bias = part_bias.sum((0, 1)).to(raw_dtype).to(bias_dtype)
        d_a = part_a.sum((0, 1)).to(A.dtype)
        return dx, dz, d_bias, d_a, db, dc, dd.sum((0, 1)).to(D.dtype), None, None, None, None


def supports(hidden_states: torch.Tensor, B: torch.Tensor) -> bool:
    """Shapes the kernels tile: power-of-two head and state widths of at least 16, state a multiple of the block."""
    head_dim = hidden_states.shape[-1]
    state = B.shape[-1]

    def pow2(value: int) -> bool:
        return value >= 16 and value & (value - 1) == 0

    return (
        hidden_states.is_cuda
        and pow2(head_dim)
        and pow2(state)
        and (head_dim * state) % _PN_BLOCK == 0
        and hidden_states.shape[2] % B.shape[2] == 0
    )


def _chunk_segments(seq_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The kernels' int32 document index per token, and per chunk whether a state crosses into it: its last token
    reads the document of the previous chunk's last token."""
    length = seq_idx.shape[1]
    chunks = -(-length // CHUNK)
    seg = seq_idx.to(torch.int32).contiguous()
    last = torch.clamp(torch.arange(chunks, device=seg.device) * CHUNK + CHUNK - 1, max=length - 1)
    seg_last = seg[:, last]
    keep = torch.zeros_like(seg_last, dtype=torch.bool)
    keep[:, 1:] = seg_last[:, 1:] == seg_last[:, :-1]
    return seg, keep


# Every Mamba layer of a forward, and its recompute, reads one row layout.
_row_segments = TensorMemo(_chunk_segments)


def _int32_segments(seq_idx: torch.Tensor) -> torch.Tensor:
    return seq_idx.to(torch.int32).contiguous()


_row_int32_segments = TensorMemo(_int32_segments)


def mamba2_chunk_scan_documents(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    seq_idx: torch.Tensor | None,
) -> torch.Tensor:
    """The scan's fp32 output [b, T, H, P] (``D``'s skip included), each document of ``seq_idx`` from a zero state.
    ``dt`` goes through the same ops in its own dtype as the PyTorch scan's, before its fp32 cast."""
    batch, length, heads, _ = hidden_states.shape
    if mamba_fused_dt_prep_enabled() and heads & (heads - 1) == 0 and dt.dtype in (torch.bfloat16, torch.float16):
        if seq_idx is None:
            seg = torch.zeros(batch, length, device=hidden_states.device, dtype=torch.int32)
        else:
            seg = (
                seq_idx
                if seq_idx.dtype == torch.int32 and seq_idx.is_contiguous()
                else _row_int32_segments(seq_idx)
            )
        return _Mamba2PreppedScan.apply(
            hidden_states, dt, dt_bias, A, B, C, D, seg, float(dt_limit[0]), float(dt_limit[1]), bool(dt_softplus)
        )
    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = torch.nn.functional.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float().contiguous()
    chunks = -(-length // CHUNK)
    padded = chunks * CHUNK
    dA = dt * A.to(torch.float32)
    if padded != length:
        dA = torch.nn.functional.pad(dA, (0, 0, 0, padded - length))
    acs4 = dA.view(batch, chunks, CHUNK, heads).cumsum(dim=2)
    if seq_idx is None:
        seg, keep = _chunk_segments(torch.zeros(batch, length, device=hidden_states.device, dtype=torch.int32))
    else:
        seg, keep = _row_segments(seq_idx)
    decay = torch.where(keep[..., None], torch.exp(acs4[:, :, -1, :]), 0.0)
    acs = acs4.view(batch, padded, heads)
    return _Mamba2ChunkScan.apply(hidden_states, dt, acs, decay, B, C, D, seg)
