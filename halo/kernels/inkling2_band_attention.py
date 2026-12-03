"""Inkling 2's text attention as a banded Triton kernel with the relative logits read in place, plus FlashAttention-3
for the bias-free far part of a full-attention layer.

Every query attends to the keys at distances ``0 .. extent - 1`` with ``position_bias[b, q, h, q - kv]`` added to its
scaled score (the band), and, on a full-attention layer, to the keys at distances ``>= extent`` with no bias (the far
part, a causal FA3 call on the shifted rows). The sink logit joins the softmax as one more key whose value is zero, so
the output is the sink-free attention scaled by ``sigmoid(lse - sink)``, as ``inkling2_relative_flex`` computes it.

The band's bias tile is an affine load (each row's distances are consecutive), and its gradient is written once per
element by the dQ kernel, with no atomics: the FlexAttention kernel gathers the bias per score and scatters its
gradient atomically, which made a 16k-token layer 4-6x slower than its matmuls. The backward runs every part against
the merged output and log-normalizer (the ring-attention identity), so the parts' gradients are the merged softmax's.

Covers one document per row with no padding; the caller keeps FlexAttention for anything else."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453
# Where (b, q, h, distance) of the sheared relative logits sits past its batch's base (see _ShearedBias).
_SHEAR_OFFSET = tl.constexpr(7)
# The far part's merge with the band and the sink as one in-place kernel (rounding differs from the torch passes; it
# runs only on rows longer than the bias extent).
FAR_MERGE_KERNEL = True


@triton.jit(do_not_specialize=["S"])
def _band_fwd_kernel(
    Q,
    K,
    V,
    Bias,
    Sink,
    Out,
    Lse,
    sqb,
    sqs,
    sqh,
    skb,
    sks,
    skh,
    svb,
    svs,
    svh,
    S,
    SB,
    scale,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    E: tl.constexpr,
    W: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    MERGE_SINK: tl.constexpr,
    SHEARED: tl.constexpr,
    WR: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh - b * H
    kvh = h // GROUP
    q0 = pid_m * BM
    offs_m = q0 + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    rn = tl.arange(0, BN)
    m_ok = offs_m < S
    b64 = b.to(tl.int64)
    m64 = offs_m.to(tl.int64)
    q = tl.load(Q + b64 * sqb + m64[:, None] * sqs + h * sqh + offs_d[None, :], mask=m_ok[:, None], other=0.0)
    qk_scale = scale * 1.4426950408889634
    m_i = tl.full([BM], -1.0e30, tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    if SHEARED:
        bias_rows = Bias + b64 * SB + h * WR + m64 * (H * WR)
    else:
        bias_rows = Bias + ((b64 * S + m64) * H + h) * E
    lo = tl.maximum(q0 - W + 1, 0)
    lo = (lo // BN) * BN
    hi = tl.minimum(q0 + BM, S)
    for start_n in range(lo, hi, BN):
        # Keys in reverse within the tile, so each row's distances (and bias reads) ascend.
        kv = start_n + (BN - 1) - rn
        kv_ok = (kv < S) & (kv >= 0)
        kv64 = kv.to(tl.int64)
        k = tl.load(K + b64 * skb + kv64[None, :] * sks + kvh * skh + offs_d[:, None], mask=kv_ok[None, :], other=0.0)
        qk = tl.dot(q, k)
        dist = offs_m[:, None] - kv[None, :]
        valid = (dist >= 0) & (dist < W) & kv_ok[None, :] & m_ok[:, None]
        if SHEARED:
            col0 = tl.multiple_of(_SHEAR_OFFSET + 1 - BN - start_n, 8)
            bias = tl.load(bias_rows[:, None] + (col0 + rn)[None, :]).to(tl.float32)
        else:
            bias = tl.load(bias_rows[:, None] + dist, mask=valid, other=0.0).to(tl.float32)
        s = tl.where(valid, qk * qk_scale + bias * 1.4426950408889634, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + b64 * svb + kv64[:, None] * svs + kvh * svh + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new
    l_safe = tl.where(l_i > 0, l_i, 1.0)
    out = acc / l_safe[:, None]
    lse = (m_i + tl.log2(l_safe)) * 0.6931471805599453
    if MERGE_SINK:
        # The sink as a zero-value key: the band output, rounded as the kernel's own output would be, scaled by
        # sigmoid(lse - sink) and rounded again; the stored log-normalizer counts the sink.
        sink = tl.load(Sink + (b64 * S + m64) * H + h, mask=m_ok, other=0.0).to(tl.float32)
        top = tl.maximum(lse, sink)
        merged = top + tl.log(tl.exp(lse - top) + tl.exp(sink - top))
        out = out.to(Out.dtype.element_ty).to(tl.float32) * tl.exp(lse - merged)[:, None]
        lse = merged
    tl.store(
        Out + ((b64 * S + m64[:, None]) * H + h) * D + offs_d[None, :], out.to(Out.dtype.element_ty), mask=m_ok[:, None]
    )
    tl.store(Lse + (b64 * H + h) * S + offs_m, lse, mask=m_ok)


@triton.jit(do_not_specialize=["S"])
def _band_bwd_dkdv_kernel(
    Q,
    K,
    V,
    Bias,
    DO,
    Lse,
    Dl,
    DK,
    DV,
    sqb,
    sqs,
    sqh,
    skb,
    sks,
    skh,
    svb,
    svs,
    svh,
    S,
    SB,
    scale,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    E: tl.constexpr,
    W: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SHEARED: tl.constexpr,
    WR: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bk = tl.program_id(1)
    KVH: tl.constexpr = H // GROUP
    b = pid_bk // KVH
    kvh = pid_bk - b * KVH
    k0 = pid_n * BN
    if SHEARED:
        # Keys in reverse, so the sheared logits of a tile ascend along them (each key's own sums are unchanged).
        offs_n = k0 + (BN - 1) - tl.arange(0, BN)
    else:
        offs_n = k0 + tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    rm = tl.arange(0, BM)
    n_ok = offs_n < S
    b64 = b.to(tl.int64)
    n64 = offs_n.to(tl.int64)
    k = tl.load(K + b64 * skb + n64[:, None] * sks + kvh * skh + offs_d[None, :], mask=n_ok[:, None], other=0.0)
    v = tl.load(V + b64 * svb + n64[:, None] * svs + kvh * svh + offs_d[None, :], mask=n_ok[:, None], other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    qk_scale = scale * 1.4426950408889634
    lo = (k0 // BM) * BM
    hi = tl.minimum(k0 + BN - 1 + W, S)
    for g in range(GROUP):
        h = kvh * GROUP + g
        for start_m in range(lo, hi, BM):
            offs_m = start_m + rm
            m_ok = offs_m < S
            m64 = offs_m.to(tl.int64)
            q = tl.load(Q + b64 * sqb + m64[:, None] * sqs + h * sqh + offs_d[None, :], mask=m_ok[:, None], other=0.0)
            do = tl.load(DO + ((b64 * S + m64[:, None]) * H + h) * D + offs_d[None, :], mask=m_ok[:, None], other=0.0)
            lse = tl.load(Lse + (b64 * H + h) * S + offs_m, mask=m_ok, other=0.0) * 1.4426950408889634
            di = tl.load(Dl + (b64 * H + h) * S + offs_m, mask=m_ok, other=0.0)
            qkT = tl.dot(k, tl.trans(q))
            dist = offs_m[None, :] - offs_n[:, None]
            valid = (dist >= 0) & (dist < W) & n_ok[:, None] & m_ok[None, :]
            if SHEARED:
                col0 = tl.multiple_of(_SHEAR_OFFSET + 1 - BN - k0, 8)
                rows = Bias + b64 * SB + h * WR + m64 * (H * WR)
                biasT = tl.load(rows[None, :] + (col0 + tl.arange(0, BN))[:, None]).to(tl.float32)
            else:
                biasT = tl.load(
                    Bias + ((b64 * S + m64[None, :]) * H + h) * E + dist, mask=valid, other=0.0
                ).to(tl.float32)
            pT = tl.where(valid, tl.exp2(qkT * qk_scale + biasT * 1.4426950408889634 - lse[None, :]), 0.0)
            dv = tl.dot(pT.to(do.dtype), do, dv)
            dpT = tl.dot(v, tl.trans(do))
            dsT = pT * (dpT - di[None, :])
            dk = tl.dot(dsT.to(q.dtype), q, dk)
    dk = dk * scale
    tl.store(DK + ((b64 * S + n64[:, None]) * KVH + kvh) * D + offs_d[None, :], dk.to(DK.dtype.element_ty), mask=n_ok[:, None])
    tl.store(DV + ((b64 * S + n64[:, None]) * KVH + kvh) * D + offs_d[None, :], dv.to(DV.dtype.element_ty), mask=n_ok[:, None])


@triton.jit(do_not_specialize=["S"])
def _band_bwd_dq_kernel(
    Q,
    K,
    V,
    Bias,
    DO,
    Lse,
    Dl,
    DQ,
    DBias,
    sqb,
    sqs,
    sqh,
    skb,
    sks,
    skh,
    svb,
    svs,
    svh,
    S,
    SB,
    scale,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    E: tl.constexpr,
    W: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    SHEARED: tl.constexpr,
    WR: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh - b * H
    kvh = h // GROUP
    q0 = pid_m * BM
    offs_m = q0 + tl.arange(0, BM)
    offs_d = tl.arange(0, D)
    rn = tl.arange(0, BN)
    m_ok = offs_m < S
    b64 = b.to(tl.int64)
    m64 = offs_m.to(tl.int64)
    if SHEARED:
        sheared_rows = Bias + b64 * SB + h * WR + m64 * (H * WR)
        sheared_drows = DBias + b64 * SB + h * WR + m64 * (H * WR)
    q = tl.load(Q + b64 * sqb + m64[:, None] * sqs + h * sqh + offs_d[None, :], mask=m_ok[:, None], other=0.0)
    do = tl.load(DO + ((b64 * S + m64[:, None]) * H + h) * D + offs_d[None, :], mask=m_ok[:, None], other=0.0)
    lse = tl.load(Lse + (b64 * H + h) * S + offs_m, mask=m_ok, other=0.0) * 1.4426950408889634
    di = tl.load(Dl + (b64 * H + h) * S + offs_m, mask=m_ok, other=0.0)
    qk_scale = scale * 1.4426950408889634
    dq = tl.zeros([BM, D], tl.float32)
    row_offset = ((b64 * S + m64) * H + h) * E
    lo = tl.maximum(q0 - W + 1, 0)
    lo = (lo // BN) * BN
    hi = tl.minimum(q0 + BM, S)
    for start_n in range(lo, hi, BN):
        kv = start_n + (BN - 1) - rn
        kv_ok = (kv < S) & (kv >= 0)
        kv64 = kv.to(tl.int64)
        k = tl.load(K + b64 * skb + kv64[:, None] * sks + kvh * skh + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
        v = tl.load(V + b64 * svb + kv64[:, None] * svs + kvh * svh + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
        qk = tl.dot(q, tl.trans(k))
        dist = offs_m[:, None] - kv[None, :]
        valid = (dist >= 0) & (dist < W) & kv_ok[None, :] & m_ok[:, None]
        bias_ptrs = row_offset[:, None] + dist
        if SHEARED:
            col0 = tl.multiple_of(_SHEAR_OFFSET + 1 - BN - start_n, 8)
            cols = (col0 + rn)[None, :]
            bias = tl.load(sheared_rows[:, None] + cols).to(tl.float32)
        else:
            bias = tl.load(Bias + bias_ptrs, mask=valid, other=0.0).to(tl.float32)
        p = tl.where(valid, tl.exp2(qk * qk_scale + bias * 1.4426950408889634 - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - di[:, None])
        if SHEARED:
            # Out-of-band entries are zeros landing in the gaps between rows (row width E + 128 >= BM + BN).
            tl.store(sheared_drows[:, None] + cols, ds.to(DBias.dtype.element_ty), mask=m_ok[:, None])
        else:
            tl.store(DBias + bias_ptrs, ds.to(DBias.dtype.element_ty), mask=valid)
        dq = tl.dot(ds.to(k.dtype), k, dq)
    dq = dq * scale
    tl.store(DQ + ((b64 * S + m64[:, None]) * H + h) * D + offs_d[None, :], dq.to(DQ.dtype.element_ty), mask=m_ok[:, None])


# Measured at 16k tokens on H200 (tools/bandbench.py).
FWD_CONFIG = (64, 128, 4, 3)  # BM, BN, num_warps, num_stages
# At and below LARGE_TOKENS tokens the grids are under-filled (16 x 8 dKdV programs at 1,024 tokens) and the *_SMALL
# configs take fewer rows per program (forward 0.141 -> 0.113 ms, backward 0.410 -> ~0.34 ms per call at 1x1024).
# Rows per program is no dot's reduction length (the forward and dQ reduce over BN keys, dKdV over BM queries), so
# the results are bit for bit those of FWD_CONFIG, DKDV_CONFIG and DQ_CONFIG (checked on all four gradients).
FWD_CONFIG_SMALL = (32, 128, 8, 3)
# Above LARGE_TOKENS tokens per call the kernels read the sheared relative logits with these tiles (tools/bandbench5.py
# at 2048x8: forward 2.28 ms plain -> 0.74 ms sheared, backward 4.07 -> 2.62 ms); at and below it, the plain logits and
# the tiles whose accumulation order the short runs' loss trajectories were checked with.
FWD_CONFIG_LARGE = (128, 64, 8, 3)
LARGE_TOKENS = 1024
DKDV_CONFIG = (32, 64, 4, 2)  # BM (queries), BN (keys), num_warps, num_stages
DKDV_CONFIG_SMALL = (32, 16, 2, 2)
DQ_CONFIG = (64, 32, 4, 2)
DQ_CONFIG_SMALL = (16, 32, 4, 2)
DQ_CONFIG_LARGE = (64, 32, 4, 3)


def _config(sheared: bool, tokens: int, plain: tuple, small: tuple, large: tuple) -> tuple:
    return large if sheared else small if tokens <= LARGE_TOKENS else plain


def _strides(t: torch.Tensor) -> tuple[int, int, int]:
    return t.stride(0), t.stride(1), t.stride(2)


# The relative logits in the sheared layout: (b, q, h, distance) at ``_SHEAR_OFFSET + b * batch_stride + q * H * row
# + h * row + distance - q`` of the storage (``row`` = E + 8, so rows never overlap). A tile of consecutive queries and
# keys then reads rows ``H * row`` apart, each a contiguous, 16-byte aligned run (in the plain [B, S, H, E] layout the
# rows of a tile start one element apart, so no load vectorizes): with padding around the storage, the band kernels
# read whole tiles unmasked and drop what lies outside the band with the score mask they apply anyway.
_SHEAR_PAD = 256  # >= BM + BN of any tile config
SHEAR_BUILD_CONFIG = (16, 1024, 8)  # queries per program, column block, num_warps (tools/buildbench.py)
REL_GRAD_CONFIG = (32, 64, 2)  # the same for the relative logits' gradient (tools/relgradbench.py)


@triton.jit
def _sheared_bias_block(
    rel, rr, Proj, Out, base, q_first, q_ok, e_first, H: tl.constexpr, E: tl.constexpr, WR: tl.constexpr,
    BQ: tl.constexpr, BE: tl.constexpr,
):
    offs_e = e_first + tl.arange(0, BE)
    e_ok = (offs_e >= 0) & (offs_e < E)
    proj = tl.load(Proj + rr[:, None] * E + offs_e[None, :], mask=e_ok[None, :], other=0.0)
    logits = tl.dot(rel, proj)
    first = q_first.to(tl.int64) * (H * WR - 1) + _SHEAR_OFFSET + e_first
    rows = (8 * (H * WR - 1)) * tl.arange(0, BQ).to(tl.int64)
    out = Out + base + first + rows[:, None] + tl.arange(0, BE)[None, :]
    tl.store(out, logits.to(Out.dtype.element_ty), mask=q_ok[:, None] & e_ok[None, :])


@triton.jit(do_not_specialize=["S", "SB"])
def _sheared_bias_kernel(
    Rel, Proj, Out, S, SB, H: tl.constexpr, E: tl.constexpr, R: tl.constexpr, WR: tl.constexpr,
    BQ: tl.constexpr, BE: tl.constexpr,
):
    """``rel @ proj`` into the sheared layout. A program takes BQ queries of one residue modulo 8 (8 apart), whose
    rows start at one alignment, and a column block shifted to start each row's run on that alignment: ``E / BE``
    blocks from the first aligned distance (0 to 7), and one 16-wide block for the distances before it. (Stores the
    compiler can prove 16-byte aligned measured 3x slower here; these are not hinted.)"""
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_e = tl.program_id(2)
    b = pid_bh // H
    h = pid_bh - b * H
    residue = pid_q % 8
    q_first = (pid_q // 8) * (8 * BQ) + residue
    offs_q = q_first + 8 * tl.arange(0, BQ)
    q_ok = offs_q < S
    q64 = offs_q.to(tl.int64)
    rr = tl.arange(0, R)
    rel = tl.load(Rel + ((b.to(tl.int64) * S + q64[:, None]) * H + h) * R + rr[None, :], mask=q_ok[:, None], other=0.0)
    base = b.to(tl.int64) * SB + h * WR
    # A row's distance e sits at q * (H * WR - 1) + OFFSET + e: aligned where e = q - OFFSET (mod 8).
    aligned = (residue + 8 - _SHEAR_OFFSET) % 8
    if pid_e * BE < E:
        _sheared_bias_block(rel, rr, Proj, Out, base, q_first, q_ok, aligned + pid_e * BE, H, E, WR, BQ, BE)
    else:
        _sheared_bias_block(rel, rr, Proj, Out, base, q_first, q_ok, aligned - 16, H, E, WR, BQ, 16)


class _ShearedBias:
    """``rel_states @ proj`` (``[B, S, H, R] @ [R, E]``) in the sheared layout: ``data`` (the storage past its front
    padding), the batch stride and the row width. ``build=False`` leaves it unwritten (the bias gradient's buffer)."""

    def __init__(self, shape: tuple, device: torch.device, dtype: torch.dtype):
        batch, length, heads, extent = shape
        self.extent = extent
        # Rows E + 128 apart: the dQ kernel's out-of-band (zero) gradient stores land in the gaps.
        self.row = extent + 128
        self.batch_stride = length * heads * self.row
        self.dtype = dtype
        self.shape = tuple(shape)
        # Back padding: unmasked tiles run up to a tile past the last query.
        total = _SHEAR_PAD + batch * self.batch_stride + 128 * heads * self.row + _SHEAR_PAD
        storage = torch.empty(total, device=device, dtype=dtype)
        self.data = storage[_SHEAR_PAD:]

    @classmethod
    def build(cls, rel_states: torch.Tensor, proj: torch.Tensor) -> "_ShearedBias":
        batch, length, heads, rank = rel_states.shape
        extent = proj.shape[-1]
        self = cls((batch, length, heads, extent), rel_states.device, rel_states.dtype)
        rel = rel_states.contiguous()
        bq, be, warps = SHEAR_BUILD_CONFIG
        groups = triton.cdiv(length, 8 * bq) * 8
        _sheared_bias_kernel[(groups, batch * heads, triton.cdiv(extent, be) + 1)](
            rel, proj.contiguous(), self.data, length, self.batch_stride, H=heads, E=extent, R=rank, WR=self.row,
            BQ=bq, BE=be, num_warps=warps,
        )
        return self


@triton.jit(do_not_specialize=["S", "SB"])
def _sheared_rel_grad_kernel(
    DBias, Proj, DRel, S, SB, H: tl.constexpr, E: tl.constexpr, R: tl.constexpr, WR: tl.constexpr,
    BQ: tl.constexpr, BE: tl.constexpr,
):
    """``d_rel[b, q, h] = dbias[b, q, h, :q + 1] @ proj[:, :q + 1].T`` from the sheared bias gradient (distances past
    the query were never written), BQ queries of one residue modulo 8 per program, as the builder reads its rows."""
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh - b * H
    residue = pid_q % 8
    q_first = (pid_q // 8) * (8 * BQ) + residue
    offs_q = q_first + 8 * tl.arange(0, BQ)
    q_ok = offs_q < S
    rr = tl.arange(0, R)
    first = b.to(tl.int64) * SB + h * WR + q_first.to(tl.int64) * (H * WR - 1) + _SHEAR_OFFSET
    rows = DBias + first + ((8 * (H * WR - 1)) * tl.arange(0, BQ).to(tl.int64))[:, None]
    aligned = (residue + 8 - _SHEAR_OFFSET) % 8
    acc = tl.zeros([BQ, R], tl.float32)
    for e0 in range(aligned - BE, E, BE):
        offs_e = e0 + tl.arange(0, BE)
        ok = q_ok[:, None] & (offs_e[None, :] >= 0) & (offs_e[None, :] < E) & (offs_e[None, :] <= offs_q[:, None])
        d = tl.load(rows + offs_e[None, :], mask=ok, other=0.0)
        proj_t = tl.load(Proj + rr[None, :] * E + offs_e[:, None], mask=(offs_e[:, None] >= 0) & (offs_e[:, None] < E), other=0.0)
        acc = tl.dot(d, proj_t, acc)
    out = DRel + ((b.to(tl.int64) * S + offs_q.to(tl.int64)[:, None]) * H + h) * R + rr[None, :]
    tl.store(out, acc.to(DRel.dtype.element_ty), mask=q_ok[:, None])


def _sheared_rel_grad(dbias: "_ShearedBias", proj: torch.Tensor) -> torch.Tensor:
    batch, length, heads, extent = dbias.shape
    rank = proj.shape[0]
    d_rel = torch.empty((batch, length, heads, rank), device=proj.device, dtype=dbias.dtype)
    bq, be, warps = REL_GRAD_CONFIG
    _sheared_rel_grad_kernel[(triton.cdiv(length, 8 * bq) * 8, batch * heads)](
        dbias.data, proj.contiguous(), d_rel, length, dbias.batch_stride, H=heads, E=extent, R=rank, WR=dbias.row,
        BQ=bq, BE=be, num_warps=warps,
    )
    return d_rel


def _relative_logits(rel_states: torch.Tensor, proj: torch.Tensor):
    """The band's relative logits: sheared above LARGE_TOKENS tokens (with the tile configs those calls run), the
    plain ``[B, S, H, E]`` product at and below it."""
    batch, length = rel_states.shape[:2]
    # (A trained projection takes the plain path: its gradient reads the plain bias gradient.)
    if batch * length > LARGE_TOKENS and rel_states.shape[-1] >= 16 and proj.shape[-1] % 8 == 0 and not proj.requires_grad:
        return _ShearedBias.build(rel_states, proj)
    return rel_states @ proj


def _bias_args(bias) -> tuple:
    """``(Bias, SB, WR, SHEARED)`` kernel arguments of a plain ``[B, S, H, E]`` bias or a :class:`_ShearedBias`."""
    if isinstance(bias, _ShearedBias):
        return bias.data, bias.batch_stride, bias.row, True
    return bias, 0, bias.shape[-1], False


def _band_forward(q, k, v, bias, scale, window, sinks=None):
    """The band's ``(out [B, S, H, D], lse [B, H, S])``; with ``sinks`` (``[B, S, H]``, contiguous), merged with the
    sink: the final output and the log-normalizer over the band and the sink."""
    batch, length, heads, dim = q.shape
    group = heads // k.shape[2]
    out = torch.empty((batch, length, heads, dim), device=q.device, dtype=q.dtype)
    lse = torch.empty((batch, heads, length), device=q.device, dtype=torch.float32)
    data, batch_stride, row, sheared = _bias_args(bias)
    bm, bn, warps, stages = _config(sheared, batch * length, FWD_CONFIG, FWD_CONFIG_SMALL, FWD_CONFIG_LARGE)
    _band_fwd_kernel[(triton.cdiv(length, bm), batch * heads)](
        q, k, v, data, sinks if sinks is not None else q, out, lse, *_strides(q), *_strides(k), *_strides(v),
        length, batch_stride, scale, H=heads, GROUP=group, E=bias.shape[-1], W=window, D=dim, BM=bm, BN=bn,
        MERGE_SINK=sinks is not None, SHEARED=sheared, WR=row, num_warps=warps, num_stages=stages,
    )
    return out, lse


@triton.jit(do_not_specialize=["S"])
def _band_delta_kernel(DO, O, Lse, Sink, Delta, DSink, S, H: tl.constexpr, D: tl.constexpr, BR: tl.constexpr):
    """Per (b, s, h): delta = dO . O into ``[B, H, S]`` and the sink's gradient -exp(sink - lse) * delta into
    ``[B, S, H]``."""
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    total = S * H
    ok = rows < total
    offs_d = tl.arange(0, D)
    r64 = rows.to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    base = (b * total + r64)[:, None] * D + offs_d[None, :]
    do = tl.load(DO + base, mask=ok[:, None], other=0.0).to(tl.float32)
    o = tl.load(O + base, mask=ok[:, None], other=0.0).to(tl.float32)
    delta = tl.sum(do * o, axis=1)
    s = rows // H
    h = rows - s * H
    lse_off = (b * H + h) * S + s
    tl.store(Delta + lse_off, delta, mask=ok)
    lse = tl.load(Lse + lse_off, mask=ok, other=0.0)
    sink = tl.load(Sink + b * total + r64, mask=ok, other=0.0).to(tl.float32)
    tl.store(DSink + b * total + r64, (-tl.exp(sink - lse) * delta).to(DSink.dtype.element_ty), mask=ok)


def _delta_and_sink_grad(d_out, out, lse, sinks):
    batch, length, heads, dim = out.shape
    delta = torch.empty((batch, heads, length), device=out.device, dtype=torch.float32)
    d_sink = torch.empty((batch, length, heads), device=out.device, dtype=sinks.dtype)
    rows = 64
    _band_delta_kernel[(triton.cdiv(length * heads, rows), batch)](
        d_out, out, lse, sinks, delta, d_sink, length, H=heads, D=dim, BR=rows, num_warps=4
    )
    return delta, d_sink


def _band_backward(q, k, v, bias, d_out, lse, delta, scale, window):
    batch, length, heads, dim = q.shape
    kv_heads = k.shape[2]
    group = heads // kv_heads
    dq = torch.empty((batch, length, heads, dim), device=q.device, dtype=q.dtype)
    dk = torch.empty((batch, length, kv_heads, dim), device=q.device, dtype=k.dtype)
    dv = torch.empty((batch, length, kv_heads, dim), device=q.device, dtype=v.dtype)
    extent = bias.shape[-1]
    data, batch_stride, row, sheared = _bias_args(bias)
    if sheared:
        # Read back by _sheared_rel_grad only at the distances each query reaches.
        dbias = _ShearedBias(bias.shape, q.device, bias.dtype)
        dbias_data = dbias.data
    else:
        # The dQ kernel writes every distance a query reaches; only the first ``window - 1`` queries reach fewer.
        dbias = torch.empty((batch, length, heads, extent), device=q.device, dtype=bias.dtype)
        dbias[:, : min(length, window)].zero_()
        dbias_data = dbias
    bm, bn, warps, stages = _config(sheared, batch * length, DKDV_CONFIG, DKDV_CONFIG_SMALL, DKDV_CONFIG)
    _band_bwd_dkdv_kernel[(triton.cdiv(length, bn), batch * kv_heads)](
        q, k, v, data, d_out, lse, delta, dk, dv, *_strides(q), *_strides(k), *_strides(v), length, batch_stride,
        scale, H=heads, GROUP=group, E=extent, W=window, D=dim, BM=bm, BN=bn, SHEARED=sheared, WR=row,
        num_warps=warps, num_stages=stages,
    )
    bm, bn, warps, stages = _config(sheared, batch * length, DQ_CONFIG, DQ_CONFIG_SMALL, DQ_CONFIG_LARGE)
    _band_bwd_dq_kernel[(triton.cdiv(length, bm), batch * heads)](
        q, k, v, data, d_out, lse, delta, dq, dbias_data, *_strides(q), *_strides(k), *_strides(v), length, batch_stride,
        scale, H=heads, GROUP=group, E=extent, W=window, D=dim, BM=bm, BN=bn, SHEARED=sheared, WR=row,
        num_warps=warps, num_stages=stages,
    )
    return dq, dk, dv, dbias


def _far_forward(q, k, v, scale, extent):
    from flash_attn_interface import _flash_attn_forward  # noqa: PLC0415

    out, lse, *_ = _flash_attn_forward(
        q[:, extent:], k[:, :-extent], v[:, :-extent], softmax_scale=scale, causal=True
    )
    return out, lse


def _far_backward(q, k, v, d_out, out, lse, scale, extent):
    from flash_attn_interface import _flash_attn_backward  # noqa: PLC0415

    qf, kf, vf = q[:, extent:].contiguous(), k[:, :-extent].contiguous(), v[:, :-extent].contiguous()
    dq, dk, dv = torch.empty_like(qf), torch.empty_like(kf), torch.empty_like(vf)
    _flash_attn_backward(
        d_out[:, extent:].contiguous(),
        qf,
        kf,
        vf,
        out[:, extent:].contiguous(),
        lse[:, :, extent:].contiguous(),
        dq=dq,
        dk=dk,
        dv=dv,
        softmax_scale=scale,
        is_causal=True,
    )
    return dq, dk, dv


@triton.jit(do_not_specialize=["S", "EXT"])
def _far_merge_kernel(Out, Lse, OutFar, LseFar, Sink, S, EXT, H: tl.constexpr, D: tl.constexpr, BR: tl.constexpr):
    """Per (b, s, h), in place: ``Lse`` (the band's, ``[B, H, S]``) becomes the log-normalizer over the band, the sink
    and, on rows ``s >= EXT``, the far part (``LseFar`` ``[B, H, S - EXT]``); ``Out`` (the band's, ``[B, S, H, D]``)
    becomes the two parts' outputs weighted by their shares of it."""
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    total = S * H
    ok = rows < total
    offs_d = tl.arange(0, D)
    r64 = rows.to(tl.int64)
    b = tl.program_id(1).to(tl.int64)
    s = r64 // H
    h = r64 - s * H
    far = ok & (s >= EXT)
    far_rows = S - EXT
    lse_off = (b * H + h) * S + s
    lse_band = tl.load(Lse + lse_off, mask=ok, other=0.0)
    sink = tl.load(Sink + b * total + r64, mask=ok, other=0.0).to(tl.float32)
    lse_far = tl.load(LseFar + (b * H + h) * far_rows + (s - EXT), mask=far, other=0.0)
    top = tl.maximum(lse_band, sink)
    top = tl.where(far, tl.maximum(top, lse_far), top)
    mass = tl.exp(lse_band - top) + tl.exp(sink - top) + tl.where(far, tl.exp(lse_far - top), 0.0)
    lse = top + tl.log(mass)
    tl.store(Lse + lse_off, lse, mask=ok)
    band_share = tl.exp(lse_band - lse)
    far_share = tl.where(far, tl.exp(lse_far - lse), 0.0)
    base = (b * total + r64)[:, None] * D + offs_d[None, :]
    far_base = ((b * far_rows + (s - EXT)) * H + h)[:, None] * D + offs_d[None, :]
    out_band = tl.load(Out + base, mask=ok[:, None], other=0.0).to(tl.float32)
    out_far = tl.load(OutFar + far_base, mask=far[:, None], other=0.0).to(tl.float32)
    merged = out_band * band_share[:, None] + out_far * far_share[:, None]
    tl.store(Out + base, merged.to(Out.dtype.element_ty), mask=ok[:, None])


def _far_merge(out, lse, out_far, lse_far, sinks, extent):
    """One pass in place of the ~10 full-size fp32 elementwise passes of the same merge written in torch."""
    batch, length, heads, dim = out.shape
    rows = 64
    _far_merge_kernel[(triton.cdiv(length * heads, rows), batch)](
        out, lse, out_far.contiguous(), lse_far.contiguous(), sinks, length, extent, H=heads, D=dim, BR=rows,
        num_warps=4,
    )


class _BandAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, rel_states, proj, sinks, scale, window, far, stash, hold):
        """``q`` ``[B, S, H, D]``, ``k``/``v`` ``[B, S, KV, D]``, the relative logits ``rel_states @ proj``
        (``[B, S, H, R] @ [R, E]``), ``sinks`` ``[B, S, H]``. The ``[B, S, H, E]`` logits are rebuilt in the backward
        rather than held. ``stash`` (a dict) carries a checkpointed call's output from its first pass to its recompute,
        which then runs no attention kernel: the first pass fills it, the recompute takes it. ``hold`` keeps the
        relative logits for the backward (the caller knows the device has the room) instead of rebuilding them."""
        extent = proj.shape[-1]
        length = q.shape[1]
        sinks = sinks.contiguous()
        use_far = far and length > extent
        ctx.bias = None
        recorded = stash.pop("band", None) if stash is not None else None
        if recorded is not None:
            out, lse = recorded
            ctx.save_for_backward(q, k, v, rel_states, proj, sinks, out, lse)
            ctx.meta = (scale, window, use_far)
            return out
        bias = _relative_logits(rel_states, proj)
        if not use_far:
            out, lse = _band_forward(q, k, v, bias, scale, window, sinks)
        else:
            out, lse = _band_forward(q, k, v, bias, scale, window)
            out_far, lse_far = _far_forward(q, k, v, scale, extent)
            if FAR_MERGE_KERNEL and out_far.dtype == out.dtype and lse_far.dtype == lse.dtype:
                _far_merge(out, lse, out_far, lse_far, sinks, extent)
            else:
                out_band, lse_band = out, lse
                lse = torch.logaddexp(lse_band, sinks.float().permute(0, 2, 1))
                lse_rows = lse[:, :, extent:]
                lse_rows.copy_(torch.logaddexp(lse_rows, lse_far))
                merged = out_band.float() * torch.exp(lse_band - lse).transpose(1, 2).unsqueeze(-1)
                far_weight = torch.exp(lse_far - lse[:, :, extent:]).transpose(1, 2).unsqueeze(-1)
                merged[:, extent:] += out_far.float() * far_weight
                out = merged.to(q.dtype)
                del out_band, lse_band
            del out_far, lse_far
        if hold:
            ctx.bias = bias
        del bias
        if stash is not None and not torch.is_grad_enabled():
            stash["band"] = (out, lse)
        ctx.save_for_backward(q, k, v, rel_states, proj, sinks, out, lse)
        ctx.meta = (scale, window, use_far)
        return out

    @staticmethod
    def backward(ctx, d_out):
        q, k, v, rel_states, proj, sinks, out, lse = ctx.saved_tensors
        scale, window, use_far = ctx.meta
        d_out = d_out.contiguous()
        bias, ctx.bias = ctx.bias, None
        if bias is None:
            bias = _relative_logits(rel_states, proj)
        delta, d_sink = _delta_and_sink_grad(d_out, out, lse, sinks)
        dq, dk, dv, dbias = _band_backward(q, k, v, bias, d_out, lse, delta, scale, window)
        del bias
        if use_far:
            extent = proj.shape[-1]
            dq_far, dk_far, dv_far = _far_backward(q, k, v, d_out, out, lse, scale, extent)
            dq[:, extent:] += dq_far
            dk[:, :-extent] += dk_far
            dv[:, :-extent] += dv_far
        if not ctx.needs_input_grad[3]:
            d_rel = None
        elif isinstance(dbias, _ShearedBias):
            d_rel = _sheared_rel_grad(dbias, proj)
        else:
            d_rel = dbias @ proj.t()
        d_proj = None
        if ctx.needs_input_grad[4]:
            d_proj = rel_states.reshape(-1, rel_states.shape[-1]).t() @ dbias.reshape(-1, dbias.shape[-1])
        return dq, dk, dv, d_rel, d_proj, d_sink, None, None, None, None, None


def band_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
    window: int,
    full: bool,
    stash: dict | None = None,
    hold_bias: bool = False,
) -> torch.Tensor:
    """``[B, S, H, D]``: the band (distances below ``window``, which is the bias extent) with the relative logits
    ``rel_states @ proj`` (``[B, S, H, R] @ [R, E]``), the far part (``full``) without, and the sink, in one softmax.
    ``q`` ``[B, S, H, D]``, ``k``/``v`` ``[B, S, KV, D]``, ``sinks`` ``[B, S, H]``. ``stash``: a checkpointed call's
    slot, filled by its no-grad first pass and taken by its recompute."""
    if proj.shape[-1] != window:
        raise ValueError(f"the band covers the bias extent: window {window}, extent {proj.shape[-1]}")
    return _BandAttention.apply(
        q, k, v, rel_states, proj, sinks, float(scale), int(window), bool(full), stash, bool(hold_bias)
    )


def head_dim_supported(dim: int) -> bool:
    return dim in (64, 128) and math.log2(dim).is_integer()
