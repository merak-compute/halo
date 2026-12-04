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
from triton.language.extra import libdevice

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453
# Where (b, q, h, distance) of the sheared relative logits sits past its batch's base (see _ShearedBias).
_SHEAR_OFFSET = tl.constexpr(7)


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
    MASKED: tl.constexpr,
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
        if SHEARED and not MASKED:
            # No score mask: outside the band a tile reads the -inf of the gaps between the logits' rows (keys past
            # the end are zeros at negative distances; a query past the end is not stored).
            s = qk * qk_scale + bias * 1.4426950408889634
        else:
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
    DS,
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
    MASKED: tl.constexpr,
):
    """With ``SHEARED``, also writes each score gradient ``dS`` (the relative logits' gradient) to ``DS`` in the sheared
    layout, which the dQ pass then reads instead of recomputing the scores; out-of-band entries are zeros that land in
    the gaps between rows. Without ``MASKED`` (whole query tiles only) the probabilities outside the band are zero
    through the -inf logits of those gaps, with no mask."""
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
                row_offsets = b64 * SB + h * WR + m64 * (H * WR)
                cols = (col0 + tl.arange(0, BN))[:, None]
                biasT = tl.load(Bias + row_offsets[None, :] + cols).to(tl.float32)
            else:
                biasT = tl.load(
                    Bias + ((b64 * S + m64[None, :]) * H + h) * E + dist, mask=valid, other=0.0
                ).to(tl.float32)
            if SHEARED and not MASKED:
                pT = tl.exp2(qkT * qk_scale + biasT * 1.4426950408889634 - lse[None, :])
            else:
                pT = tl.where(valid, tl.exp2(qkT * qk_scale + biasT * 1.4426950408889634 - lse[None, :]), 0.0)
            dv = tl.dot(pT.to(do.dtype), do, dv)
            dpT = tl.dot(v, tl.trans(do))
            dsT = pT * (dpT - di[None, :])
            if SHEARED:
                tl.store(DS + row_offsets[None, :] + cols, dsT.to(DS.dtype.element_ty), mask=m_ok[None, :])
            dk = tl.dot(dsT.to(q.dtype), q, dk)
    dk = dk * scale
    tl.store(DK + ((b64 * S + n64[:, None]) * KVH + kvh) * D + offs_d[None, :], dk.to(DK.dtype.element_ty), mask=n_ok[:, None])
    tl.store(DV + ((b64 * S + n64[:, None]) * KVH + kvh) * D + offs_d[None, :], dv.to(DV.dtype.element_ty), mask=n_ok[:, None])


@triton.jit(do_not_specialize=["S"])
def _band_dq_from_ds_kernel(
    K, DS, DQ, skb, sks, skh, S, SB, scale,
    H: tl.constexpr, GROUP: tl.constexpr, W: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
    WR: tl.constexpr, MASKED: tl.constexpr,
):
    """``dQ = scale * dS @ K`` over the band, ``dS`` read from the sheared score gradient the dK/dV pass wrote (entries
    outside the band, never written or zero, are masked; without ``MASKED`` every entry read was written, the ones
    outside the band as zeros: see :func:`_band_backward`)."""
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
    rows = DS + b64 * SB + h * WR + m64 * (H * WR)
    dq = tl.zeros([BM, D], tl.float32)
    lo = tl.maximum(q0 - W + 1, 0)
    lo = (lo // BN) * BN
    hi = tl.minimum(q0 + BM, S)
    for start_n in range(lo, hi, BN):
        kv = start_n + (BN - 1) - rn
        kv_ok = (kv < S) & (kv >= 0)
        kv64 = kv.to(tl.int64)
        k = tl.load(K + b64 * skb + kv64[:, None] * sks + kvh * skh + offs_d[None, :], mask=kv_ok[:, None], other=0.0)
        col0 = tl.multiple_of(_SHEAR_OFFSET + 1 - BN - start_n, 8)
        ds = tl.load(rows[:, None] + (col0 + rn)[None, :])
        if MASKED:
            dist = offs_m[:, None] - kv[None, :]
            valid = (dist >= 0) & (dist < W) & kv_ok[None, :] & m_ok[:, None]
            ds = tl.where(valid, ds, 0.0)
        dq = tl.dot(ds.to(k.dtype), k, dq)
    dq = dq * scale
    tl.store(DQ + ((b64 * S + m64[:, None]) * H + h) * D + offs_d[None, :], dq.to(DQ.dtype.element_ty), mask=m_ok[:, None])


# BM, BN, num_warps, num_stages over the sheared relative logits (at 2048x8: forward 2.28 ms plain -> 0.74 ms sheared,
# backward 4.07 -> 2.62 ms). The kernels' plain-layout branches (SHEARED False) are not launched any more.
FWD_CONFIG_LARGE = (128, 64, 8, 3)
DQ_FROM_DS_CONFIG = (64, 64, 4, 3)
DKDV_CONFIG_LARGE = (64, 64, 4, 2)  # BM (queries), BN (keys); the dK/dV pass stores dS too
# Up to this many tokens the dK/dV pass takes half-width key blocks. Backward of one call, full / half width (same
# bits): 1x1024 0.196 / 0.183 ms, 1x2048 0.272 / 0.383, 1x4096 0.537 / 0.744 (so not at 2,048, where it was before).
DKDV_SMALL_TOKENS = 1024


def _strides(t: torch.Tensor) -> tuple[int, int, int]:
    return t.stride(0), t.stride(1), t.stride(2)


# The relative logits in the sheared layout: (b, q, h, distance) at ``_SHEAR_OFFSET + b * batch_stride + q * H * row
# + h * row + distance - q`` of the storage (``row`` = E + _SHEAR_GAP, so rows never overlap). A tile of consecutive
# queries and keys then reads rows ``H * row`` apart, each a contiguous, 16-byte aligned run (in the plain [B, S, H, E]
# layout the rows of a tile start one element apart, so no load vectorizes): with padding around the storage, the band
# kernels read whole tiles unmasked; what lies outside the band is in the gaps.
_SHEAR_PAD = 256  # >= BM + BN of any tile config
_SHEAR_GAP = 256  # between rows; >= 2 * BM of the forward tile
# The band kernels without their per-score masks: what a tile reads outside the band is the -inf of the gaps between
# the logits' rows (forward), a zero probability from it (dK/dV), a zero the dK/dV pass stored (dQ). Same bits; per
# call at 16,384 tokens forward 0.937 -> 0.741 ms, backward 2.146 -> 1.984 ms. The gaps are filled once per buffer:
# the buffers are reused (writing the gaps in the builder cost 0.21 ms a build, more than the masks).
MASK_FREE = True
# (dK/dV queries, dK/dV keys, dQ queries, dQ keys) for which the dQ pass reads only score gradients the dK/dV pass
# wrote (see _band_backward; sbx/bandt2.py checks each against a NaN-filled gradient buffer).
_DQ_COVERED = {
    (64, 32, 64, 64), (64, 64, 64, 64), (64, 128, 64, 64), (128, 64, 64, 64), (128, 128, 64, 64),
    (128, 64, 128, 64), (128, 64, 64, 128),
}
_LOGITS_POOL: dict = {"key": None, "free": [], "lent": 0}
_LENT_BACKWARDS = 2
# Set by the caller around the attention calls that run near its memory peak (the last decoder calls of a forward):
# a call that found the pool empty frees its buffer instead of pooling it.
LEND = [False]


def pooled_logits() -> list:
    """The free logits buffers and the projection tables. A CUDA graph captured over them reads and writes their
    addresses on every replay, so whoever keeps the graph keeps this list with it."""
    return list(_LOGITS_POOL["free"]) + [entry[2] for entry in _PROJ_TABLES.values()]


def drop_pooled_logits() -> None:
    _LOGITS_POOL["key"], _LOGITS_POOL["free"] = None, []


def idle_logits_bytes(most: int = 2) -> int:
    """The bytes of a pool that :func:`trim_pooled_logits` and ``LEND`` free at the caller's peak (at most ``most``
    buffers: calls that do not hold their logits), else 0."""
    free = _LOGITS_POOL["free"]
    return sum(bias.data._base.numel() * bias.data.element_size() for bias in free) if len(free) <= most else 0


def trim_pooled_logits(lend: bool, most: int = 2) -> None:
    """Free a pool of at most ``most`` buffers (the steps whose calls do not hold their logits: one buffer, ~1 GiB at
    16,384 tokens), for the caller's memory peak between two runs of attention calls: refilling one buffer's gaps
    costs ~0.3 ms where the buffer, idle at the step's peak, cost the checkpoint plan its room. ``lend``: the first
    backwards after it run at that peak too and do not keep their buffers either."""
    if len(_LOGITS_POOL["free"]) <= most:
        _LOGITS_POOL["free"] = []
    _LOGITS_POOL["lent"] = _LENT_BACKWARDS if lend else 0


SHEAR_BUILD_CONFIG = (16, 1024, 8)  # queries per program, column block, num_warps (tools/buildbench.py)
REL_GRAD_CONFIG = (32, 64, 2)  # the same for the relative logits' gradient (tools/relgradbench.py)
# The same two over whole query groups (no row mask) with the projection read from its shifted table: unmasked,
# aligned loads and stores. Builder 0.434 -> 0.391 ms and gradient 0.384 -> 0.286 ms a call at 16,384 tokens, same
# bits (a mask that varies along a row makes Triton load and store it element by element).
SHEAR_BUILD_FAST_CONFIG = (16, 1024, 4)
_TABLE_PAD = 64  # columns before distance ``aligned`` in the table: >= the gradient's column block, and 16
_PROJ_TABLES: dict = {}


def _shifted_proj(proj: torch.Tensor) -> torch.Tensor:
    """``[8, R, E + 2 * _TABLE_PAD]``: for each residue of a query modulo 8, the (frozen) projection from distance
    ``aligned - _TABLE_PAD`` on with zeros outside ``[0, E)``, so the column blocks a kernel reads for that residue
    start on 16-byte boundaries. Built once per projection tensor (kept with it, by identity and version)."""
    hit = _PROJ_TABLES.get(id(proj))
    if hit is not None and hit[0] is proj and hit[1] == proj._version:
        return hit[2]
    rank, extent = proj.shape
    aligned = (torch.arange(8, device=proj.device) + 8 - _SHEAR_OFFSET.value) % 8
    idx = aligned[:, None] - _TABLE_PAD + torch.arange(extent + 2 * _TABLE_PAD, device=proj.device)[None, :]
    inside = (idx >= 0) & (idx < extent)
    table = proj.detach()[:, idx.clamp(0, extent - 1)].permute(1, 0, 2)
    table = torch.where(inside[:, None, :], table, torch.zeros((), device=proj.device, dtype=proj.dtype)).contiguous()
    if len(_PROJ_TABLES) >= 256:
        _PROJ_TABLES.clear()
    _PROJ_TABLES[id(proj)] = (proj, proj._version, table)
    return table


@triton.jit
def _sheared_bias_fast_block(
    rel, rr, Table, Out, start, e_first, col, H: tl.constexpr, E: tl.constexpr, EP: tl.constexpr, WR: tl.constexpr,
    BQ: tl.constexpr, BE: tl.constexpr,
):
    cols = tl.arange(0, BE)
    offs_e = e_first + cols
    logits = tl.dot(rel, tl.load(Table + rr[:, None] * EP + (col + cols)[None, :]))
    rows = (8 * (H * WR - 1)) * tl.arange(0, BQ).to(tl.int64)
    # Outside the row's E distances lies a gap, which holds -inf.
    values = tl.where(((offs_e >= 0) & (offs_e < E))[None, :], logits, float("-inf"))
    tl.store(Out + tl.multiple_of(start + e_first, 8) + rows[:, None] + cols[None, :], values.to(Out.dtype.element_ty))


@triton.jit(do_not_specialize=["S", "SB"])
def _sheared_bias_fast_kernel(
    Rel, Table, Out, S, SB, H: tl.constexpr, E: tl.constexpr, EP: tl.constexpr, R: tl.constexpr, WR: tl.constexpr,
    BQ: tl.constexpr, BE: tl.constexpr, PAD: tl.constexpr,
):
    """_sheared_bias_kernel for ``S`` a multiple of ``8 * BQ``, the projection from :func:`_shifted_proj`."""
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_e = tl.program_id(2)
    b = pid_bh // H
    h = pid_bh - b * H
    residue = pid_q % 8
    q_first = (pid_q // 8) * (8 * BQ) + residue
    q64 = (q_first + 8 * tl.arange(0, BQ)).to(tl.int64)
    rr = tl.arange(0, R)
    rel = tl.load(Rel + ((b.to(tl.int64) * S + q64[:, None]) * H + h) * R + rr[None, :])
    start = b.to(tl.int64) * SB + h * WR + q_first.to(tl.int64) * (H * WR - 1) + _SHEAR_OFFSET
    aligned = (residue + 8 - _SHEAR_OFFSET) % 8
    table = Table + residue * (R * EP)
    if pid_e * BE < E:
        _sheared_bias_fast_block(
            rel, rr, table, Out, start, aligned + pid_e * BE, PAD + pid_e * BE, H, E, EP, WR, BQ, BE
        )
    else:
        _sheared_bias_fast_block(rel, rr, table, Out, start, aligned - 16, PAD - 16, H, E, EP, WR, BQ, 16)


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
        # Rows E + 256 apart: a forward tile (128 queries) reaches 127 distances past either end of a row, which must
        # not meet another row's logits; the dK/dV kernel's out-of-band (zero) gradient stores land in the gaps too.
        self.row = extent + _SHEAR_GAP
        self.batch_stride = length * heads * self.row
        self.dtype = dtype
        self.shape = tuple(shape)
        # Back padding: unmasked tiles run up to a tile past the last query.
        total = _SHEAR_PAD + batch * self.batch_stride + 128 * heads * self.row + _SHEAR_PAD
        storage = torch.empty(total, device=device, dtype=dtype)
        self.data = storage[_SHEAR_PAD:]
        self.pool = None

    @classmethod
    def pooled(cls, shape: tuple, device: torch.device, dtype: torch.dtype) -> "_ShearedBias":
        """A logits buffer of this shape whose gaps and padding hold -inf: a released one, or a new one filled once
        (the builder writes only the rows' ``E`` distances, so the gaps stay as they are for the buffer's life)."""
        key = (tuple(shape), device, dtype)
        if _LOGITS_POOL["key"] != key:
            # Another shape: its buffers go (a captured graph that reads them holds them itself, see pooled_logits).
            _LOGITS_POOL["key"], _LOGITS_POOL["free"] = key, []
        if _LOGITS_POOL["free"]:
            return _LOGITS_POOL["free"].pop()
        self = cls(shape, device, dtype)
        self.data._base.fill_(float("-inf"))
        self.pool = key
        return self

    def release(self, backward: bool = False) -> None:
        if self.pool is not None and _LOGITS_POOL["key"] == self.pool:
            if not _LOGITS_POOL["free"]:
                # The pool's one buffer at a time the step's memory peaks: freed, not kept idle.
                if backward and _LOGITS_POOL["lent"] > 0:
                    _LOGITS_POOL["lent"] -= 1
                    return
                if LEND[0]:
                    return
            _LOGITS_POOL["free"].append(self)

    @classmethod
    def build(cls, rel_states: torch.Tensor, proj: torch.Tensor) -> "_ShearedBias":
        batch, length, heads, rank = rel_states.shape
        extent = proj.shape[-1]
        self = cls.pooled((batch, length, heads, extent), rel_states.device, rel_states.dtype)
        rel = rel_states.contiguous()
        bq, be, warps = SHEAR_BUILD_FAST_CONFIG
        if length % (8 * bq) == 0 and extent % be == 0 and proj.dtype == rel.dtype:
            _sheared_bias_fast_kernel[(length // bq, batch * heads, extent // be + 1)](
                rel, _shifted_proj(proj), self.data, length, self.batch_stride, H=heads, E=extent,
                EP=extent + 2 * _TABLE_PAD, R=rank, WR=self.row, BQ=bq, BE=be, PAD=_TABLE_PAD, num_warps=warps,
            )
            return self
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


@triton.jit(do_not_specialize=["S", "SB"])
def _sheared_rel_grad_fast_kernel(
    DBias, Table, DRel, S, SB, H: tl.constexpr, E: tl.constexpr, EP: tl.constexpr, R: tl.constexpr, WR: tl.constexpr,
    BQ: tl.constexpr, BE: tl.constexpr, PAD: tl.constexpr,
):
    """_sheared_rel_grad_kernel for ``S`` a multiple of ``8 * BQ``: the same tiles and sums, the gradient loaded
    whole (what the mask dropped, garbage included, selected away) and the projection from :func:`_shifted_proj`."""
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // H
    h = pid_bh - b * H
    residue = pid_q % 8
    q_first = (pid_q // 8) * (8 * BQ) + residue
    offs_q = q_first + 8 * tl.arange(0, BQ)
    rr = tl.arange(0, R)
    first = b.to(tl.int64) * SB + h * WR + q_first.to(tl.int64) * (H * WR - 1) + _SHEAR_OFFSET
    rows = ((8 * (H * WR - 1)) * tl.arange(0, BQ).to(tl.int64))[:, None]
    aligned = (residue + 8 - _SHEAR_OFFSET) % 8
    table = Table + residue * (R * EP)
    cols = tl.arange(0, BE)
    acc = tl.zeros([BQ, R], tl.float32)
    # A block of distances past the group's last query holds no gradient (every cell of it is selected away below):
    # not read. At 1,024-token rows that is a third of the blocks.
    stop = tl.minimum(E + BE, q_first + 8 * (BQ - 1) - aligned + BE + 1)
    for i in range(0, stop, BE):
        e0 = aligned - BE + i
        offs_e = e0 + cols
        ok = (offs_e[None, :] >= 0) & (offs_e[None, :] < E) & (offs_e[None, :] <= offs_q[:, None])
        d = tl.load(DBias + tl.multiple_of(first + e0, 8) + rows + cols[None, :])
        d = tl.where(ok, d, 0.0)
        proj_t = tl.load(table + rr[None, :] * EP + (PAD - BE + i + cols)[:, None])
        acc = tl.dot(d, proj_t, acc)
    out = DRel + ((b.to(tl.int64) * S + offs_q.to(tl.int64)[:, None]) * H + h) * R + rr[None, :]
    tl.store(out, acc.to(DRel.dtype.element_ty))


def _sheared_rel_grad(dbias: "_ShearedBias", proj: torch.Tensor) -> torch.Tensor:
    batch, length, heads, extent = dbias.shape
    rank = proj.shape[0]
    d_rel = torch.empty((batch, length, heads, rank), device=proj.device, dtype=dbias.dtype)
    bq, be, warps = REL_GRAD_CONFIG
    if length % (8 * bq) == 0 and extent % be == 0 and be <= _TABLE_PAD and proj.dtype == dbias.dtype:
        _sheared_rel_grad_fast_kernel[(length // bq, batch * heads)](
            dbias.data, _shifted_proj(proj), d_rel, length, dbias.batch_stride, H=heads, E=extent,
            EP=extent + 2 * _TABLE_PAD, R=rank, WR=dbias.row, BQ=bq, BE=be, PAD=_TABLE_PAD, num_warps=warps,
        )
        return d_rel
    _sheared_rel_grad_kernel[(triton.cdiv(length, 8 * bq) * 8, batch * heads)](
        dbias.data, proj.contiguous(), d_rel, length, dbias.batch_stride, H=heads, E=extent, R=rank, WR=dbias.row,
        BQ=bq, BE=be, num_warps=warps,
    )
    return d_rel


def sheared_logits_cover(proj: torch.Tensor) -> bool:
    """The relative projections the sheared logits serve (``[R, E]``, frozen); the caller keeps FlexAttention for
    any other."""
    return proj.shape[0] >= 16 and proj.shape[-1] % 8 == 0 and not proj.requires_grad


def _relative_logits(rel_states: torch.Tensor, proj: torch.Tensor):
    return _ShearedBias.build(rel_states, proj)


def _bias_args(bias) -> tuple:
    """``(Bias, SB, WR, SHEARED)`` kernel arguments of a :class:`_ShearedBias`."""
    return bias.data, bias.batch_stride, bias.row, True


def _band_forward(q, k, v, bias, scale, window, sinks=None):
    """The band's ``(out [B, S, H, D], lse [B, H, S])``; with ``sinks`` (``[B, S, H]``, contiguous), merged with the
    sink: the final output and the log-normalizer over the band and the sink."""
    batch, length, heads, dim = q.shape
    group = heads // k.shape[2]
    out = torch.empty((batch, length, heads, dim), device=q.device, dtype=q.dtype)
    lse = torch.empty((batch, heads, length), device=q.device, dtype=torch.float32)
    data, batch_stride, row, sheared = _bias_args(bias)
    bm, bn, warps, stages = FWD_CONFIG_LARGE
    # A tile reaches at most bm + bn - 2 distances before a row or past it: inside the gap (every cell of it -inf).
    masked = not (MASK_FREE and bm + bn <= _SHEAR_GAP)
    _band_fwd_kernel[(triton.cdiv(length, bm), batch * heads)](
        q, k, v, data, sinks if sinks is not None else q, out, lse, *_strides(q), *_strides(k), *_strides(v),
        length, batch_stride, scale, H=heads, GROUP=group, E=bias.shape[-1], W=window, D=dim, BM=bm, BN=bn,
        MERGE_SINK=sinks is not None, SHEARED=sheared, WR=row, MASKED=masked, num_warps=warps, num_stages=stages,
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
    # Read back by _sheared_rel_grad only at the distances each query reaches.
    dbias = _ShearedBias(bias.shape, q.device, bias.dtype)
    dbias_data = dbias.data
    bm, bn, warps, stages = DKDV_CONFIG_LARGE
    if batch * length <= DKDV_SMALL_TOKENS:
        # Few key blocks: half-width ones fill the device (same query tiles, so each key's sums are unchanged).
        bn = bn // 2
    # Mask-free when every query tile is whole (a query past the end would count in a key's sums), a tile stays
    # inside the gaps (at most bm + bn - 2 distances before a row or past it) and, for the dQ pass, when the dK/dV
    # tiles wrote every score gradient its tiles read (_DQ_COVERED: the tile pairs for which that is worked out,
    # e.g. with 64-query tiles in both a pair of a dQ tile is a pair of its key's block, whose queries run from the
    # block's first tile to the one that holds the band's end for its last key).
    dq_bm, dq_bn, dq_warps, dq_stages = DQ_FROM_DS_CONFIG
    masked = not (MASK_FREE and length % bm == 0 and bm + bn <= _SHEAR_GAP)
    dq_masked = masked or not (
        (bm, bn, dq_bm, dq_bn) in _DQ_COVERED and length % dq_bm == 0 and length % dq_bn == 0 and window % 128 == 0
    )
    _band_bwd_dkdv_kernel[(triton.cdiv(length, bn), batch * kv_heads)](
        q, k, v, data, d_out, lse, delta, dk, dv, dbias_data, *_strides(q), *_strides(k),
        *_strides(v), length, batch_stride, scale, H=heads, GROUP=group, E=extent, W=window, D=dim, BM=bm, BN=bn,
        SHEARED=sheared, WR=row, MASKED=masked, num_warps=warps, num_stages=stages,
    )
    # dQ from the score gradient the dK/dV pass stored: one GEMM per tile, no recomputed scores.
    _band_dq_from_ds_kernel[(triton.cdiv(length, dq_bm), batch * heads)](
        k, dbias_data, dq, *_strides(k), length, batch_stride, scale, H=heads, GROUP=group, W=window, D=dim,
        BM=dq_bm, BN=dq_bn, WR=row, MASKED=dq_masked, num_warps=dq_warps, num_stages=dq_stages,
    )
    return dq, dk, dv, dbias


@triton.jit(do_not_specialize=["S"])
def _far_merge_kernel(
    Out, Lse, OutFar, LseFar, Sink, S, E: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BR: tl.constexpr
):
    """In place per (b, s, h): the band's output and log-normalizer merged with the sink (a zero-value key) and, at
    ``s >= E``, with the far part's, as ``logaddexp`` and the two ``exp`` weights compute them."""
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    total = S * H
    ok = rows < total
    offs_d = tl.arange(0, D)
    b = tl.program_id(1).to(tl.int64)
    r64 = rows.to(tl.int64)
    s = rows // H
    h = rows - s * H
    far = ok & (s >= E)
    lse_off = (b * H + h) * S + s
    band = tl.load(Lse + lse_off, mask=ok, other=0.0)
    sink = tl.load(Sink + b * total + r64, mask=ok, other=0.0).to(tl.float32)
    lse = tl.maximum(band, sink) + libdevice.log1p(tl.exp(-tl.abs(band - sink)))
    lse_far = tl.load(LseFar + (b * H + h) * (S - E) + (s - E), mask=far, other=0.0)
    lse = tl.where(far, tl.maximum(lse, lse_far) + libdevice.log1p(tl.exp(-tl.abs(lse - lse_far))), lse)
    base = (b * total + r64)[:, None] * D + offs_d[None, :]
    out = tl.load(Out + base, mask=ok[:, None], other=0.0).to(tl.float32) * tl.exp(band - lse)[:, None]
    far_base = ((b * (S - E) + (s - E)).to(tl.int64) * H + h)[:, None] * D + offs_d[None, :]
    out_far = tl.load(OutFar + far_base, mask=far[:, None], other=0.0).to(tl.float32)
    out += out_far * tl.where(far, tl.exp(lse_far - lse), 0.0)[:, None]
    tl.store(Out + base, out.to(Out.dtype.element_ty), mask=ok[:, None])
    tl.store(Lse + lse_off, lse, mask=ok)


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


class _BandAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, rel_states, proj, sinks, scale, window, far, stash, hold):
        """``q`` ``[B, S, H, D]``, ``k``/``v`` ``[B, S, KV, D]``, the relative logits ``rel_states @ proj``
        (``[B, S, H, R] @ [R, E]``), ``sinks`` ``[B, S, H]``. The ``[B, S, H, E]`` logits are rebuilt in the backward
        rather than held, unless ``hold``. ``stash`` (a dict) carries a checkpointed call's output from its first pass
        to its recompute, which then runs no attention kernel: the first pass fills it, the recompute takes it."""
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
        if hold:
            ctx.bias = bias
        if not use_far:
            out, lse = _band_forward(q, k, v, bias, scale, window, sinks)
        else:
            out, lse = _band_forward(q, k, v, bias, scale, window)
            out_far, lse_far = _far_forward(q, k, v, scale, extent)
            # One in-place pass where torch took a dozen over the fp32 copies of both outputs (4.2 -> 3.6 ms per
            # full-attention call at 16,384 tokens in the previous round); 1 in 20,000 outputs moves a bf16 step.
            batch, _, heads, dim = out.shape
            _far_merge_kernel[(triton.cdiv(length * heads, 64), batch)](
                out, lse, out_far.contiguous(), lse_far.contiguous(), sinks, length, E=extent, H=heads, D=dim, BR=64,
                num_warps=4,
            )
        if not hold:
            bias.release()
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
        bias.release(backward=True)
        del bias
        if use_far:
            extent = proj.shape[-1]
            dq_far, dk_far, dv_far = _far_backward(q, k, v, d_out, out, lse, scale, extent)
            dq[:, extent:] += dq_far
            dk[:, :-extent] += dk_far
            dv[:, :-extent] += dv_far
        d_rel = _sheared_rel_grad(dbias, proj) if ctx.needs_input_grad[3] else None
        return dq, dk, dv, d_rel, None, d_sink, None, None, None, None, None


# Tokens per step up to which a call with a graph holds its relative logits for the backward (0.45 GB per call at
# 4,096 tokens, 11 GB a step) instead of rebuilding them: the steps that keep every decoder call with room to spare.
# Above it the caller says (``hold``) whether its memory plan left the room.
HOLD_BIAS_TOKENS = 4096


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
    hold: bool | None = None,
) -> torch.Tensor:
    """``[B, S, H, D]``: the band (distances below ``window``, which is the bias extent) with the relative logits
    ``rel_states @ proj`` (``[B, S, H, R] @ [R, E]``), the far part (``full``) without, and the sink, in one softmax.
    ``q`` ``[B, S, H, D]``, ``k``/``v`` ``[B, S, KV, D]``, ``sinks`` ``[B, S, H]``. ``stash``: a checkpointed call's
    slot, filled by its no-grad first pass and taken by its recompute."""
    if proj.shape[-1] != window:
        raise ValueError(f"the band covers the bias extent: window {window}, extent {proj.shape[-1]}")
    if hold is None:
        hold = q.shape[0] * q.shape[1] <= HOLD_BIAS_TOKENS
    hold = bool(hold) and torch.is_grad_enabled()
    return _BandAttention.apply(q, k, v, rel_states, proj, sinks, float(scale), int(window), bool(full), stash, hold)


def head_dim_supported(dim: int) -> bool:
    return dim in (64, 128) and math.log2(dim).is_integer()
