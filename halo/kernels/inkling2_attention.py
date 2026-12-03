"""Inkling 2's text attention as hand-written Triton kernels: causal (optionally sliding-window) attention over
token-major ``[batch, seq, heads, head_dim]`` projections with grouped key/value heads, the learned relative logits read
per score at their compact ``[batch, seq, heads, rel_extent]`` size, and the sink applied from the softmax normalizer.

It computes what ``inkling2_relative_flex`` computes for rows that hold one unpadded document each:

    score[q, k] = scale * <query[q], key[k]> + bias[q, q - k]   (the bias only where q - k < rel_extent)
    raw[q]      = softmax over k in (q - window, q] of score[q, k]  @ value        (rounded to the inputs' dtype)
    out[q]      = raw[q] * sigmoid(lse[q] - sink[q])                              (rounded again)

The relative logits arrive reversed along their last axis (``logits[..., rel_extent - 1 - d]`` is the logit at distance
``d``, as ``relative_states @ proj.flip(-1)`` makes them): a query row's logits for a tile of keys are then one
ascending run of memory, which the kernels read and write as they do a key tile.

Every batch row and head is one launch, where the flex path makes one compiled call per row. A query tile meets three
kinds of key tile: ``far`` ones (a full-attention layer's keys at least ``rel_extent`` behind: no bias, no mask),
``interior`` ones (every pair in reach and causal: the bias read unmasked) and ``edge`` ones (the diagonal and the tiles
the window or the relative extent cuts: masked). The backward is three launches: an elementwise one through the sink
share, one over query tiles (query and relative-logit gradients) and one over key tiles (key and value gradients), both
recomputing the probabilities from the saved normalizer."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.models.recompute_stash import recording_stash, replaying_stash

# Launch settings of the three tiled kernels: query rows by key rows per tile, warps and pipeline stages. Measured on
# an H200 at head_dim 128 (16,384 tokens, sliding / full layer): forward 2.6 / 5.6 ms, backward 4.2 / 16.2 ms. The
# settings matter: the forward at 128 x 64 runs half as fast, either backward kernel with 8 warps up to twice as slow,
# and with 2 warps ten times.
_FWD = {"BLOCK_M": 128, "BLOCK_N": 128, "num_warps": 8, "num_stages": 2}
_BWD_Q = {"BLOCK_M": 64, "BLOCK_N": 32, "num_warps": 4, "num_stages": 2}
_BWD_KV = {"BLOCK_M": 64, "BLOCK_N": 64, "num_warps": 4, "num_stages": 2}
_PRE_TILE = 2048
# Sequence lengths that are a multiple of this hold only whole tiles, and their kernels carry no length masks.
_ALIGNMENT = 128
_FAR, _INTERIOR, _EDGE = 0, 1, 2


@triton.jit
def _tile(ptr, offs, mask, MASKED: tl.constexpr):
    if MASKED:
        x = tl.load(ptr + offs, mask=mask, other=0.0)
    else:
        x = tl.load(ptr + offs)
    return x


@triton.jit
def _scores(
    q, k, bias_ptr, bias_rows, offs_m, cols, scale, m_mask, n_mask,
    E: tl.constexpr, WINDOW: tl.constexpr, MODE: tl.constexpr, ALIGNED: tl.constexpr,
):
    """One tile's scores, a pair out of reach at -1e6: finite, so a tile holding no key in a query's reach leaves no
    NaN behind (the first tile with one rescales what it accumulated by ``exp(-1e6 - m) = 0``)."""
    s = tl.dot(q, tl.trans(k)) * scale
    # ``bias_rows`` points each query row at its logit for key 0, so a tile of keys is a contiguous ascending read.
    if MODE == 1:
        s = s + tl.load(bias_ptr + bias_rows[:, None] + cols[None, :]).to(tl.float32)
    if MODE == 2:
        dist = offs_m[:, None] - cols[None, :]
        near = (dist >= 0) & (dist < E)
        valid = dist >= 0
        if WINDOW > 0:
            valid = valid & (dist < WINDOW)
        if not ALIGNED:
            near = near & m_mask[:, None]
            valid = valid & n_mask[None, :] & m_mask[:, None]
        s = s + tl.load(bias_ptr + bias_rows[:, None] + cols[None, :], mask=near, other=0.0).to(tl.float32)
        s = tl.where(valid, s, -1.0e6)
    return s


@triton.jit
def _softmax_step(s, v, m_i, l_i, acc):
    m_new = tl.maximum(m_i, tl.max(s, axis=1))
    p = tl.exp(s - m_new[:, None])
    alpha = tl.exp(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, l_i, acc


@triton.jit
def _query_tile_bounds(start_m, seq_len, E: tl.constexpr, WINDOW: tl.constexpr, REACH: tl.constexpr,
                       ALIGNED: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """The key-tile ranges of the query tile at ``start_m``: ``[0, far_end)`` far, ``[far_end, int_start)`` and
    ``[int_end, hi)`` edge, ``[int_start, int_end)`` interior."""
    hi = tl.minimum(start_m + BLOCK_M, seq_len)
    if WINDOW > 0:
        far_end = (tl.maximum(start_m - (WINDOW - 1), 0) // BLOCK_N) * BLOCK_N
    else:
        far_end = (tl.maximum(start_m - E + 1, 0) // BLOCK_N) * BLOCK_N
    # Interior: the last query of the tile still reaches the tile's first key, and its first query is past its last.
    int_start = (tl.maximum(start_m + BLOCK_M - REACH + BLOCK_N - 1, 0) // BLOCK_N) * BLOCK_N
    int_start = tl.maximum(int_start, far_end)
    int_end = tl.maximum(((start_m + 1) // BLOCK_N) * BLOCK_N, int_start)
    if not ALIGNED:
        if start_m + BLOCK_M > seq_len:
            int_end = int_start
    return far_end, int_start, int_end, hi


@triton.jit(do_not_specialize=["seq_len"])
def _attn_fwd_kernel(
    q_ptr, k_ptr, v_ptr, bias_ptr, sink_ptr, out_ptr, raw_ptr, lse_ptr, seq_len, scale,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, E: tl.constexpr, WINDOW: tl.constexpr,
    REACH: tl.constexpr, ALIGNED: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    GROUP: tl.constexpr = HQ // HKV
    start_m = tl.program_id(0) * BLOCK_M
    bh = tl.program_id(1)
    batch = (bh // HQ).to(tl.int64)
    head = bh % HQ
    kv_head = head // GROUP
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    m_mask = offs_m < seq_len
    rows = batch * seq_len + offs_m
    q_offs = ((rows * HQ + head) * D)[:, None] + offs_d[None, :]
    bias_rows = (rows * HQ + head) * E + (E - 1) - offs_m
    kv_base = batch * seq_len
    q = _tile(q_ptr, q_offs, m_mask[:, None], not ALIGNED)

    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)
    far_end, int_start, int_end, hi = _query_tile_bounds(start_m, seq_len, E, WINDOW, REACH, ALIGNED, BLOCK_M, BLOCK_N)
    if WINDOW == 0:
        for start_n in range(0, far_end, BLOCK_N):
            cols = start_n + offs_n
            kv_offs = (((kv_base + cols) * HKV + kv_head) * D)[:, None] + offs_d[None, :]
            k = tl.load(k_ptr + kv_offs)
            v = tl.load(v_ptr + kv_offs)
            s = _scores(q, k, bias_ptr, bias_rows, offs_m, cols, scale, m_mask, m_mask, E, WINDOW, 0, ALIGNED)
            m_i, l_i, acc = _softmax_step(s, v, m_i, l_i, acc)
    for start_n in range(far_end, int_start, BLOCK_N):
        cols = start_n + offs_n
        n_mask = cols < seq_len
        kv_offs = (((kv_base + cols) * HKV + kv_head) * D)[:, None] + offs_d[None, :]
        k = _tile(k_ptr, kv_offs, n_mask[:, None], not ALIGNED)
        v = _tile(v_ptr, kv_offs, n_mask[:, None], not ALIGNED)
        s = _scores(q, k, bias_ptr, bias_rows, offs_m, cols, scale, m_mask, n_mask, E, WINDOW, 2, ALIGNED)
        m_i, l_i, acc = _softmax_step(s, v, m_i, l_i, acc)
    for start_n in range(int_start, int_end, BLOCK_N):
        cols = start_n + offs_n
        kv_offs = (((kv_base + cols) * HKV + kv_head) * D)[:, None] + offs_d[None, :]
        k = tl.load(k_ptr + kv_offs)
        v = tl.load(v_ptr + kv_offs)
        s = _scores(q, k, bias_ptr, bias_rows, offs_m, cols, scale, m_mask, m_mask, E, WINDOW, 1, ALIGNED)
        m_i, l_i, acc = _softmax_step(s, v, m_i, l_i, acc)
    for start_n in range(int_end, hi, BLOCK_N):
        cols = start_n + offs_n
        n_mask = cols < seq_len
        kv_offs = (((kv_base + cols) * HKV + kv_head) * D)[:, None] + offs_d[None, :]
        k = _tile(k_ptr, kv_offs, n_mask[:, None], not ALIGNED)
        v = _tile(v_ptr, kv_offs, n_mask[:, None], not ALIGNED)
        s = _scores(q, k, bias_ptr, bias_rows, offs_m, cols, scale, m_mask, n_mask, E, WINDOW, 2, ALIGNED)
        m_i, l_i, acc = _softmax_step(s, v, m_i, l_i, acc)

    lse = m_i + tl.log(l_i)
    raw = (acc / l_i[:, None]).to(raw_ptr.dtype.element_ty)
    head_rows = rows * HQ + head
    sink = tl.load(sink_ptr + head_rows, mask=m_mask, other=0.0).to(tl.float32)
    share = tl.sigmoid(lse - sink)
    tl.store(raw_ptr + q_offs, raw, mask=m_mask[:, None])
    tl.store(out_ptr + q_offs, raw.to(tl.float32) * share[:, None], mask=m_mask[:, None])
    tl.store(lse_ptr + head_rows, lse, mask=m_mask)


@triton.jit(do_not_specialize=["n_rows"])
def _attn_pre_bwd_kernel(
    grad_ptr, raw_ptr, lse_ptr, sink_ptr, do_ptr, coef_ptr, dsink_ptr, n_rows, D: tl.constexpr, BLOCK_R: tl.constexpr
):
    """Per ``(token, head)`` row, back through ``out = raw * sigmoid(lse - sink)``: the gradient of ``raw`` (rounded,
    as the eager cast's backward rounds it), the sink's gradient, and ``coef = dlse - <d raw, raw>``, the per-row term
    of the scores' gradient ``p * (<d raw, v> + coef)``."""
    r = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = r < n_rows
    offs = r[:, None] * D + tl.arange(0, D)[None, :]
    grad = tl.load(grad_ptr + offs, mask=rm[:, None], other=0.0).to(tl.float32)
    raw = tl.load(raw_ptr + offs, mask=rm[:, None], other=0.0).to(tl.float32)
    lse = tl.load(lse_ptr + r, mask=rm, other=0.0)
    sink = tl.load(sink_ptr + r, mask=rm, other=0.0).to(tl.float32)
    share = tl.sigmoid(lse - sink)
    d_raw = (grad * share[:, None]).to(do_ptr.dtype.element_ty)
    d_lse = tl.sum(grad * raw, axis=1) * share * (1.0 - share)
    delta = tl.sum(d_raw.to(tl.float32) * raw, axis=1)
    tl.store(do_ptr + offs, d_raw, mask=rm[:, None])
    tl.store(coef_ptr + r, d_lse - delta, mask=rm)
    tl.store(dsink_ptr + r, -d_lse, mask=rm)


@triton.jit(do_not_specialize=["seq_len"])
def _attn_bwd_q_kernel(
    q_ptr, k_ptr, v_ptr, bias_ptr, lse_ptr, do_ptr, coef_ptr, dq_ptr, dbias_ptr, seq_len, scale,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, E: tl.constexpr, WINDOW: tl.constexpr,
    REACH: tl.constexpr, ALIGNED: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """One query tile against its keys: the query gradient, and each score's gradient stored at its relative
    distance (every ``(query, distance)`` entry belongs to one key, so the store is no accumulation)."""
    GROUP: tl.constexpr = HQ // HKV
    start_m = tl.program_id(0) * BLOCK_M
    bh = tl.program_id(1)
    batch = (bh // HQ).to(tl.int64)
    head = bh % HQ
    kv_head = head // GROUP
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    m_mask = offs_m < seq_len
    rows = batch * seq_len + offs_m
    q_offs = ((rows * HQ + head) * D)[:, None] + offs_d[None, :]
    bias_rows = (rows * HQ + head) * E + (E - 1) - offs_m
    head_rows = rows * HQ + head
    kv_base = batch * seq_len
    q = _tile(q_ptr, q_offs, m_mask[:, None], not ALIGNED)
    do = _tile(do_ptr, q_offs, m_mask[:, None], not ALIGNED)
    lse = tl.load(lse_ptr + head_rows, mask=m_mask, other=0.0)
    coef = tl.load(coef_ptr + head_rows, mask=m_mask, other=0.0)
    dq = tl.zeros((BLOCK_M, D), dtype=tl.float32)
    far_end, int_start, int_end, hi = _query_tile_bounds(start_m, seq_len, E, WINDOW, REACH, ALIGNED, BLOCK_M, BLOCK_N)
    if WINDOW == 0:
        for start_n in range(0, far_end, BLOCK_N):
            cols = start_n + offs_n
            kv_offs = (((kv_base + cols) * HKV + kv_head) * D)[:, None] + offs_d[None, :]
            k = tl.load(k_ptr + kv_offs)
            v = tl.load(v_ptr + kv_offs)
            s = _scores(q, k, bias_ptr, bias_rows, offs_m, cols, scale, m_mask, m_mask, E, WINDOW, 0, ALIGNED)
            ds = tl.exp(s - lse[:, None]) * (tl.dot(do, tl.trans(v)) + coef[:, None])
            dq += tl.dot(ds.to(k.dtype), k)
    for start_n in range(far_end, int_start, BLOCK_N):
        cols = start_n + offs_n
        n_mask = cols < seq_len
        kv_offs = (((kv_base + cols) * HKV + kv_head) * D)[:, None] + offs_d[None, :]
        k = _tile(k_ptr, kv_offs, n_mask[:, None], not ALIGNED)
        v = _tile(v_ptr, kv_offs, n_mask[:, None], not ALIGNED)
        s = _scores(q, k, bias_ptr, bias_rows, offs_m, cols, scale, m_mask, n_mask, E, WINDOW, 2, ALIGNED)
        ds = tl.exp(s - lse[:, None]) * (tl.dot(do, tl.trans(v)) + coef[:, None])
        dist = offs_m[:, None] - cols[None, :]
        tl.store(dbias_ptr + bias_rows[:, None] + cols[None, :], ds, mask=(dist >= 0) & (dist < E) & (s > -1.0e5))
        dq += tl.dot(ds.to(k.dtype), k)
    for start_n in range(int_start, int_end, BLOCK_N):
        cols = start_n + offs_n
        kv_offs = (((kv_base + cols) * HKV + kv_head) * D)[:, None] + offs_d[None, :]
        k = tl.load(k_ptr + kv_offs)
        v = tl.load(v_ptr + kv_offs)
        s = _scores(q, k, bias_ptr, bias_rows, offs_m, cols, scale, m_mask, m_mask, E, WINDOW, 1, ALIGNED)
        ds = tl.exp(s - lse[:, None]) * (tl.dot(do, tl.trans(v)) + coef[:, None])
        tl.store(dbias_ptr + bias_rows[:, None] + cols[None, :], ds)
        dq += tl.dot(ds.to(k.dtype), k)
    for start_n in range(int_end, hi, BLOCK_N):
        cols = start_n + offs_n
        n_mask = cols < seq_len
        kv_offs = (((kv_base + cols) * HKV + kv_head) * D)[:, None] + offs_d[None, :]
        k = _tile(k_ptr, kv_offs, n_mask[:, None], not ALIGNED)
        v = _tile(v_ptr, kv_offs, n_mask[:, None], not ALIGNED)
        s = _scores(q, k, bias_ptr, bias_rows, offs_m, cols, scale, m_mask, n_mask, E, WINDOW, 2, ALIGNED)
        ds = tl.exp(s - lse[:, None]) * (tl.dot(do, tl.trans(v)) + coef[:, None])
        dist = offs_m[:, None] - cols[None, :]
        tl.store(dbias_ptr + bias_rows[:, None] + cols[None, :], ds, mask=(dist >= 0) & (dist < E) & (s > -1.0e5))
        dq += tl.dot(ds.to(k.dtype), k)
    tl.store(dq_ptr + q_offs, dq * scale, mask=m_mask[:, None])


@triton.jit
def _key_tile_grads(
    q_ptr, do_ptr, lse_ptr, coef_ptr, bias_ptr, k, v, dk, dv, start_m, kv_base, head, cols, n_mask, seq_len, scale,
    HQ: tl.constexpr, D: tl.constexpr, E: tl.constexpr, WINDOW: tl.constexpr, MODE: tl.constexpr,
    ALIGNED: tl.constexpr, BLOCK_M: tl.constexpr,
):
    """One query tile's share of a key tile's gradients."""
    qi = start_m + tl.arange(0, BLOCK_M)
    m_mask = qi < seq_len
    rows = kv_base + qi
    q_offs = ((rows * HQ + head) * D)[:, None] + tl.arange(0, D)[None, :]
    head_rows = rows * HQ + head
    q = _tile(q_ptr, q_offs, m_mask[:, None], not ALIGNED)
    do = _tile(do_ptr, q_offs, m_mask[:, None], not ALIGNED)
    lse = tl.load(lse_ptr + head_rows, mask=m_mask, other=0.0)
    coef = tl.load(coef_ptr + head_rows, mask=m_mask, other=0.0)
    s = _scores(q, k, bias_ptr, head_rows * E + (E - 1) - qi, qi, cols, scale, m_mask, n_mask, E, WINDOW, MODE, ALIGNED)
    p = tl.exp(s - lse[:, None])
    if MODE != 2:
        if not ALIGNED:
            p = tl.where(m_mask[:, None] & n_mask[None, :], p, 0.0)
    dv += tl.dot(tl.trans(p.to(do.dtype)), do)
    ds = p * (tl.dot(do, tl.trans(v)) + coef[:, None])
    dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
    return dk, dv


@triton.jit(do_not_specialize=["seq_len"])
def _attn_bwd_kv_kernel(
    q_ptr, k_ptr, v_ptr, bias_ptr, lse_ptr, do_ptr, coef_ptr, dk_ptr, dv_ptr, seq_len, scale,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, E: tl.constexpr, WINDOW: tl.constexpr,
    REACH: tl.constexpr, ALIGNED: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """One key tile against the queries that reach it, over the query heads of its key/value head."""
    GROUP: tl.constexpr = HQ // HKV
    start_n = tl.program_id(0) * BLOCK_N
    bg = tl.program_id(1)
    batch = (bg // HKV).to(tl.int64)
    kv_head = bg % HKV
    cols = start_n + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    n_mask = cols < seq_len
    kv_base = batch * seq_len
    kv_offs = (((kv_base + cols) * HKV + kv_head) * D)[:, None] + offs_d[None, :]
    k = _tile(k_ptr, kv_offs, n_mask[:, None], not ALIGNED)
    v = _tile(v_ptr, kv_offs, n_mask[:, None], not ALIGNED)
    dk = tl.zeros((BLOCK_N, D), dtype=tl.float32)
    dv = tl.zeros((BLOCK_N, D), dtype=tl.float32)
    last_key = start_n + BLOCK_N - 1
    q_first = (start_n // BLOCK_M) * BLOCK_M
    if WINDOW > 0:
        q_stop = tl.minimum(last_key + WINDOW, seq_len)
        near_stop = q_stop
    else:
        q_stop = seq_len
        # From this query tile on, every query is at least E past every key of the block.
        near_stop = tl.minimum(((last_key + E + BLOCK_M - 1) // BLOCK_M) * BLOCK_M, seq_len)
    # Interior query tiles: their first query is at or past the block's last key, their last one still reaches its
    # first key, and they are whole.
    int_end = tl.minimum(((start_n + REACH) // BLOCK_M) * BLOCK_M, (seq_len // BLOCK_M) * BLOCK_M)
    int_end = tl.minimum(int_end, near_stop)
    int_start = tl.minimum(((last_key + BLOCK_M - 1) // BLOCK_M) * BLOCK_M, int_end)
    int_end = tl.maximum(int_end, int_start)
    if not ALIGNED:
        if start_n + BLOCK_N > seq_len:
            int_end = int_start
    for group_head in tl.static_range(GROUP):
        head = kv_head * GROUP + group_head
        for start_m in range(q_first, int_start, BLOCK_M):
            dk, dv = _key_tile_grads(
                q_ptr, do_ptr, lse_ptr, coef_ptr, bias_ptr, k, v, dk, dv, start_m, kv_base, head, cols, n_mask,
                seq_len, scale, HQ, D, E, WINDOW, 2, ALIGNED, BLOCK_M,
            )
        for start_m in range(int_start, int_end, BLOCK_M):
            dk, dv = _key_tile_grads(
                q_ptr, do_ptr, lse_ptr, coef_ptr, bias_ptr, k, v, dk, dv, start_m, kv_base, head, cols, n_mask,
                seq_len, scale, HQ, D, E, WINDOW, 1, True, BLOCK_M,
            )
        for start_m in range(int_end, near_stop, BLOCK_M):
            dk, dv = _key_tile_grads(
                q_ptr, do_ptr, lse_ptr, coef_ptr, bias_ptr, k, v, dk, dv, start_m, kv_base, head, cols, n_mask,
                seq_len, scale, HQ, D, E, WINDOW, 2, ALIGNED, BLOCK_M,
            )
        if WINDOW == 0:
            for start_m in range(near_stop, q_stop, BLOCK_M):
                dk, dv = _key_tile_grads(
                    q_ptr, do_ptr, lse_ptr, coef_ptr, bias_ptr, k, v, dk, dv, start_m, kv_base, head, cols, n_mask,
                    seq_len, scale, HQ, D, E, WINDOW, 0, ALIGNED, BLOCK_M,
                )
    tl.store(dk_ptr + kv_offs, dk * scale, mask=n_mask[:, None])
    tl.store(dv_ptr + kv_offs, dv, mask=n_mask[:, None])


@triton.jit(do_not_specialize=["n_rows"])
def _attn_share_kernel(raw_ptr, lse_ptr, sink_ptr, out_ptr, n_rows, D: tl.constexpr, BLOCK_R: tl.constexpr):
    """``out = raw * sigmoid(lse - sink)`` per ``(token, head)`` row, as the forward kernel's last lines make it."""
    r = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    rm = r < n_rows
    offs = r[:, None] * D + tl.arange(0, D)[None, :]
    raw = tl.load(raw_ptr + offs, mask=rm[:, None], other=0.0)
    lse = tl.load(lse_ptr + r, mask=rm, other=0.0)
    sink = tl.load(sink_ptr + r, mask=rm, other=0.0).to(tl.float32)
    share = tl.sigmoid(lse - sink)
    tl.store(out_ptr + offs, raw.to(tl.float32) * share[:, None], mask=rm[:, None])


def can_fuse_relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    relative_proj: torch.Tensor,
    sinks: torch.Tensor,
) -> bool:
    """Whether :func:`relative_attention` takes token-major ``[B, S, HQ, D]`` queries, ``[B, S, HKV, D]`` keys and
    values, the relative logits as their factors (``[B, S, HQ, R]`` states and a frozen ``[R, E]`` projection) and
    ``[B, S, HQ]`` sinks."""
    if query.dim() != 4 or key.dim() != 4 or relative_states.dim() != 4 or relative_proj.dim() != 2 or sinks.dim() != 3:
        return False
    batch, seq_len, heads, head_dim = query.shape
    kv_heads = key.shape[2]
    return (
        query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16)
        and key.dtype == query.dtype == value.dtype == relative_states.dtype == relative_proj.dtype == sinks.dtype
        and key.shape == value.shape == (batch, seq_len, kv_heads, head_dim)
        and relative_states.shape == (batch, seq_len, heads, relative_proj.shape[0])
        and relative_proj.shape[1] >= 1
        and not relative_proj.requires_grad
        and sinks.shape == (batch, seq_len, heads)
        and head_dim in (32, 64, 128)
        and kv_heads >= 1
        and heads % kv_heads == 0
        and seq_len >= 1
        and all(t.is_contiguous() for t in (query, key, value, relative_states, sinks))
    )


def _constants(query, key, extent, window) -> dict:
    window = int(window) if window else 0
    return {
        "HQ": query.shape[2],
        "HKV": key.shape[2],
        "D": query.shape[3],
        "E": extent,
        "WINDOW": window,
        "REACH": min(extent, window) if window else extent,
        "ALIGNED": query.shape[1] % _ALIGNMENT == 0,
    }


class _RelativeAttention(torch.autograd.Function):
    """The relative logits enter as their factors: the ``[B, S, HQ, E]`` plane (most of what a layer call would hold
    for its backward) is built for the forward and again for the backward, one rank-``R`` product each. ``stashed``
    is a checkpointed forward's ``(raw, lse)``, which the recompute takes instead of running the attention again."""

    @staticmethod
    def forward(ctx, query, key, value, states, proj, sinks, scale, window, stashed):
        batch, seq_len, heads, head_dim = query.shape
        out = torch.empty_like(query)
        if stashed is None:
            raw = torch.empty_like(query)
            lse = torch.empty((batch, seq_len, heads), device=query.device, dtype=torch.float32)
            bias = states @ proj
            constants = _constants(query, key, proj.shape[1], window)
            _attn_fwd_kernel[(triton.cdiv(seq_len, _FWD["BLOCK_M"]), batch * heads)](
                query, key, value, bias, sinks, out, raw, lse, seq_len, float(scale), **constants, **_FWD
            )
            del bias
        else:
            raw, lse = stashed
            n_rows = batch * seq_len * heads
            block_r = max(1, _PRE_TILE // head_dim)
            _attn_share_kernel[(triton.cdiv(n_rows, block_r),)](
                raw, lse, sinks, out, n_rows, D=head_dim, BLOCK_R=block_r, num_warps=4
            )
        ctx.save_for_backward(query, key, value, states, proj, sinks, raw, lse)
        ctx.scale, ctx.window = float(scale), window
        ctx.mark_non_differentiable(raw, lse)
        return out, raw, lse

    @staticmethod
    def backward(ctx, grad_out, _grad_raw, _grad_lse):
        query, key, value, states, proj, sinks, raw, lse = ctx.saved_tensors
        batch, seq_len, heads, head_dim = query.shape
        kv_heads = key.shape[2]
        grad = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        d_raw = torch.empty_like(query)
        coef = torch.empty_like(lse)
        d_sinks = torch.empty_like(sinks)
        n_rows = batch * seq_len * heads
        block_r = max(1, _PRE_TILE // head_dim)
        _attn_pre_bwd_kernel[(triton.cdiv(n_rows, block_r),)](
            grad, raw, lse, sinks, d_raw, coef, d_sinks, n_rows, D=head_dim, BLOCK_R=block_r, num_warps=4
        )
        bias = states @ proj
        constants = _constants(query, key, proj.shape[1], ctx.window)
        d_query = torch.empty_like(query)
        d_bias = torch.zeros_like(bias)
        _attn_bwd_q_kernel[(triton.cdiv(seq_len, _BWD_Q["BLOCK_M"]), batch * heads)](
            query, key, value, bias, lse, d_raw, coef, d_query, d_bias, seq_len, ctx.scale, **constants, **_BWD_Q
        )
        d_key, d_value = torch.empty_like(key), torch.empty_like(value)
        _attn_bwd_kv_kernel[(triton.cdiv(seq_len, _BWD_KV["BLOCK_N"]), batch * kv_heads)](
            query, key, value, bias, lse, d_raw, coef, d_key, d_value, seq_len, ctx.scale, **constants, **_BWD_KV
        )
        del bias
        d_states = d_bias @ proj.t()
        return d_query, d_key, d_value, d_states, None, d_sinks, None, None, None


def relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    relative_states: torch.Tensor,
    relative_proj: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
    window: int | None,
) -> torch.Tensor:
    """``[B, S, HQ, D]``: the causal attention of each query over its own row's keys (the last ``window`` of them on a
    sliding layer), with the relative logits ``relative_states @ relative_proj`` and the sink share. ``relative_proj``
    is reversed along its last axis (the logit at distance ``d`` at index ``E - 1 - d``). The operands must pass
    :func:`can_fuse_relative_attention`."""
    signature = (*query.shape, key.shape[2], relative_proj.shape[1], int(window or 0))
    replaying = replaying_stash()
    stashed = None if replaying is None else replaying.take("relative_attention", signature)
    out, raw, lse = _RelativeAttention.apply(
        query, key, value, relative_states, relative_proj, sinks, scale, window, stashed
    )
    recording = recording_stash()
    if recording is not None:
        recording.put("relative_attention", signature, raw, lse)
    return out
