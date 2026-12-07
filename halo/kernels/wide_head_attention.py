"""Causal self-attention for heads wider than every fused kernel takes (Gemma 4's head_dim-512 global layers), where
the only stock path past the matmul-attention budget is mem-efficient SDPA with a manual KV repeat."""

# The queries are taken in chunks of positions. Each chunk's fp32 scores come from one tensor-core GEMM against the
# keys up to the chunk's end (the causal triangle above it is never computed), a row kernel softmaxes them into 16-bit
# probabilities and their log-sum-exp, and a second GEMM weighs the values. Nothing quadratic is saved: the backward
# recomputes each chunk's scores from the saved log-sum-exp, as flash attention does, and accumulates the key and value
# gradients in fp32 across chunks. A KV head's query group stacks on the row axis (row = position * group + head), so
# the keys and values are never repeated.

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_int

# Columns a row kernel program reads per pass.
_BLOCK = 1024
# Upper bound on one chunk's fp32 score plane, in bytes.
_CHUNK_SCORE_BYTES = 1536 * 2**20
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
# Sequences up to this many positions take one chunk.
_SINGLE_CHUNK_MAX = 2048


@triton.jit(do_not_specialize=["stat_stride", "R", "L", "G", "pos0"])
def _softmax_fwd_kernel(S, P, LSE, stat_stride, R, L, G, pos0, scale, BLOCK: tl.constexpr):
    """One row of a chunk: causal-masked softmax of ``scale * S`` into ``P`` and the row's log-sum-exp."""
    row32 = tl.program_id(0)
    b = row32 // R
    r = row32 % R
    hi = pos0 + r // G + 1  # keys 0 .. position
    row = row32.to(tl.int64)
    s_row = S + row * L
    p_row = P + row * L
    cols = tl.arange(0, BLOCK)
    m = tl.full([], float("-inf"), tl.float32)
    acc = tl.zeros([], tl.float32)
    for start in range(0, hi, BLOCK):
        c = start + cols
        x = tl.load(s_row + c, mask=c < hi, other=float("-inf")) * scale
        m_new = tl.maximum(m, tl.max(x, 0))
        acc = acc * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), 0)
        m = m_new
    lse = m + tl.log(acc)
    tl.store(LSE + b.to(tl.int64) * stat_stride + r, lse)
    for start in range(0, L, BLOCK):
        c = start + cols
        x = tl.load(s_row + c, mask=c < hi, other=float("-inf")) * scale
        p = tl.exp(x - lse)
        tl.store(p_row + c, p.to(P.dtype.element_ty), mask=c < L)


@triton.jit(do_not_specialize=["stat_stride", "R", "L", "G", "pos0"])
def _softmax_bwd_kernel(S, DP, LSE, DELTA, P, DS, stat_stride, R, L, G, pos0, scale, BLOCK: tl.constexpr):
    """One row of a chunk: the recomputed probabilities ``P`` and the score gradient ``DS = P * (DP - delta) * scale``,
    both zero above the diagonal."""
    row32 = tl.program_id(0)
    b = row32 // R
    r = row32 % R
    hi = pos0 + r // G + 1
    row = row32.to(tl.int64)
    stat = b.to(tl.int64) * stat_stride + r
    lse = tl.load(LSE + stat)
    delta = tl.load(DELTA + stat)
    cols = tl.arange(0, BLOCK)
    for start in range(0, L, BLOCK):
        c = start + cols
        inside = c < L
        allowed = c < hi
        x = tl.load(S + row * L + c, mask=allowed, other=float("-inf")) * scale
        dp = tl.load(DP + row * L + c, mask=allowed, other=0.0)
        p = tl.exp(x - lse)
        ds = p * (dp - delta) * scale
        tl.store(P + row * L + c, p.to(P.dtype.element_ty), mask=inside)
        tl.store(DS + row * L + c, ds.to(DS.dtype.element_ty), mask=inside)


def _chunk_positions(batch_heads: int, seq: int, group: int) -> int:
    """Positions per query chunk: the whole sequence up to :data:`_SINGLE_CHUNK_MAX` positions (few, large GEMMs; the
    upper triangle's waste is cheaper than more launches), else about an eighth of it (the diagonal chunk computes its
    upper triangle too) between 128 and 1,024; either way small enough that the chunk's fp32 scores stay under
    :data:`_CHUNK_SCORE_BYTES`."""
    chunk = seq if seq <= env_int("HALO_WIDE_SINGLE_CHUNK_MAX", _SINGLE_CHUNK_MAX) else min(1024, max(128, seq // 8))
    cap = _CHUNK_SCORE_BYTES // max(1, batch_heads * group * seq * 4)
    chunk = min(chunk, max(64, cap))
    return max(64, chunk // 64 * 64)


def _chunks(seq: int, chunk: int):
    for c0 in range(0, seq, chunk):
        yield c0, min(seq, c0 + chunk)


def _rows(t: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """``t[:, start:end]`` with the standard batch stride: the ``out_dtype`` bmm reads a sliced batch wrongly."""
    if start == 0 and end == t.shape[1]:
        return t
    return t[:, start:end].contiguous()


class _WideCausalAttention(torch.autograd.Function):
    """``q [N, S*G, D]`` (row = position * G + head of the group), ``k``/``v [N, S, D]``, all contiguous 16-bit."""

    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, group: int, scale: float) -> torch.Tensor:
        n, rows, _ = q.shape
        seq = k.shape[1]
        chunk = _chunk_positions(n, seq, group)
        out = torch.empty_like(q)
        lse = torch.empty((n, rows), device=q.device, dtype=torch.float32)
        for c0, c1 in _chunks(seq, chunk):
            r0, r1 = c0 * group, c1 * group
            span = r1 - r0
            scores = torch.bmm(_rows(q, r0, r1), _rows(k, 0, c1).transpose(1, 2), out_dtype=torch.float32)
            probs = torch.empty((n, span, c1), device=q.device, dtype=q.dtype)
            _softmax_fwd_kernel[(n * span,)](
                scores, probs, lse[:, r0:], rows, span, c1, group, c0, scale, BLOCK=_BLOCK, num_warps=4
            )
            del scores
            out[:, r0:r1] = torch.bmm(probs, _rows(v, 0, c1))
            del probs
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.group, ctx.scale, ctx.chunk = group, scale, chunk
        return out

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        q, k, v, out, lse = ctx.saved_tensors
        group, scale, chunk = ctx.group, ctx.scale, ctx.chunk
        n, rows, dim = q.shape
        seq = k.shape[1]
        dout = dout.contiguous()
        delta = torch.empty((n, rows), device=q.device, dtype=torch.float32)
        for c0, c1 in _chunks(seq, chunk):
            r0, r1 = c0 * group, c1 * group
            delta[:, r0:r1] = (dout[:, r0:r1].float() * out[:, r0:r1].float()).sum(-1)
        dq = torch.empty_like(q)
        dk = torch.zeros((n, seq, dim), device=q.device, dtype=torch.float32)
        dv = torch.zeros((n, seq, dim), device=q.device, dtype=torch.float32)
        for c0, c1 in _chunks(seq, chunk):
            r0, r1 = c0 * group, c1 * group
            span = r1 - r0
            qc, doc, kc, vc = _rows(q, r0, r1), _rows(dout, r0, r1), _rows(k, 0, c1), _rows(v, 0, c1)
            scores = torch.bmm(qc, kc.transpose(1, 2), out_dtype=torch.float32)
            dprobs = torch.bmm(doc, vc.transpose(1, 2), out_dtype=torch.float32)
            probs = torch.empty((n, span, c1), device=q.device, dtype=q.dtype)
            dscores = torch.empty_like(probs)
            _softmax_bwd_kernel[(n * span,)](
                scores, dprobs, lse[:, r0:], delta[:, r0:], probs, dscores, rows, span, c1, group, c0, scale,
                BLOCK=_BLOCK, num_warps=4,
            )
            del scores, dprobs
            dv[:, :c1] += torch.bmm(probs.transpose(1, 2), doc, out_dtype=torch.float32)
            del probs
            dk[:, :c1] += torch.bmm(dscores.transpose(1, 2), qc, out_dtype=torch.float32)
            dq[:, r0:r1] = torch.bmm(dscores, kc)
            del dscores
        return dq, dk.to(k.dtype), dv.to(v.dtype), None, None


def wide_causal_supported(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """Whether :func:`wide_causal_attention` takes these ``[B, H, S, D]`` / ``[B, Hkv, S, D]`` operands."""
    return (
        query.is_cuda
        and query.dim() == 4
        and query.dtype in _SUPPORTED_DTYPES
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and query.shape[-2] == key.shape[-2] == value.shape[-2]
        and query.shape[-1] == key.shape[-1] == value.shape[-1]
        and key.shape[1] == value.shape[1]
        and query.shape[1] % key.shape[1] == 0
        and query.shape[0] == key.shape[0]
    )


def wide_causal_attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> torch.Tensor:
    """Causal attention of ``query [B, H, S, D]`` over ``key``/``value [B, Hkv, S, D]`` (query head ``i`` reads KV head
    ``i // (H / Hkv)``, as SDPA's KV repeat does), returned as ``[B, S, H, D]``."""
    batch, heads, seq, dim = query.shape
    kv_heads = key.shape[1]
    group = heads // kv_heads
    q = (
        query.transpose(1, 2)
        .reshape(batch, seq, kv_heads, group, dim)
        .permute(0, 2, 1, 3, 4)
        .reshape(batch * kv_heads, seq * group, dim)
    )
    k = key.reshape(batch * kv_heads, seq, dim).contiguous()
    v = value.reshape(batch * kv_heads, seq, dim).contiguous()
    out = _WideCausalAttention.apply(q.contiguous(), k, v, group, float(scale))
    return out.view(batch, kv_heads, seq, group, dim).permute(0, 2, 1, 3, 4).reshape(batch, seq, heads, dim)


def warm_wide_causal_kernels(device: torch.device, dtype: torch.dtype) -> None:
    """Compile both row kernels (forward and backward) so no rank compiles one mid-step."""
    with torch.enable_grad():
        q = torch.zeros((1, 4, 256, 64), device=device, dtype=dtype, requires_grad=True)
        k = torch.zeros((1, 2, 256, 64), device=device, dtype=dtype, requires_grad=True)
        v = torch.zeros((1, 2, 256, 64), device=device, dtype=dtype, requires_grad=True)
        wide_causal_attention(q, k, v, 1.0).float().sum().backward()
