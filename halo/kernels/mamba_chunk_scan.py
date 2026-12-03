"""Mamba-2's chunked state-space scan (SSD) as one autograd node: four elementwise kernels around the batched GEMMs
of the forward, and a hand-written backward of the same shape.

The eager scan builds every ``[tokens, chunk, heads]`` plane the algebra names (the segment sums, their exponential,
the per-head copy of ``C·Bᵀ``, their product, and the permuted copies ``einsum`` hands to ``bmm``), and autograd keeps
most of them: at 4,096 tokens a layer's scan launches some sixty kernels a pass and moves a few GiB, of which the GEMMs
are a fifth. Here a pass writes each plane once, in the layout its GEMM reads:

- ``W[k, h, l, s] = (C·Bᵀ)[k, g, l, s] · exp(cs[l] - cs[s])`` for ``s <= l``, straight from the group's Gram matrix and
  the chunk's cumulative ``A·dt`` (held in fp64, so the difference of two sums loses nothing an fp32 segment sum keeps);
- ``x·dt`` per head for ``W @ x`` and ``x·dt·decay`` per group for the chunk's state, from one read of ``x`` at its own
  strides and dtype;
- the state entering each chunk by a running sum over the chunks, in place of the chunks-squared contraction;
- the output with its ``exp(cs)`` factor and the ``D`` skip added.

Letters: ``k`` a chunk (rows folded in), ``l``/``s`` positions in it, ``h`` a head, ``g`` its group and ``q`` its index
in the group, ``p`` head_dim, ``n`` state. Every reduction is fp32; the result differs from the eager scan's by the
order of its sums."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Rows of a chunk's [l, s] plane one program holds.
_W_ROWS = 32
# Rows of a chunk's [head·head_dim, state] plane one program carries through the chunks.
_STATE_ROWS = 8
# The chunk count and the strides of ``x`` change with the batch and the caller's layout; one binary serves them all,
# the one the load-time warm-up compiles (a launch otherwise specializes on an argument that equals 1).
_SHAPE_ARGS = ["chunks_per_row", "sb", "sc", "sl", "sh", "sp"]
# Whether a scan inside a checkpoint recompute keeps its planes for the backward that follows at once. The
# checkpointing relaxation turns it off for the step it measures, so a recompute holds what an unchecked layer would.
_recompute_keeps_planes = [True]


def set_recompute_keeps_planes(keep: bool) -> None:
    _recompute_keeps_planes[0] = keep


def recompute_keeps_planes() -> bool:
    return _recompute_keeps_planes[0]


@triton.jit(do_not_specialize=_SHAPE_ARGS)
def _prep_kernel(
    x_ptr,
    dt_ptr,
    dec_ptr,
    xdt_ptr,
    xdec_ptr,
    chunks_per_row,
    sb,
    sc,
    sl,
    sh,
    sp,
    H: tl.constexpr,
    Q: tl.constexpr,
    L: tl.constexpr,
    P: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    kh = k * H + h
    kg = k * (H // Q) + h // Q
    q = h % Q
    l = tl.arange(0, L).to(tl.int64)
    p = tl.arange(0, P).to(tl.int64)
    base = (k // chunks_per_row) * sb + (k % chunks_per_row) * sc + h * sh
    x = tl.load(x_ptr + base + l[:, None] * sl + p[None, :] * sp).to(tl.float32)
    dt = tl.load(dt_ptr + kh * L + l)
    dec = tl.load(dec_ptr + kh * L + l)
    xdt = x * dt[:, None]
    tl.store(xdt_ptr + (kh * L + l[:, None]) * P + p[None, :], xdt)
    tl.store(xdec_ptr + ((kg * L + l[:, None]) * Q + q) * P + p[None, :], xdt * dec[:, None])


@triton.jit
def _w_kernel(
    g_ptr,
    cs_ptr,
    w_ptr,
    H: tl.constexpr,
    Q: tl.constexpr,
    L: tl.constexpr,
    RB: tl.constexpr,
):
    kh = tl.program_id(0).to(tl.int64)
    rb = tl.program_id(1).to(tl.int64)
    kg = (kh // H) * (H // Q) + (kh % H) // Q
    l = rb * RB + tl.arange(0, RB).to(tl.int64)
    s = tl.arange(0, L).to(tl.int64)
    cs_l = tl.load(cs_ptr + kh * L + l)
    cs_s = tl.load(cs_ptr + kh * L + s)
    diff = (cs_l[:, None] - cs_s[None, :]).to(tl.float32)
    decay = tl.where(s[None, :] <= l[:, None], tl.exp(tl.minimum(diff, 0.0)), 0.0)
    gram = tl.load(g_ptr + (kg * L + l[:, None]) * L + s[None, :])
    tl.store(w_ptr + (kh * L + l[:, None]) * L + s[None, :], gram * decay)


@triton.jit(do_not_specialize=["chunks_per_row"])
def _states_kernel(
    st_ptr,
    etot_ptr,
    sin_ptr,
    chunks_per_row,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    rows = blk * R + tl.arange(0, R).to(tl.int64)
    n = tl.arange(0, N).to(tl.int64)
    h = (blk * R) // P
    offs = rows[:, None] * N + n[None, :]
    chunk_elems = H * P * N
    state = tl.zeros((R, N), dtype=tl.float32)
    for j in range(chunks_per_row):
        k = b * chunks_per_row + j
        tl.store(sin_ptr + k * chunk_elems + offs, state)
        e = tl.load(etot_ptr + k * H + h)
        state = state * e + tl.load(st_ptr + k * chunk_elems + offs)


@triton.jit(do_not_specialize=_SHAPE_ARGS)
def _out_kernel(
    yd_ptr,
    yo_ptr,
    ecs_ptr,
    x_ptr,
    d_ptr,
    out_ptr,
    chunks_per_row,
    sb,
    sc,
    sl,
    sh,
    sp,
    H: tl.constexpr,
    Q: tl.constexpr,
    L: tl.constexpr,
    P: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    kh = k * H + h
    kg = k * (H // Q) + h // Q
    q = h % Q
    l = tl.arange(0, L).to(tl.int64)
    p = tl.arange(0, P).to(tl.int64)
    base = (k // chunks_per_row) * sb + (k % chunks_per_row) * sc + h * sh
    x = tl.load(x_ptr + base + l[:, None] * sl + p[None, :] * sp).to(tl.float32)
    yd = tl.load(yd_ptr + (kh * L + l[:, None]) * P + p[None, :])
    yo = tl.load(yo_ptr + ((kg * L + l[:, None]) * Q + q) * P + p[None, :])
    ecs = tl.load(ecs_ptr + kh * L + l)
    skip = tl.load(d_ptr + h)
    out = yd + ecs[:, None] * yo + skip * x
    tl.store(out_ptr + ((k * L + l[:, None]) * H + h) * P + p[None, :], out)


@triton.jit
def _out_bwd_kernel(
    do_ptr,
    yo_ptr,
    ecs_ptr,
    dyo_ptr,
    doa_ptr,
    r1_ptr,
    H: tl.constexpr,
    Q: tl.constexpr,
    L: tl.constexpr,
    P: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    kh = k * H + h
    kg = k * (H // Q) + h // Q
    q = h % Q
    l = tl.arange(0, L).to(tl.int64)
    p = tl.arange(0, P).to(tl.int64)
    do = tl.load(do_ptr + ((k * L + l[:, None]) * H + h) * P + p[None, :]).to(tl.float32)
    yo = tl.load(yo_ptr + ((kg * L + l[:, None]) * Q + q) * P + p[None, :])
    ecs = tl.load(ecs_ptr + kh * L + l)
    tl.store(dyo_ptr + ((kg * L + l[:, None]) * Q + q) * P + p[None, :], do * ecs[:, None])
    tl.store(doa_ptr + (kh * L + l[:, None]) * P + p[None, :], do)
    tl.store(r1_ptr + kh * L + l, tl.sum(do * yo, axis=1) * ecs)


@triton.jit(do_not_specialize=["chunks_per_row"])
def _states_bwd_kernel(
    dsin_ptr,
    sin_ptr,
    etot_ptr,
    dst_ptr,
    det_ptr,
    chunks_per_row,
    H: tl.constexpr,
    P: tl.constexpr,
    N: tl.constexpr,
    R: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    rows = blk * R + tl.arange(0, R).to(tl.int64)
    n = tl.arange(0, N).to(tl.int64)
    h = (blk * R) // P
    offs = rows[:, None] * N + n[None, :]
    chunk_elems = H * P * N
    blocks = (H * P) // R
    carry = tl.zeros((R, N), dtype=tl.float32)
    last = b * chunks_per_row + chunks_per_row - 1
    # The last chunk's own state enters no later chunk.
    tl.store(dst_ptr + last * chunk_elems + offs, carry)
    for i in range(chunks_per_row - 1):
        k = last - i
        total = carry + tl.load(dsin_ptr + k * chunk_elems + offs)
        tl.store(dst_ptr + (k - 1) * chunk_elems + offs, total)
        entering = tl.load(sin_ptr + (k - 1) * chunk_elems + offs)
        tl.store(det_ptr + (k - 1) * blocks + blk, tl.sum(tl.sum(total * entering, axis=1), axis=0))
        e = tl.load(etot_ptr + (k - 1) * H + h)
        carry = total * e


@triton.jit
def _w_bwd_kernel(
    dw_ptr,
    g_ptr,
    cs_ptr,
    dg_ptr,
    rs_ptr,
    csp_ptr,
    H: tl.constexpr,
    Q: tl.constexpr,
    L: tl.constexpr,
    RB: tl.constexpr,
):
    kg = tl.program_id(0).to(tl.int64)
    rb = tl.program_id(1).to(tl.int64)
    k = kg // (H // Q)
    g = kg % (H // Q)
    l = rb * RB + tl.arange(0, RB).to(tl.int64)
    s = tl.arange(0, L).to(tl.int64)
    lower = s[None, :] <= l[:, None]
    gram = tl.load(g_ptr + (kg * L + l[:, None]) * L + s[None, :])
    acc = tl.zeros((RB, L), dtype=tl.float32)
    for q in tl.static_range(Q):
        kh = k * H + g * Q + q
        cs_l = tl.load(cs_ptr + kh * L + l)
        cs_s = tl.load(cs_ptr + kh * L + s)
        diff = (cs_l[:, None] - cs_s[None, :]).to(tl.float32)
        decay = tl.where(lower, tl.exp(tl.minimum(diff, 0.0)), 0.0)
        dwe = tl.load(dw_ptr + (kh * L + l[:, None]) * L + s[None, :]) * decay
        acc += dwe
        t = dwe * gram
        tl.store(rs_ptr + kh * L + l, tl.sum(t, axis=1))
        tl.store(csp_ptr + (kh * (L // RB) + rb) * L + s, tl.sum(t, axis=0))
    tl.store(dg_ptr + (kg * L + l[:, None]) * L + s[None, :], acc)


@triton.jit(do_not_specialize=_SHAPE_ARGS)
def _prep_bwd_kernel(
    dxa_ptr,
    dxd_ptr,
    doa_ptr,
    x_ptr,
    dt_ptr,
    dec_ptr,
    d_ptr,
    dx_ptr,
    r2_ptr,
    r3_ptr,
    dd_ptr,
    chunks_per_row,
    sb,
    sc,
    sl,
    sh,
    sp,
    H: tl.constexpr,
    Q: tl.constexpr,
    L: tl.constexpr,
    P: tl.constexpr,
):
    k = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    kh = k * H + h
    kg = k * (H // Q) + h // Q
    q = h % Q
    l = tl.arange(0, L).to(tl.int64)
    p = tl.arange(0, P).to(tl.int64)
    base = (k // chunks_per_row) * sb + (k % chunks_per_row) * sc + h * sh
    x = tl.load(x_ptr + base + l[:, None] * sl + p[None, :] * sp).to(tl.float32)
    dxa = tl.load(dxa_ptr + (kh * L + l[:, None]) * P + p[None, :])
    dxd = tl.load(dxd_ptr + ((kg * L + l[:, None]) * Q + q) * P + p[None, :])
    do = tl.load(doa_ptr + (kh * L + l[:, None]) * P + p[None, :])
    dt = tl.load(dt_ptr + kh * L + l)
    dec = tl.load(dec_ptr + kh * L + l)
    skip = tl.load(d_ptr + h)
    dxdt = dxa + dxd * dec[:, None]
    tl.store(r2_ptr + kh * L + l, tl.sum(dxd * x, axis=1) * dt * dec)
    tl.store(r3_ptr + kh * L + l, tl.sum(dxdt * x, axis=1))
    dx = dxdt * dt[:, None] + skip * do
    tl.store(dx_ptr + ((k * L + l[:, None]) * H + h) * P + p[None, :], dx.to(dx_ptr.dtype.element_ty))
    tl.store(dd_ptr + kh, tl.sum(tl.sum(do * x, axis=1), axis=0))


def _is_power_of_two(value: int) -> bool:
    return value > 0 and value & (value - 1) == 0


def fused_chunk_scan_supported(hidden_states: torch.Tensor, B: torch.Tensor, chunk_size: int) -> bool:
    """Whether :func:`fused_chunk_scan` takes this call: CUDA, whole chunks, and the power-of-two chunk, head_dim and
    state sizes its programs' tiles are cut to."""
    _, length, heads, head_dim = hidden_states.shape
    groups, state = B.shape[2:]
    return (
        hidden_states.is_cuda
        and length > 0
        and length % chunk_size == 0
        and heads % groups == 0
        and chunk_size % _W_ROWS == 0
        and head_dim % _STATE_ROWS == 0
        and all(_is_power_of_two(size) for size in (chunk_size, head_dim, state))
    )


def _per_group(tensor: torch.Tensor, rows: int, chunks: int, chunk: int) -> torch.Tensor:
    """``[rows, tokens, groups, state]`` at any strides and dtype as contiguous fp32 ``[rows·chunks·groups, chunk,
    state]``, in one copy."""
    groups, state = tensor.shape[2:]
    out = torch.empty((rows, chunks, groups, chunk, state), dtype=torch.float32, device=tensor.device)
    out.copy_(tensor.reshape(rows, chunks, chunk, groups, state).permute(0, 1, 3, 2, 4))
    return out.view(rows * chunks * groups, chunk, state)


class FusedChunkScan(torch.autograd.Function):
    """``y`` of the scan from zero states: ``x`` ``[rows, tokens, heads, head_dim]`` and ``B``, ``C`` ``[rows, tokens,
    groups, state]`` in any float dtype and strides, ``dt`` the fp32 time steps ``[rows, tokens, heads]`` past their
    softplus and clamp, ``A`` and ``D`` fp32 per head. Returns fp32 ``[rows, tokens, heads, head_dim]``."""

    @staticmethod
    def forward(ctx, x, dt, A, B, C, D, chunk: int, keep_planes: bool = True):
        """``keep_planes`` holds the planes the backward reads beyond the operands (the Gram matrix, ``W``, both scaled
        copies of ``x`` and the cross-chunk output) from this pass; off, the backward rebuilds them from the operands
        and the entering states, for a layer whose graph outlives the forward."""
        rows, tokens, H, P = x.shape
        G, N = B.shape[2:]
        Q, L = H // G, chunk
        chunks = tokens // L
        K = rows * chunks
        device = x.device
        f32 = torch.float32

        dt_t = dt.reshape(rows, chunks, L, H).permute(0, 1, 3, 2).reshape(K * H, L).contiguous()
        a_row = A.repeat(K).unsqueeze(1)
        cs = (dt_t * a_row).double().cumsum(1)
        total = cs[:, -1:]
        ecs = cs.float().exp()
        dec = (total - cs).float().exp()
        etot = total.float().exp().reshape(K, H).contiguous()
        b_f = _per_group(B, rows, chunks, L)
        c_f = _per_group(C, rows, chunks, L)
        gram = torch.bmm(c_f, b_f.transpose(1, 2))

        x_v = x.reshape(rows, chunks, L, H, P)
        strides = x_v.stride()
        D = D.contiguous()

        xdt = torch.empty((K * H, L, P), dtype=f32, device=device)
        xdec = torch.empty((K * G, L, Q * P), dtype=f32, device=device)
        _prep_kernel[(K, H)](x_v, dt_t, dec, xdt, xdec, chunks, *strides, H=H, Q=Q, L=L, P=P)
        w = torch.empty((K * H, L, L), dtype=f32, device=device)
        _w_kernel[(K * H, L // _W_ROWS)](gram, cs, w, H=H, Q=Q, L=L, RB=_W_ROWS)
        y_diag = torch.bmm(w, xdt)
        local_states = torch.bmm(xdec.transpose(1, 2), b_f)
        entering = torch.empty_like(local_states)
        _states_kernel[(rows, (H * P) // _STATE_ROWS)](
            local_states, etot, entering, chunks, H=H, P=P, N=N, R=_STATE_ROWS
        )
        del local_states
        y_off = torch.bmm(c_f, entering.transpose(1, 2))
        out = torch.empty((rows, tokens, H, P), dtype=f32, device=device)
        _out_kernel[(K, H)](y_diag, y_off, ecs, x_v, D, out, chunks, *strides, H=H, Q=Q, L=L, P=P)

        if any(ctx.needs_input_grad):
            ctx.save_for_backward(x, A, D)
            ctx.dims = (rows, tokens, H, P, G, N, Q, L, chunks, K)
            ctx.kept = (dt_t, cs, ecs, dec, etot, b_f, c_f, entering)
            ctx.planes = (gram, xdt, xdec, w, y_off) if keep_planes else None
            ctx.grad_dtypes = (B.dtype, C.dtype)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        x, A, D = ctx.saved_tensors
        rows, tokens, H, P, G, N, Q, L, chunks, K = ctx.dims
        dt_t, cs, ecs, dec, etot, b_f, c_f, entering = ctx.kept
        planes, ctx.kept, ctx.planes = ctx.planes, None, None
        device = x.device
        f32 = torch.float32
        grad_out = grad_out.contiguous()
        x_v = x.reshape(rows, chunks, L, H, P)
        strides = x_v.stride()
        if planes is None:
            # As the forward built them, from the same operands.
            gram = torch.bmm(c_f, b_f.transpose(1, 2))
            xdt = torch.empty((K * H, L, P), dtype=f32, device=device)
            xdec = torch.empty((K * G, L, Q * P), dtype=f32, device=device)
            _prep_kernel[(K, H)](x_v, dt_t, dec, xdt, xdec, chunks, *strides, H=H, Q=Q, L=L, P=P)
            w = torch.empty((K * H, L, L), dtype=f32, device=device)
            _w_kernel[(K * H, L // _W_ROWS)](gram, cs, w, H=H, Q=Q, L=L, RB=_W_ROWS)
            y_off = torch.bmm(c_f, entering.transpose(1, 2))
        else:
            gram, xdt, xdec, w, y_off = planes
            del planes

        d_yoff = torch.empty((K * G, L, Q * P), dtype=f32, device=device)
        d_out = torch.empty((K * H, L, P), dtype=f32, device=device)
        r1 = torch.empty((K * H, L), dtype=f32, device=device)
        _out_bwd_kernel[(K, H)](grad_out, y_off, ecs, d_yoff, d_out, r1, H=H, Q=Q, L=L, P=P)
        del y_off, grad_out
        grad_c = torch.bmm(d_yoff, entering)
        d_entering = torch.bmm(d_yoff.transpose(1, 2), c_f)
        del d_yoff
        d_states = torch.empty_like(d_entering)
        blocks = (H * P) // _STATE_ROWS
        det = torch.zeros((K, blocks), dtype=f32, device=device)
        _states_bwd_kernel[(rows, blocks)](
            d_entering, entering, etot, d_states, det, chunks, H=H, P=P, N=N, R=_STATE_ROWS
        )
        del d_entering, entering
        d_xdec = torch.bmm(b_f, d_states.transpose(1, 2))
        grad_b = torch.bmm(xdec, d_states)
        del d_states, xdec
        d_w = torch.bmm(d_out, xdt.transpose(1, 2))
        d_xdt = torch.bmm(w.transpose(1, 2), d_out)
        del w, xdt
        d_gram = torch.empty((K * G, L, L), dtype=f32, device=device)
        row_sums = torch.empty((K * H, L), dtype=f32, device=device)
        col_parts = torch.empty((K * H, L // _W_ROWS, L), dtype=f32, device=device)
        _w_bwd_kernel[(K * G, L // _W_ROWS)](d_w, gram, cs, d_gram, row_sums, col_parts, H=H, Q=Q, L=L, RB=_W_ROWS)
        del d_w, gram
        grad_c.baddbmm_(d_gram, b_f)
        grad_b.baddbmm_(d_gram.transpose(1, 2), c_f)
        del d_gram, b_f, c_f

        grad_x = torch.empty((rows, tokens, H, P), dtype=x.dtype, device=device)
        r2 = torch.empty((K * H, L), dtype=f32, device=device)
        r3 = torch.empty((K * H, L), dtype=f32, device=device)
        dd = torch.empty((K * H,), dtype=f32, device=device)
        _prep_bwd_kernel[(K, H)](
            d_xdt, d_xdec, d_out, x_v, dt_t, dec, D, grad_x, r2, r3, dd, chunks, *strides, H=H, Q=Q, L=L, P=P
        )
        del d_xdt, d_xdec, d_out

        d_cs = row_sums - col_parts.sum(1) + r1 - r2
        d_total = det.view(K, H, P // _STATE_ROWS).sum(-1) * etot
        d_cs[:, -1] += r2.sum(1) + d_total.reshape(-1)
        d_a = d_cs.double().flip(1).cumsum(1).flip(1).float()
        grad_dt_t = d_a * A.repeat(K).unsqueeze(1) + r3
        grad_a = (d_a * dt_t).view(K, H, L).sum((0, 2))
        grad_d = dd.view(K, H).sum(0)
        grad_dt = grad_dt_t.view(rows, chunks, H, L).permute(0, 1, 3, 2).reshape(rows, tokens, H)
        b_dtype, c_dtype = ctx.grad_dtypes

        def per_token(grad: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
            return grad.view(rows, chunks, G, L, N).permute(0, 1, 3, 2, 4).reshape(rows, tokens, G, N).to(dtype)

        return grad_x, grad_dt, grad_a, per_token(grad_b, b_dtype), per_token(grad_c, c_dtype), grad_d, None, None


def fused_chunk_scan(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    chunk_size: int,
    keep_planes: bool = True,
) -> torch.Tensor:
    """The scan's output for whole chunks from zero states; see :class:`FusedChunkScan`."""
    return FusedChunkScan.apply(hidden_states, dt.float(), A.float(), B, C, D.float(), chunk_size, keep_planes)
