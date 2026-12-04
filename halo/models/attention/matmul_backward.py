"""SDPA's mem-efficient kernel with a closed-form backward: the forward is the stock kernel on the stock operands (the
manual KV repeat, the boolean mask as its additive bias, or the kernel's own causal flag), so its output has the stock
bits; the backward rebuilds each tile of scores from ``q`` and ``k`` on the tensor cores and reads the kernel's
log-sum-exp, where the kernel's own backward takes most of a long step (71 ms a 8,192-token global layer of Gemma 4 on
an H200, against about 10 here). Nothing but the inputs, the output and the log-sum-exp is saved: the repeated keys and
values the stock node keeps are not."""

from __future__ import annotations

import torch
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.attention_backward import (
    NO_WINDOW,
    attention_softmax_backward,
    causal_softmax_forward,
    causal_softmax_grad_,
)
from halo.kernels.fp32_matmul import GEMM_ALIGNMENT, bmm_fp32, to_autocast_dtype, wide_dtype

# fp32 scores a tile's backward holds (entries x rows x keys): 0.5 GiB, beside the upstream products of the same size
# and the two 16-bit results, 1.5 GiB in all.
SCORES_PER_TILE = 1 << 27
# The kernel takes a 16-bit bias at a row stride of multiples of this; SDPA pads any other itself.
_BIAS_ALIGNMENT = 16
_HALF_DTYPES = (torch.bfloat16, torch.float16)
# On the boolean mask, so every layer of a forward shares the additive form SDPA would build per call.
_BIAS_ATTR = "_matmul_backward_bias"
# On the boolean mask: whether it was found to be the plain causal triangle on every row.
_PLAIN_CAUSAL_ATTR = "_matmul_backward_plain_causal"
# The widest head FlashAttention-2's kernels take.
_FLASH_MAX_HEAD_DIM = 256


def matmul_backward_enabled() -> bool:
    """``HALO_ATTN_MATMUL_BACKWARD=0`` keeps the stock kernel's own backward."""
    return env_flag("HALO_ATTN_MATMUL_BACKWARD", True)


def _repeat_kv(states: torch.Tensor, group: int) -> torch.Tensor:
    """transformers' ``repeat_kv``: each KV head once per query head of its group, in place of ``enable_gqa``."""
    if group == 1:
        return states
    batch, kv_heads, length, dim = states.shape
    return states[:, :, None].expand(batch, kv_heads, group, length, dim).reshape(batch, kv_heads * group, length, dim)


def _additive_bias(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The boolean mask as SDPA converts it: zeros where allowed, ``-inf`` elsewhere, in the query's dtype."""
    cached = getattr(mask, _BIAS_ATTR, None)
    if cached is not None and cached.dtype == dtype:
        return cached
    bias = torch.zeros(mask.shape, dtype=dtype, device=mask.device).masked_fill_(mask.logical_not(), float("-inf"))
    setattr(mask, _BIAS_ATTR, bias)
    return bias


def _plan_tiles(batch: int, rows_per_query: int, q_len: int, kv_len: int) -> list[tuple[slice, slice]]:
    """``(batch entries, queries)`` per tile, each of at most :data:`SCORES_PER_TILE` scores before any cropping; a
    GEMM-aligned number of queries, the inner dimension of the key and value gradients' products."""
    per_query = rows_per_query * kv_len
    if per_query * q_len <= SCORES_PER_TILE:
        b_step = max(1, SCORES_PER_TILE // (per_query * q_len))
        return [(slice(start, min(start + b_step, batch)), slice(0, q_len)) for start in range(0, batch, b_step)]
    q_step = max(GEMM_ALIGNMENT, SCORES_PER_TILE // per_query // GEMM_ALIGNMENT * GEMM_ALIGNMENT)
    return [
        (slice(row, row + 1), slice(start, min(start + q_step, q_len)))
        for row in range(batch)
        for start in range(0, q_len, q_step)
    ]


class _EfficientAttentionMatmulBackward(torch.autograd.Function):
    """``softmax(q @ k^T * scale, mask) @ v`` for ``q`` ``[B, H, Q, D]`` and ``k``, ``v`` ``[B, KV, K, D]`` of one
    half dtype, ``H`` a multiple of ``KV``, applied outside autocast. ``mask`` is a boolean ``[B, 1, Q, K]`` or, with
    ``is_causal``, None. Returns ``[B, Q, H, D]``."""

    @staticmethod
    def _matmul_forward(query, key, value, scale: float):
        """The causal forward on the tensor cores, tile by tile as the backward takes them: fp32 scores of a tile's
        queries against the keys up to its end, one launch for the weights and the log-sum-exp, and the weights'
        product with the values. Returns ``[B, Q, H, D]`` and the log-sum-exp ``[B, H, Q]``. Not the stock kernel's
        rounding."""
        batch, heads, q_len, dim = query.shape
        kv_heads, kv_len = key.shape[1], key.shape[2]
        group = heads // kv_heads
        query5 = query.reshape(batch, kv_heads, group, q_len, dim)
        out = torch.empty((batch, q_len, kv_heads, group, dim), dtype=query.dtype, device=query.device)
        lse = torch.empty((batch, kv_heads, group, q_len), dtype=torch.float32, device=query.device)
        for rows, queries in _plan_tiles(batch, heads, q_len, kv_len):
            entries = (rows.stop - rows.start) * kv_heads
            n_queries = queries.stop - queries.start
            n_keys = min(kv_len, -(-queries.stop // GEMM_ALIGNMENT) * GEMM_ALIGNMENT)
            q = query5[rows, :, :, queries].reshape(entries, group * n_queries, dim)
            k = key[rows, :, :n_keys].reshape(entries, n_keys, dim)
            v = value[rows, :, :n_keys].reshape(entries, n_keys, dim)
            probs, tile_lse = causal_softmax_forward(
                bmm_fp32(q, k.transpose(1, 2)), scale, query.dtype, n_queries=n_queries, q_start=queries.start, k_start=0
            )
            out[rows, queries] = (
                torch.bmm(probs, v).view(-1, kv_heads, group, n_queries, dim).permute(0, 3, 1, 2, 4)
            )
            lse[rows, :, :, queries] = tile_lse.view(-1, kv_heads, group, n_queries)
            del probs
        return out.view(batch, q_len, heads, dim), lse.view(batch, heads, q_len)

    @staticmethod
    def forward(
        ctx, query, key, value, mask, scale: float, is_causal: bool, window: int, flash_backward: bool, tiled: bool
    ):
        batch, heads, q_len, _ = query.shape
        group = heads // key.shape[1]
        records_grad = any(ctx.needs_input_grad[:3])
        if tiled:
            out, lse = _EfficientAttentionMatmulBackward._matmul_forward(query, key, value, scale)
            if records_grad:
                ctx.save_for_backward(query, key, value, mask, out, lse)
                ctx.scale, ctx.window, ctx.flash_backward = scale, window, False
            return out
        bias = None if mask is None else _additive_bias(mask, query.dtype).expand(batch, heads, -1, -1)
        out, lse, seed, offset = torch._scaled_dot_product_efficient_attention(
            query, _repeat_kv(key, group), _repeat_kv(value, group), bias, records_grad, 0.0, is_causal, scale=scale
        )
        out = out.transpose(1, 2).contiguous()
        if records_grad:
            # Padded on the query axis.
            lse = lse[:, :, :q_len]
            if flash_backward:
                # The mask stays with the caller: the flash kernel is causal by its own flag.
                ctx.save_for_backward(query, key, value, out, lse.contiguous(), seed, offset)
            else:
                ctx.save_for_backward(query, key, value, mask, out, lse)
            ctx.scale, ctx.window, ctx.flash_backward = scale, window, flash_backward
        return out

    @staticmethod
    def _flash_backward(ctx, grad):
        """FlashAttention-2's backward over the stock forward's output and log-sum-exp: one launch, grouped KV heads
        read in place, and gradients in the forward's ``[B, S, H, D]`` layout."""
        query, key, value, out, lse, seed, offset = ctx.saved_tensors
        q, k, v = (states.transpose(1, 2).contiguous() for states in (query, key, value))
        d_query, d_key, d_value = torch.ops.aten._flash_attention_backward(
            grad.contiguous(),
            q,
            k,
            v,
            out,
            lse,
            None,
            None,
            q.shape[1],
            k.shape[1],
            0.0,
            True,
            seed,
            offset,
            scale=ctx.scale,
            window_size_left=-1,
            window_size_right=0,
        )
        return (d_query.transpose(1, 2), d_key.transpose(1, 2), d_value.transpose(1, 2), *(None,) * 6)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        if ctx.flash_backward:
            return _EfficientAttentionMatmulBackward._flash_backward(ctx, grad)
        query, key, value, mask, out, lse = ctx.saved_tensors
        needs_query, needs_key, needs_value = ctx.needs_input_grad[:3]
        batch, heads, q_len, dim = query.shape
        kv_heads, kv_len = key.shape[1], key.shape[2]
        group = heads // kv_heads
        wide = wide_dtype(query.dtype)
        # Rows of a tile entry: the heads of one KV group, each over the tile's queries.
        query5 = query.reshape(batch, kv_heads, group, q_len, dim)
        grad5 = grad.transpose(1, 2).reshape(batch, kv_heads, group, q_len, dim)
        out5 = out.transpose(1, 2).reshape(batch, kv_heads, group, q_len, dim)
        lse5 = lse.reshape(batch, kv_heads, group, q_len)
        # Laid out ``[B, Q, H, D]`` and handed back as its transposed view, as the stock backward returns it: the
        # model's own transpose then gives the rotary and norm backwards a contiguous gradient.
        d_query = (
            torch.empty((batch, q_len, kv_heads, group, dim), dtype=query.dtype, device=query.device)
            if needs_query
            else None
        )
        d_key = torch.zeros(key.shape, dtype=wide, device=key.device) if needs_key else None
        d_value = torch.zeros(value.shape, dtype=wide, device=value.device) if needs_value else None
        with torch.autocast(grad.device.type, enabled=False):
            for rows, queries in _plan_tiles(batch, heads, q_len, kv_len):
                entries = (rows.stop - rows.start) * kv_heads
                n_queries = queries.stop - queries.start
                if mask is None:
                    # A causal tile reads no key past its last query, nor one before its first query's window.
                    first = max(0, queries.start - ctx.window + 1) // GEMM_ALIGNMENT * GEMM_ALIGNMENT
                    last = min(kv_len, -(-queries.stop // GEMM_ALIGNMENT) * GEMM_ALIGNMENT)
                    keys = slice(first, last)
                else:
                    keys = slice(0, kv_len)
                n_keys = keys.stop - keys.start
                q = query5[rows, :, :, queries].reshape(entries, group * n_queries, dim)
                upstream_out = grad5[rows, :, :, queries].reshape(entries, group * n_queries, dim)
                k = key[rows, :, keys].reshape(entries, n_keys, dim)
                v = value[rows, :, keys].reshape(entries, n_keys, dim)
                delta = None
                d_scores = probs = None
                if needs_query or needs_key:
                    produced = out5[rows, :, :, queries].reshape(entries, group * n_queries, dim)
                    delta = (upstream_out.to(wide) * produced.to(wide)).sum(-1)
                    del produced
                probs, d_scores = attention_softmax_backward(
                    bmm_fp32(q, k.transpose(1, 2)),
                    bmm_fp32(upstream_out, v.transpose(1, 2)),
                    lse5[rows, :, :, queries].reshape(entries, group * n_queries).contiguous(),
                    delta if delta is not None else lse5.new_zeros((entries, group * n_queries)),
                    ctx.scale,
                    query.dtype,
                    n_queries=n_queries,
                    q_start=queries.start,
                    k_start=keys.start,
                    window=ctx.window,
                    mask=None if mask is None else mask[rows],
                )
                if needs_query:
                    d_query[rows, queries] = (
                        torch.bmm(d_scores, k).view(-1, kv_heads, group, n_queries, dim).permute(0, 3, 1, 2, 4)
                    )
                if needs_key:
                    bmm_fp32(d_scores.transpose(1, 2), q, out=d_key[rows, :, keys].view(entries, n_keys, dim))
                if needs_value:
                    bmm_fp32(
                        probs.transpose(1, 2), upstream_out, out=d_value[rows, :, keys].view(entries, n_keys, dim)
                    )
                del probs, d_scores, q, k, v, upstream_out
        return (
            None if d_query is None else d_query.view(batch, q_len, heads, dim).transpose(1, 2),
            None if d_key is None else d_key.to(key.dtype),
            None if d_value is None else d_value.to(value.dtype),
            *(None,) * 6,
        )


class _CausalMatmulAttention(torch.autograd.Function):
    """Causal matmul attention over fp32 scores for ``q`` ``[B, H, S, D]`` and ``k``, ``v`` ``[B, KV, S, D]`` of one
    half dtype: the forward is the eager chain op for op (the fp32 score GEMM, the scale, the mask fill, torch's
    softmax, the 16-bit weights' GEMM), so its output has the eager bits. The backward runs the eager chain's four
    GEMMs and replaces what lies between them (the cotangent's fp32 copy, the softmax's, the mask's and the scale's
    backward and the cast back, seven passes over ``[B, H, S, S]`` and five such temporaries) with one launch in
    place. Saved: the operands and the weights in fp32 and in 16 bits, as the eager graph saves them."""

    @staticmethod
    def forward(ctx, query, key, value, scaling: float):
        batch, heads, q_len, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        q = query.reshape(batch * kv_heads, group * q_len, dim)
        k = key.reshape(batch * kv_heads, q_len, dim)
        scores = bmm_fp32(q, k.transpose(1, 2))
        if scaling != 1.0:
            scores.mul_(scaling)
        scores = scores.view(batch, kv_heads, group, q_len, q_len)
        allowed = torch.ones(q_len, q_len, dtype=torch.bool, device=query.device).tril()
        # In place: no graph records these scores, so the fill needs no copy of them.
        scores.masked_fill_(~allowed, torch.finfo(scores.dtype).min)
        # Rebound, so the fp32 logits are freed before the 16-bit copy of the weights is made.
        scores = torch.softmax(scores, dim=-1)
        weights = scores.to(query.dtype).view(batch, kv_heads, group * q_len, q_len)
        out = torch.matmul(weights, value)
        ctx.save_for_backward(query, key, value, scores, weights)
        ctx.scaling = scaling
        return out.view(batch, heads, q_len, dim).transpose(1, 2).contiguous()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        query, key, value, probs, weights = ctx.saved_tensors
        needs_query, needs_key, needs_value = ctx.needs_input_grad[:3]
        batch, heads, q_len, dim = query.shape
        kv_heads = key.shape[1]
        group = heads // kv_heads
        upstream = grad.transpose(1, 2).reshape(batch, kv_heads, group * q_len, dim)
        d_query = d_key = d_value = None
        if needs_value:
            d_value = torch.matmul(weights.transpose(-1, -2), upstream)
        del weights
        if needs_query or needs_key:
            # The weights' cotangent, rounded to 16 bits as the eager matmul's backward leaves it.
            d_scores = torch.matmul(upstream, value.transpose(-1, -2))
            causal_softmax_grad_(probs.view(d_scores.shape), d_scores, q_len, ctx.scaling)
            d_scores = d_scores.view(batch * kv_heads, group * q_len, q_len)
            if needs_query:
                k = key.reshape(batch * kv_heads, q_len, dim)
                # Laid out ``[B, S, H, D]`` and handed back as its transposed view, as the kernels' backwards return
                # it: the model's own transpose then gives the rotary and norm backwards a contiguous gradient.
                d_query = (
                    torch.bmm(d_scores, k)
                    .view(batch, kv_heads, group, q_len, dim)
                    .permute(0, 3, 1, 2, 4)
                    .reshape(batch, q_len, heads, dim)
                    .transpose(1, 2)
                )
            if needs_key:
                q = query.reshape(batch * kv_heads, group * q_len, dim)
                d_key = torch.bmm(q.transpose(1, 2), d_scores).transpose(1, 2).reshape(key.shape)
        return d_query, d_key, d_value, None


def causal_matmul_attention_serves(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """Whether :class:`_CausalMatmulAttention` takes a causal call with no mask: a recorded one over CUDA operands of
    one half dtype, which autocast would leave as they are, with as many keys as queries and whole KV groups."""
    if not (
        matmul_backward_enabled()
        and query.is_cuda
        and type(query) is type(key) is type(value) is torch.Tensor
        and query.dim() == key.dim() == value.dim() == 4
        and query.dtype == key.dtype == value.dtype
        and query.dtype in _HALF_DTYPES
        and key.shape == value.shape
        and query.shape[-1] == key.shape[-1]
        and query.shape[-2] == key.shape[-2] > 1
        and query.shape[1] % key.shape[1] == 0
        and torch.is_grad_enabled()
        and any(states.requires_grad for states in (query, key, value))
    ):
        return False
    device_type = query.device.type
    return not torch.is_autocast_enabled(device_type) or torch.get_autocast_dtype(device_type) == query.dtype


def causal_matmul_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scaling: float
) -> torch.Tensor:
    """See :class:`_CausalMatmulAttention`. Returns ``[B, S, H, D]``."""
    return _CausalMatmulAttention.apply(query, key, value, float(scaling))


def flash_backward_enabled() -> bool:
    """``HALO_ATTN_FLASH_BACKWARD=0`` keeps the matmul backward for the plain causal calls flash's kernel takes."""
    return env_flag("HALO_ATTN_FLASH_BACKWARD", True)


def _flash_backward_available() -> bool:
    try:
        return torch.ops.aten._flash_attention_backward is not None
    except (AttributeError, RuntimeError):
        return False


def _is_plain_causal(mask: torch.Tensor) -> bool:
    """Whether a boolean ``[B, 1, S, S]`` mask is the causal triangle on every row (no padding, no packed documents,
    no window shorter than the row). One device comparison and host read per mask, which every layer of a forward
    shares."""
    cached = getattr(mask, _PLAIN_CAUSAL_ATTR, None)
    if cached is not None:
        return cached
    batch, _, q_len, kv_len = mask.shape
    plain = False
    if q_len == kv_len:
        triangle = torch.ones((q_len, kv_len), dtype=torch.bool, device=mask.device).tril_()
        plain = bool(torch.equal(mask[:, 0], triangle.expand(batch, q_len, kv_len)))
    setattr(mask, _PLAIN_CAUSAL_ATTR, plain)
    return plain


def flash_backward_usable(head_dim: int) -> bool:
    """Whether FlashAttention-2's backward may stand in at this head width: within its kernels' widths, switched on,
    and outside deterministic mode."""
    return (
        head_dim <= _FLASH_MAX_HEAD_DIM
        and flash_backward_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and _flash_backward_available()
    )


def flash_attention_backward(
    grad: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    scale: float,
    window: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FlashAttention-2's causal backward over a forward's output and natural log-sum-exp ``[B, H, S]``, whichever
    kernel ran that forward. ``query`` ``[B, H, S, D]`` and ``key``, ``value`` ``[B, KV, S, D]`` as the model lays them
    (transposed views of ``[B, S, heads, D]``, read in place), ``out`` and ``grad`` ``[B, S, H, D]``. ``window`` is the
    number of keys a query sees, itself included, or 0 for all before it. One launch for the batch, grouped KV heads
    read without the repeat; the gradients come back as transposed views of the kernel's ``[B, S, heads, D]``."""
    q, k, v = (states.transpose(1, 2).contiguous() for states in (query, key, value))
    # The dropout stream, unread at a dropout of zero.
    rng_state = torch.zeros(2, dtype=torch.int64, device=grad.device)
    d_query, d_key, d_value = torch.ops.aten._flash_attention_backward(
        grad.contiguous(),
        q,
        k,
        v,
        out,
        lse,
        None,
        None,
        q.shape[1],
        k.shape[1],
        0.0,
        True,
        rng_state,
        torch.empty(0, device=grad.device),
        scale=scale,
        window_size_left=window - 1 if window else -1,
        window_size_right=0,
    )
    return d_query.transpose(1, 2), d_key.transpose(1, 2), d_value.transpose(1, 2)


def is_plain_causal_mask(mask: torch.Tensor) -> bool:
    """Whether ``mask`` is a boolean ``[B, 1, S, S]`` that is the causal triangle on every row: one comparison per
    mask (:func:`_is_plain_causal`)."""
    return mask.dtype == torch.bool and mask.dim() == 4 and mask.shape[1] == 1 and _is_plain_causal(mask)


def flash_forward_enabled() -> bool:
    """Whether a sliding layer's plain causal window runs on FlashAttention-2 forward as well as backward (merged
    from the fleet's j000117: 0.42 ms against 1.35 a layer at 8x1,024 tokens on an H200, 0.54 against 1.10 at
    2x4,096, the same error against fp64). ``HALO_ATTN_FLASH_FORWARD=0`` keeps the stock forward kernels
    (mem-efficient SDPA, FlexAttention) under FlashAttention-2's backward, and with them the stock forward's bits:
    the two forwards differ in rounding (2e-3 relative in bf16), which moves the step-1 loss in its last digits."""
    return env_flag("HALO_ATTN_FLASH_FORWARD", True)


def _flash_forward_available() -> bool:
    try:
        return torch.ops.aten._flash_attention_forward is not None
    except (AttributeError, RuntimeError):
        return False


class _FlashCausalAttention(torch.autograd.Function):
    """Causal attention on torch's FlashAttention-2 kernels both ways, for ``q`` ``[B, H, S, D]`` and ``k``, ``v``
    ``[B, KV, S, D]`` of one half dtype with ``D`` at most 256: each query sees itself and the ``window - 1`` keys
    before it (every earlier key at ``window`` 0). The operands are read as the model lays them (transposed views of
    ``[B, S, heads, D]``), grouped KV heads without the repeat. Not the stock kernels' rounding: the output differs
    from mem-efficient SDPA's and FlexAttention's in the last bits (about 1e-3 relative in bf16)."""

    @staticmethod
    def forward(ctx, query, key, value, scale: float, window: int):
        q, k, v = (states.transpose(1, 2).contiguous() for states in (query, key, value))
        out, lse, _, _, _ = torch.ops.aten._flash_attention_forward(
            q,
            k,
            v,
            None,
            None,
            q.shape[1],
            k.shape[1],
            0.0,
            True,
            False,
            scale=scale,
            window_size_left=window - 1 if window else -1,
            window_size_right=0,
        )
        ctx.save_for_backward(query, key, value, out, lse)
        ctx.scale, ctx.window = scale, window
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        query, key, value, out, lse = ctx.saved_tensors
        return (*flash_attention_backward(grad, query, key, value, out, lse, ctx.scale, ctx.window), None, None)


def flash_causal_attention_serves(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> bool:
    """Whether :class:`_FlashCausalAttention` takes operands of these shapes and dtypes: CUDA self-attention of one
    half dtype (as autocast would leave it) and one head width FlashAttention-2 runs, whole KV groups."""
    if not (
        flash_forward_enabled()
        and query.is_cuda
        and type(query) is type(key) is type(value) is torch.Tensor
        and query.dim() == key.dim() == value.dim() == 4
        and query.dtype == key.dtype == value.dtype
        and query.dtype in _HALF_DTYPES
        and key.shape == value.shape
        and query.shape[-1] == key.shape[-1]
        and query.shape[-1] % GEMM_ALIGNMENT == 0
        and query.shape[-2] == key.shape[-2] > 1
        and query.shape[1] % key.shape[1] == 0
        and flash_backward_usable(query.shape[-1])
        and _flash_forward_available()
    ):
        return False
    device_type = query.device.type
    return not torch.is_autocast_enabled(device_type) or torch.get_autocast_dtype(device_type) == query.dtype


def flash_causal_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float, window: int = 0
) -> torch.Tensor:
    """See :class:`_FlashCausalAttention`. Returns ``[B, S, H, D]``."""
    with torch.autocast(query.device.type, enabled=False):
        return _FlashCausalAttention.apply(query, key, value, float(scale), int(window))


def _flash_backward_serves(query: torch.Tensor, mask: torch.Tensor | None, causal: bool) -> bool:
    """A plain causal call at a head width FlashAttention-2 takes, outside deterministic mode."""
    if not flash_backward_usable(query.shape[-1]):
        return False
    return causal if mask is None else _is_plain_causal(mask)


def matmul_backward_serves(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, attention_mask: torch.Tensor | None, is_causal: bool
) -> bool:
    """Whether :func:`efficient_attention_matmul_backward` takes the call: half-precision CUDA operands of one head
    width at the kernel's alignment, whole KV groups, and a mask that is the kernel's own causal flag or a boolean
    ``[B, 1, Q, K]`` at the bias alignment (SDPA pads any other)."""
    if not (
        query.is_cuda
        and type(query) is type(key) is type(value) is torch.Tensor
        and query.dim() == key.dim() == value.dim() == 4
        and query.shape[-1] == key.shape[-1] == value.shape[-1]
        and query.shape[-1] % GEMM_ALIGNMENT == 0
        and key.shape == value.shape
        and query.shape[1] % key.shape[1] == 0
        and query.shape[-2] > 1
    ):
        return False
    if attention_mask is None:
        return is_causal and query.shape[-2] == key.shape[-2]
    return (
        attention_mask.dtype == torch.bool
        and attention_mask.shape == (query.shape[0], 1, query.shape[-2], key.shape[-2])
        and key.shape[-2] % _BIAS_ALIGNMENT == 0
    )


def efficient_attention_matmul_backward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scale: float,
    is_causal: bool,
    window: int | None = None,
    tiled_forward: bool = False,
) -> torch.Tensor | None:
    """The stock mem-efficient attention over ``[B, H, Q, D]`` queries and ``[B, KV, K, D]`` keys and values, with the
    closed-form backward. ``window`` crops a causal tile's keys and is read only without a mask. With
    ``tiled_forward`` (a causal call with no mask and no window) the forward runs on the tensor cores too, tile by
    tile like the backward, in place of the stock kernel and with other rounding. Returns ``[B, Q, H, D]``, or None
    where the operands, once at the autocast dtype, are not of one half dtype."""
    query, key, value = to_autocast_dtype(query, key, value)
    if not (query.dtype == key.dtype == value.dtype and query.dtype in _HALF_DTYPES):
        return None
    causal = attention_mask is None and is_causal
    tiled = bool(tiled_forward and causal and not window)
    flash_backward = not tiled and _flash_backward_serves(query, attention_mask, causal)
    with torch.autocast(query.device.type, enabled=False):
        # As they lie (the model's transposed views), which is how the stock call hands them to the kernel.
        return _EfficientAttentionMatmulBackward.apply(
            query,
            key,
            value,
            attention_mask,
            float(scale),
            causal,
            int(window) if window else NO_WINDOW,
            flash_backward,
            tiled,
        )


def tiled_forward_enabled() -> bool:
    """``HALO_ATTN_TILED_FORWARD=1`` runs a wide head's plain causal call of :data:`TILED_FORWARD_MIN_SCORES` scores
    or more on tensor-core GEMMs forward as well as backward (the fleet's j000117 wide-head attention), in place of
    the eager matmul chain within its budget and of mem-efficient SDPA past it; off, those forwards and their bits
    stay."""
    return env_flag("HALO_ATTN_TILED_FORWARD", False)


# Scores (batch x heads x queries x keys) from which the tiled forward takes a wide head's causal call. Per Gemma 4
# global layer on an H200, forward and backward: agent-1 measured 4.5 ms against the eager chain's 9.3 at 1x4,096 and
# 7.5 against 11.7 at 5x2,048; under that the eager forward with the fused backward is the faster (3.8 ms at 8x1,024).
TILED_FORWARD_MIN_SCORES = 200_000_000


def warm_matmul_backward_kernels(dtype: torch.dtype, device: torch.device) -> None:
    """Compile the backward's launch in both mask forms and load the kernels the node runs, so no rank compiles one
    mid-step. Rank-local; call with grad enabled. Zeros, drawn from no generator."""
    if dtype not in _HALF_DTYPES or device.type != "cuda":
        return
    heads, kv_heads, length = 4, 2, 32
    causal = torch.ones((1, 1, length, length), dtype=torch.bool, device=device).tril()
    # A mask that is not the causal triangle, which keeps the matmul backward at any width.
    banded = causal & ~torch.ones_like(causal).tril(-length // 2)
    # The widths: a head flash's backward takes at its widest (its kernels are built per width), and one past it.
    for dim, masks in ((_FLASH_MAX_HEAD_DIM, (None, causal, banded)), (2 * _FLASH_MAX_HEAD_DIM, (None, banded))):
        for attention_mask in masks:
            operands = [
                torch.zeros((1, count, length, dim), device=device, dtype=dtype, requires_grad=True)
                for count in (heads, kv_heads, kv_heads)
            ]
            out = efficient_attention_matmul_backward(*operands, attention_mask, 1.0, True)
            torch.autograd.grad(out.float().sum(), operands)
    # The tiled forward's launch, at the wide head's width.
    operands = [
        torch.zeros((1, count, length, 2 * _FLASH_MAX_HEAD_DIM), device=device, dtype=dtype, requires_grad=True)
        for count in (heads, kv_heads, kv_heads)
    ]
    out = efficient_attention_matmul_backward(*operands, None, 1.0, True, tiled_forward=True)
    torch.autograd.grad(out.float().sum(), operands)
    # The causal matmul attention's launch, at a scale that takes the multiply.
    operands = [
        torch.zeros((1, count, length, _FLASH_MAX_HEAD_DIM), device=device, dtype=dtype, requires_grad=True)
        for count in (heads, kv_heads, kv_heads)
    ]
    if causal_matmul_attention_serves(*operands):
        torch.autograd.grad(causal_matmul_attention(*operands, 0.5).float().sum(), operands)
