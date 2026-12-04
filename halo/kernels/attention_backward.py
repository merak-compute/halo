"""The element-wise half of softmax attention's backward for a tile of queries, as one launch: from the tile's fp32
scores and the kernel's log-sum-exp to the probabilities and the scores' cotangent, both in the matmuls' dtype. The
mask is either read off a boolean ``[B, 1, Q, K]`` tensor or, for a plain causal call, the comparison of the two
positions (with an optional window), so a causal tile needs no mask tensor at all."""

import torch
import triton
import triton.language as tl

_BLOCK_KEYS = 1024
# A window no causal query reaches the edge of.
NO_WINDOW = 1 << 30


# Tile shapes and offsets change with the call; specialized, each class of them would compile its own binary mid-step.
@triton.jit(
    do_not_specialize=[
        "n_queries",
        "n_keys",
        "q_start",
        "k_start",
        "window",
        "rows_per_batch",
        "mask_stride_b",
        "mask_stride_q",
        "scale",
    ],
    do_not_specialize_on_alignment=[
        "scores_ptr",
        "upstream_ptr",
        "lse_ptr",
        "delta_ptr",
        "mask_ptr",
        "probs_ptr",
        "d_scores_ptr",
    ],
)
def _attention_softmax_backward_kernel(
    scores_ptr,
    upstream_ptr,
    lse_ptr,
    delta_ptr,
    mask_ptr,
    probs_ptr,
    d_scores_ptr,
    n_queries,
    n_keys,
    q_start,
    k_start,
    window,
    rows_per_batch,
    mask_stride_b,
    mask_stride_q,
    scale,
    HAS_MASK: tl.constexpr,
    BLOCK_KEYS: tl.constexpr,
):
    # One program per (row, block of keys). Rows are ``[batch entries, heads of a KV group, queries]`` flattened, so
    # a row's query is its index modulo the tile's queries. int64, as rows * n_keys can exceed 2**31.
    row = tl.program_id(0).to(tl.int64)
    keys = tl.program_id(1) * BLOCK_KEYS + tl.arange(0, BLOCK_KEYS)
    in_tile = keys < n_keys
    offsets = row * n_keys + keys
    q_pos = row % n_queries + q_start
    key_pos = keys.to(tl.int64) + k_start
    if HAS_MASK:
        batch = row // rows_per_batch
        allowed = (
            tl.load(mask_ptr + batch * mask_stride_b + q_pos * mask_stride_q + key_pos, mask=in_tile, other=0) > 0
        )
    else:
        allowed = (key_pos <= q_pos) & (key_pos > q_pos - window)
    scores = tl.load(scores_ptr + offsets, mask=in_tile, other=0.0)
    lse = tl.load(lse_ptr + row)
    delta = tl.load(delta_ptr + row)
    probs = tl.where(allowed, tl.exp(scores * scale - lse), 0.0)
    tl.store(probs_ptr + offsets, probs.to(probs_ptr.dtype.element_ty), mask=in_tile)
    upstream = tl.load(upstream_ptr + offsets, mask=in_tile, other=0.0)
    d_scores = probs * (upstream - delta) * scale
    tl.store(d_scores_ptr + offsets, d_scores.to(d_scores_ptr.dtype.element_ty), mask=in_tile)


@triton.jit(
    do_not_specialize=["n_queries", "n_keys", "scale"],
    do_not_specialize_on_alignment=["probs_ptr", "grad_ptr"],
)
def _causal_softmax_grad_kernel(probs_ptr, grad_ptr, n_queries, n_keys, scale, BLOCK_KEYS: tl.constexpr):
    # One program per row of ``[.., queries, keys]``: the row's query is its index modulo the queries. int64, as
    # rows * n_keys can exceed 2**31.
    row = tl.program_id(0).to(tl.int64)
    base = row * n_keys
    # A causal query weighs no key past itself.
    reach = (row % n_queries).to(tl.int32) + 1
    inner = tl.zeros((1,), dtype=tl.float32)
    for start in range(0, reach, BLOCK_KEYS):
        keys = start + tl.arange(0, BLOCK_KEYS)
        live = keys < reach
        probs = tl.load(probs_ptr + base + keys, mask=live, other=0.0)
        grad = tl.load(grad_ptr + base + keys, mask=live, other=0.0).to(tl.float32)
        inner += tl.sum(grad * probs, axis=0)
    for start in range(0, n_keys, BLOCK_KEYS):
        keys = start + tl.arange(0, BLOCK_KEYS)
        live = keys < reach
        probs = tl.load(probs_ptr + base + keys, mask=live, other=0.0)
        grad = tl.load(grad_ptr + base + keys, mask=live, other=0.0).to(tl.float32)
        # torch's softmax backward, then the scale multiply's, each in fp32; the store rounds once.
        d_scores = (grad - inner) * probs * scale
        tl.store(grad_ptr + base + keys, d_scores.to(grad_ptr.dtype.element_ty), mask=keys < n_keys)


def causal_softmax_grad_(probs: torch.Tensor, grad: torch.Tensor, n_queries: int, scale: float) -> torch.Tensor:
    """The cotangent of ``softmax(scores * scale)``'s scores from the weights' cotangent, written over it. ``probs`` is
    the contiguous fp32 softmax ``[.., Q, K]`` of a causal call (zero past each row's own query, ``Q == n_queries``
    rows per head) and ``grad`` the weights' cotangent of that shape in a half dtype: ``(grad - sum(grad * probs)) *
    probs * scale`` per row, as ``SoftmaxBackward`` and the scale's ``MulBackward`` compute it in fp32, in one pass
    and with no fp32 copy of ``grad``."""
    keys = probs.shape[-1]
    if probs.shape != grad.shape or not (probs.is_contiguous() and grad.is_contiguous()):
        raise ValueError(
            f"causal_softmax_grad_ takes contiguous weights and cotangent of one shape, got {tuple(probs.shape)} and "
            f"{tuple(grad.shape)}"
        )
    rows = probs.numel() // max(keys, 1)
    if rows:
        _causal_softmax_grad_kernel[(rows,)](probs, grad, n_queries, keys, float(scale), BLOCK_KEYS=_BLOCK_KEYS)
    return grad


@triton.jit(
    do_not_specialize=["n_queries", "n_keys", "q_start", "k_start", "scale"],
    do_not_specialize_on_alignment=["scores_ptr", "probs_ptr", "lse_ptr"],
)
def _causal_softmax_forward_kernel(
    scores_ptr, probs_ptr, lse_ptr, n_queries, n_keys, q_start, k_start, scale, BLOCK_KEYS: tl.constexpr
):
    # One program per row of ``[.., rows, keys]``: the row's query is its index modulo the tile's queries, and it
    # weighs the tile's keys up to its own position. int64, as rows * n_keys can exceed 2**31.
    row = tl.program_id(0).to(tl.int64)
    base = row * n_keys
    reach = (row % n_queries + q_start - k_start).to(tl.int32) + 1
    top = tl.full((1,), float("-inf"), dtype=tl.float32)
    total = tl.zeros((1,), dtype=tl.float32)
    for start in range(0, reach, BLOCK_KEYS):
        keys = start + tl.arange(0, BLOCK_KEYS)
        scaled = tl.load(scores_ptr + base + keys, mask=keys < reach, other=float("-inf")) * scale
        new_top = tl.maximum(top, tl.max(scaled, axis=0))
        total = total * tl.exp(top - new_top) + tl.sum(tl.exp(scaled - new_top), axis=0)
        top = new_top
    lse = top + tl.log(total)
    tl.store(lse_ptr + row, tl.sum(lse, axis=0))
    for start in range(0, n_keys, BLOCK_KEYS):
        keys = start + tl.arange(0, BLOCK_KEYS)
        scaled = tl.load(scores_ptr + base + keys, mask=keys < reach, other=float("-inf")) * scale
        probs = tl.exp(scaled - lse)
        tl.store(probs_ptr + base + keys, probs.to(probs_ptr.dtype.element_ty), mask=keys < n_keys)


def causal_softmax_forward(
    scores: torch.Tensor, scale: float, dtype: torch.dtype, *, n_queries: int, q_start: int, k_start: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``softmax(scores * scale)`` under the causal mask as ``[N, R, K]`` weights in ``dtype`` and each row's fp32
    log-sum-exp ``[N, R]``, for a tile's contiguous fp32 ``scores`` ``[N, R, K]``: ``R / n_queries`` heads of the
    tile's ``n_queries`` queries, which start at position ``q_start``, over keys that start at ``k_start``; a query
    weighs the keys up to its own position. The log-sum-exp is what :func:`attention_softmax_backward` reads."""
    entries, rows, keys = scores.shape
    probs = torch.empty(scores.shape, dtype=dtype, device=scores.device)
    lse = torch.empty((entries, rows), dtype=torch.float32, device=scores.device)
    if scores.numel():
        _causal_softmax_forward_kernel[(entries * rows,)](
            scores, probs, lse, n_queries, keys, q_start, k_start, float(scale), BLOCK_KEYS=_BLOCK_KEYS
        )
    return probs, lse


def attention_softmax_backward(
    scores: torch.Tensor,
    upstream: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    scale: float,
    dtype: torch.dtype,
    *,
    n_queries: int,
    q_start: int,
    k_start: int,
    window: int = NO_WINDOW,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``probs = exp(scores * scale - lse)`` where the mask allows the pair and ``d_scores = probs * (upstream - delta)
    * scale``, both ``[N, R, K]`` in ``dtype``. ``scores`` and ``upstream`` are contiguous fp32 ``[N, R, K]`` and
    ``lse`` and ``delta`` contiguous fp32 ``[N, R]``; each of the ``N`` entries holds ``R / n_queries`` heads of the
    tile's ``n_queries`` queries, which start at position ``q_start``, and the keys start at ``k_start``. With
    ``mask``, the boolean ``[b, 1, Q, K]`` rows of the tile's ``b`` batch entries (``N / b`` tile entries each, in
    order), a pair is allowed where it says so; without, where ``q - window < k <= q``."""
    entries, rows, keys = scores.shape
    probs = torch.empty(scores.shape, dtype=dtype, device=scores.device)
    d_scores = torch.empty(scores.shape, dtype=dtype, device=scores.device)
    if scores.numel() == 0:
        return probs, d_scores
    has_mask = mask is not None
    if has_mask:
        if mask.stride(-1) != 1:
            mask = mask.contiguous()
        mask_view = mask.view(torch.uint8)
        rows_per_batch = entries * rows // mask.shape[0]
        stride_b, stride_q = mask_view.stride(0), mask_view.stride(2)
    else:
        mask_view, rows_per_batch, stride_b, stride_q = lse, 1, 0, 0
    _attention_softmax_backward_kernel[(entries * rows, triton.cdiv(keys, _BLOCK_KEYS))](
        scores,
        upstream,
        lse,
        delta,
        mask_view,
        probs,
        d_scores,
        n_queries,
        keys,
        q_start,
        k_start,
        window,
        rows_per_batch,
        stride_b,
        stride_q,
        float(scale),
        HAS_MASK=has_mask,
        BLOCK_KEYS=_BLOCK_KEYS,
    )
    return probs, d_scores
