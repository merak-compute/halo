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
