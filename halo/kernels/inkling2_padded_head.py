"""The softcapped cross-entropy of a frozen output head whose vocabulary width is not a multiple of 8, through
Liger's own cross-entropy kernel on row chunks, as Liger's fused linear cross-entropy runs it, with both head GEMMs
on a zero-padded copy of the weight."""
# Inkling-2-Mini's head is ``[200058, H]``: a ``[rows, 200058]`` bf16 GEMM output has a leading dimension no aligned
# kernel takes, and cuBLAS falls back to a generic one that ran at a third of the aligned rate. Here the chunk's logits
# are ``[rows, Vp]`` (``Vp`` the next multiple of 64), the kernel reads and rewrites its first ``V`` columns through
# the row stride, and the padding columns hold exactly zero (zero weight rows), so they add nothing to the input
# gradient GEMM that runs on the padded weight too. The loss, its gradient and the token accuracy are Liger's, chunk
# for chunk.

from __future__ import annotations

import torch
import triton
import triton.language as tl

_PAD = 64
_PADDED_ATTR = "_halo_padded_head"
CHUNK_ROWS = 2048
# Above this many rows the input gradient GEMM runs over the padded vocabulary too (a different accumulation order
# than Liger's GEMM over the vocabulary itself, which runs at and below it); every size takes it.
PADDED_GRADIENT_MIN_ROWS = 0
# Above this many rows the cross-entropy kernel runs with CE_CONFIG_LARGE (block, warps) instead of Liger's own
# (another reduction order within a row).
CE_LARGE_MIN_ROWS = 0
# Above this many rows the head projects only the rows that predict a trained token (other GEMM shapes than the
# full batch's, so short runs keep the full projection).
TRAINED_ROWS_MIN_ROWS = 0
CE_CONFIG_LARGE = (16384, 16)
# Above this many rows of hidden states (a step's tokens) the cross-entropy runs in ``_ce_table_kernel``: Liger's
# arithmetic to within an fp32 rounding (other operations, so other last bits: the exact steps keep Liger's kernel).
CE_TABLE_MIN_ROWS = 1024
# (block, warps), swept at 2048 rows of 200,058 in sbx/ceb3.py: 1.00 ms against 2.29 for Liger's kernel.
CE_TABLE_CONFIG = (2048, 8)
# exp(-softcap) must stay a normal fp32 (the target's 1 - tanh^2 is read as a quotient of two table entries).
_CE_TABLE_MAX_SOFTCAP = 80.0
_ce_tables: dict = {}


@triton.jit
def _ce_table_kernel(
    X_ptr,
    X_stride,
    Y_ptr,
    table_ptr,
    loss_ptr,
    acc_ptr,
    n_cols,
    n_full,
    n_non_ignore,
    ignore_index,
    softcap,
    HAS_GRADIENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One row of softcapped logits (bf16, ``n_cols`` of them): its mean-reduced loss, whether its target is the
    first maximum, and (``HAS_GRADIENTS``) the loss gradient written over the logits, as Liger's kernel leaves them.

    Liger's kernel masks every load and store by the column count, which makes them scalar (0.7 TB/s where the card
    reads 4.4), and evaluates tanh and exp twice an element. Here the blocks below ``n_full`` (a multiple of
    ``BLOCK``) carry no mask, so they load and store as vectors; ``exp(softcap * tanh(x / softcap))`` and that times
    ``1 - tanh^2`` come from ``table_ptr`` (``[65536, 2]`` fp32 over the bf16 bit patterns); and the sum and the
    target's rank accumulate per lane and reduce once a row. ``softcap * tanh`` lies in ``[-softcap, softcap]``, so
    the plain sum of exponentials needs no running maximum."""
    row = tl.program_id(0).to(tl.int64)
    y = tl.load(Y_ptr + row)
    X = X_ptr + row * X_stride
    cols = tl.arange(0, BLOCK)
    tail = n_full + cols
    tail_mask = tail < n_cols
    if y == ignore_index:
        for i in range(0, n_full, BLOCK):
            tl.store(X + i + cols, tl.zeros([BLOCK], tl.float32).to(X_ptr.dtype.element_ty))
        tl.store(X + tail, tl.zeros([BLOCK], tl.float32).to(X_ptr.dtype.element_ty), mask=tail_mask)
        return
    # Read before any thread writes a gradient (the reductions below are barriers between the two passes).
    x_y = tl.load(X + y)
    idx_y = x_y.to(tl.uint16, bitcast=True).to(tl.int32)
    e_y = tl.load(table_ptr + idx_y * 2)
    f_y = tl.load(table_ptr + idx_y * 2 + 1)
    total = tl.zeros([BLOCK], tl.float32)
    ahead = tl.zeros([BLOCK], tl.int32)
    for i in range(0, n_full, BLOCK):
        x = tl.load(X + i + cols)
        e = tl.load(table_ptr + x.to(tl.uint16, bitcast=True).to(tl.int32) * 2)
        total += e
        # Entries the first-maximum rule ranks ahead of the target: larger, or equal and earlier.
        ahead += ((e > e_y) | ((e == e_y) & (i + cols < y))).to(tl.int32)
    x = tl.load(X + tail, mask=tail_mask, other=0.0)
    e = tl.load(table_ptr + x.to(tl.uint16, bitcast=True).to(tl.int32) * 2, mask=tail_mask, other=0.0)
    total += e
    ahead += (tail_mask & ((e > e_y) | ((e == e_y) & (tail < y)))).to(tl.int32)
    d = tl.sum(total)
    z_y = softcap * (2.0 / (1.0 + tl.exp(-2.0 * x_y.to(tl.float32) / softcap)) - 1.0)
    tl.store(loss_ptr + row, (tl.log(d) - z_y) / n_non_ignore)
    tl.store(acc_ptr + row, tl.where(tl.sum(ahead) == 0, 1.0, 0.0))
    if HAS_GRADIENTS:
        scale = (1.0 / d) / n_non_ignore
        for i in range(0, n_full, BLOCK):
            x = tl.load(X + i + cols)
            f = tl.load(table_ptr + x.to(tl.uint16, bitcast=True).to(tl.int32) * 2 + 1)
            tl.store(X + i + cols, (f * scale).to(X_ptr.dtype.element_ty))
        x = tl.load(X + tail, mask=tail_mask, other=0.0)
        f = tl.load(table_ptr + x.to(tl.uint16, bitcast=True).to(tl.int32) * 2 + 1, mask=tail_mask, other=0.0)
        tl.store(X + tail, (f * scale).to(X_ptr.dtype.element_ty), mask=tail_mask)
        # The target's own entry, its probability less one, by the lane that stored it above: a scalar store is one
        # thread's, which other warps' vector stores may follow.
        start = (y // BLOCK) * BLOCK
        fixed = f_y * scale - (f_y / e_y) / n_non_ignore
        tl.store(
            X + start + cols,
            (tl.zeros([BLOCK], tl.float32) + fixed).to(X_ptr.dtype.element_ty),
            mask=(start + cols) == y,
        )


def _ce_table(softcap: float, device: torch.device) -> torch.Tensor:
    """``[65536, 2]`` fp32 over the bf16 bit patterns ``x``: ``exp(softcap * tanh(x / softcap))`` and that times
    ``1 - tanh(x / softcap)^2``, computed in fp64 (a NaN pattern holds zeros)."""
    key = (softcap, device)
    table = _ce_tables.get(key)
    if table is None:
        bits = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
        tanh = torch.tanh(bits.view(torch.bfloat16).double() / softcap)
        capped = torch.exp(softcap * tanh)
        table = torch.nan_to_num(torch.stack((capped, capped * (1.0 - tanh * tanh)), dim=1).float(), nan=0.0)
        table = _ce_tables[key] = table.contiguous()
    return table


def padded_weight(weight: torch.Tensor) -> torch.Tensor:
    """``weight`` ``[V, H]`` with zero rows up to a multiple of 64, built once per weight storage."""
    key = (weight.data_ptr(), tuple(weight.shape), weight.dtype, weight._version)
    cached = getattr(weight, _PADDED_ATTR, None)
    if cached is not None and cached[0] == key:
        return cached[1]
    rows = -(-weight.shape[0] // _PAD) * _PAD
    with torch.no_grad():
        padded = torch.zeros((rows, weight.shape[1]), device=weight.device, dtype=weight.dtype)
        padded[: weight.shape[0]].copy_(weight)
    setattr(weight, _PADDED_ATTR, (key, padded))
    return padded


class _PaddedHeadCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight_padded, weight, targets, softcap, ignore_index, table):
        vocab = weight.shape[0]
        import liger_kernel.ops.fused_linear_cross_entropy as flce  # noqa: PLC0415

        all_rows = hidden.shape[0]
        needs_grad = hidden.requires_grad
        padded_gradient = all_rows > PADDED_GRADIENT_MIN_ROWS
        target, n_non_ignore, selected = targets
        full_input = hidden
        if selected is not None:
            # Only the rows that predict a trained token: the others add nothing to the loss or the gradient.
            hidden = hidden.index_select(0, selected)
            target = target.index_select(0, selected)
        rows = hidden.shape[0]
        # Liger bounds a chunk's logits to the size of the hidden states, about 87 chunks at any length here, each
        # GEMM re-reading the 0.9 GB weight: bandwidth-bound at every size. Chunks of CHUNK_ROWS rows keep each GEMM
        # compute-bound for one 0.8 GB transient.
        chunk = min(rows, CHUNK_ROWS)
        grad_input = torch.zeros_like(hidden) if needs_grad else None
        loss_1d = torch.zeros(rows, dtype=torch.float32, device=hidden.device)
        accuracy_1d = torch.zeros(rows, dtype=torch.float32, device=hidden.device)
        storage = torch.empty((chunk, weight_padded.shape[0]), dtype=hidden.dtype, device=hidden.device)
        if all_rows > CE_LARGE_MIN_ROWS:
            # tools/cebench.py, 2048 rows of 200058: 3.8 ms at Liger's (32768, 32 warps), 2.2 ms here.
            block, warps = CE_CONFIG_LARGE
        else:
            block, warps = min(flce.MAX_FUSED_SIZE, triton.next_power_of_2(vocab)), 32
        # By the step's size alone (never by the batch's content or the grad mode).
        table = (
            _ce_table(softcap, hidden.device)
            if table
            and all_rows > CE_TABLE_MIN_ROWS
            and hidden.dtype == torch.bfloat16
            and target.dtype == torch.int64
            and 0.0 < softcap <= _CE_TABLE_MAX_SOFTCAP
            else None
        )
        for start in range(0, rows, chunk):
            end = min(start + chunk, rows)
            logits = storage[: end - start]
            torch.mm(hidden[start:end], weight_padded.t(), out=logits)
            view = logits[:, :vocab]
            if table is not None:
                table_block, table_warps = CE_TABLE_CONFIG
                _ce_table_kernel[(end - start,)](
                    logits,
                    logits.stride(0),
                    target[start:end],
                    table,
                    loss_1d[start:end],
                    accuracy_1d[start:end],
                    vocab,
                    vocab // table_block * table_block,
                    float(n_non_ignore),
                    ignore_index,
                    softcap,
                    HAS_GRADIENTS=needs_grad,
                    BLOCK=table_block,
                    num_warps=table_warps,
                )
                if needs_grad:
                    if padded_gradient:
                        torch.mm(logits, weight_padded, out=grad_input[start:end])
                    else:
                        torch.mm(view, weight, out=grad_input[start:end])
                continue
            flce.liger_cross_entropy_kernel[(end - start,)](
                X_ptr=view,
                X_stride=view.stride(-2),
                Y_ptr=target[start:end],
                Y_stride=1,
                weight_ptr=None,
                loss_ptr=loss_1d[start:end],
                z_loss_ptr=None,
                loss_stride=1,
                token_accuracy_ptr=accuracy_1d[start:end],
                token_accuracy_stride=1,
                predicted_tokens_ptr=None,
                predicted_tokens_stride=0,
                n_cols=vocab,
                # As floats: Triton compiles a kernel again for an integer argument that is 1 or a multiple of 16, and
                # the trained-token count is one batch in sixteen (step 8 of 8192x1 took 1.12 s for 0.62: the compile).
                # The kernel only divides by them, as fp32 either way.
                n_non_ignore=float(n_non_ignore),
                sum_non_ignore_weight=float(n_non_ignore),
                weight_sum=0.0,
                ignore_index=ignore_index,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction="mean",
                softcap=softcap,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=True,
                RETURN_PREDICTED_TOKENS=False,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=True,
                HAS_GRADIENTS=needs_grad,
                BLOCK_SIZE=block,
                num_warps=warps,
            )
            if needs_grad:
                if padded_gradient:
                    # The padding columns hold zero logits against zero weight rows: the same sum, on an aligned
                    # operand (the [rows, V] view runs cuBLAS's 2-aligned fallback at under half the rate).
                    torch.mm(logits, weight_padded, out=grad_input[start:end])
                else:
                    # Over the vocabulary itself, as Liger's GEMM, whose accumulation order short runs keep.
                    torch.mm(view, weight, out=grad_input[start:end])
        del storage
        if selected is not None and needs_grad:
            grad_input = torch.zeros_like(full_input).index_copy_(0, selected, grad_input)
        ctx.save_for_backward(grad_input)
        return loss_1d.sum(), accuracy_1d.sum() / max(n_non_ignore, 1)

    @staticmethod
    def backward(ctx, grad_loss, grad_accuracy):
        (grad_input,) = ctx.saved_tensors
        return grad_input.mul_(grad_loss), None, None, None, None, None, None


def head_count(labels: torch.Tensor, ignore_index: int = -100) -> int:
    """How many next-token targets of ``labels`` are trained, read back to the host: the one read-back the head needs.
    Called before the decoder's forward is queued (two small launches on a drained device), so that the rest of
    :func:`head_targets` can be queued behind the forward."""
    return int((labels[..., 1:] != ignore_index).sum().item())


def head_targets(labels: torch.Tensor, ignore_index: int = -100, count: int | None = None) -> tuple:
    """The head's ``(target, trained count, trained rows or None)`` for ``labels`` (shifted as ``LigerForCausalLMLoss``
    shifts them). The count is read back to the host here unless ``count`` (:func:`head_count` of the same labels)
    is given: with it this queues work only, so it can follow the decoder's launch."""
    target = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:].contiguous().view(-1)
    trained = target != ignore_index
    n_non_ignore = int(trained.sum().item()) if count is None else int(count)
    selected = None
    if target.numel() > TRAINED_ROWS_MIN_ROWS and 0 < n_non_ignore < target.numel():
        selected = torch.nonzero_static(trained, size=n_non_ignore).squeeze(1)
    return target, n_non_ignore, selected


def padded_head_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    softcap: float,
    ignore_index: int = -100,
    targets: tuple | None = None,
    table: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(mean loss, token accuracy)`` of ``softcap * tanh(hidden @ weight.T / softcap)`` against the next-token
    ``labels`` (shifted as ``LigerForCausalLMLoss`` shifts them); ``weight`` frozen. ``targets``: :func:`head_targets`
    of ``labels``, taken ahead. ``table``: above ``CE_TABLE_MIN_ROWS`` rows the cross-entropy runs in
    ``_ce_table_kernel`` instead of Liger's kernel."""
    if targets is None:
        targets = head_targets(labels, ignore_index)
    flat = hidden.contiguous().view(-1, hidden.shape[-1])
    return _PaddedHeadCrossEntropy.apply(
        flat, padded_weight(weight), weight, targets, float(softcap), ignore_index, bool(table)
    )
