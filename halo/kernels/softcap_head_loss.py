"""A causal-LM head with a final logit softcap and its summed cross-entropy over the rows that train, as three GEMMs
and two launches, the gradients written in the forward.

The eager head projects every row, then divides, tanh-es and multiplies the ``[rows, vocab]`` logits, upcasts them to
fp32 for the cross-entropy, and reads them twice more for the logged accuracy and entropy: about ten passes over 4 to
9 GiB at a 262,144-token vocabulary, and as many again backward. Here only the rows whose shifted label is trained are
projected (an ignored row adds zero to the loss, to both metrics and to the weight's gradient, and its hidden state's
gradient is zero), and two kernels pass over the raw logits in blocks of a row: the first leaves the tanh in place and
reduces each block of capped logits (maximum, arg-max, the two sums of the softmax and of the entropy, the target's
logit), a handful of small tensor ops fold the blocks into each row's log-sum-exp, and the second writes
``d loss / d raw logit`` in place.

Rounding. Each value is rounded where the eager chain stores it: the divide as the reciprocal multiply torch's CUDA
kernel runs, the tanh and the multiply in the logits' dtype, and backward the same four steps (the fp32-to-half copy,
the multiply, the tanh's ``g * (1 - t * t)`` with each of its operations rounded, the reciprocal multiply). The
cross-entropy itself is a softmax in fp32, as Liger's. The loss scale the backward is handed multiplies the two
gradient products instead of the logits' gradient, in fp32 with one rounding."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.kernels.fp32_matmul import GEMM_ALIGNMENT
from halo.kernels.half_rounding import round_to_bf16

# Logits one program reads: a block of one row.
_BLOCK = 1024
_NUM_WARPS = 4
_SCALE_BLOCK = 4096
# The kernels round as bf16 rounds.
_HALF_DTYPES = (torch.bfloat16,)


@triton.jit(do_not_specialize=["row_stride", "n_cols", "n_blocks"])
def _softcap_block_stats_kernel(
    logits_ptr,
    targets_ptr,
    max_ptr,
    sum_ptr,
    weighted_ptr,
    argmax_ptr,
    target_ptr,
    row_stride,
    n_cols,
    n_blocks,
    inv_cap,
    cap,
    BLOCK: tl.constexpr,
):
    """One block of one row: the tanh of the scaled raw logits written in place, and over the capped logits ``z`` the
    block's maximum, its first arg-max, ``sum exp(z - cap)``, ``sum exp(z - cap) * z`` and the target's ``z``. No
    capped logit passes ``cap``, so the exponentials need no running maximum: they lie in ``[exp(-2 cap), 1]``."""
    # int64, as row * stride passes 2**31 on a few thousand rows of a large vocabulary.
    row = tl.program_id(0).to(tl.int64)
    block = tl.program_id(1)
    cols = block * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    raw = tl.load(logits_ptr + row * row_stride + cols, mask=mask, other=0.0)
    # The eager chain's three stores: the reciprocal multiply, the tanh, the multiply.
    scaled = round_to_bf16(raw.to(tl.float32) * inv_cap)
    squashed = round_to_bf16(tanh(scaled))
    tl.store(logits_ptr + row * row_stride + cols, squashed.to(tl.bfloat16), mask=mask)
    capped = round_to_bf16(squashed * cap)
    logits = tl.where(mask, capped, float("-inf"))
    weights = tl.where(mask, tl.exp(capped - cap), 0.0)
    slot = row * n_blocks + block
    tl.store(max_ptr + slot, tl.max(logits, axis=0))
    tl.store(sum_ptr + slot, tl.sum(weights, axis=0))
    tl.store(weighted_ptr + slot, tl.sum(weights * capped, axis=0))
    tl.store(argmax_ptr + slot, block * BLOCK + tl.argmax(logits, axis=0))
    # An ignored row's target matches no column.
    target = tl.load(targets_ptr + row)
    tl.store(target_ptr + slot, tl.sum(tl.where(cols == target, capped, 0.0), axis=0))


@triton.jit(do_not_specialize=["row_stride", "n_cols", "ignore_index"])
def _softcap_grad_kernel(
    logits_ptr, targets_ptr, log_z_ptr, row_stride, n_cols, ignore_index, inv_cap, cap, BLOCK: tl.constexpr
):
    """One block of one row, over the tanh the first kernel left: ``d loss / d raw logit`` in place, zero for an
    ignored row."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n_cols
    squashed = tl.load(logits_ptr + row * row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    capped = round_to_bf16(squashed * cap)
    target = tl.load(targets_ptr + row)
    grad = tl.exp(capped - tl.load(log_z_ptr + row))
    grad = tl.where(cols == target, grad - 1.0, grad)
    grad = tl.where(target == ignore_index, 0.0, grad)
    # The eager backward's four stores: the half copy, the multiply, the tanh, the reciprocal multiply.
    grad = round_to_bf16(round_to_bf16(grad) * cap)
    slope = round_to_bf16(1.0 - round_to_bf16(squashed * squashed))
    grad = round_to_bf16(round_to_bf16(grad * slope) * inv_cap)
    tl.store(logits_ptr + row * row_stride + cols, grad.to(tl.bfloat16), mask=mask)


@triton.jit(do_not_specialize=["n"])
def _scale_kernel(x_ptr, scale_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr).to(tl.float32)
    tl.store(out_ptr + offsets, (x * scale).to(out_ptr.dtype.element_ty), mask=mask)


def _scaled(grad: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``grad * scale`` with the fp32 scalar applied in fp32 and the product rounded once to ``grad``'s dtype."""
    grad = grad.contiguous()
    out = torch.empty_like(grad)
    n = grad.numel()
    if n:
        scale = scale.detach().to(device=grad.device, dtype=torch.float32).reshape(1)
        _scale_kernel[(triton.cdiv(n, _SCALE_BLOCK),)](grad, scale, out, n, BLOCK=_SCALE_BLOCK)
    return out


def _reciprocal(cap: float) -> float:
    """``1 / cap`` as torch's CUDA divide-by-scalar forms it: an fp32 divide."""
    return (torch.tensor(1.0, dtype=torch.float32) / torch.tensor(cap, dtype=torch.float32)).item()


def _softcap_cross_entropy_(
    logits: torch.Tensor, targets: torch.Tensor, cap: float, ignore_index: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per row of the raw ``logits [R, V]``, which are overwritten with the loss's gradient onto them: the
    cross-entropy of the capped logits, whether their arg-max is the target, and their entropy; zeros for an ignored
    row."""
    rows, vocab = logits.shape
    device = logits.device
    n_blocks = triton.cdiv(vocab, _BLOCK)
    block_max, block_sum, block_weighted, block_target = (
        torch.empty((rows, n_blocks), dtype=torch.float32, device=device) for _ in range(4)
    )
    block_argmax = torch.empty((rows, n_blocks), dtype=torch.int32, device=device)
    inv_cap = _reciprocal(cap)
    grid = (rows, n_blocks)
    _softcap_block_stats_kernel[grid](
        logits,
        targets,
        block_max,
        block_sum,
        block_weighted,
        block_argmax,
        block_target,
        logits.stride(0),
        vocab,
        n_blocks,
        inv_cap,
        float(cap),
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )
    sum_exp = block_sum.sum(dim=1)
    log_z = torch.log(sum_exp) + float(cap)
    # The first maximum of the row: the earliest block that holds it, and that block's own first.
    row_max = block_max.amax(dim=1, keepdim=True)
    blocks = torch.arange(n_blocks, device=device, dtype=torch.int64)
    first_block = torch.where(block_max == row_max, blocks, n_blocks).amin(dim=1, keepdim=True)
    best = block_argmax.gather(1, first_block).squeeze(1)
    trained = targets != ignore_index
    zero = log_z.new_zeros(())
    nll = torch.where(trained, log_z - block_target.sum(dim=1), zero)
    # -sum p log p = log Z - sum p * logit.
    entropy = torch.where(trained, log_z - block_weighted.sum(dim=1) / sum_exp, zero)
    correct = (best == targets) & trained
    _softcap_grad_kernel[grid](
        logits,
        targets,
        log_z,
        logits.stride(0),
        vocab,
        ignore_index,
        inv_cap,
        float(cap),
        BLOCK=_BLOCK,
        num_warps=_NUM_WARPS,
    )
    return nll, correct, entropy


class SoftcapHeadCrossEntropy(torch.autograd.Function):
    """``(summed cross-entropy, rows whose arg-max is the target, summed entropy)`` over the rows of ``hidden [N, H]``
    whose int64 ``targets [N]`` are not ``ignore_index``, under the bias-free head ``weight [V, H]`` and
    ``cap * tanh(logits / cap)``. ``rows`` indexes those rows. Both gradients are computed in the forward and scaled in
    the backward."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, rows, cap: float, ignore_index: int):
        count = rows.shape[0]
        # A GEMM-aligned row count, the inner dimension of the weight gradient's product; a padding row is ignored.
        padded = -(-count // GEMM_ALIGNMENT) * GEMM_ALIGNMENT
        kept = hidden.new_zeros((padded, hidden.shape[1]))
        kept[:count] = hidden.index_select(0, rows)
        kept_targets = targets.new_full((padded,), ignore_index)
        kept_targets[:count] = targets.index_select(0, rows)
        logits = torch.mm(kept, weight.t())
        if padded:
            nll, correct, entropy = _softcap_cross_entropy_(logits, kept_targets, cap, ignore_index)
            loss, hits, entropy_sum = nll.sum(), correct.sum(), entropy.sum()
        else:
            loss = hidden.new_zeros((), dtype=torch.float32)
            hits, entropy_sum = torch.zeros((), dtype=torch.int64, device=hidden.device), loss.clone()
        need_hidden, need_weight = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_kept = torch.mm(logits, weight) if need_hidden else None
        grad_weight = torch.mm(logits.t(), kept) if need_weight else None
        del logits
        ctx.grads = (grad_kept, grad_weight)
        ctx.rows, ctx.count, ctx.hidden_shape = rows, count, hidden.shape
        ctx.mark_non_differentiable(hits, entropy_sum)
        return loss, hits, entropy_sum

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_loss, _grad_correct, _grad_entropy):
        grad_kept, grad_weight = ctx.grads
        ctx.grads = None
        grad_hidden = None
        if grad_kept is not None:
            grad_hidden = grad_kept.new_zeros(ctx.hidden_shape)
            grad_hidden.index_copy_(0, ctx.rows, _scaled(grad_kept[: ctx.count], grad_loss))
        return (
            grad_hidden,
            None if grad_weight is None else _scaled(grad_weight, grad_loss),
            None,
            None,
            None,
            None,
        )


def softcap_head_serves(hidden: torch.Tensor, weight: torch.Tensor) -> bool:
    """Half-precision CUDA rows and a head weight of their dtype."""
    return (
        type(hidden) is torch.Tensor
        and hidden.is_cuda
        and hidden.dtype in _HALF_DTYPES
        and weight.dtype == hidden.dtype
        and weight.dim() == 2
        and weight.shape[1] == hidden.shape[-1]
    )


def softcap_head_cross_entropy(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, cap: float, ignore_index: int = -100
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """See :class:`SoftcapHeadCrossEntropy`; also returns the number of trained rows (one host read)."""
    rows = (targets != ignore_index).nonzero().squeeze(1)
    loss, correct, entropy = SoftcapHeadCrossEntropy.apply(hidden, weight, targets, rows, float(cap), ignore_index)
    return loss, correct, entropy, rows.shape[0]


def warm_softcap_head(hidden_size: int, vocab: int, cap: float, dtype: torch.dtype, device: torch.device) -> None:
    """Compile and load the node's kernels. Call with grad enabled; zeros, drawn from no generator. The kernels
    specialize on nothing a vocabulary changes, so a small one compiles the binaries the model's runs."""
    if dtype not in _HALF_DTYPES or device.type != "cuda":
        return
    vocab = min(vocab, 4 * _BLOCK)
    hidden = torch.zeros((GEMM_ALIGNMENT, hidden_size), device=device, dtype=dtype, requires_grad=True)
    weight = torch.zeros((vocab, hidden_size), device=device, dtype=dtype, requires_grad=True)
    targets = torch.zeros(GEMM_ALIGNMENT, device=device, dtype=torch.long)
    loss, _, _, _ = softcap_head_cross_entropy(hidden, weight, targets, cap)
    torch.autograd.grad(loss, (hidden, weight))
