"""A fused-GLU expert FFN over expert-sorted rows as one autograd node (tanh-GeGLU: Gemma 4's routed experts).

The eager chain is six nodes (gather, grouped GEMM, GLU, grouped GEMM, cast, weighted unpermute) and keeps, for the
backward, the sorted rows, the fused ``[gate | up]`` projection, the activation's output and the down projection's
output. This node keeps the sorted rows (the up weight's gradient), the ``[gate | up]`` projection, from which the
activation ``h`` and its two partials are one kernel away, and, where the gate weights take a gradient, the down
projection's output that gradient reads.

Rounding. The forward runs the eager chain's kernels on the same operands, so its output has the eager bits. The
backward runs the eager backward's kernels and GEMMs on the eager operands (the weighted gradient rows and the gate
weights' gradient from the eager unpermute kernel, and ``h`` and the GLU partials rebuilt from the saved projection by
the eager kernels' expressions), so every gradient has the eager bits. With ``weight_grad_scale`` (a power of two) the
two weight gradients leave their GEMMs already multiplied by it: ``h`` and the partials are scaled, exactly, before the
products, and the rows' gradient takes the scale back out in the reduce that sums each row's slots, so every value is
the unscaled one times an exact power of two."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.fused_glu import (
    _GELU_SQRT_2_OVER_PI,  # noqa: F401 -- read by the jitted body
    _GELU_TANH_COEFF,  # noqa: F401 -- read by the jitted body
    GluCombine,
    _gelu_tanh_terms,
    _glu_forward,
)
from halo.kernels.half_rounding import round_to_bf16
from halo.kernels.moe_permute import _BLOCK_H as _UNPERMUTE_BLOCK_H
from halo.kernels.moe_permute import _weighted_unpermute_bwd_kernel, gather_reduce_rows

# Columns one program reads: the experts' intermediate width fits one block.
_BLOCK_M = 1024
_GELU_TANH = GluCombine.gelu_tanh()


# One program per sorted row; the row count follows the dispatch.
@triton.jit(do_not_specialize=["width", "stride_gu", "scale"])
def _lean_gelu_bwd_kernel(gu_ptr, z_ptr, dgu_ptr, h_ptr, width, stride_gu, scale, BLOCK: tl.constexpr):
    """Per sorted row ``j`` with ``z = (w * grad_out[token(j)]) @ W_down^T``: the activation ``h[j]`` the forward's
    down GEMM read and the GLU's partials ``d[gate | up][j]``, each with the bits the eager kernels store and then
    times ``scale``."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    gate = tl.load(gu_ptr + row * stride_gu + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(gu_ptr + row * stride_gu + width + cols, mask=mask, other=0.0).to(tl.float32)
    z = tl.load(z_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
    # The expressions of fused_glu's forward and backward kernels, each result rounded where they store it.
    activated, tanh_inner = _gelu_tanh_terms(gate)
    inner_grad = _GELU_SQRT_2_OVER_PI * (1.0 + 3.0 * _GELU_TANH_COEFF * (gate * gate))
    activation_grad = 0.5 * (1.0 + tanh_inner) + 0.5 * gate * (1.0 - tanh_inner * tanh_inner) * inner_grad
    dgate = round_to_bf16(z * up * activation_grad)
    dup = round_to_bf16(z * activated)
    h = round_to_bf16(activated * up)
    tl.store(dgu_ptr + row * (2 * width) + cols, (dgate * scale).to(tl.bfloat16), mask=mask)
    tl.store(dgu_ptr + row * (2 * width) + width + cols, (dup * scale).to(tl.bfloat16), mask=mask)
    tl.store(h_ptr + row * width + cols, (h * scale).to(tl.bfloat16), mask=mask)


# The source row count follows the dispatch; the widths are the model's, one binary for every step.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_wire_kernel(
    src_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    out_stride,
    TOP_K: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """``moe_permute._gather_reduce_kernel``'s sums, the same fp32 adds in the same order, written into rows of
    ``out_stride`` columns: the real ``hidden`` columns, then zeros up to the row's end."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=col_mask & valid, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            vals = vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
        acc += vals
    tl.store(out_ptr + row * out_stride + cols, acc.to(out_ptr.dtype.element_ty), mask=cols < out_stride)


def gather_reduce_rows_wire(
    src: torch.Tensor, inv_map: torch.Tensor, weight: torch.Tensor | None, wire_width: int
) -> torch.Tensor:
    """:func:`halo.kernels.moe_permute.gather_reduce_rows`, the same values, as the leading ``hidden`` columns of
    rows ``wire_width`` wide whose padding is zero: the DeepEP transport sends that buffer without a padding copy."""
    hidden = src.shape[-1]
    if wire_width <= hidden or not src.is_cuda:
        return gather_reduce_rows(src, inv_map, weight)
    n_out, top_k = inv_map.shape
    out = torch.empty((n_out, wire_width), device=src.device, dtype=src.dtype)
    if n_out:
        src = src.contiguous()
        _gather_reduce_wire_kernel[(n_out, triton.cdiv(wire_width, _UNPERMUTE_BLOCK_H))](
            src,
            weight.contiguous() if weight is not None else src,
            inv_map.contiguous(),
            out,
            src.shape[0],
            hidden,
            wire_width,
            TOP_K=top_k,
            HAS_WEIGHT=weight is not None,
            BLOCK_H=_UNPERMUTE_BLOCK_H,
        )
    return out[:, :hidden]


class LeanGeluFFN(torch.autograd.Function):
    """``out[r] = sum_j w[j] * (gelu_tanh(g) * u) @ W_down[e(j)]`` with ``[g | u] = tokens[tok(j)] @ W_gate_up[e(j)]``
    over the sorted slots ``j`` of received row ``r``. ``tokens`` ``[rows, H]`` bf16 (a row-strided view is read in
    place), ``weights`` ``[n_sorted]`` bf16, ``gate_up`` ``[E, H, 2M]``, ``down`` ``[E, M, H]`` bf16, and the sort's
    ``sorted_token_idx``, ``inv_map`` and ``offs``."""

    @staticmethod
    def forward(
        ctx, tokens, weights, gate_up, down, sorted_token_idx, inv_map, offs, weight_grad_scale: float, wire_width: int
    ):
        offs = offs.to(torch.int32)
        sorted_token_idx = sorted_token_idx.contiguous()
        sorted_rows = tokens.index_select(0, sorted_token_idx)
        projected = F.grouped_mm(sorted_rows, gate_up, offs=offs)
        width = projected.shape[-1] // 2
        hidden = _glu_forward(projected[:, :width], projected[:, width:], _GELU_TANH)
        expert_out = F.grouped_mm(hidden, down, offs=offs)
        weights = weights.contiguous()
        # Intermediates, so held on the node and dropped by the backward. The down projection's output is kept only
        # where the gate weights take a gradient, the one gradient that reads it (as the eager unpermute keeps it).
        ctx.sorted_rows, ctx.projected = sorted_rows, projected
        ctx.expert_out = expert_out if ctx.needs_input_grad[1] else None
        ctx.weight_grad_scale = float(weight_grad_scale)
        ctx.wire_width = int(wire_width)
        ctx.save_for_backward(weights, gate_up, down, sorted_token_idx, inv_map, offs)
        return gather_reduce_rows_wire(expert_out, inv_map, weights, ctx.wire_width)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        weights, gate_up, down, sorted_token_idx, inv_map, offs = ctx.saved_tensors
        sorted_rows, projected, expert_out = ctx.sorted_rows, ctx.projected, ctx.expert_out
        ctx.sorted_rows = ctx.projected = ctx.expert_out = None
        needs_tokens, needs_weights, needs_gate_up, needs_down = ctx.needs_input_grad[:4]
        weight_grad = needs_weights and expert_out is not None
        n_sorted, width = projected.shape[0], projected.shape[1] // 2
        hidden = grad_out.shape[-1]
        device, dtype = projected.device, projected.dtype
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        # The eager unpermute's backward: each sorted row's weighted gradient, which the down GEMM's backward reads,
        # and the gate weight's gradient ``<grad_out[token], expert_out[row]>``.
        grad_rows = torch.empty((n_sorted, hidden), device=device, dtype=grad_out.dtype)
        grad_weights = torch.empty(n_sorted if weight_grad else 0, device=device, dtype=torch.float32)
        if n_sorted:
            _weighted_unpermute_bwd_kernel[(n_sorted,)](
                grad_out,
                expert_out if weight_grad else grad_rows,
                weights,
                sorted_token_idx,
                grad_rows,
                grad_weights,
                hidden,
                grad_out.stride(0),
                int(weight_grad),
                BLOCK_H=_UNPERMUTE_BLOCK_H,
            )
        del expert_out
        z = F.grouped_mm(grad_rows, down.transpose(-2, -1), offs=offs)
        scale = ctx.weight_grad_scale
        d_projected = torch.empty_like(projected)
        activation = torch.empty((n_sorted, width), device=device, dtype=dtype)
        if n_sorted:
            _lean_gelu_bwd_kernel[(n_sorted,)](
                projected,
                z,
                d_projected,
                activation,
                width,
                projected.stride(0),
                scale,
                BLOCK=_BLOCK_M,
            )
        del z, projected
        grad_down = F.grouped_mm(activation.transpose(-2, -1), grad_rows, offs=offs) if needs_down else None
        del activation, grad_rows
        grad_gate_up = F.grouped_mm(sorted_rows.transpose(-2, -1), d_projected, offs=offs) if needs_gate_up else None
        del sorted_rows
        grad_tokens = None
        if needs_tokens:
            # The rows' gradient takes the scale back out in the reduce that sums each row's slots.
            unscale = (
                None if scale == 1.0 else torch.full((n_sorted,), 1.0 / scale, device=device, dtype=d_projected.dtype)
            )
            grad_tokens = gather_reduce_rows_wire(
                F.grouped_mm(d_projected, gate_up.transpose(-2, -1), offs=offs), inv_map, unscale, ctx.wire_width
            )
        return (
            grad_tokens,
            grad_weights.to(weights.dtype) if weight_grad else None,
            grad_gate_up,
            grad_down,
            None,
            None,
            None,
            None,
            None,
        )


def lean_gelu_ffn_serves(tokens: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor) -> bool:
    """bf16 CUDA rows and expert banks, and an intermediate width one kernel block holds."""
    return (
        tokens.is_cuda
        and tokens.dtype == gate_up.dtype == down.dtype == torch.bfloat16
        and gate_up.dim() == down.dim() == 3
        and gate_up.shape[-1] == 2 * down.shape[1]
        and down.shape[1] <= _BLOCK_M
    )


def lean_gelu_ffn(
    tokens,
    weights,
    gate_up,
    down,
    sorted_token_idx,
    inv_map,
    offs,
    *,
    weight_grad_scale: float = 1.0,
    wire_width: int = 0,
) -> torch.Tensor:
    """``weight_grad_scale``, a power of two, multiplies the gradients of ``gate_up`` and ``down`` and no other: with
    ``1 / d`` they are the unscaled gradients divided by ``d``, bit for bit short of bf16's underflow. With
    ``wire_width`` above the hidden width the output and the rows' gradient are zero-padded rows that wide
    (:func:`gather_reduce_rows_wire`)."""
    return LeanGeluFFN.apply(
        tokens, weights, gate_up, down, sorted_token_idx, inv_map, offs, weight_grad_scale, wire_width
    )


def warm_lean_gelu_ffn(
    gate_up: torch.Tensor, down: torch.Tensor, rows_per_expert: int, top_k: int, wire_width: int = 0
) -> None:
    """One forward and backward over zero rows, ``rows_per_expert`` for each expert, in the layout a dispatch hands
    over: every kernel the node launches compiles and loads before the first dispatch. Call with grad enabled; the
    operands are zeros, drawn from no generator."""
    experts, hidden, _ = gate_up.shape
    device, dtype = gate_up.device, gate_up.dtype
    rows = experts * rows_per_expert
    tokens = torch.zeros((rows, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros(rows, device=device, dtype=dtype, requires_grad=True)
    sorted_token_idx = torch.arange(rows, device=device)
    inv_map = torch.full((rows, top_k), rows, dtype=torch.long, device=device)
    inv_map[:, 0] = sorted_token_idx
    offs = torch.arange(1, experts + 1, device=device, dtype=torch.int32) * rows_per_expert
    for scale in (1.0, 0.125):
        out = lean_gelu_ffn(
            tokens,
            weights,
            gate_up,
            down,
            sorted_token_idx,
            inv_map,
            offs,
            weight_grad_scale=scale,
            wire_width=wire_width,
        )
        trainable = [tensor for tensor in (tokens, weights, gate_up, down) if tensor.requires_grad]
        torch.autograd.grad(out.sum(), trainable, allow_unused=True)
