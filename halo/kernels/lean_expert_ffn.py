"""A gateless ``relu²`` expert FFN as one autograd node, for the routed experts (grouped GEMM over expert-sorted rows)
and for a dense MLP (the shared expert)."""
# The eager chain keeps, for the backward, the sorted rows, the up projection's output, the activation's output and the
# down projection's output. The backward needs two of them: the up projection's input (its weight gradient) and its
# output ``u``, from which ``relu(u)²`` and ``2·relu(u)`` are a multiply away. The down projection's output is read
# only by the gate weights' gradient, ``<grad_out, h @ W_down>``, which is ``<grad_out @ W_downᵀ, h>``: the product the
# backward forms anyway. So each node saves its input rows and ``u`` and nothing else.
#
# Nothing past the down projection is read by this node's backward either. A checkpoint recompute, whose outputs only
# carry the graph, can therefore stop at ``u`` (``skip_output``): it returns an uninitialised tensor of the output's
# shape and skips the activation, the down GEMM and the weighted unpermute. A caller passes ``skip_output`` only where
# nothing after the node saves a value computed from its output.
#
# Rounding: the forward runs the eager chain's kernels on the same operands, so its output has the eager bits. The
# backward runs the eager backward's GEMMs on the eager operands too (the weighted gradient rows, ``relu(u)²`` and
# ``2·relu(u)`` rebuilt from the saved ``u`` as the eager kernels compute them), so the gradients of the rows and of
# both weights have the eager bits; the gate weights' gradient is the same sum in another order of products.

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.moe_permute import _BLOCK_H as _UNPERMUTE_BLOCK_H
from halo.kernels.moe_permute import _weighted_unpermute_bwd_kernel, gather_reduce_rows
from halo.kernels.relu_squared import launch_relu_squared_bwd, launch_relu_squared_fwd

_BLOCK_M = 1024


# ``width`` is the experts' intermediate width; the grid, one program per sorted row, follows the dispatch.
@triton.jit(do_not_specialize=["scale"])
def _routed_bwd_kernel(u_ptr, z_ptr, w_ptr, du_ptr, h_ptr, gw_ptr, width, scale, BLOCK: tl.constexpr):
    """Per sorted row ``j`` with gate weight ``w`` and ``z = (w · grad_out[token(j)]) @ W_downᵀ``: ``h[j]``, the
    ``relu(u[j])²`` the forward's down GEMM read, ``du[j] = z · 2·relu(u[j])`` (zero where the ReLU is off), both
    with the bits of the eager ``relu²`` kernels and then times ``scale``, and ``gw[j] = <h, z> / w``, the gate
    weight's gradient ``<grad_out, h @ W_down>`` (zero for a zero weight, whose row the weighted gradient no longer
    holds)."""
    row = tl.program_id(0).to(tl.int64)
    w = tl.load(w_ptr + row).to(tl.float32)
    dot = tl.zeros((BLOCK,), dtype=tl.float32)
    for start in range(0, width, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < width
        offsets = row * width + cols
        u = tl.load(u_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(z_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        r = tl.maximum(u, 0.0)
        h = (r * r).to(h_ptr.dtype.element_ty).to(tl.float32)
        du = tl.where(u > 0.0, z * (2.0 * u), 0.0).to(du_ptr.dtype.element_ty).to(tl.float32)
        tl.store(du_ptr + offsets, (du * scale).to(du_ptr.dtype.element_ty), mask=mask)
        tl.store(h_ptr + offsets, (h * scale).to(h_ptr.dtype.element_ty), mask=mask)
        dot += tl.where(mask, h * z, 0.0)
    total = tl.sum(dot, axis=0)
    tl.store(gw_ptr + row, tl.where(w != 0.0, total / w, 0.0))


# The source row count follows the dispatch; the widths are the model's, one binary for every step.
@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_wire_kernel(
    src_ptr, weight_ptr, inv_map_ptr, out_ptr, n_src, hidden, out_stride,
    TOP_K: tl.constexpr, HAS_WEIGHT: tl.constexpr, BLOCK_H: tl.constexpr,
):  # fmt: skip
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


def _relu_squared(u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(u)
    launch_relu_squared_fwd(u, out)
    return out


def _relu_squared_grad(grad: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(u)
    launch_relu_squared_bwd(grad, u, out)
    return out


class LeanRoutedFFN(torch.autograd.Function):
    """``out[r] = Σ_j w[j] · (relu(tokens[tok(j)] @ W_up[e(j)])² @ W_down[e(j)])`` over the sorted slots ``j`` of
    received row ``r``. ``tokens`` [rows, H] (a row-strided view is read in place), ``weights`` [n_sorted] in the
    tokens' dtype, ``up`` [E, H, M], ``down`` [E, M, H], and the sort's ``sorted_token_idx``, ``inv_map`` and
    ``offs``."""

    @staticmethod
    def forward(
        ctx,
        tokens,
        weights,
        up,
        down,
        sorted_token_idx,
        inv_map,
        offs,
        skip_output,
        weight_grad_scale,
        wire_width=0,
    ):
        offs = offs.to(torch.int32)
        sorted_rows = tokens.index_select(0, sorted_token_idx)
        u = F.grouped_mm(sorted_rows, up, offs=offs)
        # Intermediates, so held on the node and dropped by the backward.
        ctx.sorted_rows, ctx.u = sorted_rows, u
        ctx.weight_grad_scale = float(weight_grad_scale)
        ctx.wire_width = int(wire_width)
        ctx.save_for_backward(weights, up, down, sorted_token_idx, inv_map, offs)
        if skip_output:
            return tokens.new_empty((inv_map.shape[0], down.shape[-1]))
        expert_out = F.grouped_mm(_relu_squared(u), down, offs=offs)
        return gather_reduce_rows_wire(expert_out, inv_map, weights.contiguous(), ctx.wire_width)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        weights, up, down, sorted_token_idx, inv_map, offs = ctx.saved_tensors
        sorted_rows, u = ctx.sorted_rows, ctx.u
        ctx.sorted_rows = ctx.u = None
        needs_tokens, needs_weights, needs_up, needs_down = ctx.needs_input_grad[:4]
        n_sorted, width = u.shape
        hidden = grad_out.shape[-1]
        weights = weights.contiguous()
        # Under EP the gradient arrives as a row-strided view of the padded transport buffer, read in place.
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        # Each sorted row's weighted gradient, as the eager unpermute's backward hands it to the down GEMM's.
        grad_rows = torch.empty((n_sorted, hidden), device=grad_out.device, dtype=grad_out.dtype)
        unread = torch.empty(0, device=grad_out.device, dtype=torch.float32)
        if n_sorted:
            _weighted_unpermute_bwd_kernel[(n_sorted,)](
                grad_out,
                grad_rows,
                weights,
                sorted_token_idx,
                grad_rows,
                unread,
                hidden,
                grad_out.stride(0),
                0,
                BLOCK_H=_UNPERMUTE_BLOCK_H,
            )
        z = F.grouped_mm(grad_rows, down.transpose(-2, -1), offs=offs)
        # ``du`` and ``h`` leave the kernel times the scale, so both weight gradients come out of their GEMMs scaled:
        # for a power of two, the bits of the unscaled gradient divided afterwards.
        scale = ctx.weight_grad_scale
        du = torch.empty_like(u)
        h = torch.empty_like(u)
        grad_weights = torch.empty(n_sorted, device=u.device, dtype=torch.float32)
        if n_sorted:
            _routed_bwd_kernel[(n_sorted,)](u, z, weights, du, h, grad_weights, width, scale, BLOCK=_BLOCK_M)
        del z, u
        grad_down = F.grouped_mm(h.transpose(-2, -1), grad_rows, offs=offs) if needs_down else None
        del h, grad_rows
        grad_up = F.grouped_mm(sorted_rows.transpose(-2, -1), du, offs=offs) if needs_up else None
        del sorted_rows
        grad_tokens = None
        if needs_tokens:
            # The rows' gradient takes the scale back out in the reduce that sums each row's slots.
            unscale = None if scale == 1.0 else torch.full((n_sorted,), 1.0 / scale, device=du.device, dtype=du.dtype)
            grad_tokens = gather_reduce_rows_wire(
                F.grouped_mm(du, up.transpose(-2, -1), offs=offs), inv_map, unscale, ctx.wire_width
            )
        return (
            grad_tokens,
            grad_weights.to(weights.dtype) if needs_weights else None,
            grad_up,
            grad_down,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class LeanDenseFFN(torch.autograd.Function):
    """``relu(x @ W_upᵀ)² @ W_downᵀ`` for ``nn.Linear`` weights without a bias: ``up`` [M, H], ``down`` [H, M]."""

    @staticmethod
    def forward(ctx, x, up, down, skip_output):
        u = F.linear(x, up)
        ctx.u = u
        ctx.save_for_backward(x, up, down)
        if skip_output:
            return x.new_empty((*x.shape[:-1], down.shape[0]))
        return F.linear(_relu_squared(u), down)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        x, up, down = ctx.saved_tensors
        u, ctx.u = ctx.u, None
        needs_x, needs_up, needs_down = ctx.needs_input_grad[:3]
        grad_rows = grad_out.reshape(-1, grad_out.shape[-1])
        u = u.reshape(-1, u.shape[-1])
        grad_down = grad_rows.t().mm(_relu_squared(u)) if needs_down else None
        du = _relu_squared_grad(grad_rows.mm(down), u)
        del u
        grad_up = du.t().mm(x.reshape(-1, x.shape[-1])) if needs_up else None
        grad_x = du.mm(up).view(x.shape) if needs_x else None
        return grad_x, grad_up, grad_down, None


def lean_routed_ffn(
    tokens,
    weights,
    up,
    down,
    sorted_token_idx,
    inv_map,
    offs,
    *,
    skip_output: bool = False,
    weight_grad_scale: float = 1.0,
    wire_width: int = 0,
):
    """``weight_grad_scale``, a power of two, multiplies the gradients of ``up`` and ``down`` and no other: with
    ``1 / d`` they are the unscaled gradients divided by ``d``, bit for bit short of bf16's underflow. With
    ``wire_width`` above the hidden width the output and the rows' gradient are zero-padded rows that wide
    (:func:`gather_reduce_rows_wire`)."""
    return LeanRoutedFFN.apply(
        tokens, weights, up, down, sorted_token_idx, inv_map, offs, skip_output, weight_grad_scale, wire_width
    )


def lean_dense_ffn(x, up, down, *, skip_output: bool = False):
    return LeanDenseFFN.apply(x, up, down, skip_output)


def warm_gather_reduce_wire(hidden: int, wire_width: int, top_k: int, device: torch.device, dtype: torch.dtype) -> None:
    """Compile and load :func:`gather_reduce_rows_wire`'s kernel at the model's widths, weighted, as both of the
    routed node's calls launch it. Zeros, drawn from no generator."""
    if wire_width <= hidden:
        return
    src = torch.zeros((2, hidden), device=device, dtype=dtype)
    inv_map = torch.full((1, top_k), 2, dtype=torch.long, device=device)
    inv_map[0, 0] = 0
    gather_reduce_rows_wire(src, inv_map, torch.zeros(2, device=device, dtype=dtype), wire_width)


def warm_lean_routed_ffn(
    up: torch.Tensor, down: torch.Tensor, rows_per_expert: int, top_k: int, dtype: torch.dtype, wire_width: int = 0
) -> None:
    """One forward and backward over zero rows, ``rows_per_expert`` for each expert of ``up``, in the layout a
    dispatch hands over: every kernel the node launches compiles and loads before the first dispatch. Call with grad
    enabled; the operands are zeros, drawn from no generator."""
    experts, hidden, _ = up.shape
    device = up.device
    rows = experts * rows_per_expert
    tokens = torch.zeros((rows, hidden), device=device, dtype=dtype, requires_grad=True)
    weights = torch.zeros(rows, device=device, dtype=dtype, requires_grad=True)
    sorted_token_idx = torch.arange(rows, device=device)
    inv_map = torch.full((rows, top_k), rows, dtype=torch.long, device=device)
    inv_map[:, 0] = sorted_token_idx
    offs = torch.arange(1, experts + 1, device=device, dtype=torch.int32) * rows_per_expert
    out = lean_routed_ffn(tokens, weights, up, down, sorted_token_idx, inv_map, offs, wire_width=wire_width)
    trainable = [tensor for tensor in (tokens, weights, up, down) if tensor.requires_grad]
    torch.autograd.grad(out.sum(), trainable, allow_unused=True)
