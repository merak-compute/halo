"""Mamba-2's gated group RMSNorm, ``weight · v · rsqrt(mean_group(v²) + eps)`` with ``v = y · silu(gate)``, as one
kernel a pass. The eager module walks the fp32 ``[tokens, width]`` plane eight times forward (the gate's cast, its
SiLU, the product, the square, the mean, the rsqrt product, the weight) and autograd as often again backward; here a
program holds a few tokens of one group, reads ``y`` and the gate once at the gate's own dtype and row stride, and
writes the result. The backward recomputes ``v`` from the same two reads and reduces the weight's gradient per block
of tokens, summed after the launch."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Tokens of one group a program holds.
_ROWS = 8


@triton.jit(do_not_specialize=["gate_stride"])
def _gated_norm_fwd_kernel(
    y_ptr,
    gate_ptr,
    weight_ptr,
    out_ptr,
    rstd_ptr,
    gate_stride,
    eps,
    C: tl.constexpr,
    GS: tl.constexpr,
    R: tl.constexpr,
):
    blk = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1).to(tl.int64)
    rows = blk * R + tl.arange(0, R).to(tl.int64)
    cols = grp * GS + tl.arange(0, GS).to(tl.int64)
    y = tl.load(y_ptr + rows[:, None] * C + cols[None, :])
    gate = tl.load(gate_ptr + rows[:, None] * gate_stride + cols[None, :]).to(tl.float32)
    weight = tl.load(weight_ptr + cols).to(tl.float32)
    v = y * (gate * tl.sigmoid(gate))
    rstd = tl.rsqrt(tl.sum(v * v, axis=1) / GS + eps)
    tl.store(out_ptr + rows[:, None] * C + cols[None, :], weight[None, :] * (v * rstd[:, None]))
    tl.store(rstd_ptr + rows * (C // GS) + grp, rstd)


@triton.jit(do_not_specialize=["gate_stride"])
def _gated_norm_bwd_kernel(
    dout_ptr,
    y_ptr,
    gate_ptr,
    weight_ptr,
    rstd_ptr,
    dy_ptr,
    dgate_ptr,
    dweight_ptr,
    gate_stride,
    C: tl.constexpr,
    GS: tl.constexpr,
    R: tl.constexpr,
):
    blk = tl.program_id(0).to(tl.int64)
    grp = tl.program_id(1).to(tl.int64)
    rows = blk * R + tl.arange(0, R).to(tl.int64)
    cols = grp * GS + tl.arange(0, GS).to(tl.int64)
    offs = rows[:, None] * C + cols[None, :]
    dout = tl.load(dout_ptr + offs).to(tl.float32)
    y = tl.load(y_ptr + offs)
    gate = tl.load(gate_ptr + rows[:, None] * gate_stride + cols[None, :]).to(tl.float32)
    weight = tl.load(weight_ptr + cols).to(tl.float32)
    rstd = tl.load(rstd_ptr + rows * (C // GS) + grp)
    sig = tl.sigmoid(gate)
    silu = gate * sig
    v = y * silu
    m = dout * weight[None, :]
    dot = tl.sum(m * v, axis=1) / GS
    dv = rstd[:, None] * (m - v * (rstd * rstd * dot)[:, None])
    tl.store(dy_ptr + offs, dv * silu)
    dgate = dv * y * (sig * (1.0 + gate * (1.0 - sig)))
    tl.store(dgate_ptr + offs, dgate.to(dgate_ptr.dtype.element_ty))
    tl.store(dweight_ptr + blk * C + cols, tl.sum(dout * v * rstd[:, None], axis=0))


def gated_group_norm_supported(y: torch.Tensor, gate: torch.Tensor | None, group_size: int) -> bool:
    """Whether :func:`gated_group_norm` takes this call: an fp32 CUDA ``y`` with a gate of its shape, whole power-of-two
    groups and whole blocks of tokens."""
    if gate is None or not y.is_cuda or y.dtype != torch.float32 or gate.shape != y.shape or y.dim() < 2:
        return False
    width = y.shape[-1]
    tokens = y.numel() // max(width, 1)
    return (
        group_size > 0
        and group_size & (group_size - 1) == 0
        and width % group_size == 0
        and tokens > 0
        and tokens % _ROWS == 0
        and gate.is_floating_point()
    )


class GatedGroupNorm(torch.autograd.Function):
    """``y`` fp32 ``[..., width]``, ``gate`` of the same shape in any float dtype and row stride, ``weight``
    ``[width]``. Returns fp32, as the eager module does for an fp32 input."""

    @staticmethod
    def forward(ctx, y, gate, weight, eps: float, group_size: int):
        width = y.shape[-1]
        y2 = y.reshape(-1, width).contiguous()
        gate2 = gate.reshape(-1, width)
        if gate2.stride(1) != 1:
            gate2 = gate2.contiguous()
        weight = weight.contiguous()
        tokens = y2.shape[0]
        out = torch.empty_like(y2)
        rstd = torch.empty((tokens, width // group_size), dtype=torch.float32, device=y.device)
        _gated_norm_fwd_kernel[(tokens // _ROWS, width // group_size)](
            y2, gate2, weight, out, rstd, gate2.stride(0), float(eps), C=width, GS=group_size, R=_ROWS
        )
        if any(ctx.needs_input_grad):
            ctx.save_for_backward(y, gate, weight)
            ctx.rstd = rstd
            ctx.group_size = group_size
        return out.view(y.shape)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        y, gate, weight = ctx.saved_tensors
        rstd, group_size = ctx.rstd, ctx.group_size
        ctx.rstd = None
        width = y.shape[-1]
        y2 = y.reshape(-1, width).contiguous()
        gate2 = gate.reshape(-1, width)
        if gate2.stride(1) != 1:
            gate2 = gate2.contiguous()
        tokens = y2.shape[0]
        grad_out = grad_out.reshape(-1, width).contiguous()
        grad_y = torch.empty_like(y2)
        grad_gate = torch.empty((tokens, width), dtype=gate.dtype, device=y.device)
        weight_parts = torch.empty((tokens // _ROWS, width), dtype=torch.float32, device=y.device)
        _gated_norm_bwd_kernel[(tokens // _ROWS, width // group_size)](
            grad_out, y2, gate2, weight, rstd, grad_y, grad_gate, weight_parts, gate2.stride(0),
            C=width, GS=group_size, R=_ROWS,
        )  # fmt: skip
        grad_weight = weight_parts.sum(0).to(weight.dtype)
        return grad_y.view(y.shape), grad_gate.view(gate.shape), grad_weight, None, None


def gated_group_norm(
    y: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float, group_size: int
) -> torch.Tensor:
    """See :class:`GatedGroupNorm`."""
    return GatedGroupNorm.apply(y, gate, weight, eps, group_size)
