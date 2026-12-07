"""Nemotron-H's gated group RMSNorm (``NemotronHRMSNormGated``) as one Triton kernel each way."""
# Upstream runs ``x * silu(gate)``, the per-group mean of squares, the scale and the weight as about ten fp32 passes
# over ``[tokens, intermediate]`` and as many again in the backward. These compute the same fp32 values per element,
# the group's sum of squares in another order, and write the result in the dtype the mixer casts it to before
# ``out_proj``, rounding as that cast does.

from __future__ import annotations

import torch
import triton
import triton.language as tl

_ROWS = 16


@triton.jit
def _gated_norm_fwd(
    X, Z, W, OUT, RSTD, M, eps,
    s_xm, s_zm, s_om,
    GROUPS: tl.constexpr, GROUP: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    g = tl.program_id(1)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = g * GROUP + tl.arange(0, GROUP)
    mask = rows[:, None] < M
    x = tl.load(X + rows[:, None] * s_xm + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    z = tl.load(Z + rows[:, None] * s_zm + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    h = x * (z * tl.sigmoid(z))
    rstd = 1.0 / tl.sqrt(tl.sum(h * h, axis=1) / GROUP + eps)
    w = tl.load(W + cols).to(tl.float32)
    out = w[None, :] * (h * rstd[:, None])
    tl.store(OUT + rows[:, None] * s_om + cols[None, :], out.to(OUT.dtype.element_ty), mask=mask)
    tl.store(RSTD + rows * GROUPS + g, rstd, mask=rows < M)


@triton.jit(do_not_specialize=["BLOCKS"])
def _gated_norm_bwd(
    X, Z, W, RSTD, DOUT, DX, DZ, DW, M, BLOCKS,
    s_xm, s_zm, s_dom, s_dxm, s_dzm,
    GROUPS: tl.constexpr, GROUP: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    """Each program walks ``BLOCKS`` row blocks of one group and writes its share of the weight's gradient."""
    pid = tl.program_id(0)
    g = tl.program_id(1)
    cols = g * GROUP + tl.arange(0, GROUP)
    w = tl.load(W + cols).to(tl.float32)
    dw = tl.zeros((GROUP,), dtype=tl.float32)
    for i in range(BLOCKS):
        rows = (pid * BLOCKS + i) * ROWS + tl.arange(0, ROWS)
        mask = rows[:, None] < M
        x = tl.load(X + rows[:, None] * s_xm + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        z = tl.load(Z + rows[:, None] * s_zm + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(DOUT + rows[:, None] * s_dom + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + rows * GROUPS + g, mask=rows < M, other=0.0)
        sig = tl.sigmoid(z)
        silu = z * sig
        h = x * silu
        n = h * rstd[:, None]
        dw += tl.sum(dout * n, axis=0)
        dn = dout * w[None, :]
        c = tl.sum(dn * n, axis=1) / GROUP
        dh = rstd[:, None] * (dn - n * c[:, None])
        dx = dh * silu
        dz = dh * x * (sig * (1.0 + z * (1.0 - sig)))
        tl.store(DX + rows[:, None] * s_dxm + cols[None, :], dx.to(DX.dtype.element_ty), mask=mask)
        tl.store(DZ + rows[:, None] * s_dzm + cols[None, :], dz.to(DZ.dtype.element_ty), mask=mask)
    tl.store(DW + pid * GROUPS * GROUP + cols, dw)


class _GatedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, weight, group, eps, out_dtype):
        shape = x.shape
        width = shape[-1]
        x2 = x.reshape(-1, width)
        z2 = gate.reshape(-1, width)
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        if z2.stride(-1) != 1:
            z2 = z2.contiguous()
        rows = x2.shape[0]
        groups = width // group
        out = torch.empty(rows, width, device=x.device, dtype=out_dtype)
        rstd = torch.empty(rows, groups, device=x.device, dtype=torch.float32)
        _gated_norm_fwd[(triton.cdiv(rows, _ROWS), groups)](
            x2, z2, weight, out, rstd, rows, eps, x2.stride(0), z2.stride(0), out.stride(0),
            GROUPS=groups, GROUP=group, ROWS=_ROWS, num_warps=8,
        )  # fmt: skip
        ctx.save_for_backward(x2, z2, weight, rstd)
        ctx.shape, ctx.group, ctx.gate_shape = shape, group, gate.shape
        return out.view(shape)

    @staticmethod
    def backward(ctx, dout):
        x2, z2, weight, rstd = ctx.saved_tensors
        rows, width = x2.shape
        group = ctx.group
        groups = width // group
        dout2 = dout.reshape(rows, width)
        if dout2.stride(-1) != 1:
            dout2 = dout2.contiguous()
        dx = torch.empty(rows, width, device=x2.device, dtype=x2.dtype)
        dz = torch.empty(rows, width, device=x2.device, dtype=z2.dtype)
        row_blocks = triton.cdiv(rows, _ROWS)
        per_program = max(1, triton.cdiv(row_blocks, 256))
        programs = triton.cdiv(row_blocks, per_program)
        dw = torch.empty(programs, width, device=x2.device, dtype=torch.float32)
        _gated_norm_bwd[(programs, groups)](
            x2, z2, weight, rstd, dout2, dx, dz, dw, rows, per_program,
            x2.stride(0), z2.stride(0), dout2.stride(0), dx.stride(0), dz.stride(0),
            GROUPS=groups, GROUP=group, ROWS=_ROWS, num_warps=8,
        )  # fmt: skip
        return dx.view(ctx.shape), dz.view(ctx.gate_shape), dw.sum(0).to(weight.dtype), None, None, None


def supports(x: torch.Tensor, gate: torch.Tensor | None, group: int) -> bool:
    return (
        gate is not None
        and x.is_cuda
        and x.shape == gate.shape
        and x.shape[-1] % group == 0
        and group >= 16
        and group & (group - 1) == 0
    )


def gated_rms_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group: int, eps: float, out_dtype: torch.dtype
) -> torch.Tensor:
    """``weight * rmsnorm_per_group(x * silu(gate))`` in fp32, written as ``out_dtype``."""
    return _GatedRMSNorm.apply(x, gate, weight, group, eps, out_dtype)
