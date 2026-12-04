"""RMSNorm with torch's own fused forward and a one-pass backward.

``F.rms_norm`` on CUDA runs ``aten._fused_rms_norm``, whose backward is two kernels: one for the input gradient and a
second (``GammaBetaBackward``) that reads the input and the output gradient again for the weight gradient. Here the
forward is that same op (the same output bits, and its saved ``rstd``), and the backward is one Triton pass over the
rows: each program walks a strided set of rows, writes ``dx = rstd * (w*dy - x_hat * mean(x_hat * w*dy))`` and keeps
its share of ``dw = sum(dy * x_hat)`` in fp32 registers; the shares are summed once at the end. The input gradient is
the same expression the eager backward evaluates, in another fp32 order."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_PROGRAMS_PER_SM = 2


@triton.jit(do_not_specialize=["n_rows", "n_programs"])
def _rms_norm_bwd_kernel(
    X, DY, RSTD, W, DX, DW_PART, n_rows, n_cols, n_programs, HAS_W: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    if HAS_W:
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        dw = tl.zeros((BLOCK,), dtype=tl.float32)
    for row in range(pid, n_rows, n_programs):
        offs = row.to(tl.int64) * n_cols + cols
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + row)
        x_hat = x * rstd
        if HAS_W:
            wdy = dy * w
            dw += dy * x_hat
        else:
            wdy = dy
        c = tl.sum(x_hat * wdy, axis=0) / n_cols
        dx = (wdy - x_hat * c) * rstd
        tl.store(DX + offs, dx.to(DX.dtype.element_ty), mask=mask)
    if HAS_W:
        tl.store(DW_PART + pid.to(tl.int64) * n_cols + cols, dw, mask=mask)


class _RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float):
        out, rstd = torch.ops.aten._fused_rms_norm(x, [x.shape[-1]], weight, eps)
        ctx.save_for_backward(x, rstd, weight)
        ctx.has_weight = weight is not None
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, rstd, weight = ctx.saved_tensors
        n_cols = x.shape[-1]
        x2 = x.reshape(-1, n_cols)
        dy = grad.reshape(-1, n_cols)
        if not dy.is_contiguous():
            dy = dy.contiguous()
        n_rows = x2.shape[0]
        dx = torch.empty_like(x2)
        n_programs = max(1, min(n_rows, torch.cuda.get_device_properties(x.device).multi_processor_count * _PROGRAMS_PER_SM))
        dw_part = (
            torch.empty((n_programs, n_cols), device=x.device, dtype=torch.float32) if ctx.has_weight else dx
        )
        block = triton.next_power_of_2(n_cols)
        if n_rows:
            _rms_norm_bwd_kernel[(n_programs,)](
                x2,
                dy,
                rstd.reshape(-1),
                weight if ctx.has_weight else x2,
                dx,
                dw_part,
                n_rows,
                n_cols,
                n_programs,
                HAS_W=ctx.has_weight,
                BLOCK=block,
                num_warps=8 if block >= 2048 else 4,
            )
        dw = None
        if ctx.has_weight and ctx.needs_input_grad[1]:
            dw = dw_part.sum(0).to(weight.dtype) if n_rows else torch.zeros_like(weight)
        return dx.view_as(x), dw, None


def fused_rms_norm_supported(x: torch.Tensor, weight: torch.Tensor | None) -> bool:
    return (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.is_contiguous()
        and (weight is None or (weight.dtype == x.dtype and weight.is_contiguous() and weight.dim() == 1))
        and x.shape[-1] <= 8192
        and hasattr(torch.ops.aten, "_fused_rms_norm")
    )


def rms_norm_one_pass_backward(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    return _RMSNorm.apply(x, weight, eps)
