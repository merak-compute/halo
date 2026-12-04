"""RMSNorm through torch's fused kernel, with its backward as one launch.

``F.rms_norm`` on CUDA is ``aten::_fused_rms_norm``, which also returns each row's reciprocal root mean square. Its
autograd backward passes over the input and the output's gradient twice, once for the input's gradient and once more
for the weight's. Here the forward is that op itself (so the output has its bits) and the backward is one Triton launch
that reads each row once: a program takes every ``n_programs``-th row, writes the row's input gradient and keeps its
share of the weight's gradient in fp32 registers, and the shares are summed at the end. Gemma 4 26B-A4B runs 331 norms
a step; at 8,192 tokens a rank on an H200 their backwards take 37 ms.

Per row, with ``x_hat = x * rstd`` and ``g = dy * w`` (``dy`` where there is no weight):

    dx = rstd * (g - x_hat * mean(x_hat * g))        dw = sum over rows of dy * x_hat

in fp32, each result rounded once."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import rms_norm_one_pass_backward

# The widest row a program holds in registers with its weight-gradient share.
_MAX_WIDTH = 8192
# Programs per multiprocessor: enough to fill the device, few enough that a share of the weight's gradient per program
# stays small beside the rows.
_PROGRAMS_PER_SM = 2
_HALF_DTYPES = (torch.bfloat16, torch.float16)


@triton.jit(
    do_not_specialize=["n_rows", "n_programs"],
    do_not_specialize_on_alignment=["x_ptr", "grad_ptr", "rstd_ptr", "weight_ptr", "dx_ptr", "dw_ptr"],
)
def _rms_norm_backward_kernel(
    x_ptr,
    grad_ptr,
    rstd_ptr,
    weight_ptr,
    dx_ptr,
    dw_ptr,
    n_rows,
    n_cols,
    n_programs,
    HAS_WEIGHT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    in_row = cols < n_cols
    if HAS_WEIGHT:
        weight = tl.load(weight_ptr + cols, mask=in_row, other=0.0).to(tl.float32)
        d_weight = tl.zeros((BLOCK,), dtype=tl.float32)
    for row in range(program, n_rows, n_programs):
        # int64, as rows * n_cols passes 2**31 on a long batch of head rows.
        offsets = row.to(tl.int64) * n_cols + cols
        rstd = tl.load(rstd_ptr + row).to(tl.float32)
        x_hat = tl.load(x_ptr + offsets, mask=in_row, other=0.0).to(tl.float32) * rstd
        upstream = tl.load(grad_ptr + offsets, mask=in_row, other=0.0).to(tl.float32)
        if HAS_WEIGHT:
            d_weight += upstream * x_hat
            upstream = upstream * weight
        projection = tl.sum(x_hat * upstream, axis=0) / n_cols
        d_x = (upstream - x_hat * projection) * rstd
        tl.store(dx_ptr + offsets, d_x.to(dx_ptr.dtype.element_ty), mask=in_row)
    if HAS_WEIGHT:
        tl.store(dw_ptr + program.to(tl.int64) * n_cols + cols, d_weight, mask=in_row)


class _RmsNormOnePassBackward(torch.autograd.Function):
    """``F.rms_norm(x, (x.shape[-1],), weight, eps)`` for a contiguous half-precision CUDA ``x`` and a 1-D weight of
    its dtype or None."""

    @staticmethod
    def forward(ctx, x, weight, eps: float):
        out, rstd = torch.ops.aten._fused_rms_norm(x, [x.shape[-1]], weight, eps)
        ctx.save_for_backward(x, rstd, weight)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, rstd, weight = ctx.saved_tensors
        width = x.shape[-1]
        rows = x.numel() // width
        has_weight = weight is not None
        d_x = torch.empty_like(x)
        d_weight = None
        if rows == 0:
            if has_weight and ctx.needs_input_grad[1]:
                d_weight = torch.zeros_like(weight)
            return d_x, d_weight, None
        n_programs = min(rows, torch.cuda.get_device_properties(x.device).multi_processor_count * _PROGRAMS_PER_SM)
        shares = torch.empty((n_programs, width), dtype=torch.float32, device=x.device) if has_weight else d_x
        block = triton.next_power_of_2(width)
        _rms_norm_backward_kernel[(n_programs,)](
            x,
            grad.contiguous(),
            rstd.reshape(-1),
            weight if has_weight else x,
            d_x,
            shares,
            rows,
            width,
            n_programs,
            HAS_WEIGHT=has_weight,
            BLOCK=block,
            num_warps=8 if block >= 2048 else 4,
        )
        if has_weight and ctx.needs_input_grad[1]:
            d_weight = shares.sum(dim=0).to(weight.dtype)
        return d_x, d_weight, None


def _is_row_weight(weight: torch.Tensor, x: torch.Tensor) -> bool:
    return (
        weight.dtype == x.dtype and weight.dim() == 1 and weight.shape[0] == x.shape[-1] and weight.is_contiguous()
    )


def one_pass_rms_norm_serves(x: torch.Tensor, weight: torch.Tensor | None) -> bool:
    """A recorded call over a contiguous half-precision CUDA tensor, its weight (if any) a contiguous vector of the
    same dtype, where torch has the fused op."""
    return (
        type(x) is torch.Tensor
        and x.is_cuda
        and x.dtype in _HALF_DTYPES
        and x.is_contiguous()
        and 0 < x.shape[-1] <= _MAX_WIDTH
        and (weight is None or _is_row_weight(weight, x))
        and torch.is_grad_enabled()
        and (x.requires_grad or (weight is not None and weight.requires_grad))
        and rms_norm_one_pass_backward()
        and hasattr(torch.ops.aten, "_fused_rms_norm")
    )


def rms_norm_one_pass(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """See :class:`_RmsNormOnePassBackward`; call where :func:`one_pass_rms_norm_serves`."""
    return _RmsNormOnePassBackward.apply(x, weight, float(eps))


def warm_rms_norm_one_pass(width: int, dtype: torch.dtype, device: torch.device) -> None:
    """Compile and load the launch for rows of ``width``, with and without a weight. Rank-local; call with grad
    enabled. Zeros, drawn from no generator."""
    if dtype not in _HALF_DTYPES or device.type != "cuda" or not 0 < width <= _MAX_WIDTH:
        return
    for with_weight in (True, False):
        x = torch.zeros((4, width), device=device, dtype=dtype, requires_grad=True)
        weight = torch.ones(width, device=device, dtype=dtype, requires_grad=True) if with_weight else None
        if one_pass_rms_norm_serves(x, weight):
            rms_norm_one_pass(x, weight, 1e-6).float().sum().backward()
