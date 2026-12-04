"""RMSNorm with torch's fused forward and a row-tiled one-pass backward.

``F.rms_norm`` on CUDA runs ``aten._fused_rms_norm``, whose backward is two kernels (``layer_norm_grad_input`` and
``GammaBetaBackward``), each reading the input and the output gradient again; on an H200 they take ~0.16 ms for
8,192 rows of 2,816 and ~0.3 ms for 131,072 rows of 256 (Gemma 4's q/k norms), several times what the bytes cost. Here
the forward is that same op (the same output bits and its saved ``rstd``), and the backward is one Triton pass: each
program takes tiles of ``BLOCK_M`` whole rows, writes ``dx = rstd * (w*dy - x_hat * mean(x_hat * w*dy))`` and keeps
its share of ``dw = sum(dy * x_hat)`` in fp32, the shares summed once at the end. The gradients are the eager
expression in another fp32 order. (An earlier one-row-a-step version, ``rms_norm_backward.py``, was latency-bound and
slower than torch's.)"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from halo.env import env_flag, env_int

# Elements of one tile (BLOCK_M rows x the row width padded to a power of two), programs per SM and warps: the best of
# a sweep on an H200 (backward, us, torch -> tiled): 65,536x256 270 -> 61, 131,072x256 161 -> 99, 131,072x512
# 233 -> 150, 16,384x512 79 -> 56, 8,192x2,816 84 -> 78; but 1,024x2,816 17 -> 55 (a call's fixed cost).
_TILE_ELEMENTS = 2048
_PROGRAMS_PER_SM = 8
_NUM_WARPS = 4
# Elements from which a norm takes the tiled backward; below it torch's is the faster.
_MIN_ELEMENTS = 8 * 2**20


def rms_norm_tiled_enabled() -> bool:
    """``HALO_RMS_NORM_TILED_BACKWARD=0`` keeps torch's backward for every norm. On Gemma 4 26B-A4B ep8 it saves
    ~9-11 ms a step at 8,192 tokens a rank (8192x1 0.765-0.768 vs 0.775-0.781 s, j000250). Its changed gradient
    rounding moves the short run's trajectory; in the sandbox its 8192x1 loss means (1.40-1.45) sit in the same
    spread as torch's backward's (1.40-1.44)."""
    return env_flag("HALO_RMS_NORM_TILED_BACKWARD", True)


def rms_norm_tiled_min_elements() -> int:
    return env_int("HALO_RMS_NORM_TILED_MIN_ELEMENTS", _MIN_ELEMENTS)


@triton.jit(do_not_specialize=["n_rows", "n_cols", "n_programs"])
def _rms_norm_bwd_kernel(
    X,
    DY,
    RSTD,
    W,
    DX,
    DW_PART,
    n_rows,
    n_cols,
    n_programs,
    HAS_W: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_N)
    cmask = cols < n_cols
    if HAS_W:
        w = tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32)
        dw = tl.zeros((BLOCK_N,), dtype=tl.float32)
    n_blocks = tl.cdiv(n_rows, BLOCK_M)
    for block in range(pid, n_blocks, n_programs):
        rows = block.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        rmask = rows < n_rows
        mask = rmask[:, None] & cmask[None, :]
        offs = rows[:, None] * n_cols + cols[None, :]
        x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + rows, mask=rmask, other=0.0)
        x_hat = x * rstd[:, None]
        if HAS_W:
            wdy = dy * w[None, :]
            dw += tl.sum(dy * x_hat, axis=0)
        else:
            wdy = dy
        c = tl.sum(x_hat * wdy, axis=1) / n_cols
        dx = (wdy - x_hat * c[:, None]) * rstd[:, None]
        tl.store(DX + offs, dx.to(DX.dtype.element_ty), mask=mask)
    if HAS_W:
        tl.store(DW_PART + pid.to(tl.int64) * n_cols + cols, dw, mask=cmask)


@functools.cache
def _sm_count(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def rms_norm_tiled_backward(
    x2: torch.Tensor, dy: torch.Tensor, rstd: torch.Tensor, weight: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """``(dx, dw)`` of ``rms_norm`` over ``x2 [rows, cols]`` (contiguous) from ``dy`` and the forward's ``rstd``."""
    n_rows, n_cols = x2.shape
    dx = torch.empty_like(x2)
    block_n = triton.next_power_of_2(n_cols)
    block_m = max(1, min(_TILE_ELEMENTS // block_n, triton.next_power_of_2(max(1, n_rows))))
    n_blocks = triton.cdiv(n_rows, block_m)
    n_programs = max(1, min(n_blocks, _sm_count(x2.device.index or 0) * _PROGRAMS_PER_SM))
    has_w = weight is not None
    dw_part = torch.empty((n_programs, n_cols), device=x2.device, dtype=torch.float32) if has_w else dx
    if n_rows:
        _rms_norm_bwd_kernel[(n_programs,)](
            x2,
            dy,
            rstd,
            weight if has_w else x2,
            dx,
            dw_part,
            n_rows,
            n_cols,
            n_programs,
            HAS_W=has_w,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=_NUM_WARPS,
        )
    dw = None
    if has_w:
        dw = dw_part.sum(0).to(weight.dtype) if n_rows else torch.zeros_like(weight)
    return dx, dw


class _TiledRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor | None, eps: float):
        out, rstd = torch.ops.aten._fused_rms_norm(x, [x.shape[-1]], weight, eps)
        ctx.save_for_backward(x, rstd, weight)
        return out

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        x, rstd, weight = ctx.saved_tensors
        n_cols = x.shape[-1]
        dy = grad.reshape(-1, n_cols)
        if not dy.is_contiguous():
            dy = dy.contiguous()
        dx, dw = rms_norm_tiled_backward(x.reshape(-1, n_cols), dy, rstd.reshape(-1), weight)
        return dx.view_as(x), dw if ctx.needs_input_grad[1] else None, None


def rms_norm_tiled_supported(x: torch.Tensor, weight: torch.Tensor | None) -> bool:
    """bf16/fp16 contiguous CUDA input, a same-dtype 1-D weight or none, rows up to 8,192 wide."""
    return (
        x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and x.is_contiguous()
        and (weight is None or (weight.dtype == x.dtype and weight.is_contiguous() and weight.dim() == 1))
        and x.shape[-1] <= 8192
        and hasattr(torch.ops.aten, "_fused_rms_norm")
    )


def rms_norm_tiled(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    return _TiledRMSNorm.apply(x, weight, eps)
