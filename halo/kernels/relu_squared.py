"""``relu(x)²`` as one kernel a pass. The eager activation walks the plane twice forward (the ReLU, the square) and
three times backward (the square's ``2·relu(x)·grad``, its product, the ReLU's mask); at the widths of an expert
bank's intermediate that is most of what the activation costs. Both directions round once, as the eager chain does:
the ReLU and the doubling are exact, so the bits are the eager ones."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_BLOCK = 4096


# ``n`` follows the dispatch, a new count every step: one binary for all of them.
@triton.jit(do_not_specialize=["n"])
def _relu_squared_fwd_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.maximum(tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32), 0.0)
    tl.store(out_ptr + offsets, (x * x).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n"])
def _relu_squared_bwd_kernel(grad_ptr, x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    # A zero where the ReLU is off, whatever the gradient holds, as the eager mask writes it.
    out = tl.where(x > 0.0, grad * (2.0 * x), 0.0)
    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)


# The same two passes without a mask, for a plane of at least one block: the last program starts ``BLOCK`` before the
# end and rewrites what its neighbour wrote with the same values. A mask on an unspecialized ``n`` has no known
# alignment, so the masked kernels load and store one element an instruction; these take whole vectors.
@triton.jit(do_not_specialize=["n"])
def _relu_squared_fwd_full_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.minimum(tl.program_id(0).to(tl.int64) * BLOCK, n - BLOCK) + tl.arange(0, BLOCK)
    x = tl.maximum(tl.load(x_ptr + offsets).to(tl.float32), 0.0)
    tl.store(out_ptr + offsets, (x * x).to(out_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["n"])
def _relu_squared_bwd_full_kernel(grad_ptr, x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.minimum(tl.program_id(0).to(tl.int64) * BLOCK, n - BLOCK) + tl.arange(0, BLOCK)
    x = tl.load(x_ptr + offsets).to(tl.float32)
    grad = tl.load(grad_ptr + offsets).to(tl.float32)
    out = tl.where(x > 0.0, grad * (2.0 * x), 0.0)
    tl.store(out_ptr + offsets, out.to(out_ptr.dtype.element_ty))


def launch_relu_squared_fwd(x: torch.Tensor, out: torch.Tensor) -> None:
    """``out = relu(x)²`` elementwise; ``x`` and ``out`` are contiguous planes of one size that do not overlap."""
    n = x.numel()
    if n >= _BLOCK:
        _relu_squared_fwd_full_kernel[(triton.cdiv(n, _BLOCK),)](x, out, n, BLOCK=_BLOCK)
    elif n:
        _relu_squared_fwd_kernel[(triton.cdiv(n, _BLOCK),)](x, out, n, BLOCK=_BLOCK)


def launch_relu_squared_bwd(grad: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> None:
    """``out = grad · 2·relu(x)`` elementwise, zero where the ReLU is off; contiguous planes, ``out`` apart."""
    n = x.numel()
    if n >= _BLOCK:
        _relu_squared_bwd_full_kernel[(triton.cdiv(n, _BLOCK),)](grad, x, out, n, BLOCK=_BLOCK)
    elif n:
        _relu_squared_bwd_kernel[(triton.cdiv(n, _BLOCK),)](grad, x, out, n, BLOCK=_BLOCK)


def relu_squared_eager(x: torch.Tensor) -> torch.Tensor:
    return torch.square(torch.nn.functional.relu(x))


_PROBE_INPUT = (-64.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 64.0)


def is_relu_squared_activation(act_fn: object) -> bool:
    """Whether ``act_fn`` computes ``relu(x)²`` bit for bit over a probe of both signs, zero and both tails:
    behavioural, as the activation registry's class is not the function."""
    if not callable(act_fn):
        return False
    try:
        probe = torch.tensor(_PROBE_INPUT, dtype=torch.float32)
        with torch.no_grad():
            out = act_fn(probe)
        return isinstance(out, torch.Tensor) and out.dtype == probe.dtype and torch.equal(out, relu_squared_eager(probe))
    except Exception:  # noqa: BLE001 — an activation that cannot be probed keeps its eager chain
        return False


class ReluSquared(torch.autograd.Function):
    """``relu(x)²`` of a CUDA tensor in its own dtype."""

    @staticmethod
    def forward(ctx, x):
        x = x.contiguous()
        out = torch.empty_like(x)
        launch_relu_squared_fwd(x, out)
        ctx.save_for_backward(x)
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        grad_x = torch.empty_like(x)
        launch_relu_squared_bwd(grad_out, x, grad_x)
        return grad_x


def relu_squared(x: torch.Tensor) -> torch.Tensor:
    """The fused kernel on CUDA, the eager chain elsewhere."""
    if x.is_cuda and x.is_floating_point():
        return ReluSquared.apply(x)
    return relu_squared_eager(x)
