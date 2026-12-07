"""Linear projections that a reentrant checkpoint's recompute runs without their forward GEMM."""
# A reentrant recompute reruns a block's forward only to rebuild the autograd graph its backward walks; the block's
# output values are the roots of that backward and are never read. A projection whose output reaches the block output
# through ops that keep none of their inputs (residual adds, casts, views) therefore needs only its autograd node in
# the recompute: the input and weight it keeps, and the two gradient GEMMs it runs. :class:`OutputlessLinear` is that
# node, returning an uninitialized output; its backward runs the GEMMs ``aten::linear``'s own backward runs, on the
# same operands. Outside a recompute (an unchecked layer, the no-grad first pass) the projection runs as it always
# does.

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.models.gradient_checkpointing import active_recompute_scope


class OutputlessLinear(torch.autograd.Function):
    """``F.linear(x, weight, bias)``'s autograd node with no forward product: the output is uninitialized."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None):
        ctx.save_for_backward(x, weight)
        ctx.has_bias = bias is not None
        return x.new_empty((*x.shape[:-1], weight.shape[0]))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        x, weight = ctx.saved_tensors
        grad_2d = grad_out.reshape(-1, grad_out.shape[-1])
        if grad_2d.dtype != x.dtype:
            grad_2d = grad_2d.to(x.dtype)
        grad_x = grad_w = grad_b = None
        if ctx.needs_input_grad[0]:
            grad_x = grad_2d.mm(weight).view(x.shape)
        if ctx.needs_input_grad[1]:
            # As MmBackward computes it for ``x @ weight.t()``: ``x2ᵀ @ grad``, then the transpose's view.
            grad_w = x.reshape(-1, x.shape[-1]).t().mm(grad_2d).t()
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_b = grad_2d.sum(0)
        return grad_x, grad_w, grad_b


def in_output_free_recompute() -> bool:
    """Inside a checkpoint's recompute pass that builds a graph."""
    scope = active_recompute_scope()
    return scope is not None and scope.is_recompute and torch.is_grad_enabled()


def linear_skipping_recompute(module: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """``module(x)``; in a recompute, its autograd node alone, with the operands autocast would hand ``F.linear``."""
    if not in_output_free_recompute():
        return F.linear(x, module.weight, module.bias)
    weight, bias = module.weight, module.bias
    if torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
        if x.is_floating_point() and x.dtype != dtype:
            x = x.to(dtype)
        if weight.dtype != dtype:
            weight = weight.to(dtype)
        if bias is not None and bias.dtype != dtype:
            bias = bias.to(dtype)
    elif weight.dtype != x.dtype:
        return F.linear(x, module.weight, module.bias)
    return OutputlessLinear.apply(x, weight, bias)


def _skipping_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    return linear_skipping_recompute(self, x)


def install_output_skip(module: nn.Module | None) -> bool:
    """Route a plain ``nn.Linear``'s calls through :func:`linear_skipping_recompute`; anything else (an adapter
    wrapper, a quantized linear) is left as it is. Returns whether it was installed."""
    if module is None or type(module) is not nn.Linear:
        return False
    module.forward = _skipping_forward.__get__(module, nn.Linear)
    return True
