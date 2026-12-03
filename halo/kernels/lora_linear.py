"""A LoRA-adapted bias-free linear over a frozen base weight as one autograd node:

    out = x @ W.T + scaling * (x @ A.T) @ B.T

PEFT's ``lora.Linear.forward`` computes the same expression as five kernels (three matmuls, a multiply by the scaling
and an add over the full output) and its backward as seven. Here the low-rank term is accumulated into the base
output by the matmul itself (``addmm_`` with ``alpha=scaling``), and in the backward the scaling rides on the two
matmuls that need it and the input's low-rank gradient is accumulated into its base gradient the same way: three
kernels forward, five backward, no output-sized temporary, and one consumer of ``x`` in the graph instead of two.

The base and low-rank matmuls are the ones ``F.linear`` runs; the sum is rounded once (in the matmul's accumulator)
where the eager chain rounds the low-rank term, its scaled copy and the sum."""

from __future__ import annotations

import torch


class _LoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, lora_a, lora_b, scaling):
        rows = x.reshape(-1, x.shape[-1])
        low = rows @ lora_a.t()
        out = rows @ weight.t()
        out.addmm_(low, lora_b.t(), alpha=scaling)
        ctx.save_for_backward(x, weight, lora_a, lora_b, low)
        ctx.scaling = scaling
        return out.view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, lora_a, lora_b, low = ctx.saved_tensors
        needs_x, _, needs_a, needs_b, _ = ctx.needs_input_grad
        grad = grad_out.reshape(-1, grad_out.shape[-1])
        d_x = d_a = d_b = None
        if needs_x or needs_a:
            # ``beta=0`` ignores the first operand, which only gives the result's shape.
            grad_low = torch.addmm(low, grad, lora_b, beta=0, alpha=ctx.scaling)
            if needs_a:
                d_a = grad_low.t() @ x.reshape(-1, x.shape[-1])
            if needs_x:
                d_x = (grad @ weight).addmm_(grad_low, lora_a).view(x.shape)
        if needs_b:
            d_b = torch.addmm(lora_b, grad.t(), low, beta=0, alpha=ctx.scaling)
        return d_x, None, d_a, d_b, None


def can_fuse_lora_linear(x: torch.Tensor, weight: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dim() >= 2
        and x.numel() > 0
        and x.dtype == weight.dtype == lora_a.dtype == lora_b.dtype
        and x.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and not weight.requires_grad
        and weight.dim() == lora_a.dim() == lora_b.dim() == 2
        and x.shape[-1] == weight.shape[1] == lora_a.shape[1]
        and lora_b.shape == (weight.shape[0], lora_a.shape[0])
    )


def lora_linear(
    x: torch.Tensor, weight: torch.Tensor, lora_a: torch.Tensor, lora_b: torch.Tensor, scaling: float
) -> torch.Tensor:
    """``x @ weight.T + scaling * (x @ lora_a.T) @ lora_b.T`` for operands passing :func:`can_fuse_lora_linear`."""
    return _LoraLinear.apply(x, weight, lora_a, lora_b, float(scaling))
