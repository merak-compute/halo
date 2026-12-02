"""PEFT ``lora.Linear`` as one autograd node: the frozen base GEMM, the adapter's low-rank path and their sum.

PEFT's eager forward computes ``base(x) + lora_B(lora_A(dropout(x))) * scaling``: the adapter output, its scaled
copy and the sum each make a full ``[tokens, out_features]`` pass, and the backward repeats them. Here the scale is
applied to the rank-``r`` intermediate and the adapter product accumulates into the base output in place
(``addmm_``), and the backward accumulates the adapter's input gradient into the base's the same way. The function is
the same; with a power-of-two ``scaling`` (``lora_alpha / r`` here) the scale moves no bit, and the in-place
accumulation rounds the sum once where the eager path rounds the adapter product and the sum separately.

Only the plain case is taken: one active adapter, no variant (DoRA), no adapter bias, a frozen ``nn.Linear`` base in
the activations' dtype. Anything else runs PEFT's own forward.
"""

from __future__ import annotations

import logging
import numbers
from types import MethodType

import torch
import torch.nn as nn

from halo.env import env_flag

logger = logging.getLogger(__name__)

_FUSED_ATTR = "_halo_fused_lora_forward"


def fused_lora_enabled() -> bool:
    """``HALO_FUSED_LORA`` (default on)."""
    return env_flag("HALO_FUSED_LORA", True)


class _FusedLoraLinear(torch.autograd.Function):
    """``y = x Wᵀ + b + s · (x_l Aᵀ) Bᵀ`` with ``x_l`` the adapter's (dropped-out) input, ``x`` itself when the dropout
    is the identity. Saves the adapter input and the rank-``r`` intermediate, as PEFT's ``lora_A``/``lora_B`` do."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, x, x_lora, weight, bias, lora_a, lora_b, scaling):
        in_features = x.shape[-1]
        x2 = x.reshape(-1, in_features)
        shared = x_lora is x
        xl2 = x2 if shared else x_lora.reshape(-1, in_features)
        xa = torch.mm(xl2, lora_a.t())
        y = torch.mm(x2, weight.t()) if bias is None else torch.addmm(bias, x2, weight.t())
        y.addmm_(xa, lora_b.t(), alpha=scaling)
        ctx.scaling = scaling
        ctx.shared = shared
        ctx.x_shape = x.shape
        ctx.xl_shape = x_lora.shape
        ctx.save_for_backward(xl2, xa, weight, lora_a, lora_b)
        return y.view(*x.shape[:-1], weight.shape[0])

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_out):
        xl2, xa, weight, lora_a, lora_b = ctx.saved_tensors
        needs_x, needs_xl, _, needs_bias, needs_a, needs_b, _ = ctx.needs_input_grad
        scaling = ctx.scaling
        g = grad_out.reshape(-1, grad_out.shape[-1])
        grad_xa = torch.mm(g, lora_b)
        grad_xa.mul_(scaling)
        grad_b = torch.mm(g.t(), xa).mul_(scaling) if needs_b else None
        grad_a = torch.mm(grad_xa.t(), xl2) if needs_a else None
        grad_bias = g.sum(0) if needs_bias else None
        grad_x = grad_xl = None
        if ctx.shared:
            if needs_x:
                grad_x = torch.mm(g, weight)
                grad_x.addmm_(grad_xa, lora_a)
                grad_x = grad_x.view(ctx.x_shape)
        else:
            if needs_x:
                grad_x = torch.mm(g, weight).view(ctx.x_shape)
            if needs_xl:
                grad_xl = torch.mm(grad_xa, lora_a).view(ctx.xl_shape)
        return grad_x, grad_xl, None, grad_bias, grad_a, grad_b, None


def _adapter_input(dropout: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """``x`` itself where the dropout cannot change it, so the fused node accumulates both input gradients in place."""
    if isinstance(dropout, nn.Identity):
        return x
    if isinstance(dropout, nn.Dropout) and (dropout.p == 0 or not dropout.training):
        return x
    return dropout(x)


def _fused_adapter(module, x: torch.Tensor, args: tuple, kwargs: dict):
    """``(adapter name, lora_A, lora_B, scaling)`` when the fused node computes this call exactly, else ``None``."""
    if args or kwargs.get("adapter_names") is not None or any(k != "adapter_names" for k in kwargs):
        return None
    if module.disable_adapters or module.merged or getattr(module, "fan_in_fan_out", False):
        return None
    active = module.active_adapters
    if len(active) != 1:
        return None
    name = active[0]
    if name not in module.lora_A or name in getattr(module, "lora_variant", {}):
        return None
    lora_a, lora_b = module.lora_A[name], module.lora_B[name]
    if type(lora_a) is not nn.Linear or type(lora_b) is not nn.Linear or lora_a.bias is not None or lora_b.bias is not None:
        return None
    base = module.base_layer
    if type(base) is not nn.Linear or base.weight.requires_grad:
        return None
    if base.bias is not None and base.bias.requires_grad:
        return None
    scaling = module.scaling[name]
    if not isinstance(scaling, numbers.Real) or isinstance(scaling, bool):
        return None
    dtype = x.dtype
    if not x.is_cuda or base.weight.dtype != dtype or lora_a.weight.dtype != dtype or lora_b.weight.dtype != dtype:
        return None
    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != dtype:
        return None
    if type(base.weight.data) is not torch.Tensor or type(lora_a.weight.data) is not torch.Tensor:
        return None
    return name, lora_a, lora_b, float(scaling)


def _fused_forward(self, x: torch.Tensor, *args, **kwargs):
    adapter = _fused_adapter(self, x, args, kwargs)
    if adapter is None:
        return type(self).forward(self, x, *args, **kwargs)
    name, lora_a, lora_b, scaling = adapter
    x_lora = _adapter_input(self.lora_dropout[name], x)
    base = self.base_layer
    return _FusedLoraLinear.apply(x, x_lora, base.weight, base.bias, lora_a.weight, lora_b.weight, scaling)


def install_fused_lora(model: nn.Module) -> int:
    """Bind the fused forward on every PEFT ``lora.Linear`` of ``model``; returns how many. Idempotent."""
    if not fused_lora_enabled():
        return 0
    try:
        from peft.tuners.lora.layer import Linear as LoraLinear
    except ImportError:
        return 0
    count = 0
    for module in model.modules():
        if type(module) is not LoraLinear:
            continue
        if not getattr(module, _FUSED_ATTR, False):
            module.forward = MethodType(_fused_forward, module)
            setattr(module, _FUSED_ATTR, True)
        count += 1
    if count:
        logger.info(f"Fused LoRA forward bound on {count} lora.Linear modules (HALO_FUSED_LORA=0 turns it off)")
    return count
