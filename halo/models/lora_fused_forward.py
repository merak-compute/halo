"""Routes PEFT's ``lora.Linear.forward`` through :mod:`halo.kernels.lora_linear` where the layer is the plain case
that kernel computes: one active, unmerged adapter of vanilla LoRA with no dropout, over a frozen bias-free
``nn.Linear``, called with the input alone, and no forward hook on the three linears (a hook expects its module's own
call). Every other call takes PEFT's forward unchanged. Installed by the lean SFT step when it is built."""

from __future__ import annotations

import functools

import torch.nn as nn
from peft.tuners.lora.layer import Linear as PeftLoraLinear

from halo.kernels.lora_linear import can_fuse_lora_linear, lora_linear

_installed: list[bool] = []


def _plain_linear(module: object) -> bool:
    return (
        type(module) is nn.Linear
        and module.bias is None
        and not module._forward_hooks
        and not module._forward_pre_hooks
        and not module._backward_hooks
        and not module._backward_pre_hooks
    )


def _fused_operands(layer: PeftLoraLinear, x) -> tuple | None:
    if layer.disable_adapters or layer.merged or getattr(layer, "fan_in_fan_out", False):
        return None
    active = layer.active_adapters
    if len(active) != 1:
        return None
    name = active[0]
    if name not in layer.lora_A or name not in layer.lora_B or name in getattr(layer, "lora_variant", {}):
        return None
    use_dora = getattr(layer, "use_dora", None)
    if use_dora and use_dora.get(name, False):
        return None
    if type(layer.lora_dropout[name]) is not nn.Identity:
        return None
    base, lora_a, lora_b = layer.base_layer, layer.lora_A[name], layer.lora_B[name]
    if not (_plain_linear(base) and _plain_linear(lora_a) and _plain_linear(lora_b)):
        return None
    operands = (base.weight, lora_a.weight, lora_b.weight)
    if not can_fuse_lora_linear(x, *operands):
        return None
    return (*operands, layer.scaling[name])


def _fused_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, x, *args, **kwargs):
        operands = None if args or kwargs else _fused_operands(self, x)
        if operands is None:
            return upstream(self, x, *args, **kwargs)
        return lora_linear(x, *operands)

    return forward


def install_fused_lora_forward() -> None:
    """Once per process."""
    if _installed:
        return
    _installed.append(True)
    PeftLoraLinear.forward = _fused_forward(PeftLoraLinear.forward)
