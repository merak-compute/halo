"""A plain LoRA ``Linear``'s training forward in four kernels: the base GEMM, the adapter's dropout and down
projection, and one GEMM that accumulates the scaled up projection into the base output (``beta = 1``), in place of
PEFT's separate up projection, scaling pass and sum. The function is PEFT's, ``W x + scaling * B A dropout(x)``; the
adapter's product is added before the output is rounded to its dtype rather than after, so values may differ by a
rounding step.

Installed on PEFT's class once and taken only by the layers a run opts in (:func:`enable_lean_lora_forward`), for the
calls it covers: one active plain adapter on an ``nn.Linear``, nothing merged or disabled, every tensor in one dtype.
Any other call runs PEFT's own forward."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear

_OPT_IN_ATTR = "_halo_lean_lora_forward"
_stock_forward = LoraLinear.forward


def _lean_forward(self: LoraLinear, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
    if args or kwargs or not getattr(self, _OPT_IN_ATTR, False):
        return _stock_forward(self, x, *args, **kwargs)
    if self.disable_adapters or self.merged or getattr(self, "fan_in_fan_out", False):
        return _stock_forward(self, x)
    adapters = self.active_adapters
    if len(adapters) != 1:
        return _stock_forward(self, x)
    adapter = adapters[0]
    base = self.base_layer
    if type(base) is not nn.Linear or adapter not in self.lora_A or adapter in self.lora_variant:
        return _stock_forward(self, x)
    down, up, weight = self.lora_A[adapter], self.lora_B[adapter], base.weight
    dtype = weight.dtype
    if (
        down.bias is not None
        or up.bias is not None
        or not isinstance(x, torch.Tensor)
        or x.dim() < 2
        or x.dtype != dtype
        or down.weight.dtype != dtype
        or up.weight.dtype != dtype
    ):
        return _stock_forward(self, x)
    rows = x.reshape(-1, x.shape[-1])
    result = F.linear(rows, weight, base.bias)
    projected = F.linear(self.lora_dropout[adapter](rows), down.weight)
    result.addmm_(projected, up.weight.t(), alpha=self.scaling[adapter])
    return result.view(*x.shape[:-1], result.shape[-1])


def enable_lean_lora_forward(model: nn.Module) -> int:
    """Opt every plain LoRA ``Linear`` of ``model`` in; returns how many. The class-level forward is installed on the
    first call and stays PEFT's own for every layer not opted in."""
    if LoraLinear.forward is not _lean_forward:
        LoraLinear.forward = _lean_forward
    enabled = 0
    for module in model.modules():
        if type(module) is LoraLinear:
            setattr(module, _OPT_IN_ATTR, True)
            enabled += 1
    return enabled
