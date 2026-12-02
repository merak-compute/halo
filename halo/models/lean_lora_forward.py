"""A plain LoRA ``Linear``'s training forward in four kernels: the base GEMM, the adapter's dropout and down
projection, and one GEMM that accumulates the scaled up projection into the base output (``beta = 1``), in place of
PEFT's separate up projection, scaling pass and sum. The function is PEFT's, ``W x + scaling * B A dropout(x)``; the
adapter's product is added before the output is rounded to its dtype rather than after, so values may differ by a
rounding step.

Installed on PEFT's class once and taken only by the layers a run opts in (:func:`enable_lean_lora_forward`), for the
calls it covers: one active plain adapter on an ``nn.Linear``, nothing merged or disabled, every tensor in one dtype.
Any other call runs PEFT's own forward."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft.tuners.lora.layer import Linear as LoraLinear

_OPT_IN_ATTR = "_halo_lean_lora_forward"
# Set on the last adapted projection of a checkpointed block: its base GEMM runs last (see :func:`_lean_forward`).
_BASE_LAST_ATTR = "_halo_lean_lora_base_last"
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
    if base.bias is None and getattr(self, _BASE_LAST_ATTR, False):
        # The adapter's scaled product first and the base GEMM after it, so that the base GEMM is the block's last op
        # to save a tensor for the backward (its weight, saved before it runs): a checkpoint's recompute, which stops
        # at the last saved tensor, then never runs it. The two products are each rounded and then summed, as PEFT
        # sums them: accumulating the base GEMM onto the adapter's product (``addmm_``) would keep adapter terms
        # under half a unit in the last place of the base output, which PEFT's sum loses, and trains measurably
        # differently in the first steps.
        projected = F.linear(self.lora_dropout[adapter](rows), down.weight)
        delta = torch.mm(projected * self.scaling[adapter], up.weight.t())
        result = torch.mm(rows, weight.t())
        result.add_(delta)
        return result.view(*x.shape[:-1], result.shape[-1])
    result = F.linear(rows, weight, base.bias)
    projected = F.linear(self.lora_dropout[adapter](rows), down.weight)
    result.addmm_(projected, up.weight.t(), alpha=self.scaling[adapter])
    return result.view(*x.shape[:-1], result.shape[-1])


def enable_lean_lora_forward(model: nn.Module, blocks: Iterable[nn.Module] = ()) -> int:
    """Opt every plain LoRA ``Linear`` of ``model`` in; returns how many. The class-level forward is installed on the
    first call and stays PEFT's own for every layer not opted in. ``blocks`` are the modules a run checkpoints (its
    decoder layers): the last adapted projection of each, in module order, takes its base GEMM last."""
    if LoraLinear.forward is not _lean_forward:
        LoraLinear.forward = _lean_forward
    enabled = 0
    for module in model.modules():
        if type(module) is LoraLinear:
            setattr(module, _OPT_IN_ATTR, True)
            enabled += 1
    for block in blocks:
        adapted = [module for module in block.modules() if type(module) is LoraLinear]
        if adapted:
            setattr(adapted[-1], _BASE_LAST_ATTR, True)
    return enabled
