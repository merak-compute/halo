"""Gradient checkpointing within a memory budget: a training forward leaves as many checkpointed decoder layers
uncheckpointed as the device's memory holds, so short rows stop paying the recompute forward.

Checkpointing changes no value, only what is kept for the backward: an uncheckpointed layer keeps its activations
instead of recomputing them. Before each grad-enabled training forward of the backbone, the plan reads the bytes
allocated now and the batch's token count, reserves what the checkpointed run needs (each layer's checkpointed input,
one layer's recompute and backward working set, the head), and lets the first ``n`` layers run unchecked, ``n`` the
whole number of layers whose kept activations still fit under ``HALO_GC_BUDGET_FRACTION`` of the device. A layer's
activations per token are estimated from the config's widths with a margin (``HALO_GC_LAYER_BYTES_SCALE``).
``HALO_GC_BUDGET=0`` keeps every layer checkpointed.
"""

from __future__ import annotations

import logging
import math

import torch
import torch.nn as nn
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import env_flag, env_float
from halo.models.gradient_checkpointing import CHECKPOINT_SKIP_ATTR as SKIP_ATTR

logger = logging.getLogger(__name__)

_PLAN_ATTR = "_halo_gc_budget_plan"
_DEFAULT_FRACTION = 0.70
_ACTIVATION_BYTES = 2


def gc_budget_enabled() -> bool:
    return env_flag("HALO_GC_BUDGET", True)


def _config_width(config, *names, default=0) -> int:
    for name in names:
        value = getattr(config, name, None)
        if isinstance(value, int) and value > 0:
            return value
    return default


def layer_bytes_per_token(config) -> tuple[float, float]:
    """``(kept activations of one uncheckpointed layer, its checkpointed input)`` per token, in bytes."""
    hidden = _config_width(config, "hidden_size")
    heads = _config_width(config, "num_attention_heads")
    head_dim = _config_width(config, "head_dim", default=hidden // max(heads, 1))
    kv_heads = _config_width(config, "num_key_value_heads", default=heads)
    intermediate = _config_width(config, "intermediate_size", default=4 * hidden)
    q_width, kv_width = heads * head_dim, kv_heads * head_dim
    elements = 6 * hidden + 3 * q_width + 4 * kv_width + 4 * intermediate
    scale = env_float("HALO_GC_LAYER_BYTES_SCALE", 1.0)
    return elements * _ACTIVATION_BYTES * scale, hidden * _ACTIVATION_BYTES


class CheckpointBudget:
    """The per-forward plan over ``layers``, installed as a forward pre-hook on the module that runs them."""

    def __init__(self, layers: list[nn.Module], config):
        self.layers = layers
        self.kept_per_token, self.input_per_token = layer_bytes_per_token(config)
        self.hidden = _config_width(config, "hidden_size")
        self.fraction = env_float("HALO_GC_BUDGET_FRACTION", _DEFAULT_FRACTION)
        self._logged: set[tuple[int, int]] = set()

    def free_layers(self, tokens: int, device: torch.device) -> int:
        total = torch.cuda.get_device_properties(device).total_memory
        allocated = torch.cuda.memory_allocated(device)
        count = len(self.layers)
        # One layer's recompute and its backward transients, and the head's working set, beside every checkpoint input.
        working = tokens * (3 * self.kept_per_token + 8 * self.hidden * _ACTIVATION_BYTES)
        reserved = allocated + tokens * count * self.input_per_token + working
        room = self.fraction * total - reserved
        per_layer = tokens * (self.kept_per_token - self.input_per_token)
        if room <= 0 or per_layer <= 0:
            return 0
        return max(0, min(count, math.floor(room / per_layer)))

    def __call__(self, module: nn.Module, args: tuple, kwargs: dict):
        if not (module.training and torch.is_grad_enabled()):
            self._set(0)
            return None
        hidden = kwargs.get("inputs_embeds")
        ids = kwargs.get("input_ids")
        if ids is None and args and isinstance(args[0], torch.Tensor):
            ids = args[0]
        if isinstance(hidden, torch.Tensor):
            tokens, device = hidden.numel() // max(hidden.shape[-1], 1), hidden.device
        elif isinstance(ids, torch.Tensor):
            tokens, device = ids.numel(), ids.device
        else:
            self._set(0)
            return None
        if device.type != "cuda" or tokens <= 0:
            self._set(0)
            return None
        free = self.free_layers(tokens, device)
        self._set(free)
        key = (tokens, free)
        if key not in self._logged and len(self._logged) < 16:
            self._logged.add(key)
            logger.info(f"Gradient checkpointing budget: {free}/{len(self.layers)} layers unchecked at {tokens} tokens")
        return None

    def _set(self, free: int) -> None:
        for index, layer in enumerate(self.layers):
            setattr(layer, SKIP_ATTR, index < free)


def _checkpointed_layer_owner(model: nn.Module) -> tuple[nn.Module, list[nn.Module]] | None:
    """The module whose ``layers`` list holds the checkpointing decoder layers, and those layers."""
    for module in model.modules():
        layers = getattr(module, "layers", None)
        if isinstance(layers, nn.ModuleList) and len(layers) and all(
            isinstance(layer, GradientCheckpointingLayer) for layer in layers
        ):
            return module, list(layers)
    return None


def install_checkpoint_budget(model: nn.Module, config) -> bool:
    """Hook the plan on ``model``'s backbone; returns whether it was installed. Idempotent."""
    if not gc_budget_enabled() or not torch.cuda.is_available():
        return False
    found = _checkpointed_layer_owner(model)
    if found is None:
        return False
    owner, layers = found
    if getattr(owner, _PLAN_ATTR, None) is not None:
        return True
    plan = CheckpointBudget(layers, config)
    owner.register_forward_pre_hook(plan, with_kwargs=True)
    setattr(owner, _PLAN_ATTR, plan)
    logger.info(
        f"Gradient checkpointing budget on {type(owner).__name__}: {len(layers)} layers, "
        f"~{plan.kept_per_token / 1024:.0f} KiB kept per token per uncheckpointed layer, "
        f"{plan.fraction:.0%} of the device"
    )
    return True
