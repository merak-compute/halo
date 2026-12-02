"""Attention kept out of a checkpoint's recompute: a checkpointed decoder layer whose plan keeps its attention saves the
attention kernel's own tensors (q, k, v, output, log-sum-exp) for real in the first pass, and its recompute replays
that output instead of running the kernel again. The backward is the kernel's own, on the same tensors; every other op
of the layer is recomputed as before. At long rows the attention forward is most of a layer's recompute, for about a
fifth of the memory an uncheckpointed layer keeps.

The plan (halo/models/checkpoint_budget.py) marks a layer with :data:`KEEP_ATTENTION_ATTR`; the layer call opens
:func:`keeping_attention` around its checkpointed first pass, and the wrapped attention function queues its output on
the attention module. A recompute runs inside the backward, where the queue is popped in the same order.
"""

from __future__ import annotations

import collections
import contextlib
import functools
import logging
import threading

import torch
import torch.nn as nn

from halo.models.gradient_checkpointing import in_backward_pass

logger = logging.getLogger(__name__)

KEEP_ATTENTION_ATTR = "_halo_gc_keep_attention"
_QUEUE_ATTR = "_halo_attention_replay_queue"
_WRAPPED_ATTR = "_halo_attention_replay_wrapped"
_LAYER_ID_ATTR = "_halo_attention_replay_layer_id"

_local = threading.local()


def _keep(tensor):
    return tensor


@contextlib.contextmanager
def keeping_attention(layer: nn.Module):
    """The first pass of ``layer``'s checkpoint: its attention call keeps its tensors and queues its output."""
    previous = getattr(_local, "layer", None)
    _local.layer = layer
    try:
        yield
    finally:
        _local.layer = previous


def _replaying(function):
    @functools.wraps(function)
    def attention(module, *args, **kwargs):
        queue = getattr(module, _QUEUE_ATTR, None)
        if queue is None:
            return function(module, *args, **kwargs)
        if in_backward_pass():
            if queue:
                return queue.popleft()
            return function(module, *args, **kwargs)
        layer = getattr(_local, "layer", None)
        if layer is None or getattr(module, _LAYER_ID_ATTR, None) != id(layer) or not torch.is_grad_enabled():
            return function(module, *args, **kwargs)
        # Inner hooks win over the checkpoint's own: these tensors are kept, not dropped for the recompute.
        with torch.autograd.graph.saved_tensors_hooks(_keep, _keep):
            result = function(module, *args, **kwargs)
        queue.append(result)
        return result

    setattr(attention, _WRAPPED_ATTR, True)
    return attention


def _wrap_registry_entry(name: str) -> bool:
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except ImportError:
        return False
    try:
        function = ALL_ATTENTION_FUNCTIONS[name]
    except KeyError:
        return False
    if getattr(function, _WRAPPED_ATTR, False):
        return True
    ALL_ATTENTION_FUNCTIONS[name] = _replaying(function)
    return True


def install_attention_replay(layers: list[nn.Module], attn_implementation: str | None) -> bool:
    """Queue on each layer's ``self_attn`` and wrap the registered attention function the model calls; ``False`` (and
    nothing installed) where a layer has no ``self_attn`` or the implementation is not a registered function."""
    if not attn_implementation or attn_implementation == "eager":
        return False
    attentions = [getattr(layer, "self_attn", None) for layer in layers]
    if any(attention is None for attention in attentions):
        return False
    if not _wrap_registry_entry(attn_implementation):
        return False
    for layer, attention in zip(layers, attentions, strict=True):
        # Plain attributes: the layer itself would register as a submodule of its own attention.
        object.__setattr__(attention, _QUEUE_ATTR, collections.deque())
        object.__setattr__(attention, _LAYER_ID_ATTR, id(layer))
    logger.info(f"Attention replay installed on {len(layers)} layers ({attn_implementation})")
    return True


def clear_replay_queues(layers: list[nn.Module]) -> None:
    """Drop outputs a forward queued but no backward replayed (a forward without backward)."""
    for layer in layers:
        queue = getattr(getattr(layer, "self_attn", None), _QUEUE_ATTR, None)
        if queue:
            queue.clear()
