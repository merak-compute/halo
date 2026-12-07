"""Gemma 4's multimodal head with its training loss scored by :mod:`halo.kernels.softcap_head_loss`."""

# ``Gemma4ForConditionalGeneration.forward`` projects every position to the 262k vocabulary in bf16, softcaps the plane
# with three eager ops, copies it to fp32 and runs a cross-entropy over it, ignored positions included. In a training
# forward with labels (and no ``num_items_in_batch`` / ``shift_labels`` / ``logits_to_keep`` to honour) the head is
# instead run by the fused softcap loss over the supervised positions alone; the forward returns that loss,
# ``logits=None``, and the token accuracy and mean entropy the SFT trainer would have computed off the logits. Every
# other call runs the original forward unchanged. ``HALO_FUSED_SOFTCAP_HEAD=0`` turns it off.

from __future__ import annotations

import functools

import torch
import torch.nn as nn

from halo.env import env_flag, gemma4_short_row_min_seq
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.softcap_head_loss import softcap_head_loss, warm_softcap_head_kernels
from halo.models.gradient_checkpointing import patch_layer_forward

_PATCHED_ATTR = "_halo_fused_softcap_head"
_CLASS_NAMES = ("Gemma4ForConditionalGeneration",)


def fused_softcap_head_enabled() -> bool:
    return env_flag("HALO_FUSED_SOFTCAP_HEAD", True)


def _softcap(model: nn.Module) -> float | None:
    config = model.config
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    return getattr(text, "final_logit_softcapping", None)


def _head_serves(model: nn.Module, labels, kwargs: dict) -> bool:
    head = getattr(model, "lm_head", None)
    return (
        fused_softcap_head_enabled()
        and labels is not None
        and model.training
        and torch.is_grad_enabled()
        and labels.is_cuda
        and labels.dim() == 2
        and labels.shape[1] >= gemma4_short_row_min_seq()
        and kwargs.get("num_items_in_batch") is None
        and kwargs.get("shift_labels") is None
        and kwargs.get("logits_to_keep", 0) in (0, None)
        and kwargs.get("return_dict", True) is not False
        and isinstance(head, nn.Linear)
        and type(head).forward is nn.Linear.forward
        and "forward" not in head.__dict__
        and head.bias is None
        and _softcap(model) is not None
    )


def _fused_forward(original):
    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        labels = kwargs.get("labels")
        if args or not _head_serves(self, labels, kwargs):
            return original(self, *args, **kwargs)
        # The causal shift ForCausalLMLoss makes: position i predicts label i + 1, the last predicts nothing.
        shifted = torch.full_like(labels, LABEL_IGNORE_INDEX)
        shifted[:, :-1] = labels[:, 1:]
        shifted = shifted.reshape(-1)
        rows = (shifted != LABEL_IGNORE_INDEX).nonzero().squeeze(1)
        if rows.numel() == 0:
            return original(self, *args, **kwargs)
        targets = shifted.index_select(0, rows)
        linear, cap = self.lm_head, float(_softcap(self))
        scored = {}

        def score_hidden(hidden: torch.Tensor) -> torch.Tensor:
            weight = linear.weight
            if hidden.dtype != weight.dtype or not hidden.is_cuda or hidden.dim() != 3:
                return nn.functional.linear(hidden, weight)
            loss, predicted, entropy_sum = softcap_head_loss(
                hidden.reshape(-1, hidden.shape[-1]), weight, rows, targets, cap
            )
            scored.update(loss=loss, predicted=predicted, entropy_sum=entropy_sum)
            # A one-column stand-in the original forward softcaps; the forward returns no logits.
            return hidden.new_zeros((*hidden.shape[:-1], 1))

        linear.forward = score_hidden
        try:
            outputs = original(self, **{**kwargs, "labels": None})
        finally:
            del linear.forward
        if not scored:
            # The head ran eagerly (an unexpected dtype or layout): score its logits as the original forward does.
            logits = outputs["logits"]
            text = self.config.get_text_config() if hasattr(self.config, "get_text_config") else self.config
            outputs["loss"] = self.loss_function(logits, labels, text.vocab_size)
            return outputs
        fields = {key: value for key, value in outputs.items() if key not in ("loss", "logits")}
        result = type(outputs)(loss=scored["loss"], **fields)
        tokens = rows.numel()
        with torch.no_grad():
            result.token_accuracy = (scored["predicted"] == targets).sum().float() / tokens
            result.token_entropy = scored["entropy_sum"].detach() / tokens
        return result

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def install_gemma4_fused_head() -> None:
    """Patch ``Gemma4ForConditionalGeneration.forward`` (idempotent)."""
    try:
        from transformers.models.gemma4 import modeling_gemma4  # noqa: PLC0415
    except ImportError:
        return
    for name in _CLASS_NAMES:
        cls = getattr(modeling_gemma4, name, None)
        if cls is None or getattr(cls.forward, _PATCHED_ATTR, False):
            continue
        patch_layer_forward(cls, _fused_forward(cls.forward))


def warm_gemma4_head_kernels(model: nn.Module, *, dtype: torch.dtype) -> None:
    """Compile the fused head's row kernel for a patched model, so no rank compiles it mid-step. Rank-local."""
    if not fused_softcap_head_enabled() or not torch.cuda.is_available():
        return
    if not getattr(type(model).forward, _PATCHED_ATTR, False):
        return
    from halo.kernels.gemma4_warmup import join_gemma4_kernel_warmup  # noqa: PLC0415

    if join_gemma4_kernel_warmup():
        return
    warm_softcap_head_kernels(torch.device(f"cuda:{torch.cuda.current_device()}"), dtype)
