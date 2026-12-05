"""gpt-oss's causal-LM head with its training loss scored by :mod:`halo.kernels.supervised_head_loss`.

``GptOssForCausalLM.forward`` projects every position to the 201,088-token vocabulary in bf16, and its loss copies the
plane to fp32 and runs a cross-entropy over every position, ignored ones included; the SFT trainer's metrics then scan
the plane again for the arg-max and the entropy. In a training forward with labels (no ``shift_labels`` or
``logits_to_keep`` to honour) the head is instead run by the fused loss over the supervised positions alone: the forward
returns ``ForCausalLMLoss``'s value (the summed cross-entropy over ``num_items_in_batch``, or its mean without it) plus
the router aux loss as upstream adds it, ``logits=None``, and the token accuracy and mean entropy the trainer would have
computed off the logits. Every other call runs the original forward unchanged. ``HALO_GPT_OSS_FUSED_HEAD=0`` turns it
off."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.supervised_head_loss import supervised_head_loss, warm_supervised_head_kernels

_PATCHED_ATTR = "_halo_fused_supervised_head"
# ``GptOssForCausalLM.forward``'s named arguments, which it does not hand on to its loss.
_FORWARD_ARGUMENTS = frozenset(
    (
        "input_ids",
        "attention_mask",
        "position_ids",
        "cache",
        "past_key_values",
        "inputs_embeds",
        "labels",
        "use_cache",
        "output_router_logits",
        "logits_to_keep",
    )
)


def gpt_oss_fused_head_enabled() -> bool:
    return env_flag("HALO_GPT_OSS_FUSED_HEAD", True)


def _head_serves(model: nn.Module, args: tuple, labels, kwargs: dict) -> bool:
    head = getattr(model, "lm_head", None)
    return (
        not args
        and gpt_oss_fused_head_enabled()
        and labels is not None
        and model.training
        and torch.is_grad_enabled()
        and labels.is_cuda
        and labels.dim() == 2
        and kwargs.get("shift_labels") is None
        and kwargs.get("logits_to_keep", 0) in (0, None)
        and kwargs.get("return_dict", True) is not False
        and kwargs.get("cache") is None
        and kwargs.get("past_key_values") is None
        and isinstance(head, nn.Linear)
        and type(head).forward is nn.Linear.forward
        and "forward" not in head.__dict__
        and head.bias is None
    )


def _fused_forward(original):
    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        labels = kwargs.get("labels")
        if not _head_serves(self, args, labels, kwargs):
            return original(self, *args, **kwargs)
        # The causal shift ForCausalLMLoss makes: position i predicts label i + 1, the last predicts nothing.
        shifted = torch.full_like(labels, LABEL_IGNORE_INDEX)
        shifted[:, :-1] = labels[:, 1:]
        shifted = shifted.reshape(-1)
        rows = (shifted != LABEL_IGNORE_INDEX).nonzero().squeeze(1)
        targets = shifted.index_select(0, rows)
        head = self.lm_head
        scored = {}

        def score_hidden(hidden: torch.Tensor) -> torch.Tensor:
            weight = head.weight
            if hidden.dtype != weight.dtype or not hidden.is_cuda or hidden.dim() != 3:
                return nn.functional.linear(hidden, weight)
            loss_sum, predicted, entropy_sum = supervised_head_loss(
                hidden.reshape(-1, hidden.shape[-1]), weight, rows, targets
            )
            scored.update(loss_sum=loss_sum, predicted=predicted, entropy_sum=entropy_sum)
            # A one-column stand-in the original forward returns as its logits; dropped below.
            return hidden.new_zeros((*hidden.shape[:-1], 1))

        head.forward = score_hidden
        try:
            outputs = original(self, **{**kwargs, "labels": None})
        finally:
            del head.forward
        if not scored:
            # The head ran eagerly (an unexpected dtype or layout): score its logits as the original forward does.
            logits = outputs["logits"]
            loss_kwargs = {key: value for key, value in kwargs.items() if key not in _FORWARD_ARGUMENTS}
            loss = self.loss_function(logits, labels, self.vocab_size, **loss_kwargs)
            aux_loss = outputs.get("aux_loss")
            if aux_loss is not None:
                loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)
            outputs["loss"] = loss
            return outputs
        # ``fixed_cross_entropy``: a sum over ``num_items_in_batch`` when the trainer passes it, else a mean.
        num_items = kwargs.get("num_items_in_batch")
        if num_items is not None:
            if torch.is_tensor(num_items):
                num_items = num_items.to(scored["loss_sum"].device)
            loss = scored["loss_sum"] / num_items
        else:
            loss = scored["loss_sum"] / rows.numel()
        aux_loss = outputs.get("aux_loss")
        if aux_loss is not None:
            loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)
        fields = {key: value for key, value in outputs.items() if key not in ("loss", "logits")}
        result = type(outputs)(loss=loss, **fields)
        tokens = max(rows.numel(), 1)
        with torch.no_grad():
            result.token_accuracy = (scored["predicted"] == targets).sum().float() / tokens
            result.token_entropy = scored["entropy_sum"].detach() / tokens
        return result

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def install_gpt_oss_fused_head() -> None:
    """Patch ``GptOssForCausalLM.forward`` (idempotent)."""
    try:
        from transformers.models.gpt_oss import modeling_gpt_oss  # noqa: PLC0415
    except ImportError:
        return
    cls = getattr(modeling_gpt_oss, "GptOssForCausalLM", None)
    if cls is None or getattr(cls.forward, _PATCHED_ATTR, False):
        return
    cls.forward = _fused_forward(cls.forward)


def warm_gpt_oss_head_kernels(model: nn.Module, *, dtype: torch.dtype) -> None:
    """Compile the fused head's row kernels for a patched model, so no rank compiles them mid-step. Rank-local."""
    if not gpt_oss_fused_head_enabled() or not torch.cuda.is_available():
        return
    if not getattr(type(model).forward, _PATCHED_ATTR, False):
        return
    warm_supervised_head_kernels(torch.device(f"cuda:{torch.cuda.current_device()}"), dtype)
