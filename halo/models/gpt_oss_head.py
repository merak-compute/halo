"""GptOss's causal-LM head with its training loss scored by :mod:`halo.kernels.head_ce_loss`.

``GptOssForCausalLM.forward`` projects every position to the 201,088-token vocabulary in bf16, copies the plane to fp32
and runs a cross-entropy over it, ignored positions included; the SFT trainer then reads the plane again for the token
accuracy and the entropy it logs. In a training forward with labels (and no ``shift_labels`` / ``logits_to_keep`` to
honour) the head is instead run by the fused head loss over the supervised positions alone: the forward returns that
loss with the router aux term the family's own forward adds, ``logits=None``, and the token accuracy and mean entropy
the trainer would have computed off the logits. Every other call runs the original forward unchanged.
``HALO_FUSED_HEAD_LOSS=0`` turns it off."""

from __future__ import annotations

import functools

import torch
import torch.nn as nn

from halo.env import fused_head_loss_enabled
from halo.kernels.head_ce_loss import head_ce_loss, head_ce_loss_supported
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

_PATCHED_ATTR = "_halo_fused_head_loss"
_CLASS_NAMES = ("GptOssForCausalLM",)


def _head_serves(model: nn.Module, labels, kwargs: dict) -> bool:
    head = getattr(model, "lm_head", None)
    return (
        fused_head_loss_enabled()
        and labels is not None
        and model.training
        and torch.is_grad_enabled()
        and labels.is_cuda
        and labels.dim() == 2
        and labels.shape[1] > 1
        and kwargs.get("shift_labels") is None
        and kwargs.get("logits_to_keep", 0) in (0, None)
        and kwargs.get("return_dict", True) is not False
        and not kwargs.get("output_hidden_states")
        and isinstance(head, nn.Linear)
        and type(head).forward is nn.Linear.forward
        and "forward" not in head.__dict__
        and head.bias is None
        and head.weight.dtype in (torch.bfloat16, torch.float16)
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
        count = rows.numel()
        if count == 0:
            return original(self, *args, **kwargs)
        targets = shifted.index_select(0, rows)
        head = self.lm_head
        scored = {}

        def score_hidden(hidden: torch.Tensor) -> torch.Tensor:
            weight = head.weight
            flat = hidden.reshape(-1, hidden.shape[-1])
            if hidden.dim() != 3 or flat.shape[0] != shifted.shape[0] or not head_ce_loss_supported(flat, weight):
                logits = nn.functional.linear(hidden, weight)
                scored["logits"] = logits
                return logits
            loss_sum, predicted, entropy_sum = head_ce_loss(
                flat.contiguous(), weight, None if count == flat.shape[0] else rows, targets
            )
            scored.update(loss_sum=loss_sum, predicted=predicted, entropy_sum=entropy_sum)
            # A one-column stand-in for the logits the original forward returns; this forward returns none.
            return hidden.new_zeros((*hidden.shape[:-1], 1))

        head.forward = score_hidden
        try:
            outputs = original(self, **{**kwargs, "labels": None})
        finally:
            del head.forward
        num_items = kwargs.get("num_items_in_batch")
        if "loss_sum" not in scored:
            # The head ran eagerly (an unexpected dtype or layout): score its logits as the original forward does.
            loss_kwargs = {} if num_items is None else {"num_items_in_batch": num_items}
            loss = self.loss_function(scored["logits"], labels, self.vocab_size, **loss_kwargs)
        elif num_items is None:
            loss = scored["loss_sum"] / count
        else:
            if torch.is_tensor(num_items):
                num_items = num_items.to(scored["loss_sum"].device)
            loss = scored["loss_sum"] / num_items
        aux_loss = outputs.get("aux_loss")
        if torch.is_tensor(aux_loss):
            # As the family's own forward adds it to a labelled loss.
            loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)
        if "loss_sum" not in scored:
            outputs["loss"] = loss
            return outputs
        fields = {key: value for key, value in outputs.items() if key not in ("loss", "logits")}
        result = type(outputs)(loss=loss, **fields)
        with torch.no_grad():
            result.token_accuracy = (scored["predicted"] == targets).sum().float() / count
            result.token_entropy = scored["entropy_sum"].detach() / count
        return result

    setattr(forward, _PATCHED_ATTR, True)
    return forward


def install_gpt_oss_fused_head() -> None:
    """Patch ``GptOssForCausalLM.forward`` (idempotent)."""
    try:
        from transformers.models.gpt_oss import modeling_gpt_oss  # noqa: PLC0415
    except ImportError:
        return
    for name in _CLASS_NAMES:
        cls = getattr(modeling_gpt_oss, name, None)
        if cls is None or getattr(cls.forward, _PATCHED_ATTR, False):
            continue
        cls.forward = _fused_forward(cls.forward)
