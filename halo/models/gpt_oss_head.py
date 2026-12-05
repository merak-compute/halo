"""GptOss's output head with its training loss scored by :mod:`halo.kernels.head_ce_loss`.

``GptOssForCausalLM.forward`` projects every position to the 201,088-token vocabulary in bf16, and its loss copies the
plane to fp32 and runs a cross-entropy over it, ignored positions included; the SFT trainer then reads the plane twice
more for the token accuracy and the entropy it logs. In a training forward with labels (and no ``shift_labels`` /
``logits_to_keep`` to honour) the head is instead run by the fused loss over the supervised positions alone; the forward
returns that loss with the router aux term its own forward adds, ``logits=None``, and the token accuracy and mean
entropy the SFT trainer would have computed off the logits. Every other call runs the original forward unchanged.
``HALO_GPT_OSS_FUSED_HEAD=0`` turns it off."""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn

from halo.env import env_flag
from halo.kernels.head_ce_loss import head_ce_loss, head_ce_loss_supported, warm_head_ce_kernels
from halo.kernels.logprobs import LABEL_IGNORE_INDEX

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_fused_head"
_CLASS_NAMES = ("GptOssForCausalLM",)


def fused_head_enabled() -> bool:
    return env_flag("HALO_GPT_OSS_FUSED_HEAD", True)


def _head_serves(model: nn.Module, labels, kwargs: dict) -> bool:
    head = getattr(model, "lm_head", None)
    return (
        fused_head_enabled()
        and labels is not None
        and model.training
        and torch.is_grad_enabled()
        and labels.is_cuda
        and labels.dim() == 2
        and kwargs.get("shift_labels") is None
        and kwargs.get("logits_to_keep", 0) in (0, None)
        and kwargs.get("return_dict", True) is not False
        and isinstance(head, nn.Linear)
        and type(head).forward is nn.Linear.forward
        and "forward" not in head.__dict__
        and head.bias is None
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
        head = self.lm_head
        scored = {}

        def score_hidden(hidden: torch.Tensor) -> torch.Tensor:
            weight = head.weight
            flat = hidden.reshape(-1, hidden.shape[-1])
            if hidden.dim() != 3 or not head_ce_loss_supported(flat, weight):
                return nn.functional.linear(hidden, weight)
            loss_sum, predicted, entropy_sum = head_ce_loss(flat, weight, rows, targets)
            scored.update(loss_sum=loss_sum, predicted=predicted, entropy_sum=entropy_sum)
            # A one-column stand-in; the forward returns no logits.
            return hidden.new_zeros((*hidden.shape[:-1], 1))

        head.forward = score_hidden
        try:
            # Without labels the original forward scores nothing and adds no aux term; both are done below.
            outputs = original(self, **{**kwargs, "labels": None})
        finally:
            del head.forward
        aux_loss = outputs.get("aux_loss")
        if not scored:
            # The head ran eagerly (an unexpected dtype or layout): score its logits as the original forward does.
            logits = outputs["logits"]
            loss_kwargs = {key: value for key, value in kwargs.items() if key == "num_items_in_batch"}
            loss = self.loss_function(logits, labels, self.vocab_size, **loss_kwargs)
            if aux_loss is not None:
                loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)
            fields = {key: value for key, value in outputs.items() if key != "loss"}
            return type(outputs)(loss=loss, **fields)
        tokens = rows.numel()
        loss = scored["loss_sum"]
        # As transformers' fixed_cross_entropy: the sum over the trainer's item count where it hands one, else the
        # mean over this forward's supervised positions.
        num_items = kwargs.get("num_items_in_batch")
        if num_items is None:
            loss = loss / tokens
        else:
            if torch.is_tensor(num_items):
                num_items = num_items.to(loss.device)
            loss = loss / num_items
        if aux_loss is not None:
            loss = loss + self.router_aux_loss_coef * aux_loss.to(loss.device)
        fields = {key: value for key, value in outputs.items() if key not in ("loss", "logits")}
        result = type(outputs)(loss=loss, **fields)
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
    for name in _CLASS_NAMES:
        cls = getattr(modeling_gpt_oss, name, None)
        if cls is None or getattr(cls.forward, _PATCHED_ATTR, False):
            continue
        cls.forward = _fused_forward(cls.forward)


def warm_gpt_oss_head_kernels(model: nn.Module, *, dtype: torch.dtype) -> None:
    """Compile the fused head's row kernels for a patched model, so no rank compiles them mid-step. Rank-local."""
    if not fused_head_enabled() or not torch.cuda.is_available():
        return
    if not any(getattr(getattr(cls, "forward", None), _PATCHED_ATTR, False) for cls in type(model).__mro__):
        return
    if dtype not in (torch.bfloat16, torch.float16):
        return
    warm_head_ce_kernels(torch.device(f"cuda:{torch.cuda.current_device()}"), dtype)
