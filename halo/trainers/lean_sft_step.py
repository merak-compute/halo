"""The lean SFT step of a one-GPU run: the model's own decoder forward, the loss and its gradient taken at the trained
positions only, and no more recompute than the device needs. It computes what ``Trainer.training_step`` computes for
the same batch (the mean cross-entropy of the shifted labels through the family's head) and records the same metrics.

Two things differ from the stock step, neither of them in what is trained:

- the head projects only the hidden states that predict a trained token, a chunk at a time, so the ``[B, S, V]`` logits
  never exist and neither do their fp32 copies;
- the first step of a batch shape runs fully checkpointed and measures what each decoder-layer call's recompute holds;
  from the next step on, as many trailing layer calls as the device's memory budget holds keep their activations
  instead of recomputing them. A looped layer is planned per call, not per module.

Any batch or run the step does not cover takes the stock step, and so does a step that runs out of memory here."""

from __future__ import annotations

import functools
import gc
import logging
import math
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn
from peft.tuners.tuners_utils import BaseTunerLayer
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.env import (
    lean_step_budget_fraction,
    lean_step_enabled,
    lean_step_fused_head_enabled,
    lean_step_fused_lora_enabled,
    lean_step_graphs_enabled,
    lean_step_stash_enabled,
    lean_step_strict,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.dtype import has_packed_quantized_params, is_kbit_quantized
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.lora_fused_forward import install_fused_lora_forward
from halo.models.recompute_stash import CallStash
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# Heads whose forward is ``softcap(lm_head(hidden).float())`` over an output embedding already cut to the unpadded
# vocabulary, the softcap a module holding its cap as ``softcap``.
_FP32_SOFTCAP_HEADS = frozenset(
    {
        "Inkling2ForCausalLM",
        "Inkling2ForConditionalGeneration",
        "Inkling2LoopForCausalLM",
        "Inkling2LoopForConditionalGeneration",
    }
)
_BATCH_KEYS = frozenset({"input_ids", "labels", "attention_mask"})
# Head outputs of one chunk in the head's dtype; the chunk's working set is about twice this.
_HEAD_CHUNK_BYTES = 1 << 30
# Leading rows of the first chunk the fused head kernel is checked on.
_FUSED_CHECK_ROWS = 64
# Left free beside a planned step's kept activations for the backward's transients.
_HEADROOM_BYTES = 3 << 30
_MAX_PLANS = 64
_MAX_CAPTURES = 6
# How far a captured step may sit from an eager pass over the same batch: the two run the same kernels on the same
# inputs, so only a kernel's own run-to-run noise separates them.
_MIN_GRADIENT_COSINE = 0.999
_MAX_GRADIENT_NORM_RATIO = 1.02
_MAX_LOSS_DEVIATION = 1e-4


@dataclass(frozen=True)
class _Targets:
    """The trained positions of a batch: the flat ``[B * S]`` rows of the hidden state that predict a trained token,
    and the token each predicts."""

    positions: torch.Tensor
    tokens: torch.Tensor
    count: int


@dataclass(frozen=True)
class _Plan:
    """What a batch shape runs with from its second step on: of its ``calls`` decoder-layer calls, those from
    ``free_from`` on keep their activations; with ``graphs`` (every call kept, and room beside them for the check) the
    step is captured as CUDA graphs and replayed."""

    calls: int
    free_from: int
    graphs: bool = False


@dataclass
class _CapturedStep:
    key: tuple
    forward: torch.cuda.CUDAGraph
    backward: torch.cuda.CUDAGraph
    input_ids: torch.Tensor
    hidden: torch.Tensor
    grad_hidden: torch.Tensor
    params: list[nn.Parameter]
    grads: list[torch.Tensor | None]


class _CallPlan:
    """One backbone forward's decoder-layer calls, counted as they are made."""

    __slots__ = ("layer_ids", "free_from", "stash", "cursor")

    def __init__(self, layer_ids: frozenset[int], free_from: int | None, stash: bool):
        self.layer_ids = layer_ids
        self.free_from = free_from
        self.stash = stash
        self.cursor = 0


_active_plan: list[_CallPlan] = []
_planned_inner_call = GradientCheckpointingLayer.__call__


def _stashing_call(layer, args, kwargs):
    """A checkpointed call whose forward leaves its recompute the outputs worth keeping
    (:mod:`halo.models.recompute_stash`): the checkpoint runs the layer under this call's own stash, both times."""
    checkpoint = layer._gradient_checkpointing_func
    stash = CallStash()

    @functools.wraps(checkpoint)
    def stashing(function: Callable, *inputs, **options):
        return checkpoint(stash.wrap(function), *inputs, **options)

    layer._gradient_checkpointing_func = stashing
    try:
        return _planned_inner_call(layer, *args, **kwargs)
    finally:
        layer._gradient_checkpointing_func = checkpoint


@functools.wraps(_planned_inner_call)
def _planned_call(self, *args, **kwargs):
    """A planned decoder layer's call runs unchecked where the active plan frees it. A checkpoint's recompute calls
    the module beneath this, so it is never counted."""
    if not _active_plan:
        return _planned_inner_call(self, *args, **kwargs)
    plan = _active_plan[-1]
    if id(self) not in plan.layer_ids or not self.gradient_checkpointing or in_backward_pass():
        return _planned_inner_call(self, *args, **kwargs)
    index = plan.cursor
    plan.cursor = index + 1
    if plan.free_from is None or index < plan.free_from:
        if plan.stash and self.training and torch.is_grad_enabled():
            return _stashing_call(self, args, kwargs)
        return _planned_inner_call(self, *args, **kwargs)
    self.gradient_checkpointing = False
    try:
        return _planned_inner_call(self, *args, **kwargs)
    finally:
        self.gradient_checkpointing = True


GradientCheckpointingLayer.__call__ = _planned_call


class _RecomputeProbe:
    """Measures, during one fully checkpointed step, what each decoder-layer call's backward recompute leaves
    allocated: the activations that call would hold through the step if it were not checkpointed. The backward runs
    the calls last to first."""

    def __init__(self, layers: list[nn.Module]):
        self.recompute: list[int] = []
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in layers}
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = self._measuring(checkpoint)

    def close(self) -> None:
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint

    def _measuring(self, checkpoint: Callable) -> Callable:
        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, function), *args, **kwargs)

        return measuring

    def _measure(self, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            return function(*args, **kwargs)
        start = torch.cuda.memory_allocated()
        output = function(*args, **kwargs)
        self.recompute.append(torch.cuda.memory_allocated() - start)
        return output


def _to_device(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    """``host`` on ``device`` through pinned memory, without waiting."""
    return host.pin_memory().to(device, non_blocking=True)


def _shifted_targets(labels: torch.Tensor, device: torch.device) -> _Targets | None:
    host = labels.detach().to("cpu")
    width = host.shape[1]
    shifted = host[:, 1:]
    trained = shifted != LABEL_IGNORE_INDEX
    rows, columns = trained.nonzero(as_tuple=True)
    count = rows.numel()
    if count == 0:
        return None
    return _Targets(_to_device(rows * width + columns, device), _to_device(shifted[trained], device), count)


def _eager_chunk(raw: torch.Tensor, tokens: torch.Tensor, inv_denominator: torch.Tensor, softcap: Callable | None):
    """``(nll, entropy, correct, scaled gradient of the raw head outputs)`` through torch's own ops, the head as the
    model's forward applies it: upcast, softcap, cross-entropy."""
    with torch.enable_grad():
        leaf = raw.detach().requires_grad_(True)
        logits = leaf.float()
        if softcap is not None:
            logits = softcap(logits)
        logps = torch.log_softmax(logits, dim=-1)
        nll = -logps.gather(1, tokens.unsqueeze(1)).sum(dtype=torch.float64)
        (grad,) = torch.autograd.grad(nll.float() * inv_denominator, leaf)
    with torch.no_grad():
        correct = (logits.argmax(dim=-1) == tokens).sum()
        entropy = -(logps * logps.exp()).sum(dtype=torch.float64)
    return nll.detach(), entropy, correct, grad


def _fused_chunk(raw: torch.Tensor, tokens: torch.Tensor, inv_denominator: torch.Tensor, cap: float | None):
    """As :func:`_eager_chunk` through the one-kernel cross-entropy, which rewrites ``raw`` with the gradient."""
    from halo.kernels.head_cross_entropy import softcap_cross_entropy_  # noqa: PLC0415

    nll, entropy, correct = softcap_cross_entropy_(raw, tokens, inv_denominator, cap)
    return nll.sum(dtype=torch.float64), entropy.sum(dtype=torch.float64), correct.sum(), raw


def _frozen_head(model: nn.Module) -> tuple[torch.Tensor, nn.Module | None] | None:
    """The output embedding's weight and the head's softcap module where the head is one of
    :data:`_FP32_SOFTCAP_HEADS` over a frozen, bias-free ``nn.Linear`` that no adapter wraps; else ``None``."""
    base = base_transformers_model(model)
    if type(base).__name__ not in _FP32_SOFTCAP_HEADS:
        return None
    head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None
    if type(head) is not nn.Linear or head.bias is not None or head.weight.requires_grad:
        return None
    if type(head.weight) is not nn.Parameter or not head.weight.is_cuda:
        return None
    if any(isinstance(module, BaseTunerLayer) and module.get_base_layer() is head for module in base.modules()):
        return None
    softcap = getattr(base, "logit_softcap", None)
    if softcap is not None and not isinstance(getattr(softcap, "softcap", None), int | float):
        return None
    return head.weight, softcap


def _static_refusal(trainer) -> str | None:
    if not lean_step_enabled():
        return "HALO_LEAN_STEP is off"
    if not torch.cuda.is_available() or get_global_world_size() != 1:
        return "it runs on one CUDA process only"
    config, args = trainer.parallelism_config, trainer.args
    if config.is_pp_mode or config.is_cp_mode or config.is_tp_mode or config.is_expert_tp_mode:
        return "a parallel axis is on"
    if getattr(trainer, "_pp_runner", None) is not None or getattr(trainer, "_fsdp_wrapped", False):
        return "the model is wrapped for a parallel mode"
    if getattr(trainer, "_qlora_grad_sync", False):
        return "the model carries a QLoRA gradient sync"
    if args.gradient_accumulation_steps != 1 or args.n_gpu > 1:
        return "gradient accumulation or several visible GPUs"
    if args.fp16 or args.torch_compile:
        return "fp16 or torch_compile is on"
    if getattr(args, "loss_type", "nll") != "nll":
        return f"loss_type is {args.loss_type!r}"
    if getattr(args, "activation_offloading", False):
        return "activation offloading is on"
    if trainer.label_smoother is not None or trainer.compute_loss_func is not None:
        return "a label smoother or a compute_loss_func owns the loss"
    if getattr(trainer, "aux_loss_enabled", False):
        return "the router aux loss is on"
    model = trainer.model
    if is_kbit_quantized(model) or has_packed_quantized_params(model):
        return "the base is quantized"
    if hidden_state_backbone(model) is None:
        return "the model exposes no backbone"
    return None


def _batch_refusal(inputs) -> str | None:
    """Why ``inputs`` is not a batch of unpadded ``[B, S]`` rows with a label per token and nothing the step does not
    hand the decoder, or ``None``."""
    if not isinstance(inputs, Mapping):
        return f"a {type(inputs).__name__} batch"
    extra = set(inputs) - _BATCH_KEYS
    if extra:
        return f"keys {sorted(extra)}"
    input_ids, labels = inputs.get("input_ids"), inputs.get("labels")
    if not isinstance(input_ids, torch.Tensor) or not isinstance(labels, torch.Tensor):
        return "no input_ids or labels"
    if input_ids.dim() != 2 or input_ids.shape[1] < 2 or labels.shape != input_ids.shape or labels.dtype != torch.long:
        return f"input_ids {tuple(input_ids.shape)} and labels {tuple(labels.shape)}"
    attention_mask = inputs.get("attention_mask")
    if attention_mask is None:
        return None
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.shape != input_ids.shape:
        return "an attention mask of another shape"
    return None if bool(attention_mask.all()) else "padding"


class LeanSFTStep:
    """One trainer's lean step. Built at the first training step, after ``train()`` enabled checkpointing."""

    _live: weakref.WeakSet = weakref.WeakSet()

    def __init__(self, trainer, head_weight: torch.Tensor, softcap: nn.Module | None):
        model = trainer.model
        self._backbone = hidden_state_backbone(model)
        self._head_weight = head_weight
        self._softcap = softcap
        self._cap = None if softcap is None else float(softcap.softcap)
        self._layers = plan_layers(model)
        self._layer_ids = frozenset(id(layer) for layer in self._layers)
        self._plans: dict[tuple, _Plan] = {}
        self._positions: dict[tuple, torch.Tensor] = {}
        self._budget_scale = 1.0
        self._out_of_memory_steps = 0
        self._disabled = False
        self._fused_head: bool | None = None
        self._refusals_logged = 0
        self._captured: _CapturedStep | None = None
        self._captures = 0
        self._graphs_enabled = lean_step_graphs_enabled()
        self._stash_enabled = lean_step_stash_enabled()
        self._last_calls = 0
        if lean_step_fused_lora_enabled():
            install_fused_lora_forward()
        LeanSFTStep._live.add(self)

    @classmethod
    def build(cls, trainer) -> LeanSFTStep | None:
        refusal = _static_refusal(trainer)
        head = None
        if refusal is None:
            head = _frozen_head(trainer.model)
            if head is None:
                refusal = "the head is not a frozen softcapped projection the step knows"
        if refusal is None:
            if is_global_main_process():
                logger.info("Lean SFT step on: head at trained positions, checkpointing sized to the device.")
            return cls(trainer, *head)
        if lean_step_strict() and lean_step_enabled():
            raise RuntimeError(f"HALO_LEAN_STEP_STRICT: the lean SFT step does not cover this run: {refusal}.")
        if is_global_main_process():
            logger.info(f"Lean SFT step off: {refusal}.")
        return None

    def training_step(self, trainer, model, inputs, num_items_in_batch) -> torch.Tensor | None:
        refusal = "the lean step is off after running out of memory" if self._disabled else _batch_refusal(inputs)
        if refusal is None and not self._checkpointing_is_uniform():
            refusal = "only some decoder layers checkpoint: another policy owns their flags"
        if refusal is not None:
            if self._refusals_logged < 3 and is_global_main_process():
                self._refusals_logged += 1
                logger.info(f"Lean SFT step: stock step for this batch ({refusal}).")
            if lean_step_strict() and not self._disabled:
                raise RuntimeError(f"HALO_LEAN_STEP_STRICT: the lean SFT step does not cover this batch ({refusal}).")
            return None
        try:
            return self._step(trainer, model, inputs, num_items_in_batch)
        except torch.OutOfMemoryError as error:
            if lean_step_strict():
                raise
            message = str(error).splitlines()[0] if str(error) else "out of memory"
        self._recover_from_out_of_memory(trainer, message)
        return None

    def _checkpointing_is_uniform(self) -> bool:
        """Every decoder layer checkpoints (the step then plans which calls keep their activations) or none does.
        The flags are read, not the training arguments: under an EP layer the toolkit enables checkpointing itself
        and clears the argument."""
        flags = [bool(layer.gradient_checkpointing) for layer in self._layers]
        return all(flags) or not any(flags)

    @staticmethod
    def _trainable_params(trainer) -> list[nn.Parameter]:
        return [param for param in trainer.model.parameters() if param.requires_grad]

    def _recover_from_out_of_memory(self, trainer, message: str) -> None:
        for param in self._trainable_params(trainer):
            param.grad = None
        self._captured = None
        self._plans.clear()
        self._budget_scale *= 0.85
        self._out_of_memory_steps += 1
        self._disabled = self._out_of_memory_steps >= 3
        gc.collect()
        torch.cuda.empty_cache()
        if is_global_main_process():
            logger.warning(
                f"The lean SFT step ran out of memory ({message}); this step reruns on the stock step and "
                + ("the lean step is off for the rest of the run." if self._disabled else "its shapes are re-planned.")
            )

    def _step(self, trainer, model, raw_inputs, num_items_in_batch) -> torch.Tensor | None:
        model.train()
        if callable(getattr(trainer.optimizer, "train", None)):
            trainer.optimizer.train()
        targets = _shifted_targets(raw_inputs["labels"], trainer.args.device)
        if targets is None:
            return None
        inputs = trainer._prepare_inputs(raw_inputs)
        trainer._warn_once_on_empty_labels(inputs)
        input_ids = inputs["input_ids"]
        if not input_ids.is_cuda:
            return None
        inv_denominator = self._inv_loss_denominator(trainer, num_items_in_batch, targets.count, input_ids.device)

        key = tuple(input_ids.shape)
        if self._captured is not None and self._captured.key != key:
            self.release()
        sums = None
        if self._captured is not None:
            sums = self._replay_step(self._captured, input_ids, targets, inv_denominator)
        plan = self._plans.get(key)
        if sums is None and plan is not None and plan.graphs and self._graphs_enabled and self._captured is None:
            sums = self._capture_step(trainer, key, input_ids, targets, inv_denominator)
        if sums is None:
            sums = self._eager_step(trainer, key, plan, input_ids, targets, inv_denominator)
        nll, entropy, correct = sums

        metrics = trainer._loss_metrics["train"]
        metrics.fraction("mean_token_accuracy", correct, targets.count)
        metrics.fraction("entropy", entropy, targets.count)
        metrics.sum("attended_tokens", input_ids.numel())
        return (nll * inv_denominator).to(torch.float32)

    def _hidden(self, trainer, input_ids: torch.Tensor, free_from: int | None) -> torch.Tensor:
        """The backbone's last hidden state, its decoder-layer calls from ``free_from`` on unchecked."""
        calls = _CallPlan(self._layer_ids, free_from, self._stash_enabled)
        _active_plan.append(calls)
        try:
            with trainer.compute_loss_context_manager():
                hidden = self._backbone(
                    input_ids=input_ids, position_ids=self._row_positions(input_ids), use_cache=False
                ).last_hidden_state
        finally:
            _active_plan.pop()
        self._last_calls = calls.cursor
        return hidden

    def _eager_step(self, trainer, key, plan: _Plan | None, input_ids, targets, inv_denominator):
        measuring = plan is None and bool(self._layers) and all(layer.gradient_checkpointing for layer in self._layers)
        probe = None
        baseline = head_peak = 0
        if measuring:
            # Another trainer's captured graphs (a previous run in this process) hold memory this shape may need.
            for other in list(LeanSFTStep._live):
                if other is not self:
                    other.release()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            probe = _RecomputeProbe(self._layers)
        try:
            hidden = self._hidden(trainer, input_ids, None if plan is None else plan.free_from)
            grad_hidden = torch.empty_like(hidden)
            sums = self._head(hidden, targets, inv_denominator, grad_hidden)
            if measuring:
                head_peak = torch.cuda.max_memory_allocated()
            hidden.backward(grad_hidden)
        finally:
            if probe is not None:
                probe.close()
        if measuring:
            self._remember_plan(key, self._resolve_plan(probe, self._last_calls, head_peak, baseline))
        return sums

    def release(self) -> None:
        """Drop the captured graphs and the memory pool they hold."""
        if self._captured is None:
            return
        self._captured = None
        gc.collect()
        torch.cuda.empty_cache()

    def _replay_step(self, captured: _CapturedStep, input_ids, targets, inv_denominator):
        if any(param.grad is not None for param in captured.params):
            return None
        captured.input_ids.copy_(input_ids)
        captured.forward.replay()
        sums = self._head(captured.hidden, targets, inv_denominator, captured.grad_hidden)
        captured.backward.replay()
        for param, grad in zip(captured.params, captured.grads, strict=True):
            param.grad = grad
        return sums

    def _capture_step(self, trainer, key, input_ids, targets, inv_denominator):
        """This step through two freshly captured CUDA graphs (the decoder forward with every call unchecked, and
        the backward from the hidden state's gradient) around the eager head, or ``None`` to run it eagerly. The
        capture is held to a checkpointed eager pass over the same batch before it is trusted."""
        params = self._trainable_params(trainer)
        if self._captures >= _MAX_CAPTURES or any(param.grad is not None for param in params):
            return None
        self._captures += 1
        captured = sums = None
        try:
            gc.collect()
            torch.cuda.empty_cache()
            captured, sums = self._capture_graphs(trainer, key, input_ids, targets, inv_denominator, params)
            failure = self._disagreement_with_eager(trainer, captured, input_ids, targets, inv_denominator, sums)
        except torch.OutOfMemoryError:
            self._graphs_enabled = False
            raise
        except Exception as error:
            if lean_step_strict():
                raise
            failure = f"the capture raised {type(error).__name__}: {str(error)[:300]}"
        if failure is None:
            self._captured = captured
            return sums
        if lean_step_strict():
            raise RuntimeError(f"HALO_LEAN_STEP_STRICT: the lean SFT step's CUDA graphs were refused: {failure}.")
        if is_global_main_process():
            logger.warning(f"Lean SFT step: CUDA graphs off for this run ({failure}); its steps run eagerly.")
        self._graphs_enabled = False
        del captured
        for param in params:
            param.grad = None
        gc.collect()
        torch.cuda.empty_cache()
        return None

    def _capture_graphs(self, trainer, key, input_ids, targets, inv_denominator, params):
        """Two graphs sharing one memory pool, replayed in capture order. The head between them stays eager: its
        trained positions change with every batch."""
        static_ids = input_ids.clone()
        forward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(forward_graph, capture_error_mode="thread_local"):
            hidden = self._hidden(trainer, static_ids, 0)
        forward_graph.replay()
        grad_hidden = torch.zeros_like(hidden)
        sums = self._head(hidden, targets, inv_denominator, grad_hidden)
        backward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(backward_graph, pool=forward_graph.pool(), capture_error_mode="thread_local"):
            hidden.backward(grad_hidden)
            grads = [param.grad for param in params]
        backward_graph.replay()
        captured = _CapturedStep(
            key=key,
            forward=forward_graph,
            backward=backward_graph,
            input_ids=static_ids,
            hidden=hidden.detach(),
            grad_hidden=grad_hidden,
            params=params,
            grads=grads,
        )
        return captured, sums

    def _disagreement_with_eager(self, trainer, captured, input_ids, targets, inv_denominator, sums) -> str | None:
        """Why the captured step is not trusted, or ``None``: its loss and gradients against an eager pass over the
        same batch, every decoder-layer call checkpointed (the pass that fits beside the graphs' pool)."""
        params = captured.params
        for param in params:
            param.grad = None
        try:
            hidden = self._hidden(trainer, input_ids, None)
            grad_hidden = torch.empty_like(hidden)
            reference_sums = self._head(hidden, targets, inv_denominator, grad_hidden)
            hidden.backward(grad_hidden)
            reference_grads = [param.grad for param in params]
        finally:
            for param, grad in zip(params, captured.grads, strict=True):
                param.grad = grad
        device = input_ids.device
        dot = torch.zeros((), device=device, dtype=torch.float64)
        captured_sq = torch.zeros((), device=device, dtype=torch.float64)
        reference_sq = torch.zeros((), device=device, dtype=torch.float64)
        unmatched = 0
        for grad, reference in zip(captured.grads, reference_grads, strict=True):
            if grad is None or reference is None:
                unmatched += (grad is None) != (reference is None)
                continue
            grad64, reference64 = grad.double().flatten(), reference.double().flatten()
            dot += torch.dot(grad64, reference64)
            captured_sq += torch.dot(grad64, grad64)
            reference_sq += torch.dot(reference64, reference64)
        dot, captured_sq, reference_sq, nll, reference_nll = torch.stack(
            [dot, captured_sq, reference_sq, sums[0], reference_sums[0]]
        ).tolist()
        if unmatched:
            return f"{unmatched} parameters take a gradient in only one of the capture and the eager pass"
        if not all(math.isfinite(value) for value in (dot, captured_sq, reference_sq, nll, reference_nll)):
            return "the capture or the eager pass gave a non-finite loss or gradient"
        if captured_sq <= 0 or reference_sq <= 0:
            return "the capture or the eager pass gave a zero gradient"
        cosine = dot / math.sqrt(captured_sq * reference_sq)
        norm_ratio = math.sqrt(captured_sq / reference_sq)
        loss_deviation = abs(nll - reference_nll) / max(abs(reference_nll), 1e-12)
        verdict = f"gradient cosine {cosine:.6f}, norm ratio {norm_ratio:.5f}, loss deviation {loss_deviation:.2e}"
        agrees = (
            cosine >= _MIN_GRADIENT_COSINE
            and 1 / _MAX_GRADIENT_NORM_RATIO <= norm_ratio <= _MAX_GRADIENT_NORM_RATIO
            and loss_deviation <= _MAX_LOSS_DEVIATION
        )
        if is_global_main_process():
            logger.info(f"Lean SFT step: CUDA graphs against an eager pass over the same batch: {verdict}.")
        return None if agrees else f"against an eager pass over the same batch: {verdict}"

    def _row_positions(self, input_ids: torch.Tensor) -> torch.Tensor:
        """The ``[1, S]`` positions the text model would build for these rows (``arange(S)``), one tensor per row
        length kept for the run: the family's patches cache what they derive from the positions on the tensor itself
        (document starts, convolution taps, log scales), each a host read or a kernel chain per fresh tensor."""
        length = input_ids.shape[1]
        key = (length, input_ids.device)
        positions = self._positions.get(key)
        if positions is None:
            if len(self._positions) >= _MAX_PLANS:
                self._positions.clear()
            positions = torch.arange(length, device=input_ids.device).unsqueeze(0)
            self._positions[key] = positions
        return positions

    @staticmethod
    def _inv_loss_denominator(trainer, num_items_in_batch, trained: int, device) -> torch.Tensor:
        if trainer.model_accepts_loss_kwargs and num_items_in_batch is not None:
            denominator = num_items_in_batch
            if not (isinstance(denominator, torch.Tensor) and denominator.device == device):
                denominator = _to_device(torch.as_tensor(denominator), device)
            denominator = denominator.reshape(()).to(torch.float32)
        else:
            steps = trainer.current_gradient_accumulation_steps
            denominator = _to_device(torch.tensor(float(trained * steps), dtype=torch.float32), device)
        return denominator.reciprocal()

    @torch.no_grad()
    def _head(self, hidden: torch.Tensor, targets: _Targets, inv_denominator: torch.Tensor, grad_hidden: torch.Tensor):
        """The summed cross-entropy of ``targets`` (with the summed entropy and the arg-max hits), and its gradient
        times ``inv_denominator`` written into ``grad_hidden``, zero at every other position."""
        width = hidden.shape[-1]
        rows_in = hidden.detach().reshape(-1, width)
        rows_out = grad_hidden.view(-1, width)
        weight = self._head_weight
        device = hidden.device
        nll = torch.zeros((), device=device, dtype=torch.float64)
        entropy = torch.zeros((), device=device, dtype=torch.float64)
        correct = torch.zeros((), device=device, dtype=torch.int64)
        rows_out.zero_()
        weight_t = weight.t()
        chunk_rows = max(2, _HEAD_CHUNK_BYTES // (weight.shape[0] * weight.element_size()))
        # Even, so every chunk's int64 targets start 16-byte aligned and the kernel keeps one compiled variant.
        chunk_rows -= chunk_rows % 2
        for start in range(0, targets.count, chunk_rows):
            positions = targets.positions[start : start + chunk_rows]
            tokens = targets.tokens[start : start + chunk_rows]
            rows = rows_in.index_select(0, positions)
            if rows.dtype != weight.dtype:
                rows = rows.to(weight.dtype)
            raw = torch.mm(rows, weight_t)
            if self._fused_head_agrees(raw, tokens, inv_denominator):
                chunk_nll, chunk_entropy, chunk_correct, grad_raw = _fused_chunk(raw, tokens, inv_denominator, self._cap)
            else:
                chunk_nll, chunk_entropy, chunk_correct, grad_raw = _eager_chunk(
                    raw, tokens, inv_denominator, self._softcap
                )
            del raw
            nll += chunk_nll
            entropy += chunk_entropy
            correct += chunk_correct
            grad_rows = torch.mm(grad_raw, weight)
            del grad_raw
            if grad_rows.dtype != rows_out.dtype:
                grad_rows = grad_rows.to(rows_out.dtype)
            rows_out.index_copy_(0, positions, grad_rows)
        return nll, entropy, correct

    def _fused_head_agrees(self, raw: torch.Tensor, tokens: torch.Tensor, inv_denominator: torch.Tensor) -> bool:
        """Whether the head runs the one-kernel cross-entropy: decided once, on the first rows the head sees, against
        the eager chain over the same rows."""
        if self._fused_head is not None:
            return self._fused_head
        verdict, detail = False, "HALO_LEAN_STEP_FUSED_HEAD is off"
        if lean_step_fused_head_enabled():
            try:
                verdict, detail = self._compare_fused_chunk(
                    raw[:_FUSED_CHECK_ROWS], tokens[:_FUSED_CHECK_ROWS], inv_denominator
                )
            except Exception as error:
                if lean_step_strict():
                    raise
                verdict, detail = False, f"{type(error).__name__}: {error}"
            if not verdict and lean_step_strict():
                raise RuntimeError(f"HALO_LEAN_STEP_STRICT: the fused head kernel was refused: {detail}.")
        self._fused_head = verdict
        if is_global_main_process():
            logger.info(f"Lean SFT step head: {'fused row kernel' if verdict else 'eager chain'} ({detail}).")
        return verdict

    def _compare_fused_chunk(self, raw, tokens, inv_denominator) -> tuple[bool, str]:
        if not raw.is_cuda or raw.dtype not in (torch.bfloat16, torch.float16):
            return False, f"{raw.dtype} logits on {raw.device.type}"
        reference_nll, reference_entropy, reference_correct, reference_grad = _eager_chunk(
            raw, tokens, inv_denominator, self._softcap
        )
        nll, entropy, correct, grad = _fused_chunk(raw.clone(), tokens, inv_denominator, self._cap)
        reference_grad, grad = reference_grad.float(), grad.float()
        nll_gap, entropy_gap, correct_gap, grad_gap, grad_scale = torch.stack(
            [
                (nll - reference_nll).abs() / reference_nll.abs().clamp(min=1e-6),
                (entropy - reference_entropy).abs() / reference_entropy.abs().clamp(min=1e-6),
                (correct - reference_correct).abs().double(),
                (grad - reference_grad).abs().max().double(),
                reference_grad.abs().max().double(),
            ]
        ).tolist()
        detail = (
            f"against the eager chain on {raw.shape[0]} rows: nll {nll_gap:.1e}, entropy {entropy_gap:.1e}, "
            f"arg-max {int(correct_gap)}, gradient {grad_gap / max(grad_scale, 1e-30):.1e} of its largest entry"
        )
        agrees = nll_gap <= 1e-4 and entropy_gap <= 1e-3 and correct_gap <= 1.0 and grad_gap <= 2e-2 * grad_scale
        return agrees, detail

    def _budget(self) -> int:
        """The allocated bytes a planned step may peak at: the budget fraction of the device, net of the memory
        outside the allocator, scaled by the measured step's allocated-to-reserved ratio."""
        peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        free, total = torch.cuda.mem_get_info()
        non_torch = max(0, (total - free) - torch.cuda.memory_reserved())
        device_share = int(total * lean_step_budget_fraction() * self._budget_scale) - non_torch
        return int(device_share * max(peak / max(reserved, peak, 1), 0.95))

    def _resolve_plan(self, probe: _RecomputeProbe, calls: int, head_peak: int, baseline: int) -> _Plan:
        """How many trailing decoder-layer calls keep their activations. The measured step kept none: its peak holds
        every call's checkpointed input, the head's transients and one recomputed set at a time. A call that keeps
        its set adds it from its forward to its backward, which the trailing calls reach first. ``baseline`` is what
        was allocated before the measured step (the weights)."""
        recompute = probe.recompute[::-1]
        if calls == 0 or len(recompute) != calls:
            return _Plan(calls=calls, free_from=calls)
        peak = torch.cuda.max_memory_allocated()
        budget = self._budget()
        held, free_from = 0, calls
        while free_from > 0:
            extra = max(recompute[free_from - 1], 0)
            if max(head_peak + held + extra, peak) + _HEADROOM_BYTES > budget:
                break
            held += extra
            free_from -= 1
        predicted = max(head_peak + held, peak)
        # A captured step holds its sets in the graphs' pool, and the check that follows a capture runs one
        # checkpointed pass (the measured step's own footprint over the weights) beside it.
        graphs = free_from == 0 and predicted + max(peak - baseline, 0) + _HEADROOM_BYTES <= budget
        if is_global_main_process():
            gib = 2**30
            logger.info(
                f"Lean SFT step plan: {calls - free_from} of {calls} decoder-layer calls keep their activations"
                f"{', replayed from CUDA graphs' if graphs and self._graphs_enabled else ''} "
                f"(predicted peak {predicted / gib:.2f} GiB against a {budget / gib:.2f} GiB budget; "
                f"all recomputed {peak / gib:.2f} GiB, head phase {head_peak / gib:.2f} GiB, one call's set "
                f"{min(recompute) / gib:.3f} to {max(recompute) / gib:.3f} GiB)."
            )
        return _Plan(calls=calls, free_from=free_from, graphs=graphs)

    def _remember_plan(self, key: tuple, plan: _Plan) -> None:
        if len(self._plans) >= _MAX_PLANS:
            self._plans.pop(next(iter(self._plans)))
        self._plans[key] = plan
