"""The lean SFT step of a one-GPU dense run: the model's own decoder forward, the loss and its gradient taken at the
trained positions only, and no more recompute than the device needs. It computes what ``Trainer.training_step`` computes
for the same batch (the token-mean cross-entropy of the shifted labels and its gradients) and records the same metrics.

Three things differ from the stock step, none of them in what is trained:

- the head projects only the hidden states that predict a trained token, a chunk at a time, so the ``[B, S, V]`` logits
  never exist and neither does their fp32 copy;
- the first step of a batch shape runs fully checkpointed and measures one layer's recompute set; from the next step on,
  as many trailing decoder layers as the device's memory budget holds run unchecked;
- a shape whose every layer fits unchecked, twice over, is captured as two CUDA graphs (the decoder forward, and the
  backward from the hidden state's gradient) around the eager head, and replayed, so the step is bound by the device
  and not by the host. The capture is held to an eager pass over the same batch before it is trusted.

Any batch or run the step does not cover takes the stock step, and so does a step that runs out of memory here."""

from __future__ import annotations

import functools
import gc
import logging
import math
import time
import traceback
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.utils.checkpoint
from peft.tuners.tuners_utils import BaseTunerLayer

from halo.env import (
    lean_step_blocks_enabled,
    lean_step_budget_fraction,
    lean_step_debug,
    lean_step_deferred_clip_enabled,
    lean_step_enabled,
    lean_step_fused_head_enabled,
    lean_step_graphs_enabled,
    lean_step_group_tokens,
    lean_step_keep_inputs_enabled,
    lean_step_lora_enabled,
    lean_step_strict,
)
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.row_cross_entropy import row_cross_entropy_
from halo.model_loading.dtype import has_packed_quantized_params, is_kbit_quantized
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import DENSE_BUDGET_FRACTION, plan_layers
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, resolve_head_transform
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.lean_decoder_blocks import BlockRun, install_lean_blocks, running_blocks
from halo.models.lean_lora_forward import enable_lean_lora_forward
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import get_global_world_size, is_global_main_process
from halo.trainers.parallelism.grad_clipping import (
    clip_coefficient,
    is_clipping_enabled,
    local_grad_shards,
    trainable_clip_params,
)

logger = logging.getLogger(__name__)

# What a batch may hold beside its labels: the ids and the kwargs the decoder's attention reads. Anything else (packed
# rows' position_ids, a tree plan, images) takes the stock step.
_BACKBONE_KEYS = frozenset({"input_ids", "cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k"})
_BATCH_KEYS = _BACKBONE_KEYS | {"labels", "attention_mask"}
# fp32 logits of one head chunk; the chunk's working set is about 2.5 times this.
_HEAD_CHUNK_BYTES = 1 << 30
# Leading rows of the first chunk the fused head kernel is checked on.
_FUSED_CHECK_ROWS = 64
# Left free beside a captured shape's two activation sets (the graphs' pool and the eager pass that checks them).
_GRAPH_HEADROOM_BYTES = 2 << 30
# The row length from which a kept attention set saves more recompute per byte than a kept MLP set.
_ATTENTION_FIRST_ROW_LENGTH = 8192
# The least allocated-to-reserved ratio a block plan's budget is scaled by.
_MIN_ALLOCATED_SHARE = 0.95
# Shapes whose plan is kept; a run with more distinct shapes than this re-measures the oldest.
_MAX_PLANS = 64
# A run whose shapes keep changing stops capturing after this many captures.
_MAX_CAPTURES = 6
# How far a captured step may sit from an eager pass over the same batch with dropout off: the two run the same
# kernels on the same inputs, so only a kernel's own run-to-run noise separates them.
_MIN_GRADIENT_COSINE = 0.9995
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
class _HeadSums:
    """Sums over the trained positions, on the device: the negative log-likelihood, the positions whose arg-max is the
    target and the entropy of the predicted distributions."""

    nll: torch.Tensor
    correct: torch.Tensor
    entropy: torch.Tensor


@dataclass(frozen=True)
class _Plan:
    """What a batch shape runs with from its second step on: how many trailing decoder layers go unchecked, and whether
    the whole step is replayed from CUDA graphs."""

    free_layers: int
    graphs: bool
    # Under the two-block layers: how many trailing layers keep their attention set, and their MLP set, and how many
    # of those also keep their adapter inputs, in an eager step and in a captured one.
    kept_attention: int = 0
    kept_mlp: int = 0
    kept_inputs: int = 0
    graph_kept_inputs: int = 0


@dataclass
class _CapturedStep:
    """One batch shape's forward and backward as CUDA graphs over static tensors. ``grads`` are the tensors the backward
    writes, re-attached to ``params`` after every replay since the loop clears ``.grad``."""

    key: tuple
    forward: torch.cuda.CUDAGraph
    backward: torch.cuda.CUDAGraph
    inputs: dict[str, torch.Tensor]
    hidden: torch.Tensor
    grad_hidden: torch.Tensor
    params: list[nn.Parameter]
    grads: list[torch.Tensor | None]
    # The gradients' global L2 norm, which the backward graph computes after them.
    grad_norm: torch.Tensor


def _global_grad_norm(grads: list[torch.Tensor]) -> torch.Tensor:
    """The L2 norm over ``grads`` as a device scalar, each tensor's norm accumulated in fp32."""
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, dtype=torch.float32)))


def _shifted_targets(labels: torch.Tensor, bounds: list[tuple[int, int]]) -> tuple[list[_Targets | None], int]:
    """The trained positions of each row group ``[start, stop)`` of ``bounds``, flat within the group, and their count
    over the batch. Read on the host at the start of the step, when the device is idle, so no later op waits on a
    count. Position ``t`` predicts ``labels[:, t + 1]``, as the model's own loss shifts them. ``None`` for a group that
    trains nothing."""
    host = labels.detach().to("cpu")
    width = host.shape[1]
    groups: list[_Targets | None] = []
    total = 0
    for start, stop in bounds:
        shifted = host[start:stop, 1:]
        trained = shifted != LABEL_IGNORE_INDEX
        rows, columns = trained.nonzero(as_tuple=True)
        count = rows.numel()
        total += count
        if count == 0:
            groups.append(None)
            continue
        positions = rows * width + columns
        groups.append(_Targets(positions.to(labels.device), shifted[trained].to(labels.device), count))
    return groups, total


def _eager_chunk(
    logits: torch.Tensor, tokens: torch.Tensor, inv_denominator: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(nll, entropy, correct, scaled gradient)`` of ``[rows, V]`` logits against ``[rows, 1]`` targets through
    torch's own ops: the sums over the chunk, the gradient in the logits' dtype. ``logits`` is left as it is."""
    correct = (logits.argmax(dim=-1, keepdim=True) == tokens).sum()
    logps = torch.log_softmax(logits.float(), dim=-1)
    nll = -logps.gather(1, tokens).sum(dtype=torch.float64)
    probs = logps.exp()
    entropy = -logps.mul_(probs).sum(dtype=torch.float64)
    del logps
    probs.scatter_add_(1, tokens, probs.new_full(tokens.shape, -1.0))
    probs.mul_(inv_denominator)
    return nll, entropy, correct, probs.to(logits.dtype)


def _fused_chunk(
    logits: torch.Tensor, tokens: torch.Tensor, inv_denominator: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """As :func:`_eager_chunk` through the one-kernel row cross-entropy, which rewrites ``logits`` with the gradient."""
    nll, entropy, correct = row_cross_entropy_(logits, tokens.squeeze(1), inv_denominator)
    return nll.sum(dtype=torch.float64), entropy.sum(dtype=torch.float64), correct.sum(), logits


# The fused kernel's verdict for this process: unset until a first chunk has been checked against the eager chain.
_fused_head_verdict: list[bool] = []


def _fused_head_agrees(logits: torch.Tensor, tokens: torch.Tensor, inv_denominator: torch.Tensor) -> bool:
    """Whether the fused kernel serves the head. Decided once, on the first chunk's leading rows: it must build, and
    match the eager chain's sums and gradient to bf16 rounding. A kernel that does not is left off for the run (raised
    instead under ``HALO_LEAN_STEP_STRICT``)."""
    if _fused_head_verdict:
        return _fused_head_verdict[0]
    verdict, detail = False, "HALO_LEAN_STEP_FUSED_HEAD is off"
    if lean_step_fused_head_enabled():
        try:
            sample, sample_tokens = logits[:_FUSED_CHECK_ROWS], tokens[:_FUSED_CHECK_ROWS]
            verdict, detail = _compare_fused_chunk(sample, sample_tokens, inv_denominator)
        except Exception as error:  # a build or launch failure of the kernel, whatever its type
            if lean_step_strict():
                raise
            verdict, detail = False, f"{type(error).__name__}: {error}"
        if not verdict and lean_step_strict():
            raise RuntimeError(f"HALO_LEAN_STEP_STRICT: the fused head kernel was refused: {detail}.")
    _fused_head_verdict.append(verdict)
    if lean_step_debug():
        _DEBUG_REPORTS.append(f"head: fused={verdict} ({detail})")
    if is_global_main_process():
        logger.info(f"Lean SFT step head: {'fused row kernel' if verdict else 'eager chain'} ({detail}).")
    return verdict


def _compare_fused_chunk(
    logits: torch.Tensor, tokens: torch.Tensor, inv_denominator: torch.Tensor
) -> tuple[bool, str]:
    if not logits.is_cuda or logits.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False, f"{logits.dtype} logits on {logits.device.type}"
    reference_nll, reference_entropy, reference_correct, reference_grad = _eager_chunk(logits, tokens, inv_denominator)
    nll, entropy, correct, grad = _fused_chunk(logits.clone(), tokens, inv_denominator)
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
        f"against the eager chain on {logits.shape[0]} rows: nll {nll_gap:.1e}, entropy {entropy_gap:.1e}, "
        f"arg-max {int(correct_gap)}, gradient {grad_gap / max(grad_scale, 1e-30):.1e} of its largest entry"
    )
    agrees = (
        nll_gap <= 1e-3
        and entropy_gap <= 1e-2
        and correct_gap <= max(1.0, logits.shape[0] / 16)
        and grad_gap <= 2e-2 * grad_scale
    )
    return agrees, detail


@torch.no_grad()
def masked_head_loss(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: _Targets,
    inv_denominator: torch.Tensor,
    grad_hidden: torch.Tensor,
) -> _HeadSums:
    """The cross-entropy of ``targets`` under ``hidden @ weight.T``, summed, and its gradient times ``inv_denominator``
    written into ``grad_hidden`` (zero at every other position). ``hidden`` and ``grad_hidden`` are ``[N, H]``.

    Each chunk's logits are the ones the model's head computes (one GEMM in the hidden state's dtype), read in fp32 as
    its loss reads them; their gradient goes back through the same weight in that dtype. Nothing is read on the host."""
    device = hidden.device
    nll = torch.zeros((), device=device, dtype=torch.float64)
    entropy = torch.zeros((), device=device, dtype=torch.float64)
    correct = torch.zeros((), device=device, dtype=torch.int64)
    grad_hidden.zero_()
    weight_t = weight.t()
    chunk_rows = max(1, _HEAD_CHUNK_BYTES // (weight.shape[0] * 4))
    for start in range(0, targets.count, chunk_rows):
        positions = targets.positions[start : start + chunk_rows]
        tokens = targets.tokens[start : start + chunk_rows].unsqueeze(1)
        rows = hidden.index_select(0, positions)
        if rows.dtype != weight.dtype:
            rows = rows.to(weight.dtype)
        logits = torch.mm(rows, weight_t)
        chunk = _fused_chunk if _fused_head_agrees(logits, tokens, inv_denominator) else _eager_chunk
        chunk_nll, chunk_entropy, chunk_correct, grad_logits = chunk(logits, tokens, inv_denominator)
        del logits
        nll += chunk_nll
        entropy += chunk_entropy
        correct += chunk_correct
        # softmax - onehot, scaled, goes back through the head in its own dtype.
        grad_rows = torch.mm(grad_logits, weight)
        del grad_logits
        if grad_rows.dtype != grad_hidden.dtype:
            grad_rows = grad_rows.to(grad_hidden.dtype)
        grad_hidden.index_copy_(0, positions, grad_rows)
    return _HeadSums(nll, correct, entropy)


class _RecomputeProbe:
    """Measures, during one fully checkpointed step, what a layer's backward recompute leaves allocated (the set an
    unchecked layer would hold from its forward on) and the bytes of a layer's checkpointed input. Early stop is off for
    the step, so a non-reentrant recompute runs to its layer's end and returns here."""

    def __init__(self, layers: list[nn.Module]):
        self.recompute: list[int] = []
        self.layer_input = 0
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in layers}
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = self._measuring(checkpoint)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()

    def close(self) -> None:
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)

    def _measuring(self, checkpoint: Callable) -> Callable:
        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, function), *args, **kwargs)

        return measuring

    def _measure(self, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            if args and isinstance(args[0], torch.Tensor):
                self.layer_input = args[0].untyped_storage().nbytes()
            return function(*args, **kwargs)
        start = torch.cuda.memory_allocated()
        output = function(*args, **kwargs)
        self.recompute.append(torch.cuda.memory_allocated() - start)
        return output


# Every report of this process, so the last launch's log tail carries the earlier shapes' too.
_DEBUG_REPORTS: list[str] = []


def _debug_fail(report: str) -> None:
    """``HALO_LEAN_STEP_DEBUG``: log every report so far and raise, so a failed launch's log tail carries them."""
    _DEBUG_REPORTS.append(report)
    logger.warning("LEAN-DEBUG\n" + "\n".join(_DEBUG_REPORTS)[-2400:])
    raise RuntimeError("LEAN-DEBUG: stopped on purpose (HALO_LEAN_STEP_DEBUG)")


def _debug_source(query: str, trainer) -> None:
    """``HALO_LEAN_STEP_DEBUG=src:<module>:<qualified name>[:<first line>[:<lines>]]`` (or ``sig:...``): log that slice
    of an installed object's source, or its signature, with the model's attention backend, then raise."""
    import importlib  # noqa: PLC0415 — debug only
    import inspect  # noqa: PLC0415 — debug only

    backend = getattr(getattr(base_transformers_model(trainer.model), "config", None), "_attn_implementation", None)
    answers = [f"attn={backend}"]
    for part_query in query.split(";"):
        kind, module_name, qualified, *window = part_query.split(":")
        try:
            target = importlib.import_module(module_name)
            for part in filter(None, qualified.split(".")):
                target = getattr(target, part)
            if kind == "sig":
                text = f"{qualified}{inspect.signature(target)}"
            else:
                first = int(window[0]) if window else 0
                count = int(window[1]) if len(window) > 1 else 40
                lines = inspect.getsource(target).splitlines()
                shown = "\n".join(line.rstrip()[:150] for line in lines[first : first + count])
                text = f"{qualified} ({len(lines)} lines)\n{shown}"
        except Exception as error:  # debug only: whatever the lookup raised is the answer
            text = f"{qualified}: {type(error).__name__}: {error}"
        answers.append(text)
    logger.warning("LEAN-DEBUG\n" + "\n".join(answers)[:2300])
    raise RuntimeError("LEAN-DEBUG: stopped on purpose (HALO_LEAN_STEP_DEBUG)")


def _frozen_plain_head(model: nn.Module) -> torch.Tensor | None:
    """The output embedding's weight when the head is a frozen, bias-free ``nn.Linear`` that no adapter wraps and the
    model's forward applies to the last hidden state as it is; else ``None``."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None
    if type(head) is not nn.Linear or head.bias is not None or head.weight.requires_grad:
        return None
    if type(head.weight) is not nn.Parameter or not head.weight.is_cuda:
        return None
    if any(isinstance(module, BaseTunerLayer) and module.get_base_layer() is head for module in base.modules()):
        return None
    if resolve_head_transform(model) != IDENTITY_HEAD_TRANSFORM:
        return None
    return head.weight


def _static_refusal(trainer) -> str | None:
    """Why this run takes the stock step, or ``None``. Read once, off the trainer as ``train()`` set it up."""
    if not lean_step_enabled():
        return "HALO_LEAN_STEP is off"
    if not torch.cuda.is_available() or get_global_world_size() != 1:
        return "it runs on one CUDA process only"
    config, args = trainer.parallelism_config, trainer.args
    if config.is_pp_mode or config.is_cp_mode or config.is_tp_mode or config.has_ep_group or config.is_expert_tp_mode:
        return "a parallel axis is on"
    if getattr(trainer, "_pp_runner", None) is not None or getattr(trainer, "_fsdp_wrapped", False):
        return "the model is wrapped for a parallel mode"
    if getattr(trainer, "_qlora_grad_sync", False) or trainer._ep_layers():
        return "the model carries EP layers or a QLoRA gradient sync"
    if args.gradient_accumulation_steps != 1 or args.n_gpu > 1:
        return "gradient accumulation or several visible GPUs"
    if args.fp16 or args.torch_compile or args.use_liger_kernel:
        return "fp16, torch_compile or the fused linear cross-entropy head is on"
    if getattr(args, "loss_type", "nll") != "nll":
        return f"loss_type is {args.loss_type!r}"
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


def _shape_key(backbone_inputs: Mapping) -> tuple:
    """What a plan and a capture are valid for: every tensor's shape and dtype and every other value."""
    return tuple(
        (name, (tuple(value.shape), str(value.dtype)) if isinstance(value, torch.Tensor) else value)
        for name, value in sorted(backbone_inputs.items(), key=lambda item: item[0])
    )


def _covers_batch(inputs) -> bool:
    """Whether ``inputs`` is a batch of unpadded ``[B, S]`` rows with a label per token and nothing the step does not
    hand the decoder."""
    if not isinstance(inputs, Mapping) or not set(inputs) <= _BATCH_KEYS:
        return False
    input_ids, labels = inputs.get("input_ids"), inputs.get("labels")
    if not isinstance(input_ids, torch.Tensor) or not isinstance(labels, torch.Tensor):
        return False
    if input_ids.dim() != 2 or input_ids.shape[1] < 2 or labels.shape != input_ids.shape or labels.dtype != torch.long:
        return False
    attention_mask = inputs.get("attention_mask")
    return attention_mask is None or (
        isinstance(attention_mask, torch.Tensor)
        and attention_mask.shape == input_ids.shape
        and bool(attention_mask.all())
    )


class LeanSFTStep:
    """One trainer's lean step. Built at the first training step, after ``train()`` enabled checkpointing."""

    # Every live instance, so a new trainer's first step can release the graphs an earlier one still holds.
    _live: weakref.WeakSet = weakref.WeakSet()

    def __init__(self, trainer, head_weight: torch.Tensor):
        model = trainer.model
        self._backbone = hidden_state_backbone(model)
        self._head_weight = head_weight
        self._layers = plan_layers(model)
        self._plans: dict[tuple, _Plan] = {}
        self._captured: _CapturedStep | None = None
        self._captures = 0
        self._graphs_enabled = lean_step_graphs_enabled()
        self._group_tokens = lean_step_group_tokens()
        self._one_row_varlen: dict[int, dict] = {}
        self._budget_scale = 1.0
        self._out_of_memory_steps = 0
        self._disabled = False
        self._head_phase_peak = 0
        self._plan_report = ""
        self._capture_verdict = ""
        LeanSFTStep._live.add(self)
        if lean_step_lora_enabled():
            adapted = enable_lean_lora_forward(model, self._layers)
            if adapted and is_global_main_process():
                logger.info(f"Lean SFT step: {adapted} LoRA layers accumulate their adapter in the base output's GEMM.")
        # The two-block layers, where every decoder layer is the shape they compute; else the layers' own forward
        # under the checkpointing plan.
        self._blocks = install_lean_blocks(self._layers) if lean_step_blocks_enabled() else None
        self._block_run: BlockRun | None = None
        # Layers whose adapter inputs a pass with nothing checkpointed keeps (set from a captured shape's plan).
        self._unchecked_inputs = 0
        if self._blocks is not None:
            # From the run's seed through a generator of its own, so the draw moves no other stream; advanced before
            # every decoder pass.
            generator = torch.Generator().manual_seed(int(trainer.args.seed))
            seed = torch.randint(0, 2**31 - 1, (1,), dtype=torch.int64, generator=generator)
            self._block_run = BlockRun(seed.to(head_weight.device), len(self._layers))
            if is_global_main_process():
                logger.info(
                    f"Lean SFT step: {len(self._blocks)} decoder layers run as attention and MLP blocks that keep or "
                    "recompute their own activations."
                )
        # The norm of the gradients a replayed step just wrote, for the clip that follows it.
        self._step_grad_norm: torch.Tensor | None = None
        if lean_step_deferred_clip_enabled():
            self._install_deferred_clip(trainer)
        if lean_step_debug().startswith(("src:", "sig:")):
            _debug_source(lean_step_debug(), trainer)

    def _install_deferred_clip(self, trainer) -> None:
        """Replace the accelerator's gradient clip with one that hands the coefficient to the optimizer where the
        optimizer applies it inside its own step (``AdamWBF16.defer_grad_scale``, which scales each gradient exactly as
        an in-place ``mul_`` would): the clip then reads the gradients once, for their norm, and never writes them. A
        replayed step's backward graph has computed that norm already. Any clip this does not cover (another norm, an
        optimizer without the hook, parameters the optimizer does not step) runs the accelerator's own."""
        stock_clip = trainer.accelerator.clip_grad_norm_
        step_ref, trainer_ref = weakref.ref(self), weakref.ref(trainer)

        def clip_grad_norm_(parameters, max_norm, norm_type=2):
            step, owner = step_ref(), trainer_ref()
            norm = None
            if step is not None:
                norm, step._step_grad_norm = step._step_grad_norm, None
            params = trainable_clip_params(parameters)
            if owner is None or norm_type != 2 or not is_clipping_enabled(max_norm):
                return stock_clip(params, max_norm, norm_type)
            optimizer = owner._grad_scale_deferring_optimizer(params)
            grads = local_grad_shards(params)
            if optimizer is None or not grads:
                return stock_clip(params, max_norm, norm_type)
            if norm is None:
                norm = _global_grad_norm(grads)
            optimizer.defer_grad_scale(clip_coefficient(float(max_norm), norm))
            return norm

        trainer.accelerator.clip_grad_norm_ = clip_grad_norm_

    @classmethod
    def build(cls, trainer) -> LeanSFTStep | None:
        """The trainer's lean step, or ``None`` where the run takes the stock one. Under ``HALO_LEAN_STEP_STRICT`` a
        refusal raises instead, unless the step was switched off."""
        refusal = _static_refusal(trainer)
        head_weight = None
        if refusal is None:
            try:
                head_weight = _frozen_plain_head(trainer.model)
            except (TypeError, ValueError) as error:
                refusal = f"the head path could not be verified ({error})"
            else:
                if head_weight is None:
                    refusal = "the output embedding is trained, adapted, biased or transformed"
        if refusal is None:
            if is_global_main_process():
                logger.info("Lean SFT step on: head at trained positions, checkpointing sized to the device.")
            return cls(trainer, head_weight)
        if lean_step_strict() and lean_step_enabled():
            raise RuntimeError(f"HALO_LEAN_STEP_STRICT: the lean SFT step does not cover this run: {refusal}.")
        if is_global_main_process():
            logger.info(f"Lean SFT step off: {refusal}.")
        return None

    def release(self) -> None:
        """Drop the captured graphs and hand their memory pool back to the device."""
        if self._captured is None:
            return
        self._captured = None
        gc.collect()
        torch.cuda.empty_cache()

    def training_step(self, trainer, model, inputs, num_items_in_batch) -> torch.Tensor | None:
        """The micro-batch's detached loss with its gradients in place, or ``None`` for the stock step: a batch the step
        does not cover, or one that ran out of memory here, whose partial gradients are dropped first."""
        self._step_grad_norm = None
        if self._disabled or not _covers_batch(inputs):
            if lean_step_strict() and not self._disabled:
                keys = sorted(inputs) if isinstance(inputs, Mapping) else type(inputs).__name__
                raise RuntimeError(f"HALO_LEAN_STEP_STRICT: the lean SFT step does not cover this batch ({keys}).")
            self.release()
            return None
        if not self._checkpointing_as_configured(trainer):
            # The layers do not checkpoint as the config asks: the stock step may switch it on around its own forward.
            self.release()
            return None
        try:
            return self._step(trainer, model, inputs, num_items_in_batch)
        except torch.OutOfMemoryError as error:
            if lean_step_strict():
                raise
            message = str(error).splitlines()[0] if str(error) else "out of memory"
        except Exception as error:
            if lean_step_debug() and "LEAN-DEBUG" not in str(error):
                _debug_fail(f"step raised: {traceback.format_exc()[-1200:]}")
            raise
        # Past the except block, whose traceback would keep the step's tensors alive.
        self._recover_from_out_of_memory(trainer, message)
        return None

    def _checkpointing_as_configured(self, trainer) -> bool:
        """Whether the decoder layers' own flags say what the config says, so a forward entered at the backbone
        recomputes what the stock step's forward would: every layer checkpoints under ``gradient_checkpointing`` (or a
        configured ``every_n_layers`` chose some), none without it."""
        flags = [bool(layer.gradient_checkpointing) for layer in self._layers]
        if trainer.args.gradient_checkpointing or getattr(trainer.args, "activation_checkpointing", False):
            return any(flags)
        return not any(flags)

    def _recover_from_out_of_memory(self, trainer, message: str) -> None:
        self._drop_gradients(trainer)
        self._captured = None
        self._plans.clear()
        self._budget_scale *= 0.8
        self._out_of_memory_steps += 1
        self._disabled = self._out_of_memory_steps >= 2
        gc.collect()
        torch.cuda.empty_cache()
        if is_global_main_process():
            logger.warning(
                f"The lean SFT step ran out of memory ({message}); this step reruns fully checkpointed and "
                + ("the lean step is off for the rest of the run." if self._disabled else "its shapes are re-planned.")
            )

    @staticmethod
    def _trainable_params(trainer) -> list[nn.Parameter]:
        return [param for param in trainer.model.parameters() if param.requires_grad]

    def _drop_gradients(self, trainer) -> None:
        for param in self._trainable_params(trainer):
            param.grad = None

    def _step(self, trainer, model, raw_inputs, num_items_in_batch) -> torch.Tensor | None:
        # As the stock step does, since a wrapper may report training while the layers below it still evaluate (a
        # freshly loaded base under a new PEFT wrapper), which would switch off checkpointing and dropout. The call
        # walks every module of the tree, a few milliseconds on an adapter-wrapped model, so under the two-block
        # layers, whose pass reads no module's mode below the decoder layers, it is made only when the wrapper or
        # a decoder layer is not in training mode.
        if self._blocks is None or not model.training or not all(layer.training for layer in self._layers):
            model.train()
        if callable(getattr(trainer.optimizer, "train", None)):
            trainer.optimizer.train()
        inputs = trainer._prepare_inputs(raw_inputs)
        trainer._warn_once_on_empty_labels(inputs)
        input_ids, labels = inputs["input_ids"], inputs["labels"]
        if not input_ids.is_cuda:
            return None
        backbone_inputs = {name: value for name, value in inputs.items() if name in _BACKBONE_KEYS}
        bounds = self._row_groups(backbone_inputs)
        groups, trained = _shifted_targets(labels, bounds)
        if trained == 0:
            return None
        inv_denominator = self._inv_loss_denominator(trainer, num_items_in_batch, trained, input_ids.device)

        # The rows of a batch share nothing but the loss denominator: each group's forward and backward adds its
        # share of the summed loss and of every gradient, and a group that trains nothing adds none.
        nll = entropy = correct = None
        for (start, stop), targets in zip(bounds, groups, strict=True):
            if targets is None:
                continue
            group_inputs = backbone_inputs if len(bounds) == 1 else self._group_inputs(input_ids, start, stop)
            # A captured step writes its gradients where an eager one adds them, so only a batch run whole replays.
            sums = self._group_step(trainer, group_inputs, targets, inv_denominator, graphs=len(bounds) == 1)
            if nll is None:
                nll, entropy, correct = sums.nll, sums.entropy, sums.correct
            else:
                nll, entropy, correct = nll + sums.nll, entropy + sums.entropy, correct + sums.correct

        metrics = trainer._loss_metrics["train"]
        metrics.fraction("mean_token_accuracy", correct, trained)
        metrics.fraction("entropy", entropy, trained)
        metrics.sum("attended_tokens", input_ids.numel())
        return (nll * inv_denominator).to(torch.float32)

    def _row_groups(self, backbone_inputs: dict) -> list[tuple[int, int]]:
        """The ``[start, stop)`` row ranges the step runs one after the other: a batch of several rows past
        ``HALO_LEAN_STEP_GROUP_TOKENS`` tokens is cut into groups of whole rows within it, so that each group keeps
        its activations where the whole batch would recompute them. One range for any other batch."""
        rows, length = backbone_inputs["input_ids"].shape
        per_group = max(1, self._group_tokens // length)
        if self._group_tokens <= 0 or rows <= per_group or set(backbone_inputs) != {"input_ids"}:
            return [(0, rows)]
        return [(start, min(start + per_group, rows)) for start in range(0, rows, per_group)]

    def _group_inputs(self, input_ids: torch.Tensor, start: int, stop: int) -> dict:
        """The decoder inputs of rows ``[start, stop)``. A group of one row carries the varlen set the collator hands
        a one-row batch (``single_row_varlen_kwargs``), without which every attention layer would test the row for
        packing on the host."""
        ids = input_ids[start:stop]
        if stop - start != 1:
            return {"input_ids": ids}
        length = ids.shape[1]
        varlen = self._one_row_varlen.get(length)
        if varlen is None:
            cu_seq_lens = torch.tensor([0, length], dtype=torch.int32, device=ids.device)
            varlen = {
                "cu_seq_lens_q": cu_seq_lens,
                "cu_seq_lens_k": cu_seq_lens,
                "max_length_q": length,
                "max_length_k": length,
            }
            self._one_row_varlen[length] = varlen
        return {"input_ids": ids, **varlen}

    def _group_step(
        self, trainer, backbone_inputs: dict, targets: _Targets, inv_denominator: torch.Tensor, *, graphs: bool
    ) -> _HeadSums:
        """One row group's forward, head and backward under its shape's plan, its gradients added to those in place."""
        backbone_inputs = {**backbone_inputs, "use_cache": False}
        key = _shape_key(backbone_inputs)
        if self._captured is not None and self._captured.key != key:
            self.release()
        plan = self._plans.get(key)
        if plan is None:
            return self._measured_step(trainer, key, backbone_inputs, targets, inv_denominator)
        if plan.graphs and graphs and self._graphs_enabled:
            self._unchecked_inputs = plan.graph_kept_inputs
            return self._graph_step(trainer, key, backbone_inputs, targets, inv_denominator)
        return self._eager_step(backbone_inputs, targets, inv_denominator, plan)

    def _unchecked_plan(self) -> _Plan:
        """Every layer keeping its activations, without graphs: what a captured shape's passes run with, the adapter
        inputs kept as its plan sized them for two sets."""
        count = len(self._layers)
        return _Plan(
            free_layers=count,
            graphs=False,
            kept_attention=count,
            kept_mlp=count,
            kept_inputs=self._unchecked_inputs,
        )

    def _decoder_hidden(self, backbone_inputs: dict, plan: _Plan) -> torch.Tensor:
        """The decoder's last hidden state under ``plan``. Through the two-block layers, the last ``kept_attention``
        and ``kept_mlp`` layers keep those sets and the seed their dropouts read is advanced first (inside a capture
        too, so every replay draws new masks). Through the layers' own forward, the last ``free_layers`` checkpointed
        layers run unchecked. Trailing layers either way, so that the backward frees what they keep before the first
        recompute."""
        layers = self._layers
        if self._blocks is not None:
            run = self._block_run
            run.keep(plan.kept_attention, plan.kept_mlp, plan.kept_inputs)
            run.seed.add_(1)
            with running_blocks(layers, self._blocks, run):
                return self._backbone(**backbone_inputs).last_hidden_state
        relaxed = [layer for layer in layers[len(layers) - plan.free_layers :] if layer.gradient_checkpointing]
        relaxed = relaxed if plan.free_layers else []
        for layer in relaxed:
            layer.gradient_checkpointing = False
        try:
            return self._backbone(**backbone_inputs).last_hidden_state
        finally:
            for layer in relaxed:
                layer.gradient_checkpointing = True

    @staticmethod
    def _inv_loss_denominator(trainer, num_items_in_batch, trained: int, device) -> torch.Tensor:
        """One over what the stock step divides the summed cross-entropy by: the loop's ``num_items_in_batch`` where the
        model's loss takes it, else the trained positions (the mean) times the accumulation steps."""
        if trainer.model_accepts_loss_kwargs and num_items_in_batch is not None:
            denominator = torch.as_tensor(num_items_in_batch, device=device).reshape(()).to(torch.float32)
        else:
            steps = trainer.current_gradient_accumulation_steps
            denominator = torch.tensor(float(trained * steps), device=device, dtype=torch.float32)
        return denominator.reciprocal()

    def _eager_step(
        self, backbone_inputs: dict, targets: _Targets, inv_denominator: torch.Tensor, plan: _Plan
    ) -> _HeadSums:
        """Forward, head and backward through autograd under ``plan``."""
        hidden = self._decoder_hidden(backbone_inputs, plan)
        grad_hidden = torch.empty_like(hidden)
        width = hidden.shape[-1]
        sums = masked_head_loss(
            hidden.detach().reshape(-1, width), self._head_weight, targets, inv_denominator, grad_hidden.view(-1, width)
        )
        self._head_phase_peak = torch.cuda.max_memory_allocated()
        hidden.backward(grad_hidden)
        return sums

    def _measured_step(
        self, trainer, key: tuple, backbone_inputs: dict, targets: _Targets, inv_denominator: torch.Tensor
    ) -> _HeadSums:
        """A shape's first step: the stock checkpointing, with one layer's recompute set measured for its plan."""
        for other in list(LeanSFTStep._live):
            if other is not self:
                other.release()
        layers = self._layers
        checkpointed = _Plan(free_layers=0, graphs=False)
        if not layers or not all(layer.gradient_checkpointing for layer in layers):
            # Checkpointing is off, or a configured every_n_layers already chose which layers recompute.
            plan = checkpointed if self._blocks is None or any(layer.gradient_checkpointing for layer in layers) else (
                self._unchecked_plan()
            )
            self._remember_plan(key, plan)
            return self._eager_step(backbone_inputs, targets, inv_denominator, plan)
        # The budget is scaled by this step's allocated-to-reserved ratio, which an earlier shape's cache would skew.
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if self._blocks is not None:
            # Every block recomputes, and reports the bytes of the set it would keep.
            run = self._block_run
            run.attention_bytes = run.mlp_bytes = 0
            run.recompute_inputs = False
            try:
                sums = self._eager_step(backbone_inputs, targets, inv_denominator, checkpointed)
            finally:
                run.recompute_inputs = True
            self._remember_plan(key, self._resolve_block_plan(trainer, backbone_inputs["input_ids"].shape[1]))
            return sums
        probe = _RecomputeProbe(layers)
        try:
            sums = self._eager_step(backbone_inputs, targets, inv_denominator, checkpointed)
        finally:
            probe.close()
        self._remember_plan(key, self._resolve_plan(trainer, probe))
        return sums

    def _resolve_block_plan(self, trainer, row_length: int) -> _Plan:
        """How many trailing layers keep their attention set and how many their MLP set, within the budget. The
        measured step kept none: its peak holds every block's input, one recomputed set and a backward's transients,
        and each kept set adds its bytes through the forward, the head and the backward down to its block. Where not
        all fit, the kind whose byte saves more recompute goes first: measured on an H100, an MLP set saves 1.2 ms a
        layer per 39 KB a token at any length, an attention set 0.6 ms per 31 KB plus its kernel's forward, which
        grows with the row and passes the MLP's rate near 9,000 tokens. Budgeted like the checkpointing plan: a
        fraction of the device, net of the memory outside the allocator, scaled by the allocated-to-reserved ratio."""
        count = len(self._layers)
        run = self._block_run
        attention_bytes, mlp_bytes = max(run.attention_bytes, 1), max(run.mlp_bytes, 1)
        peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        free, total = torch.cuda.mem_get_info()
        non_torch = max(0, (total - free) - torch.cuda.memory_reserved())
        device_share = int(total * lean_step_budget_fraction() * self._budget_scale) - non_torch
        # The measured step runs on an emptied cache, and the blocks' transients leave its reserved bytes well above
        # its peak (17.3 against 15.2 GiB at 16384 tokens) where a planned step's sit within 1 GiB of it (57.9
        # against 57.6): the ratio is taken as measured only down to a floor.
        allocated_share = max(peak / max(reserved, peak, 1), _MIN_ALLOCATED_SHARE)
        budget = int(device_share * allocated_share)
        base = peak + self._pending_optimizer_bytes(trainer)
        room = max(0, budget - base)
        if row_length >= _ATTENTION_FIRST_ROW_LENGTH:
            kept_attention = min(count, room // attention_bytes)
            kept_mlp = min(count, (room - kept_attention * attention_bytes) // mlp_bytes)
        else:
            kept_mlp = min(count, room // mlp_bytes)
            kept_attention = min(count, (room - kept_mlp * mlp_bytes) // attention_bytes)
        kept_bytes = kept_attention * attention_bytes + kept_mlp * mlp_bytes
        all_kept = count * (attention_bytes + mlp_bytes)
        # A captured shape holds its sets twice: in the graphs' pool and in the eager pass that checks them.
        graph_room = budget - base - _GRAPH_HEADROOM_BYTES - 2 * all_kept
        graphs = kept_attention == count and kept_mlp == count and graph_room >= 0
        # What is left goes to the adapter inputs of the last layers that keep both sets, which spare their backward
        # a norm, the SiLU product and every dropout.
        inputs_bytes = max(run.attention_inputs_bytes + run.mlp_inputs_bytes, 1)
        kept_inputs = graph_kept_inputs = 0
        if lean_step_keep_inputs_enabled():
            kept_inputs = min(kept_attention, kept_mlp, (room - kept_bytes) // inputs_bytes)
            # Where every dropout is seeded the check recomputes its sets and holds no second copy of the capture's.
            copies = 1 if self._draws_seeded_masks_only() else 2
            graph_inputs_room = graph_room + (2 - copies) * all_kept
            graph_kept_inputs = min(count, graph_inputs_room // (copies * inputs_bytes)) if graphs else 0
        mib = 2**20
        self._plan_report = (
            f"plan: kept attention={kept_attention}/{count} mlp={kept_mlp}/{count} inputs={kept_inputs}"
            f"/{graph_kept_inputs} graphs={graphs} peak={peak // mib} "
            f"reserved={reserved // mib} total={total // mib} free={free // mib} non_torch={non_torch // mib} "
            f"budget={budget // mib} base={base // mib} attention_set={attention_bytes // mib} "
            f"mlp_set={mlp_bytes // mib} inputs_set={inputs_bytes // mib} (MiB)"
        )
        debug = lean_step_debug()
        if debug == "plan" or (debug == "capture" and not (graphs and self._graphs_enabled)):
            _debug_fail(self._plan_report)
        if is_global_main_process():
            gib = 2**30
            predicted = base + kept_bytes + kept_inputs * inputs_bytes
            logger.info(
                f"Lean SFT step plan: {kept_attention} of {count} attention blocks and {kept_mlp} MLP blocks keep "
                f"their activations, {kept_inputs} layers their adapter inputs"
                f"{', replayed from CUDA graphs' if graphs and self._graphs_enabled else ''} "
                f"(predicted peak {predicted / gib:.2f} GiB against a {budget / gib:.2f} GiB budget; all recomputed "
                f"{peak / gib:.2f} GiB, one layer's sets {(attention_bytes + mlp_bytes) / gib:.3f} GiB and inputs "
                f"{inputs_bytes / gib:.3f} GiB)."
            )
        return _Plan(
            free_layers=0,
            graphs=graphs,
            kept_attention=kept_attention,
            kept_mlp=kept_mlp,
            kept_inputs=kept_inputs,
            graph_kept_inputs=graph_kept_inputs,
        )

    def _remember_plan(self, key: tuple, plan: _Plan) -> None:
        if len(self._plans) >= _MAX_PLANS:
            self._plans.pop(next(iter(self._plans)))
        self._plans[key] = plan

    def _resolve_plan(self, trainer, probe: _RecomputeProbe) -> _Plan:
        """The most trailing layers whose activations fit unchecked. With ``n`` of them, each holding ``extra`` bytes
        more than its checkpointed input, the forward and head phase peaks ``n * extra`` above the measured one, and the
        backward holds them where the measured step held one recompute set. Budgeted like the checkpointing plan: a
        fraction of the device, net of the memory outside the allocator, scaled by the allocated-to-reserved ratio."""
        count = len(self._layers)
        if not probe.recompute:
            if lean_step_debug():
                _debug_fail(f"plan: no recompute measured over {count} layers")
            return _Plan(free_layers=0, graphs=False)
        peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        free, total = torch.cuda.mem_get_info()
        non_torch = max(0, (total - free) - torch.cuda.memory_reserved())
        device_share = int(total * DENSE_BUDGET_FRACTION * self._budget_scale) - non_torch
        budget = device_share * peak // max(reserved, peak, 1)
        recompute_set = max(probe.recompute)
        extra = max(recompute_set - probe.layer_input, 1)
        pending = self._pending_optimizer_bytes(trainer)
        head_phase = min(self._head_phase_peak, peak) + pending
        backward = peak + pending

        def predicted(free_layers: int) -> int:
            held = free_layers * extra
            return max(head_phase + held, backward + max(0, held - recompute_set))

        free_layers = count
        while free_layers > 0 and predicted(free_layers) > budget:
            free_layers -= 1
        graphs = free_layers == count and backward + 2 * count * extra + _GRAPH_HEADROOM_BYTES <= budget
        mib = 2**20
        self._plan_report = (
            f"plan: free_layers={free_layers}/{count} graphs={graphs} peak={peak // mib} "
            f"reserved={reserved // mib} total={total // mib} free={free // mib} non_torch={non_torch // mib} "
            f"budget={budget // mib} head_phase={self._head_phase_peak // mib} pending={pending // mib} "
            f"layer_input={probe.layer_input // mib} recomputes={len(probe.recompute)} "
            f"recompute_min={min(probe.recompute) // mib} recompute_max={recompute_set // mib} "
            f"allocated_now={torch.cuda.memory_allocated() // mib} (MiB)"
        )
        debug = lean_step_debug()
        if debug == "plan" or (debug == "capture" and not (graphs and self._graphs_enabled)):
            _debug_fail(self._plan_report)
        if is_global_main_process():
            gib = 2**30
            logger.info(
                f"Lean SFT step plan: {free_layers} of {count} decoder layers unchecked"
                f"{', replayed from CUDA graphs' if graphs and self._graphs_enabled else ''} (predicted peak "
                f"{predicted(free_layers) / gib:.2f} GiB against a {budget / gib:.2f} GiB budget; fully checkpointed "
                f"{peak / gib:.2f} GiB, one layer's activations {recompute_set / gib:.3f} GiB)."
            )
        return _Plan(free_layers=free_layers, graphs=graphs)

    def _pending_optimizer_bytes(self, trainer) -> int:
        """What the optimizer's first step still allocates: two moments per trainable parameter."""
        optimizer = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
        if optimizer is None or len(optimizer.state) > 0:
            return 0
        return 2 * sum(param.numel() * param.element_size() for param in self._trainable_params(trainer))

    def _graph_step(
        self, trainer, key: tuple, backbone_inputs: dict, targets: _Targets, inv_denominator: torch.Tensor
    ) -> _HeadSums:
        captured = self._captured
        if captured is None:
            return self._capture_step(trainer, key, backbone_inputs, targets, inv_denominator)
        if any(param.grad is not None for param in captured.params):
            # Gradients someone left in place would be overwritten, not added to.
            return self._eager_step(backbone_inputs, targets, inv_denominator, self._unchecked_plan())
        for name, static in captured.inputs.items():
            static.copy_(backbone_inputs[name])
        captured.forward.replay()
        width = captured.hidden.shape[-1]
        sums = masked_head_loss(
            captured.hidden.view(-1, width),
            self._head_weight,
            targets,
            inv_denominator,
            captured.grad_hidden.view(-1, width),
        )
        captured.backward.replay()
        for param, grad in zip(captured.params, captured.grads, strict=True):
            param.grad = grad
        self._step_grad_norm = captured.grad_norm
        return sums

    def _capture_step(
        self, trainer, key: tuple, backbone_inputs: dict, targets: _Targets, inv_denominator: torch.Tensor
    ) -> _HeadSums:
        """Capture the shape and run this step from the capture. The shape is captured twice: first with every dropout
        module switched off, where the replay has to reproduce an eager pass over the same batch, then, that capture
        dropped, as the step trains it. A capture that raises or disagrees turns the graphs off for the run, and this
        step runs eagerly."""
        params = self._trainable_params(trainer)
        if self._captures >= _MAX_CAPTURES or any(param.grad is not None for param in params):
            if lean_step_debug():
                held = sum(param.grad is not None for param in params)
                _debug_fail(f"capture skipped: {self._captures} captures, {held}/{len(params)} gradients in place")
            return self._eager_step(backbone_inputs, targets, inv_denominator, self._unchecked_plan())
        self._captures += 1
        captured = sums = None
        started = time.perf_counter()
        try:
            if self._draws_seeded_masks_only():
                # One capture, as the step trains it, held to an eager pass that redraws its masks from its seed.
                captured, sums = self._capture_graphs(key, backbone_inputs, targets, inv_denominator, params)
                captured_at = time.perf_counter()
                failure = self._disagreement_with_eager(
                    captured, backbone_inputs, targets, inv_denominator, sums, same_masks=True
                )
                if is_global_main_process():
                    logger.info(
                        f"Lean SFT step: captured in {captured_at - started:.2f} s, checked in "
                        f"{time.perf_counter() - captured_at:.2f} s."
                    )
            else:
                failure = self._disagreement_without_dropout(key, backbone_inputs, targets, inv_denominator, params)
                if failure is None:
                    captured, sums = self._capture_graphs(key, backbone_inputs, targets, inv_denominator, params)
        except torch.OutOfMemoryError:
            raise
        except Exception as error:
            if lean_step_debug():
                _debug_fail(f"capture raised: {traceback.format_exc()[-1200:]}")
            if lean_step_strict():
                raise
            failure = f"the capture raised {type(error).__name__}: {error}"
            captured = None
        if failure is not None and lean_step_debug():
            _debug_fail(f"capture refused: {failure}")
        if failure is None:
            if lean_step_debug() == "capture":
                _debug_fail(self._describe_capture(captured, targets, inv_denominator))
            self._captured = captured
            self._step_grad_norm = captured.grad_norm
            return sums
        if lean_step_strict():
            raise RuntimeError(f"HALO_LEAN_STEP_STRICT: the lean SFT step's CUDA graphs were refused: {failure}.")
        if is_global_main_process():
            logger.warning(f"Lean SFT step: CUDA graphs off for this run ({failure}); its steps run eagerly.")
        self._graphs_enabled = False
        del captured
        self._drop_gradients(trainer)
        gc.collect()
        torch.cuda.empty_cache()
        return self._eager_step(backbone_inputs, targets, inv_denominator, self._unchecked_plan())

    def _draws_seeded_masks_only(self) -> bool:
        """Whether every dropout a decoder pass draws is one the blocks draw from their seed: the blocks are on, and
        the only dropout modules live below the backbone are the adapters' own, which a block pass never calls. A
        pass over the same batch at the same seed then redraws the same masks, so a capture can be checked as it
        trains."""
        if self._blocks is None or self._block_run is None:
            return False
        owned = set()
        for layer in self._layers:
            for module in layer.modules():
                dropouts = getattr(module, "lora_dropout", None)
                if isinstance(dropouts, nn.ModuleDict):
                    owned.update(id(dropout) for dropout in dropouts.values())
        return all(
            id(module) in owned
            for module in self._backbone.modules()
            if isinstance(module, nn.modules.dropout._DropoutNd) and module.training and module.p > 0
        )

    def _disagreement_without_dropout(
        self, key: tuple, backbone_inputs: dict, targets: _Targets, inv_denominator: torch.Tensor, params: list
    ) -> str | None:
        """How a capture of this shape with every dropout module switched off disagrees with an eager pass over the same
        batch, ``None`` when it reproduces it. Dropout is off for the comparison alone, since two passes that draw masks
        differ by the masks; the capture is dropped and no gradient is left in place."""
        dropouts = [
            module
            for module in self._backbone.modules()
            if isinstance(module, nn.modules.dropout._DropoutNd) and module.training and module.p > 0
        ]
        for module in dropouts:
            module.training = False
        if self._block_run is not None:
            self._block_run.dropout = False
        try:
            captured, sums = self._capture_graphs(key, backbone_inputs, targets, inv_denominator, params)
            failure = self._disagreement_with_eager(captured, backbone_inputs, targets, inv_denominator, sums)
        finally:
            for module in dropouts:
                module.training = True
            if self._block_run is not None:
                self._block_run.dropout = True
            for param in params:
                param.grad = None
        del captured
        gc.collect()
        torch.cuda.empty_cache()
        return failure

    def _describe_capture(self, captured: _CapturedStep, targets: _Targets, inv_denominator: torch.Tensor) -> str:
        """The capture's verdict and the device time of its three parts, each the fastest of three synchronized runs."""
        width = captured.hidden.shape[-1]
        timings = []
        for _ in range(3):
            torch.cuda.synchronize()
            start = time.perf_counter()
            captured.forward.replay()
            torch.cuda.synchronize()
            forward_end = time.perf_counter()
            masked_head_loss(
                captured.hidden.view(-1, width),
                self._head_weight,
                targets,
                inv_denominator,
                captured.grad_hidden.view(-1, width),
            )
            torch.cuda.synchronize()
            head_end = time.perf_counter()
            captured.backward.replay()
            torch.cuda.synchronize()
            timings.append((forward_end - start, head_end - forward_end, time.perf_counter() - head_end))
        forward, head, backward = (min(part) * 1e3 for part in zip(*timings, strict=True))
        return (
            f"capture: {self._capture_verdict}; replay forward {forward:.1f} ms, head {head:.1f} ms, "
            f"backward {backward:.1f} ms; {self._plan_report}"
        )

    def _unchecked_hidden(self, backbone_inputs: dict) -> torch.Tensor:
        """The decoder's last hidden state with no layer checkpointed."""
        if self._blocks is not None:
            return self._decoder_hidden(backbone_inputs, self._unchecked_plan())
        flags = [layer.gradient_checkpointing for layer in self._layers]
        for layer in self._layers:
            layer.gradient_checkpointing = False
        try:
            return self._backbone(**backbone_inputs).last_hidden_state
        finally:
            for layer, flag in zip(self._layers, flags, strict=True):
                layer.gradient_checkpointing = flag

    def _capture_graphs(
        self, key: tuple, backbone_inputs: dict, targets: _Targets, inv_denominator: torch.Tensor, params: list
    ) -> tuple[_CapturedStep, _HeadSums]:
        """Two graphs sharing one memory pool, replayed in capture order: the backward's kernels read the forward's
        activations where the capture left them. The head between them stays eager, since the number of trained
        positions changes from batch to batch. ``thread_local``: the loader's pinning thread allocates beside the
        capture."""
        static = {
            name: value.clone() if isinstance(value, torch.Tensor) else value
            for name, value in backbone_inputs.items()
        }
        forward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(forward_graph, capture_error_mode="thread_local"):
            hidden = self._unchecked_hidden(static)
        forward_graph.replay()
        grad_hidden = torch.zeros_like(hidden)
        width = hidden.shape[-1]
        sums = masked_head_loss(
            hidden.detach().reshape(-1, width), self._head_weight, targets, inv_denominator, grad_hidden.view(-1, width)
        )
        backward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(backward_graph, pool=forward_graph.pool(), capture_error_mode="thread_local"):
            hidden.backward(grad_hidden)
            grads = [param.grad for param in params]
            # In the graph, so the clip that follows a replay launches nothing for the norm.
            grad_norm = _global_grad_norm([grad for grad in grads if grad is not None])
        backward_graph.replay()
        captured = _CapturedStep(
            key=key,
            forward=forward_graph,
            backward=backward_graph,
            inputs={name: value for name, value in static.items() if isinstance(value, torch.Tensor)},
            hidden=hidden.detach(),
            grad_hidden=grad_hidden,
            params=params,
            grads=grads,
            grad_norm=grad_norm,
        )
        return captured, sums

    def _disagreement_with_eager(
        self,
        captured: _CapturedStep,
        backbone_inputs: dict,
        targets: _Targets,
        inv_denominator: torch.Tensor,
        sums: _HeadSums,
        same_masks: bool = False,
    ) -> str | None:
        """How the capture's loss and gradients disagree with an eager pass over the batch it just ran, ``None`` when
        they agree. Both passes run the same kernels on the same inputs, so they are held to a gradient cosine, a norm
        ratio and a loss deviation at the kernels' own run-to-run noise; a kernel missing from a graph, or one reading a
        stale tensor, leaves them by orders. With ``same_masks`` (every dropout seeded, the capture taken with them
        on) the eager pass runs at the seed the replay ran at, and every block recomputes its set, so the check
        holds one layer's activations and not a second copy of the capture's."""
        if same_masks:
            # The pass advances the seed by one before it reads it, as the replayed forward did.
            self._block_run.seed.sub_(1)
            hidden = self._decoder_hidden(backbone_inputs, _Plan(free_layers=0, graphs=False))
        else:
            hidden = self._unchecked_hidden(backbone_inputs)
        grad_hidden = torch.zeros_like(hidden)
        width = hidden.shape[-1]
        reference_sums = masked_head_loss(
            hidden.detach().reshape(-1, width), self._head_weight, targets, inv_denominator, grad_hidden.view(-1, width)
        )
        reference_grads = torch.autograd.grad([hidden], captured.params, [grad_hidden], allow_unused=True)
        device = hidden.device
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
            [dot, captured_sq, reference_sq, sums.nll, reference_sums.nll]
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
        self._capture_verdict = verdict
        agrees = (
            cosine >= _MIN_GRADIENT_COSINE
            and 1 / _MAX_GRADIENT_NORM_RATIO <= norm_ratio <= _MAX_GRADIENT_NORM_RATIO
            and loss_deviation <= _MAX_LOSS_DEVIATION
        )
        masks = "the same masks" if same_masks else "dropout off"
        if is_global_main_process():
            logger.info(f"Lean SFT step: CUDA graphs against an eager pass over the same batch, {masks}: {verdict}.")
        return None if agrees else f"against an eager pass over the same batch, {masks}: {verdict}"
