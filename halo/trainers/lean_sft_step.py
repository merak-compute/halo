"""The lean SFT step of a one-GPU run: the model's own decoder forward, the loss and its gradient taken at the trained
positions only, and no more recompute than the device needs. It computes what ``Trainer.training_step`` computes for
the same batch (the token-sum cross-entropy of the shifted labels over the loop's ``num_items_in_batch``, through the
family's head transform) and records the same metrics.

Three things differ from the stock step, none of them in what is trained:

- the head projects only the hidden states that predict a trained token, a chunk at a time, so the ``[B, S, V]`` logits
  never exist and neither does their fp32 copy;
- the first step of a batch shape runs fully recomputed and measures one layer's activation sets; from the next step on,
  as many trailing decoder layers' sets as the device's memory budget holds are kept;
- a shape whose every layer fits kept, twice over, is captured as two CUDA graphs (the decoder forward, and the
  backward from the hidden state's gradient) around the eager head, and replayed, so the step is bound by the device
  and not by the host. The capture is held to an eager pass over the same batch before it is trusted.

Any batch or run the step does not cover takes the stock step, and so does a step that runs out of memory here."""

from __future__ import annotations

import functools
import gc
import logging
import math
import time
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.utils.checkpoint
from peft.tuners.tuners_utils import BaseTunerLayer

from halo.env import (
    lean_step_blocks_enabled,
    lean_step_blocks_min_row_length,
    lean_step_budget_fraction,
    lean_step_defer_log_enabled,
    lean_step_deferred_clip_enabled,
    lean_step_enabled,
    lean_step_fused_head_enabled,
    lean_step_graphs_enabled,
    lean_step_group_tokens,
    lean_step_offload_enabled,
    lean_step_profile_step,
    lean_step_strict,
)
from halo.kernels.lean_warm_up import join_lean_kernel_warm_up
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.dtype import has_packed_quantized_params, is_kbit_quantized
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import DENSE_BUDGET_FRACTION, plan_layers
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, HeadTransform, resolve_head_transform
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.lean_glimmer_blocks import BlockRun, install_lean_blocks, running_blocks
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
# bf16 head outputs of one chunk; the chunk's working set is about twice this.
_HEAD_CHUNK_BYTES = 1 << 30
# The blocks' dropout seed: one key per (optimizer step, micro-batch, row group), within 31 bits.
_SEED_RANGE = 1 << 31
_SEEDS_PER_MICRO_BATCH = 1 << 8
_SEEDS_PER_STEP = 1 << 16
# Leading rows of the first chunk the fused head kernel is checked on.
_FUSED_CHECK_ROWS = 64
# Left free beside a captured shape's two activation sets (the graphs' pool and the eager pass that checks them).
_GRAPH_HEADROOM_BYTES = 3 << 30
# Left free beside a planned eager step's kept sets for the backward's transients.
_EAGER_HEADROOM_BYTES = 2 << 30
# Left free beside a plan that offloads MLP sets to the host, for the allocator's slack around in-flight copies.
_OFFLOAD_HEADROOM_BYTES = 8 << 30
# The row length from which a kept attention set saves more recompute per byte than a kept MLP set.
_ATTENTION_FIRST_ROW_LENGTH = 8192
# The least allocated-to-reserved ratio a block plan's budget is scaled by.
_MIN_ALLOCATED_SHARE = 0.95
_MAX_PLANS = 64
_MAX_CAPTURES = 6
# How far a captured step may sit from an eager pass over the same batch: the two run the same kernels on the same
# inputs, so only a kernel's own run-to-run noise separates them.
_MIN_GRADIENT_COSINE = 0.999
_MAX_GRADIENT_NORM_RATIO = 1.02
_MAX_LOSS_DEVIATION = 1e-4
# Where two eager passes over the same batch differ by themselves (a backend whose backward is not deterministic), a
# capture is held to these instead: the backend's own noise, up to about 2% in norm at 1024 tokens with FA4 on a B200,
# fits well inside, and a capture that reads or writes the wrong buffer misses by far more.
_MIN_NOISY_GRADIENT_COSINE = 0.995
_MAX_NOISY_GRADIENT_NORM_RATIO = 1.05


@dataclass(frozen=True)
class _Targets:
    """The trained positions of a batch: the flat ``[B * S]`` rows of the hidden state that predict a trained token,
    and the token each predicts."""

    positions: torch.Tensor
    tokens: torch.Tensor
    count: int


@dataclass(frozen=True)
class _HeadSums:
    nll: torch.Tensor
    correct: torch.Tensor
    entropy: torch.Tensor


@dataclass(frozen=True)
class _Plan:
    """What a batch shape runs with from its second step on."""

    free_layers: int
    graphs: bool
    kept_attention: int = 0
    kept_mlp: int = 0
    # MLP sets offloaded to pinned host memory: the layers just below the trailing ones that keep theirs.
    offloaded_mlp: int = 0


@dataclass
class _CapturedStep:
    key: tuple
    forward: torch.cuda.CUDAGraph
    backward: torch.cuda.CUDAGraph
    inputs: dict[str, torch.Tensor]
    hidden: torch.Tensor
    grad_hidden: torch.Tensor
    params: list[nn.Parameter]
    grads: list[torch.Tensor | None]
    grad_norm: torch.Tensor


def _global_grad_norm(grads: list[torch.Tensor]) -> torch.Tensor:
    return torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads, dtype=torch.float32)))


def _to_device(host: torch.Tensor, device: torch.device) -> torch.Tensor:
    """``host`` on ``device`` through pinned memory, without waiting."""
    return host.pin_memory().to(device, non_blocking=True)


def _shifted_targets(
    host: torch.Tensor, device: torch.device, bounds: list[tuple[int, int]]
) -> tuple[list[_Targets | None], int]:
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
        groups.append(_Targets(_to_device(positions, device), _to_device(shifted[trained], device), count))
    return groups, total


def _eager_chunk(
    raw: torch.Tensor, tokens: torch.Tensor, inv_denominator: torch.Tensor, transform: HeadTransform
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(nll, entropy, correct, scaled gradient of the raw head outputs)`` through torch's own ops, the head transform
    as the model's forward applies it."""
    with torch.enable_grad():
        leaf = raw.detach().requires_grad_(True)
        logits = transform.scale_logits(leaf)
        logps = torch.log_softmax(logits.float(), dim=-1)
        nll = -logps.gather(1, tokens).sum(dtype=torch.float64)
        (grad,) = torch.autograd.grad(nll.float() * inv_denominator, leaf)
    with torch.no_grad():
        correct = (logits.argmax(dim=-1, keepdim=True) == tokens).sum()
        probs = logps.exp()
        entropy = -(logps * probs).sum(dtype=torch.float64)
    return nll.detach(), entropy, correct, grad


def _fused_chunk(
    raw: torch.Tensor, tokens: torch.Tensor, inv_denominator: torch.Tensor, transform: HeadTransform
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """As :func:`_eager_chunk` through the one-kernel softcapped cross-entropy, which rewrites ``raw`` with the
    gradient."""
    from halo.kernels.glimmer_kernels import softcap_cross_entropy_  # noqa: PLC0415

    nll, entropy, correct = softcap_cross_entropy_(
        raw, tokens.squeeze(1), inv_denominator, float(transform.logit_scale), float(transform.softcap)
    )
    return nll.sum(dtype=torch.float64), entropy.sum(dtype=torch.float64), correct.sum(), raw


_fused_head_verdict: list[bool] = []


def _fusable_transform(transform: HeadTransform) -> bool:
    return (
        transform.hidden_scale is None
        and transform.vocab_size is None
        and transform.logit_scale is not None
        and transform.softcap is not None
    )


def _fused_head_agrees(raw, tokens, inv_denominator, transform: HeadTransform) -> bool:
    if _fused_head_verdict:
        return _fused_head_verdict[0]
    verdict, detail = False, "HALO_LEAN_STEP_FUSED_HEAD is off"
    if not _fusable_transform(transform):
        verdict, detail = False, f"the head transform {transform} has no fused kernel"
    elif lean_step_fused_head_enabled():
        try:
            sample, sample_tokens = raw[:_FUSED_CHECK_ROWS], tokens[:_FUSED_CHECK_ROWS]
            verdict, detail = _compare_fused_chunk(sample, sample_tokens, inv_denominator, transform)
        except Exception as error:
            if lean_step_strict():
                raise
            verdict, detail = False, f"{type(error).__name__}: {error}"
        if not verdict and lean_step_strict():
            raise RuntimeError(f"HALO_LEAN_STEP_STRICT: the fused head kernel was refused: {detail}.")
    _fused_head_verdict.append(verdict)
    if is_global_main_process():
        logger.info(f"Lean SFT step head: {'fused row kernel' if verdict else 'eager chain'} ({detail}).")
    return verdict


def _compare_fused_chunk(raw, tokens, inv_denominator, transform) -> tuple[bool, str]:
    if not raw.is_cuda or raw.dtype not in (torch.bfloat16, torch.float16):
        return False, f"{raw.dtype} logits on {raw.device.type}"
    reference_nll, reference_entropy, reference_correct, reference_grad = _eager_chunk(
        raw, tokens, inv_denominator, transform
    )
    nll, entropy, correct, grad = _fused_chunk(raw.clone(), tokens, inv_denominator, transform)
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
    agrees = (
        nll_gap <= 1e-3
        and entropy_gap <= 1e-2
        and correct_gap <= max(1.0, raw.shape[0] / 16)
        and grad_gap <= 3e-2 * grad_scale
    )
    return agrees, detail


@torch.no_grad()
def masked_head_loss(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: _Targets,
    inv_denominator: torch.Tensor,
    grad_hidden: torch.Tensor,
    transform: HeadTransform,
) -> _HeadSums:
    """The cross-entropy of ``targets`` under ``transform(hidden @ weight.T)``, summed, and its gradient times
    ``inv_denominator`` written into ``grad_hidden`` (zero at every other position). ``hidden`` and ``grad_hidden``
    are ``[N, H]``."""
    device = hidden.device
    nll = torch.zeros((), device=device, dtype=torch.float64)
    entropy = torch.zeros((), device=device, dtype=torch.float64)
    correct = torch.zeros((), device=device, dtype=torch.int64)
    grad_hidden.zero_()
    weight_t = weight.t()
    chunk_rows = max(1, _HEAD_CHUNK_BYTES // (weight.shape[0] * weight.element_size()))
    for start in range(0, targets.count, chunk_rows):
        positions = targets.positions[start : start + chunk_rows]
        tokens = targets.tokens[start : start + chunk_rows].unsqueeze(1)
        rows = hidden.index_select(0, positions)
        if rows.dtype != weight.dtype:
            rows = rows.to(weight.dtype)
        raw = torch.mm(rows, weight_t)
        fused = _fused_head_agrees(raw, tokens, inv_denominator, transform)
        chunk = _fused_chunk if fused else _eager_chunk
        chunk_nll, chunk_entropy, chunk_correct, grad_raw = chunk(raw, tokens, inv_denominator, transform)
        del raw
        nll += chunk_nll
        entropy += chunk_entropy
        correct += chunk_correct
        grad_rows = torch.mm(grad_raw, weight)
        del grad_raw
        if grad_rows.dtype != grad_hidden.dtype:
            grad_rows = grad_rows.to(grad_hidden.dtype)
        grad_hidden.index_copy_(0, positions, grad_rows)
    return _HeadSums(nll, correct, entropy)


class _RecomputeProbe:
    """Measures, during one fully checkpointed step, what a layer's backward recompute leaves allocated and the bytes
    of a layer's checkpointed input (the path without the blocks)."""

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


def _frozen_head(model: nn.Module) -> tuple[torch.Tensor, HeadTransform] | None:
    """The output embedding's weight and the family's head transform when the head is a frozen, bias-free
    ``nn.Linear`` that no adapter wraps; else ``None``."""
    base = base_transformers_model(model)
    head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else None
    if type(head) is not nn.Linear or head.bias is not None or head.weight.requires_grad:
        return None
    if type(head.weight) is not nn.Parameter or not head.weight.is_cuda:
        return None
    if any(isinstance(module, BaseTunerLayer) and module.get_base_layer() is head for module in base.modules()):
        return None
    transform = resolve_head_transform(model)
    if transform != IDENTITY_HEAD_TRANSFORM and (transform.hidden_scale is not None or transform.vocab_size is not None):
        return None
    return head.weight, transform


def _static_refusal(trainer) -> str | None:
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
    return tuple(
        (name, (tuple(value.shape), str(value.dtype)) if isinstance(value, torch.Tensor) else value)
        for name, value in sorted(backbone_inputs.items(), key=lambda item: item[0])
    )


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

    def __init__(self, trainer, head_weight: torch.Tensor, transform: HeadTransform):
        join_lean_kernel_warm_up()
        model = trainer.model
        self._backbone = hidden_state_backbone(model)
        self._head_weight = head_weight
        self._transform = transform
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
        self._refusals_logged = 0
        self._calls = 0
        self._profile_call = lean_step_profile_step()
        self._offloader = None
        self._pending_sums: list[tuple[torch.Tensor, int, int]] = []
        self.defers_log = lean_step_defer_log_enabled()
        LeanSFTStep._live.add(self)
        self._text_entry = self._resolve_text_entry()
        self._blocks = install_lean_blocks(self._layers) if lean_step_blocks_enabled() else None
        self._block_run: BlockRun | None = None
        self._blocks_min_row = lean_step_blocks_min_row_length()
        # Whether the batch in hand runs through the blocks: its rows are at least ``_blocks_min_row`` long.
        self._blocks_live = self._blocks is not None
        if self._blocks is not None:
            generator = torch.Generator().manual_seed(int(trainer.args.seed))
            seed = torch.randint(0, 2**31 - 1, (1,), dtype=torch.int64, generator=generator)
            self._seed_origin = int(seed.item())
            self._seed_step = self._seed_micro = -1
            self._block_run = BlockRun(seed.to(head_weight.device), len(self._layers))
            if is_global_main_process():
                logger.info(
                    f"Lean SFT step: {len(self._blocks)} decoder layers run as attention and MLP blocks that keep or "
                    "recompute their own activations."
                )
        self._step_grad_norm: torch.Tensor | None = None
        if lean_step_deferred_clip_enabled():
            self._install_deferred_clip(trainer)

    def _resolve_text_entry(self):
        """``(embedding, text model, placeholder ids)`` where the backbone is a composite whose forward embeds its
        media placeholders as id 0 and runs its ``language_model``: the step then makes that substitution on the
        device (the composite's boolean-mask assignment waits on the host) and enters the text model directly."""
        backbone = self._backbone
        text = getattr(backbone, "language_model", None)
        config = getattr(backbone, "config", None)
        if text is None or config is None or not hasattr(backbone, "get_input_embeddings"):
            return None
        placeholder_ids = [
            int(value)
            for value in (getattr(config, "image_token_id", None), getattr(config, "video_token_id", None))
            if value is not None
        ]
        if type(backbone).__name__ != "MuseGlimmerModel":
            return None
        return backbone.get_input_embeddings(), text, tuple(placeholder_ids)

    def _backbone_hidden(self, backbone_inputs: dict) -> torch.Tensor:
        entry = self._text_entry
        if entry is None:
            return self._backbone(**backbone_inputs).last_hidden_state
        embedding, text, placeholder_ids = entry
        inputs = dict(backbone_inputs)
        ids = inputs.pop("input_ids")
        if placeholder_ids:
            hit = ids == placeholder_ids[0]
            for value in placeholder_ids[1:]:
                hit = hit | (ids == value)
            ids = torch.where(hit, torch.zeros_like(ids), ids)
        return text(inputs_embeds=embedding(ids), **inputs).last_hidden_state

    def _install_deferred_clip(self, trainer) -> None:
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
        refusal = _static_refusal(trainer)
        head = None
        if refusal is None:
            try:
                head = _frozen_head(trainer.model)
            except (TypeError, ValueError) as error:
                refusal = f"the head path could not be verified ({error})"
            else:
                if head is None:
                    refusal = "the output embedding is trained, adapted, biased or transformed beyond a softcap"
        if refusal is None:
            if is_global_main_process():
                logger.info(f"Lean SFT step on: head at trained positions ({head[1]}), checkpointing sized to the device.")
            return cls(trainer, *head)
        if lean_step_strict() and lean_step_enabled():
            raise RuntimeError(f"HALO_LEAN_STEP_STRICT: the lean SFT step does not cover this run: {refusal}.")
        if is_global_main_process():
            logger.info(f"Lean SFT step off: {refusal}.")
        return None

    def release(self) -> None:
        if self._offloader is not None:
            self._offloader.release()
        if self._captured is None:
            return
        self._captured = None
        gc.collect()
        torch.cuda.empty_cache()

    def training_step(self, trainer, model, inputs, num_items_in_batch) -> torch.Tensor | None:
        self._step_grad_norm = None
        refusal = "the lean step is off after running out of memory" if self._disabled else _batch_refusal(inputs)
        if refusal is not None:
            if self._refusals_logged < 3 and is_global_main_process():
                self._refusals_logged += 1
                logger.info(f"Lean SFT step: stock step for this batch ({refusal}).")
            if lean_step_strict() and not self._disabled:
                raise RuntimeError(f"HALO_LEAN_STEP_STRICT: the lean SFT step does not cover this batch ({refusal}).")
            self.release()
            return None
        if not self._checkpointing_as_configured(trainer):
            self.release()
            return None
        self._calls += 1
        if self._calls == self._profile_call:
            return self._profiled_step(trainer, model, inputs, num_items_in_batch)
        try:
            return self._step(trainer, model, inputs, num_items_in_batch)
        except torch.OutOfMemoryError as error:
            if lean_step_strict():
                raise
            message = str(error).splitlines()[0] if str(error) else "out of memory"
        self._recover_from_out_of_memory(trainer, message)
        return None

    def _profiled_step(self, trainer, model, inputs, num_items_in_batch):
        """This call under the torch profiler (``HALO_LEAN_STEP_PROFILE_STEP``), its top kernels logged."""
        from torch.profiler import ProfilerActivity, profile  # noqa: PLC0415

        torch.cuda.synchronize()
        started = time.perf_counter()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            loss = self._step(trainer, model, inputs, num_items_in_batch)
            torch.cuda.synchronize()
        wall = time.perf_counter() - started
        totals: dict[str, list] = {}
        for event in prof.key_averages():
            device_us = getattr(event, "self_device_time_total", 0) or 0
            if device_us > 0:
                totals[event.key] = [device_us, event.count]
        busy = sum(value[0] for value in totals.values()) / 1000
        top = sorted(totals.items(), key=lambda item: -item[1][0])[:24]
        lines = " | ".join(f"{us / 1000:.1f}ms x{count} {name[:40]}" for name, (us, count) in top)
        logger.info(f"Lean SFT step profile: wall {wall * 1000:.1f} ms, kernels {busy:.1f} ms: {lines}")
        return loss

    def _checkpointing_as_configured(self, trainer) -> bool:
        flags = [bool(layer.gradient_checkpointing) for layer in self._layers]
        if trainer.args.gradient_checkpointing or getattr(trainer.args, "activation_checkpointing", False):
            return any(flags)
        return not any(flags)

    def _recover_from_out_of_memory(self, trainer, message: str) -> None:
        self._drop_gradients(trainer)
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

    @staticmethod
    def _trainable_params(trainer) -> list[nn.Parameter]:
        return [param for param in trainer.model.parameters() if param.requires_grad]

    def _drop_gradients(self, trainer) -> None:
        for param in self._trainable_params(trainer):
            param.grad = None

    def _step(self, trainer, model, raw_inputs, num_items_in_batch) -> torch.Tensor | None:
        self._blocks_live = self._blocks is not None and raw_inputs["input_ids"].shape[-1] >= self._blocks_min_row
        if not self._blocks_live or not model.training or not all(layer.training for layer in self._layers):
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
        host_labels = labels.detach().to("cpu")
        self._advance_micro_batch(trainer)
        self._set_seed(0)
        launched = len(bounds) == 1 and self._launch_captured_forward(backbone_inputs)
        groups, trained = _shifted_targets(host_labels, labels.device, bounds)
        if trained == 0:
            return None
        inv_denominator = self._inv_loss_denominator(trainer, num_items_in_batch, trained, input_ids.device)

        nll = entropy = correct = None
        for group, ((start, stop), targets) in enumerate(zip(bounds, groups, strict=True)):
            if targets is None:
                continue
            self._set_seed(group)
            group_inputs = backbone_inputs if len(bounds) == 1 else self._group_inputs(input_ids, start, stop)
            sums = self._group_step(
                trainer, group_inputs, targets, inv_denominator, graphs=len(bounds) == 1, launched=launched
            )
            if nll is None:
                nll, entropy, correct = sums.nll, sums.entropy, sums.correct
            else:
                nll, entropy, correct = nll + sums.nll, entropy + sums.entropy, correct + sums.correct

        self._pending_sums.append((torch.stack((correct.to(torch.float64), entropy)), trained, input_ids.numel()))
        return (nll * inv_denominator).to(torch.float32)

    def _advance_micro_batch(self, trainer) -> None:
        """Count this call's place in its optimizer step: the blocks' dropout seed is a function of the optimizer
        step, the micro-batch within it and the row group, never of how many decoder passes ran before (a capture's
        check or a refused capture runs extra ones), so every launch of a run draws the same masks."""
        if self._block_run is None:
            return
        step = int(trainer.state.global_step)
        self._seed_micro = self._seed_micro + 1 if step == self._seed_step else 0
        self._seed_step = step

    def _set_seed(self, group: int) -> None:
        """Point the blocks' device seed at this optimizer step's micro-batch and row group (a stream-ordered fill a
        captured graph reads at replay; kept under 2**31 so the dropouts' salts above bit 32 stay apart)."""
        if self._block_run is None:
            return
        key = (self._seed_step * _SEEDS_PER_STEP + self._seed_micro * _SEEDS_PER_MICRO_BATCH + group) % _SEED_RANGE
        self._block_run.seed.fill_((self._seed_origin + key) % _SEED_RANGE)

    def record_metrics(self, metrics) -> None:
        pending, self._pending_sums = self._pending_sums, []
        if not pending:
            return
        values = torch.stack([sums for sums, _, _ in pending]).tolist()
        for (correct, entropy), (_, trained, tokens) in zip(values, pending, strict=True):
            metrics.fraction("mean_token_accuracy", correct, trained)
            metrics.fraction("entropy", entropy, trained)
            metrics.sum("attended_tokens", tokens)

    def _row_groups(self, backbone_inputs: dict) -> list[tuple[int, int]]:
        rows, length = backbone_inputs["input_ids"].shape
        per_group = max(1, self._group_tokens // length)
        if self._group_tokens <= 0 or rows <= per_group or set(backbone_inputs) != {"input_ids"}:
            return [(0, rows)]
        return [(start, min(start + per_group, rows)) for start in range(0, rows, per_group)]

    def _group_inputs(self, input_ids: torch.Tensor, start: int, stop: int) -> dict:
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

    def _group_step(self, trainer, backbone_inputs, targets, inv_denominator, *, graphs: bool, launched=False):
        backbone_inputs = {**backbone_inputs, "use_cache": False}
        key = _shape_key(backbone_inputs)
        if launched:
            return self._graph_step(trainer, key, backbone_inputs, targets, inv_denominator, launched=True)
        if self._captured is not None and self._captured.key != key:
            self.release()
        plan = self._plans.get(key)
        if plan is None:
            return self._measured_step(trainer, key, backbone_inputs, targets, inv_denominator)
        if plan.graphs and graphs and self._graphs_enabled:
            return self._graph_step(trainer, key, backbone_inputs, targets, inv_denominator)
        return self._eager_step(backbone_inputs, targets, inv_denominator, plan)

    def _launch_captured_forward(self, backbone_inputs: dict) -> bool:
        captured = self._captured
        if captured is None or not self._graphs_enabled:
            return False
        if captured.key != _shape_key({**backbone_inputs, "use_cache": False}):
            return False
        if any(param.grad is not None for param in captured.params):
            return False
        for name, static in captured.inputs.items():
            static.copy_(backbone_inputs[name])
        captured.forward.replay()
        return True

    def _unchecked_plan(self) -> _Plan:
        count = len(self._layers)
        return _Plan(free_layers=count, graphs=False, kept_attention=count, kept_mlp=count)

    def _decoder_hidden(self, backbone_inputs: dict, plan: _Plan) -> torch.Tensor:
        layers = self._layers
        if self._blocks_live:
            run = self._block_run
            run.keep(plan.kept_attention, plan.kept_mlp)
            run.offloader = None
            if plan.offloaded_mlp and self._offloader is not None:
                count = len(layers)
                first = count - plan.kept_mlp - plan.offloaded_mlp
                self._offloader.reset()
                self._offloader.assign(list(range(count - plan.kept_mlp - 1, first - 1, -1)))
                run.offloader = self._offloader
            with running_blocks(layers, self._blocks, run):
                return self._backbone_hidden(backbone_inputs)
        relaxed = [layer for layer in layers[len(layers) - plan.free_layers :] if layer.gradient_checkpointing]
        relaxed = relaxed if plan.free_layers else []
        for layer in relaxed:
            layer.gradient_checkpointing = False
        try:
            return self._backbone_hidden(backbone_inputs)
        finally:
            for layer in relaxed:
                layer.gradient_checkpointing = True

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

    def _head(self, hidden, targets, inv_denominator, grad_hidden) -> _HeadSums:
        width = hidden.shape[-1]
        return masked_head_loss(
            hidden.detach().reshape(-1, width),
            self._head_weight,
            targets,
            inv_denominator,
            grad_hidden.view(-1, width),
            self._transform,
        )

    def _eager_step(self, backbone_inputs, targets, inv_denominator, plan: _Plan) -> _HeadSums:
        hidden = self._decoder_hidden(backbone_inputs, plan)
        run = self._block_run if self._blocks_live else None
        if run is not None and run.offloader is not None:
            # The last offloaded layer's set comes back while the head runs.
            run.offloader.prefetch(len(self._layers) - 1 - plan.kept_mlp)
        grad_hidden = torch.empty_like(hidden)
        sums = self._head(hidden, targets, inv_denominator, grad_hidden)
        self._head_phase_peak = torch.cuda.max_memory_allocated()
        if run is None:
            hidden.backward(grad_hidden)
            return sums
        run.accumulate = run.grads_in_place
        try:
            hidden.backward(grad_hidden)
        finally:
            run.accumulate = False
        return sums

    def _measured_step(self, trainer, key, backbone_inputs, targets, inv_denominator) -> _HeadSums:
        for other in list(LeanSFTStep._live):
            if other is not self:
                other.release()
        layers = self._layers
        checkpointed = _Plan(free_layers=0, graphs=False)
        if not layers or not all(layer.gradient_checkpointing for layer in layers):
            plan = checkpointed if not self._blocks_live or any(layer.gradient_checkpointing for layer in layers) else (
                self._unchecked_plan()
            )
            self._remember_plan(key, plan)
            return self._eager_step(backbone_inputs, targets, inv_denominator, plan)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if self._blocks_live:
            run = self._block_run
            run.attention_bytes = run.mlp_bytes = 0
            self._start_offload_pool(backbone_inputs["input_ids"].numel())
            sums = self._eager_step(backbone_inputs, targets, inv_denominator, checkpointed)
            self._remember_plan(key, self._resolve_block_plan(trainer, tuple(backbone_inputs["input_ids"].shape)))
            return sums
        probe = _RecomputeProbe(layers)
        try:
            sums = self._eager_step(backbone_inputs, targets, inv_denominator, checkpointed)
        finally:
            probe.close()
        plan = self._resolve_plan(trainer, probe)
        if self._blocks is not None and not self._blocks_live:
            # Rows too short for the blocks: their LoRA dropouts draw from torch's generator, so a capture would be
            # refused (:meth:`_draws_seeded_masks_only`) and graphs turned off for the run's longer shapes as well.
            # This shape runs eagerly instead.
            plan = _Plan(free_layers=plan.free_layers, graphs=False)
        self._remember_plan(key, plan)
        return sums

    def _budget(self, fraction: float) -> int:
        peak, reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
        free, total = torch.cuda.mem_get_info()
        non_torch = max(0, (total - free) - torch.cuda.memory_reserved())
        device_share = int(total * fraction * self._budget_scale) - non_torch
        allocated_share = max(peak / max(reserved, peak, 1), _MIN_ALLOCATED_SHARE)
        return int(device_share * allocated_share)

    def _resolve_block_plan(self, trainer, shape: tuple[int, int]) -> _Plan:
        """How many trailing layers keep their attention set and how many their MLP set, within the budget, and how
        many MLP sets below those go to the host pool where one is pinned. The measured step kept none: its peak holds
        every layer's input, one recomputed set and a backward's transients, and each kept set adds its bytes through
        the forward, the head and the backward down to its layer."""
        rows, row_length = shape
        count = len(self._layers)
        run = self._block_run
        attention_bytes, mlp_bytes = max(run.attention_bytes, 1), max(run.mlp_bytes, 1)
        peak = torch.cuda.max_memory_allocated()
        budget = self._budget(lean_step_budget_fraction())
        base = peak + self._pending_optimizer_bytes(trainer) + _EAGER_HEADROOM_BYTES
        room = max(0, budget - base)
        if row_length >= _ATTENTION_FIRST_ROW_LENGTH:
            kept_attention = min(count, room // attention_bytes)
            kept_mlp = min(count, (room - kept_attention * attention_bytes) // mlp_bytes)
        else:
            kept_mlp = min(count, room // mlp_bytes)
            kept_attention = min(count, (room - kept_mlp * mlp_bytes) // attention_bytes)
        offloaded = 0
        pool = self._offload_pool(rows * row_length) if kept_mlp < count else None
        if pool is not None:
            # Two sets in flight on the device beside the kept ones (one being copied, one prefetched), and the
            # allocator's slack around blocks a copy still reads (reserved ran 13.7 GiB over allocated in a trial).
            # Every other MLP set may go to the host; a pass offloads as many as the pool has pinned by then.
            reserve = 2 * mlp_bytes + _OFFLOAD_HEADROOM_BYTES
            kept_mlp = max(0, min(kept_mlp, (room - kept_attention * attention_bytes - reserve) // mlp_bytes))
            offloaded = count - kept_mlp
            if self._offloader is None:
                from halo.models.lean_offload import Offloader  # noqa: PLC0415

                self._offloader = Offloader(pool)
        kept_bytes = kept_attention * attention_bytes + kept_mlp * mlp_bytes
        all_kept = count * (attention_bytes + mlp_bytes)
        # A captured shape holds its sets in the graphs' pool; the check that follows a capture recomputes its own.
        graph_room = budget - base - _GRAPH_HEADROOM_BYTES - all_kept
        graphs = kept_attention == count and kept_mlp == count and graph_room >= 0
        graphs = graphs and offloaded == 0
        if is_global_main_process():
            gib = 2**30
            logger.info(
                f"Lean SFT step plan: {kept_attention} of {count} attention blocks and {kept_mlp} MLP blocks keep "
                f"their activations, {offloaded} MLP sets go to the host"
                f"{', replayed from CUDA graphs' if graphs and self._graphs_enabled else ''} "
                f"(predicted peak {(base + kept_bytes) / gib:.2f} GiB against a {budget / gib:.2f} GiB budget; all "
                f"recomputed {peak / gib:.2f} GiB, one layer's sets {attention_bytes / gib:.3f} + "
                f"{mlp_bytes / gib:.3f} GiB)."
            )
        return _Plan(
            free_layers=0, graphs=graphs, kept_attention=kept_attention, kept_mlp=kept_mlp, offloaded_mlp=offloaded
        )

    def _offload_slot_bytes(self, tokens: int) -> int:
        state = self._blocks[0]
        return 2 * tokens * state.gate.weight.shape[0] * state.gate.weight.element_size()

    def _start_offload_pool(self, tokens: int) -> None:
        """Start pinning the host pool for a shape whose MLP sets may not all fit (one slot per layer)."""
        from halo.models.lean_offload import OFFLOAD_MIN_TOKENS, start_host_pool  # noqa: PLC0415

        if lean_step_offload_enabled() and self._blocks and tokens >= OFFLOAD_MIN_TOKENS:
            start_host_pool(self._offload_slot_bytes(tokens), len(self._layers))

    def _offload_pool(self, tokens: int):
        """The host pool whose slots hold one layer's gate and up projections at ``tokens``, if one is pinning."""
        if not lean_step_offload_enabled() or not self._blocks:
            return None
        from halo.models.lean_offload import host_pool  # noqa: PLC0415

        return host_pool(self._offload_slot_bytes(tokens))

    def _remember_plan(self, key: tuple, plan: _Plan) -> None:
        if len(self._plans) >= _MAX_PLANS:
            self._plans.pop(next(iter(self._plans)))
        self._plans[key] = plan

    def _resolve_plan(self, trainer, probe: _RecomputeProbe) -> _Plan:
        count = len(self._layers)
        if not probe.recompute:
            return _Plan(free_layers=0, graphs=False)
        peak = torch.cuda.max_memory_allocated()
        budget = self._budget(DENSE_BUDGET_FRACTION)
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
        if is_global_main_process():
            gib = 2**30
            logger.info(
                f"Lean SFT step plan: {free_layers} of {count} decoder layers unchecked"
                f"{', replayed from CUDA graphs' if graphs and self._graphs_enabled else ''} (predicted peak "
                f"{predicted(free_layers) / gib:.2f} GiB against a {budget / gib:.2f} GiB budget)."
            )
        return _Plan(free_layers=free_layers, graphs=graphs)

    def _pending_optimizer_bytes(self, trainer) -> int:
        optimizer = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
        if optimizer is None or len(optimizer.state) > 0:
            return 0
        return 2 * sum(param.numel() * param.element_size() for param in self._trainable_params(trainer))

    def _graph_step(self, trainer, key, backbone_inputs, targets, inv_denominator, launched: bool = False):
        captured = self._captured
        if captured is None:
            return self._capture_step(trainer, key, backbone_inputs, targets, inv_denominator)
        if not launched:
            if any(param.grad is not None for param in captured.params):
                return self._eager_step(backbone_inputs, targets, inv_denominator, self._unchecked_plan())
            for name, static in captured.inputs.items():
                static.copy_(backbone_inputs[name])
            captured.forward.replay()
        sums = self._head(captured.hidden, targets, inv_denominator, captured.grad_hidden)
        captured.backward.replay()
        for param, grad in zip(captured.params, captured.grads, strict=True):
            param.grad = grad
        self._step_grad_norm = captured.grad_norm
        return sums

    def _capture_step(self, trainer, key, backbone_inputs, targets, inv_denominator) -> _HeadSums:
        params = self._trainable_params(trainer)
        if self._captures >= _MAX_CAPTURES or any(param.grad is not None for param in params):
            return self._eager_step(backbone_inputs, targets, inv_denominator, self._unchecked_plan())
        self._captures += 1
        captured = sums = None
        started = time.perf_counter()
        try:
            if self._draws_seeded_masks_only():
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
                failure = "a dropout outside the blocks' seeded ones draws from torch's generator"
        except torch.OutOfMemoryError:
            raise
        except Exception as error:
            if lean_step_strict():
                raise
            failure = f"the capture raised {type(error).__name__}: {error}"
            captured = None
        if failure is None:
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
        if not self._blocks_live or self._block_run is None:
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
        ) or self._only_tower_dropouts(owned)

    def _only_tower_dropouts(self, owned: set) -> bool:
        """Whether every active dropout outside the blocks' adapters sits outside the text decoder the step runs (a
        composite's vision tower, which a text batch never calls)."""
        entry = self._text_entry
        if entry is None:
            return False
        text = entry[1]
        return all(
            id(module) in owned
            for module in text.modules()
            if isinstance(module, nn.modules.dropout._DropoutNd) and module.training and module.p > 0
        )

    def _unchecked_hidden(self, backbone_inputs: dict) -> torch.Tensor:
        if self._blocks_live:
            return self._decoder_hidden(backbone_inputs, self._unchecked_plan())
        flags = [layer.gradient_checkpointing for layer in self._layers]
        for layer in self._layers:
            layer.gradient_checkpointing = False
        try:
            return self._backbone_hidden(backbone_inputs)
        finally:
            for layer, flag in zip(self._layers, flags, strict=True):
                layer.gradient_checkpointing = flag

    def _capture_graphs(self, key, backbone_inputs, targets, inv_denominator, params):
        """Two graphs sharing one memory pool, replayed in capture order. The head between them stays eager."""
        static = {
            name: value.clone() if isinstance(value, torch.Tensor) else value
            for name, value in backbone_inputs.items()
        }
        # Warm the allocator and any lazy state on a side stream before the capture, as torch's own make_graphed
        # callables do: nothing here runs for the first time inside the capture.
        forward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(forward_graph, capture_error_mode="thread_local"):
            hidden = self._unchecked_hidden(static)
        forward_graph.replay()
        grad_hidden = torch.zeros_like(hidden)
        sums = self._head(hidden, targets, inv_denominator, grad_hidden)
        backward_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(backward_graph, pool=forward_graph.pool(), capture_error_mode="thread_local"):
            hidden.backward(grad_hidden)
            grads = [param.grad for param in params]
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

    def _eager_reference(self, captured, backbone_inputs, targets, inv_denominator, same_masks: bool):
        """One eager pass over the batch the capture took: its head sums and its gradients for the captured params."""
        if same_masks:
            hidden = self._decoder_hidden(backbone_inputs, _Plan(free_layers=0, graphs=False))
        else:
            hidden = self._unchecked_hidden(backbone_inputs)
        grad_hidden = torch.zeros_like(hidden)
        sums = self._head(hidden, targets, inv_denominator, grad_hidden)
        grads = torch.autograd.grad([hidden], captured.params, [grad_hidden], allow_unused=True)
        return sums, grads

    @staticmethod
    def _gradient_agreement(grads, reference_grads, nll, reference_nll, device):
        """``(cosine, norm ratio, loss deviation)`` of ``grads`` against ``reference_grads``, or a reason they can't
        be compared."""
        dot = torch.zeros((), device=device, dtype=torch.float64)
        grads_sq = torch.zeros((), device=device, dtype=torch.float64)
        reference_sq = torch.zeros((), device=device, dtype=torch.float64)
        unmatched = 0
        for grad, reference in zip(grads, reference_grads, strict=True):
            if grad is None or reference is None:
                unmatched += (grad is None) != (reference is None)
                continue
            grad64, reference64 = grad.double().flatten(), reference.double().flatten()
            dot += torch.dot(grad64, reference64)
            grads_sq += torch.dot(grad64, grad64)
            reference_sq += torch.dot(reference64, reference64)
        dot, grads_sq, reference_sq, nll, reference_nll = torch.stack(
            [dot, grads_sq, reference_sq, nll, reference_nll]
        ).tolist()
        if unmatched:
            return f"{unmatched} parameters take a gradient in only one of the capture and the eager pass"
        if not all(math.isfinite(value) for value in (dot, grads_sq, reference_sq, nll, reference_nll)):
            return "the capture or the eager pass gave a non-finite loss or gradient"
        if grads_sq <= 0 or reference_sq <= 0:
            return "the capture or the eager pass gave a zero gradient"
        cosine = dot / math.sqrt(grads_sq * reference_sq)
        norm_ratio = math.sqrt(grads_sq / reference_sq)
        loss_deviation = abs(nll - reference_nll) / max(abs(reference_nll), 1e-12)
        return cosine, norm_ratio, loss_deviation

    def _disagreement_with_eager(self, captured, backbone_inputs, targets, inv_denominator, sums, same_masks=False):
        """Why the captured step can't stand in for the eager one, or ``None``. A capture within the fixed tolerances
        passes. One outside them gets a second eager pass over the same batch and masks: if the two eager passes differ
        by themselves, the backend's backward is not deterministic (FA4 accumulates dQ with atomics unless
        FLASH_ATTENTION_DETERMINISTIC=1), and the capture is held to :data:`_MIN_NOISY_GRADIENT_COSINE` and
        :data:`_MAX_NOISY_GRADIENT_NORM_RATIO` instead. Where they agree to the bit the fixed tolerances stand. The
        loss, a forward value, is held to its fixed tolerance either way."""
        reference_sums, reference_grads = self._eager_reference(
            captured, backbone_inputs, targets, inv_denominator, same_masks
        )
        device = reference_sums.nll.device
        measured = self._gradient_agreement(captured.grads, reference_grads, sums.nll, reference_sums.nll, device)
        if isinstance(measured, str):
            return measured
        cosine, norm_ratio, loss_deviation = measured
        verdict = f"gradient cosine {cosine:.6f}, norm ratio {norm_ratio:.5f}, loss deviation {loss_deviation:.2e}"
        min_cosine, max_ratio = _MIN_GRADIENT_COSINE, _MAX_GRADIENT_NORM_RATIO
        within = cosine >= min_cosine and 1 / max_ratio <= norm_ratio <= max_ratio
        if not within and loss_deviation <= _MAX_LOSS_DEVIATION:
            second_sums, second_grads = self._eager_reference(
                captured, backbone_inputs, targets, inv_denominator, same_masks
            )
            noise = self._gradient_agreement(
                second_grads, reference_grads, second_sums.nll, reference_sums.nll, device
            )
            identical = all(
                (grad is None and reference is None)
                or (grad is not None and reference is not None and torch.equal(grad, reference))
                for grad, reference in zip(second_grads, reference_grads, strict=True)
            )
            del second_grads
            if not isinstance(noise, str) and not identical:
                min_cosine, max_ratio = _MIN_NOISY_GRADIENT_COSINE, _MAX_NOISY_GRADIENT_NORM_RATIO
                verdict += (
                    f"; two eager passes differ by themselves (cosine {noise[0]:.6f}, norm ratio {noise[1]:.5f}), so "
                    f"the capture is held to cosine {min_cosine}, norm ratio {max_ratio}"
                )
                within = cosine >= min_cosine and 1 / max_ratio <= norm_ratio <= max_ratio
        agrees = within and loss_deviation <= _MAX_LOSS_DEVIATION
        masks = "the same masks" if same_masks else "dropout off"
        if is_global_main_process():
            logger.info(f"Lean SFT step: CUDA graphs against an eager pass over the same batch, {masks}: {verdict}.")
        return None if agrees else f"against an eager pass over the same batch, {masks}: {verdict}"
