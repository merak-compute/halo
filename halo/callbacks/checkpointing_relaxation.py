"""Checkpointing relaxed to what the device holds: the first step, fully checkpointed, is measured layer by layer, then
the layers whose kept activations fit the memory budget stop being checkpointed, cheapest first, one set for every rank.

A checkpointed layer runs its forward twice a step. Where the device has room for a layer's activations, the second
run buys nothing. ``gradient_checkpointing_plan: auto`` answers this with an every-k policy priced at the largest
layer and takes packed rows only; this prices each layer by its own reading (a Mamba, an expert and an attention layer
keep very different amounts), and takes rows the collator does not pack by scaling the reading to the row bound the
config declares. The forward is the same either way, so losses and gradients are those of full checkpointing.

What the first step shows, and how a later step's peak follows from it:

- the forward's peak (to the first recompute), which every kept activation set adds to, since all are held when the
  backward starts;
- per layer, what its recompute leaves allocated (the set it would keep) and how far its recompute and backward rise
  above that (its workspace, needed whichever way the layer runs);
- the peak of the forward and backward, which a relaxed step never falls below, as the gradients are all present at
  the backward's end;
- what the first optimizer step allocated (its moments), there from the second step on."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
import torch.utils.checkpoint
from transformers import TrainerCallback

from halo.callbacks.gradient_checkpointing_plan import CUDA_MEMORY, MemoryReader, build_plan_context
from halo.distributed.parallelism_config import ParallelismConfig
from halo.env import checkpointing_relaxation_budget, checkpointing_relaxation_enabled
from halo.kernels.mamba_chunk_scan import set_recompute_keeps_planes
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import plan_layers, refusal_reasons
from halo.runtime.consensus import rank_max, rank_min
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured. Its recomputes hold what any step's do; the optimizer state it has not allocated yet is
# read off its own optimizer step, so the layers relax from the second step and its allocations settle before a third.
MEASURE_STEP = 1
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
_RATIO_SCALE = 10**6
# Leading values of a reading, before one per layer.
_HEAD_VALUES = 10


@dataclass(frozen=True)
class StepReading:
    """Bytes of one fully checkpointed step, world-reduced: see the module docstring. ``ratio`` is reserved over
    allocated at the peak, scaled by ``_RATIO_SCALE``; ``tokens`` the tokens a checkpoint's input held."""

    step_peak: int
    forward_peak: int
    backward_peak: int
    workspace: int
    state_bytes: int
    ratio: int
    non_torch: int
    begin: int
    input_bytes: int
    tokens: int
    layer_bytes: tuple[int, ...]


def predict_relaxed_peak(reading: StepReading, extra_bytes: int, scale: float = 1.0) -> int:
    """The allocated peak of a later step whose unchecked layers keep ``extra_bytes`` (already scaled) between them.
    ``scale`` stretches what grows with the tokens when the measured rows were shorter than the declared bound."""

    def grown(peak: int) -> int:
        return peak + int((scale - 1.0) * max(peak - reading.begin, 0))

    checkpointed = max(grown(reading.backward_peak) + reading.state_bytes, reading.step_peak)
    held = grown(reading.forward_peak) + reading.state_bytes + extra_bytes + int(scale * reading.workspace)
    return max(checkpointed, held)


def select_unchecked_layers(extra_bytes: Sequence[int], fits: Callable[[int], bool]) -> list[int]:
    """The layers that stop being checkpointed: cheapest first while ``fits`` takes their summed extra bytes."""
    chosen: list[int] = []
    used = 0
    for index in sorted(range(len(extra_bytes)), key=lambda i: (extra_bytes[i], i)):
        if not fits(used + extra_bytes[index]):
            break
        chosen.append(index)
        used += extra_bytes[index]
    return sorted(chosen)


class _LayerMemoryProbe:
    """One step's readings from a wrapper on every layer's checkpoint function. The allocator's peak is restarted at
    each recompute, so a layer's window (its recompute and the backward that follows) has a peak of its own; the
    step's peak is kept as the running maximum."""

    def __init__(self, model, reader: MemoryReader):
        self._reader = reader
        self.layer_bytes: dict[int, int] = {}
        self.input_bytes = 0
        self.tokens = 0
        self.forward_peak = 0
        self.backward_peak = 0
        self.workspace = 0
        self.state_bytes = 0
        self._running_peak = 0
        self._in_backward = False
        self._open: tuple[int, int] | None = None
        self._before_optimizer: int | None = None
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in plan_layers(model)}
        for index, (layer, checkpoint) in enumerate(self._checkpoint_funcs.items()):
            layer._gradient_checkpointing_func = self._measuring(index, checkpoint)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()
        self.begin_bytes = reader.allocated()

    def _measuring(self, index: int, checkpoint: Callable) -> Callable:
        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, index, function), *args, **kwargs)

        return measuring

    def _roll_peak(self) -> int:
        """The peak since the last restart, folded into the running maximum, and a restart."""
        window_peak = self._reader.peak()
        self._running_peak = max(self._running_peak, window_peak)
        self._reader.reset_peak()
        return window_peak

    def _close_window(self, window_peak: int) -> None:
        if self._open is not None:
            start, kept = self._open
            self._open = None
            self.workspace = max(self.workspace, window_peak - start - kept)

    def _measure(self, index: int, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            if self._in_backward:  # a later micro-step's forward
                self._close_window(self._roll_peak())
                self._in_backward = False
            if args and isinstance(args[0], torch.Tensor) and args[0].dim() >= 2:
                self.input_bytes = max(self.input_bytes, args[0].untyped_storage().nbytes())
                self.tokens = max(self.tokens, args[0].numel() // max(args[0].shape[-1], 1))
            return function(*args, **kwargs)
        window_peak = self._roll_peak()
        if self._in_backward:
            self._close_window(window_peak)
        else:
            self.forward_peak = max(self.forward_peak, self._running_peak)
            self._in_backward = True
        start = self._reader.allocated()
        output = function(*args, **kwargs)
        kept = self._reader.allocated() - start
        self.layer_bytes[index] = max(self.layer_bytes.get(index, 0), kept)
        self._open = (start, kept)
        return output

    def mark_backward_end(self) -> None:
        self._close_window(self._roll_peak())
        self._in_backward = False
        self.backward_peak = self._running_peak
        self._before_optimizer = self._reader.allocated()

    def mark_optimizer_end(self) -> None:
        if self._before_optimizer is not None:
            self.state_bytes = max(self._reader.allocated() - self._before_optimizer, 0)

    def close(self) -> list[int] | None:
        """Restore the checkpoint functions. The reading as the int64 vector the world reduces by MAX, or None when
        some layer did not recompute, no token count was seen or the optimizer marks did not arrive."""
        num_layers = len(self._checkpoint_funcs)
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        self._roll_peak()
        if len(self.layer_bytes) != num_layers or self.tokens <= 0 or self._before_optimizer is None:
            return None
        step_peak = max(self._running_peak, 1)
        ratio = max(-(-self._reader.reserved_peak() * _RATIO_SCALE // step_peak), _RATIO_SCALE)
        head = [step_peak, self.forward_peak, self.backward_peak, self.workspace, self.state_bytes, ratio]
        head += [self._reader.non_torch(), -self.begin_bytes, -self.input_bytes, -self.tokens]
        return [*head, *(self.layer_bytes[index] for index in range(num_layers))]


def _reading_from_world(values: Sequence[int]) -> StepReading:
    step_peak, forward_peak, backward_peak, workspace, state_bytes, ratio, non_torch, begin, inputs, tokens, *layers = (
        values
    )
    return StepReading(
        step_peak, forward_peak, backward_peak, workspace, state_bytes, ratio, non_torch, -begin, -inputs, -tokens,
        tuple(layers),
    )  # fmt: skip


class CheckpointingRelaxationCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed, then stop checkpointing the layers the
    budget holds from the next step on. Any rank that could not measure leaves every rank fully checkpointed."""

    def __init__(
        self,
        *,
        num_layers: int,
        token_bound: int,
        total_device_bytes: int,
        budget_fraction: float,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.num_layers = num_layers
        self.token_bound = token_bound
        self.total_device_bytes = total_device_bytes
        self.budget_fraction = budget_fraction
        self.reader = reader
        self.unchecked: list[int] | None = None
        self._steps_begun = 0
        self._probe: _LayerMemoryProbe | None = None

    def _measuring(self) -> bool:
        return self.unchecked is None and self._steps_begun == MEASURE_STEP

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        if self._measuring():
            try:
                self._probe = _LayerMemoryProbe(model, self.reader)
                set_recompute_keeps_planes(False)
            except Exception:  # a rank that cannot measure reports so in the step-end reduction
                logger.exception("The checkpointing relaxation could not install its probe")
                self._probe = None

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._measuring() and self._probe is not None:
            self._probe.mark_backward_end()

    def on_optimizer_step(self, args, state, control, **kwargs):
        if self._measuring() and self._probe is not None:
            self._probe.mark_optimizer_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if not self._measuring():
            return
        probe, self._probe = self._probe, None
        set_recompute_keeps_planes(True)
        local = None
        if probe is not None:
            try:
                local = probe.close()
            except Exception:  # as above
                logger.exception("The checkpointing relaxation could not read its probe")
        # One fixed-size reduction every rank enters; the leading flag marks a rank with no reading.
        width = _HEAD_VALUES + self.num_layers
        failed, *world = rank_max([0, *local] if local is not None else [1] + [0] * width)
        self.unchecked = []
        reading = _reading_from_world(world)
        if failed or reading.tokens <= 0:
            if is_global_main_process():
                logger.warning("Checkpointing stays on every layer: a rank could not measure its first step.")
            return
        # Rows shorter than the declared bound in the measured step: activations grow with the tokens.
        scale = max(1.0, self.token_bound / reading.tokens)
        extras = [int(scale * max(layer - reading.input_bytes, 0)) for layer in reading.layer_bytes]
        device_share = int(self.total_device_bytes * self.budget_fraction) - reading.non_torch
        budget = device_share * _RATIO_SCALE // reading.ratio
        self.unchecked = select_unchecked_layers(
            extras, lambda kept: predict_relaxed_peak(reading, kept, scale) <= budget
        )
        unchecked = set(self.unchecked)
        for index, layer in enumerate(plan_layers(model)):
            layer.gradient_checkpointing = index not in unchecked
        if is_global_main_process():
            gib = 2**30
            kept = sum(extras[index] for index in self.unchecked)
            logger.info(
                f"Checkpointing relaxed at step {state.global_step}: {len(self.unchecked)} of {self.num_layers} layers "
                f"keep their activations ({kept / gib:.2f} of {sum(extras) / gib:.2f} GiB), predicted peak "
                f"{predict_relaxed_peak(reading, kept, scale) / gib:.2f} GiB allocated against a budget of "
                f"{budget / gib:.2f} (forward {reading.forward_peak / gib:.2f}, backward "
                f"{reading.backward_peak / gib:.2f}, optimizer state {reading.state_bytes / gib:.2f}, workspace "
                f"{reading.workspace / gib:.2f})."
            )


def build_checkpointing_relaxation_callback(
    args, training_config, model, parallelism_config: ParallelismConfig, trainer_cls: type, *, multimodal_rows: bool
) -> CheckpointingRelaxationCallback | None:
    """COLLECTIVE when it returns a callback (the world's smallest device): None for a run the relaxation leaves alone,
    which every rank decides alike from the config: checkpointing off, a plan or an explicit policy in charge, or a
    reason the plan refuses a run for, the unpacked rows aside."""
    if not checkpointing_relaxation_enabled() or not torch.cuda.is_available():
        return None
    # One forward per example of at most ``max_length`` tokens, which a trainer promises for itself: a subclass
    # forwarding more rows per step does not inherit the flag.
    if not vars(trainer_cls).get("RELAXES_CHECKPOINTING", False):
        return None
    if getattr(args, "gradient_checkpointing_plan", "off") != "off":
        return None
    max_length = getattr(training_config, "max_length", None)
    batch_size = getattr(training_config, "per_device_train_batch_size", None)
    if not max_length or not batch_size:
        return None
    context = build_plan_context(
        training_config, model, parallelism_config, trainer_cls, packed_rows=True, multimodal_rows=multimodal_rows
    )
    if refusal_reasons(context):
        return None
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    return CheckpointingRelaxationCallback(
        num_layers=context.num_layers,
        token_bound=int(max_length) * int(batch_size),
        total_device_bytes=total_device_bytes,
        budget_fraction=checkpointing_relaxation_budget(),
    )
