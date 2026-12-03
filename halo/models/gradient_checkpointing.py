"""Recompute scopes shared by an activation checkpoint's two passes, and the gradient-checkpointing enable that
installs them. A scope makes the pass count an exact recompute signal and lets a layer replay first-pass results. Also
the input a reentrant checkpoint needs for its layer's trainable parameters to take a gradient, and the forward
replacement that keeps a transformers layer checkpointing."""

from __future__ import annotations

import functools
import inspect
import logging
import threading
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.utils.checkpoint
from torch.utils._pytree import tree_leaves
from torch.utils.checkpoint import CheckpointFunction
from transformers.modeling_layers import GradientCheckpointingLayer

logger = logging.getLogger(__name__)

_local = threading.local()


def _stack() -> list[RecomputeScope]:
    """Per thread, as the recompute pass runs on an autograd engine thread."""
    stack = getattr(_local, "stack", None)
    if stack is None:
        stack = _local.stack = []
    return stack


class RecomputeScope:
    """``slot(owner, name)`` hands out that owner's cache dict in call order within the pass: the first pass creates
    slots, the recompute re-reads them positionally. Keyed by checkpoint frame, as a 1F1B pipeline schedule keeps
    several microbatches in flight and the non-reentrant checkpoint runs both passes with grad enabled."""

    __slots__ = ("_slots", "_cursors", "_pass", "grad_enabled", "output_grads")

    def __init__(self):
        self._slots: dict[tuple[int, str], list[dict]] = {}
        self._cursors: dict[tuple[int, str], int] = {}
        self._pass = 0
        # Read before the checkpoint's internal no_grad, so this tells a training microbatch from a no_grad reference
        # or eval forward through the same checkpointed block.
        self.grad_enabled = torch.is_grad_enabled()
        # During a recompute run by :class:`_GradAwareCheckpoint`: the gradients of the checkpoint's outputs, which the
        # backward that follows the recompute starts from.
        self.output_grads: tuple | None = None

    def slots_of(self, owner: object, name: str) -> list[dict]:
        """Every slot ``owner`` filled under ``name`` in the first pass, in call order, without moving the cursor."""
        return self._slots.get((id(owner), name), [])

    @property
    def is_recompute(self) -> bool:
        return self._pass > 1

    def slot(self, owner: object, name: str) -> dict:
        key = (id(owner), name)
        index = self._cursors.get(key, 0)
        self._cursors[key] = index + 1
        slots = self._slots.setdefault(key, [])
        if index == len(slots):
            if self.is_recompute:
                raise RuntimeError(
                    f"{type(owner).__name__}: checkpoint recompute reached call {index + 1} of "
                    f"'{name}' but the original forward made only {len(slots)} — the recompute took "
                    f"a different path than the forward it must reproduce."
                )
            slots.append({})
        return slots[index]

    def __enter__(self) -> RecomputeScope:
        self._pass += 1
        self._cursors.clear()
        _stack().append(self)
        return self

    def __exit__(self, *exc_info) -> bool:
        _stack().pop()
        # The last pass that reads the slots; the reentrant checkpoint keeps this scope until the loss is dropped, and
        # with it every layer's replay cache, DeepEP receive buffers included.
        if self.is_recompute:
            self._slots.clear()
        return False


def current_graph_task() -> int:
    """``-1`` outside backward."""
    return torch._C._current_graph_task_id()


def in_backward_pass() -> bool:
    """A training forward reaching a layer here is a checkpoint recompute (the signal torch's FSDP2 uses)."""
    return current_graph_task() != -1


def active_recompute_scope() -> RecomputeScope | None:
    stack = _stack()
    return stack[-1] if stack else None


def counts_toward_expert_load() -> bool:
    """Inside a scope, the original pass of a grad-driven invocation; outside one, a grad-enabled pass, as a frozen
    reference forward would skew the balance. The scope's outer grad mode is read, as the reentrant checkpoint runs its
    original forward under ``no_grad``."""
    scope = active_recompute_scope()
    if scope is not None:
        return scope.grad_enabled and not scope.is_recompute
    return torch.is_grad_enabled()


class _GradAwareCheckpoint(CheckpointFunction):
    """torch's reentrant checkpoint, whose backward hands the gradients of the outputs to the recompute's scope before
    it reruns the forward: a layer can then start work that reads only them (an EP layer's combine backward, a
    dispatch on DeepEP's stream) beside its own recompute. Everything else is torch's."""

    @staticmethod
    def backward(ctx, *args):
        scope = getattr(ctx.run_function, "_halo_scope", None)
        if scope is not None:
            scope.output_grads = args
        try:
            return CheckpointFunction.backward(ctx, *args)
        finally:
            if scope is not None:
                scope.output_grads = None


def _plain_reentrant_checkpoint(inner: Callable) -> bool | None:
    """``preserve_rng_state`` where ``inner`` is ``torch.utils.checkpoint.checkpoint`` bound to ``use_reentrant=True``
    and nothing :class:`_GradAwareCheckpoint` would skip; else None."""
    if not isinstance(inner, functools.partial) or inner.func is not torch.utils.checkpoint.checkpoint or inner.args:
        return None
    keywords = dict(inner.keywords)
    if keywords.pop("use_reentrant", None) is not True:
        return None
    preserve = keywords.pop("preserve_rng_state", True)
    return None if keywords else bool(preserve)


def scoped_checkpoint_func(inner: Callable) -> Callable:
    """Wrapping the installed function keeps the checkpoint kwargs the model resolved, ``use_reentrant`` above all."""
    if getattr(inner, "_ep_scoped", False):
        return inner
    from halo.env import recompute_output_grads_enabled  # noqa: PLC0415

    preserve_rng = _plain_reentrant_checkpoint(inner) if recompute_output_grads_enabled() else None

    @functools.wraps(inner)
    def scoped(function: Callable, *args, **kwargs):
        scope = RecomputeScope()

        def in_scope(*call_args, **call_kwargs):
            with scope:
                return function(*call_args, **call_kwargs)

        if preserve_rng is not None and not kwargs and torch.is_grad_enabled():
            in_scope._halo_scope = scope
            return _GradAwareCheckpoint.apply(in_scope, preserve_rng, *args)
        return inner(in_scope, *args, **kwargs)

    scoped._ep_scoped = True
    return scoped


def install_recompute_scopes(model) -> int:
    """Run after the model's own ``gradient_checkpointing_enable``. Returns the checkpoint functions now scoped,
    already-scoped ones included, so a caller re-enabling GC can tell scopes in place from no checkpoint function."""
    installed = 0
    for module in model.modules():
        inner = getattr(module, "_gradient_checkpointing_func", None)
        if inner is None:
            continue
        module._gradient_checkpointing_func = scoped_checkpoint_func(inner)
        installed += 1
    return installed


def _split_enable_kwargs(
    gradient_checkpointing_kwargs: dict | None, every_n_layers: int = 1, offload: bool = False
) -> tuple[dict | None, int, bool]:
    """Left in the checkpoint kwargs they would reach ``torch.utils.checkpoint`` and fail the first recompute (TRL's
    re-enable passes the args dict unchanged)."""
    kwargs = dict(gradient_checkpointing_kwargs or {})
    every_n_layers = kwargs.pop("every_n_layers", every_n_layers)
    offload = kwargs.pop("offload", offload)
    return kwargs or None, every_n_layers, offload


def _scoped_enable(model: nn.Module, enable: Callable, kwargs_name: str) -> Callable:
    """``enable`` followed by the scope install, taking the checkpoint kwargs first or as ``kwargs_name``."""

    @functools.wraps(enable)
    def enable_with_scopes(checkpointing_kwargs=None, every_n_layers: int = 1, offload: bool = False, **named):
        checkpointing_kwargs = named.pop(kwargs_name, checkpointing_kwargs)
        kwargs, every_n_layers, offload = _split_enable_kwargs(checkpointing_kwargs, every_n_layers, offload)
        result = enable(**{kwargs_name: kwargs}, every_n_layers=every_n_layers, offload=offload, **named)
        install_recompute_scopes(model)
        return result

    enable_with_scopes._ep_scoped = True
    return enable_with_scopes


def _rescope_on_reenable(model: nn.Module) -> None:
    """A re-enable installs HF's bare checkpoint function, and online GRPO re-enables every step. Both spellings are
    wrapped: TRL calls ``gradient_checkpointing_enable``, transformers' Trainer ``activation_checkpointing_enable``."""
    for method, kwargs_name in (
        ("gradient_checkpointing_enable", "gradient_checkpointing_kwargs"),
        ("activation_checkpointing_enable", "activation_checkpointing_kwargs"),
    ):
        enable = getattr(model, method, None)
        if enable is not None and not getattr(enable, "_ep_scoped", False):
            setattr(model, method, _scoped_enable(model, enable, kwargs_name))


def enable_scoped_gradient_checkpointing(model: nn.Module, *, gradient_checkpointing_kwargs: dict) -> None:
    """An EP layer replays its DeepEP dispatch/combine from the scope, as a fresh all-to-all in the recompute would
    invalidate the handle the first pass's backward still holds."""
    if not hasattr(model, "gradient_checkpointing_enable"):
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__} has no "
            f"gradient_checkpointing_enable(): the EP path has already disabled HF Trainer's own GC "
            f"setup, so returning here would train with NO gradient checkpointing at the memory "
            f"profile of a run that asked for it. Disable gradient_checkpointing for this model."
        )

    kwargs, every_n_layers, offload = _split_enable_kwargs(gradient_checkpointing_kwargs)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs=kwargs, every_n_layers=every_n_layers, offload=offload
    )
    scoped = install_recompute_scopes(model)
    if scoped == 0:
        raise RuntimeError(
            f"gradient_checkpointing=True but {type(model).__name__}.gradient_checkpointing_enable() "
            f"installed no checkpoint function: EP's dispatch replay hangs off that function, so the "
            f"run would issue a second DeepEP dispatch inside backward and corrupt every gradient."
        )
    _rescope_on_reenable(model)
    _install_keep_plan(model)
    logger.info(
        f"Gradient checkpointing enabled on {scoped} modules (kwargs={kwargs}, every_n_layers={every_n_layers})"
    )


def patch_layer_forward(owner: type, forward: Callable) -> None:
    """Replace ``owner.forward`` with ``forward``. transformers checkpoints a ``GradientCheckpointingLayer`` inside the
    wrapper its ``__init_subclass__`` puts around the class's ``forward``, and only while that wrapper is the class's
    outermost ``forward``. A bare replacement on such a layer therefore runs it unchecked with no error, so the
    replacement is wrapped the same way, and the wrapper it replaces passes through as an inner one."""
    owner.forward = forward
    if issubclass(owner, GradientCheckpointingLayer):
        GradientCheckpointingLayer.__init_subclass__.__func__(owner)


def _declares_non_reentrant(checkpoint_func: Callable) -> bool:
    """Read through :func:`scoped_checkpoint_func` to the ``partial`` transformers installs. A function that declares
    nothing counts as reentrant, as the input it then gets changes no gradient under a non-reentrant one."""
    while (wrapped := getattr(checkpoint_func, "__wrapped__", None)) is not None:
        checkpoint_func = wrapped
    return getattr(checkpoint_func, "keywords", {}).get("use_reentrant") is False


def _with_gradient_carrying_input(layer: GradientCheckpointingLayer, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """A reentrant checkpoint's outputs carry a gradient only if a positional input does. transformers' input-grad hook
    gives that to the text embedding and to a tower declaring ``get_input_embeddings``; any other layer behind frozen
    modules, a tower block behind its patch embedding above all, would keep its trainable parameters at no gradient, and
    a frozen one would drop a gradient arriving in another argument. A hidden state passed by keyword moves to the
    positional slot it names, and a detached alias leaves the caller's tensor out of the graph. A layer with nothing
    trainable and no gradient arriving takes no new input."""
    if any(isinstance(arg, torch.Tensor) and arg.requires_grad for arg in args):
        return args, kwargs
    if _declares_non_reentrant(layer._gradient_checkpointing_func):
        return args, kwargs
    if not args:
        first_parameter = next(iter(inspect.signature(layer.forward).parameters), None)
        if isinstance(kwargs.get(first_parameter), torch.Tensor):
            args = (kwargs[first_parameter],)
            kwargs = {name: value for name, value in kwargs.items() if name != first_parameter}
            if args[0].requires_grad:
                return args, kwargs
    arriving = any(isinstance(leaf, torch.Tensor) and leaf.requires_grad for leaf in tree_leaves((args, kwargs)))
    if not arriving and not any(param.requires_grad for param in layer.parameters()):
        return args, kwargs
    for index, arg in enumerate(args):
        if isinstance(arg, torch.Tensor) and arg.is_floating_point():
            return (*args[:index], arg.detach().requires_grad_(), *args[index + 1 :]), kwargs
    raise ValueError(
        f"{type(layer).__name__} trains or takes a gradient under reentrant gradient checkpointing, and takes no "
        f"floating tensor as its first argument or positionally, so its checkpoint's outputs could carry no gradient. "
        f"Pass its hidden state positionally, or train it without gradient checkpointing."
    )


_stock_layer_call = GradientCheckpointingLayer.__call__


@functools.wraps(_stock_layer_call)
def _call_with_gradient_carrying_input(self, *args, **kwargs):
    if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
        if keeps_activations(self, args, kwargs):
            # transformers checkpoints inside the wrapper around ``forward``, which reads this flag per call.
            self.gradient_checkpointing = False
            try:
                return _stock_layer_call(self, *args, **kwargs)
            finally:
                self.gradient_checkpointing = True
        args, kwargs = _with_gradient_carrying_input(self, args, kwargs)
    return _stock_layer_call(self, *args, **kwargs)


class KeepPlan:
    """Which checkpointed layers of a Nemotron-H stack keep their activations at a step's token count, instead of
    recomputing their forward in the backward. Decided from the token count alone, so every rank decides alike and
    the collectives a recompute or a backward issues stay paired. The attention layers go first, then the MoE layers,
    then the Mamba layers: the order of recompute time saved per byte kept.

    The memory model is the 8x H100 EP8 full fine-tune of Lightning with the lean expert FFN, measured as peak
    allocated GiB: with the whole stack checkpointed 44.3 at 16,384 tokens a rank and 52.3 at 3 x 8,192, so about
    29 GiB of weights, optimizer state and gathered parameters under 0.98 MiB a token of checkpoints and replay
    caches; with every layer kept 46.2 at 4,096 tokens, so 3.3 MiB a token for the 52 layers together. At 16,384
    tokens a kept attention layer held 24 KB a token and saved 4.9 ms, a kept MoE layer 50 KB and 3.3 ms; the Mamba
    layers hold the rest, about 85 KB each. The shares below carry a margin. Reserved memory ran 8.5 to 12.5 GiB
    over allocated (69.2 GiB at 7 x 4,096 with 56.7 allocated), which is what bounds the budget."""

    PERSISTENT_GIB = 29.0
    CHECKPOINTED_BYTES_PER_TOKEN = 1.02 * 2**20
    KEEP_BYTES_PER_TOKEN = {"full_attention": 28e3, "moe": 52e3}
    OTHER_BYTES_PER_TOKEN = 95e3
    ORDER = ("full_attention", "moe")
    # Up to about 20k tokens a rank the reserved-over-allocated gap stays small (16,384 x 1 peaked at 55-56 GiB
    # allocated, 68.6 reserved, with the bf16 router logits holding no fp32 copy): 4 GiB more, and a kept MoE layer
    # costed at what it holds there (41 KB a token, agent-0's measure). Longer rows keep the model above.
    SHORT_ROW_TOKENS = 20480
    SHORT_ROW_EXTRA_GIB = 4.0
    SHORT_ROW_KEEP_BYTES_PER_TOKEN = {"moe": 41e3}

    def __init__(self, counts: dict[object, int], budget_gib: float):
        self.counts = counts
        self.budget_gib = budget_gib
        self._cache: dict[int, dict[object, int]] = {}

    def kept(self, tokens: int) -> dict[object, int]:
        plan = self._cache.get(tokens)
        if plan is None:
            plan = self._cache[tokens] = self._plan(tokens)
            logger.info(f"Keep plan at {tokens} tokens a rank: {plan} of {self.counts}")
        return plan

    def _plan(self, tokens: int) -> dict[object, int]:
        from halo.env import gc_keep_order  # noqa: PLC0415

        short = tokens <= self.SHORT_ROW_TOKENS
        budget = self.budget_gib - self.PERSISTENT_GIB - tokens * self.CHECKPOINTED_BYTES_PER_TOKEN / 2**30
        budget += self.SHORT_ROW_EXTRA_GIB if short else 0.0
        keep_bytes = {**self.KEEP_BYTES_PER_TOKEN, **(self.SHORT_ROW_KEEP_BYTES_PER_TOKEN if short else {})}
        plan: dict[object, int] = {}
        rank = {kind: position for position, kind in enumerate(gc_keep_order(self.ORDER))}
        for kind in sorted(self.counts, key=lambda kind: rank.get(kind, len(rank))):
            cost = tokens * keep_bytes.get(kind, self.OTHER_BYTES_PER_TOKEN) / 2**30
            keep = 0 if budget <= 0 else min(self.counts[kind], int(budget // cost))
            plan[kind] = keep
            budget -= keep * cost
        return plan


def keeps_activations(layer: nn.Module, args: tuple, kwargs: dict) -> bool:
    """Whether this training call runs ``layer`` without its checkpoint, keeping its activations for the backward."""
    plan: KeepPlan | None = getattr(layer, "_halo_keep_plan", None)
    if plan is None:
        return False
    hidden = args[0] if args and isinstance(args[0], torch.Tensor) else kwargs.get("hidden_states")
    if not isinstance(hidden, torch.Tensor) or hidden.dim() < 2:
        return False
    tokens = hidden.numel() // hidden.shape[-1]
    kind = getattr(layer, "block_type", None)
    return layer._halo_kind_index < plan.kept(tokens).get(kind, 0)


def _install_keep_plan(model: nn.Module) -> None:
    """Index each checkpointing layer among the layers of its block type, in forward order, and hand them one
    :class:`KeepPlan`, for a Nemotron-H stack on a CUDA device with a budget (``HALO_GC_KEEP_BUDGET_GIB``)."""
    from halo.env import gc_keep_budget_gib  # noqa: PLC0415

    layers = [module for module in model.modules() if isinstance(module, GradientCheckpointingLayer)]
    if not layers or not all(hasattr(layer, "block_type") for layer in layers):
        return
    if getattr(getattr(model, "config", None), "model_type", None) != "nemotron_h" or not torch.cuda.is_available():
        return
    budget = gc_keep_budget_gib(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**30)
    if budget <= 0:
        return
    counts: dict[object, int] = {}
    for layer in layers:
        layer._halo_kind_index = counts.get(layer.block_type, 0)
        counts[layer.block_type] = layer._halo_kind_index + 1
    plan = KeepPlan(counts, budget)
    for layer in layers:
        layer._halo_keep_plan = plan
    logger.info(f"Checkpointed layers keep their activations within {budget:.1f} GiB a rank: {counts}")


# At import, as every trainer imports this module and every transformers layer that checkpoints itself runs this call.
GradientCheckpointingLayer.__call__ = _call_with_gradient_carrying_input
