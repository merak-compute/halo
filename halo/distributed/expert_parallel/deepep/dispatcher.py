"""The DeepEP token dispatcher, its dispatch/combine autograd functions and their checkpoint-recompute replay."""

from __future__ import annotations

import contextlib
import logging
import sys
import weakref

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.backends import (
    DeepEPBackend,
    build_ep_backend,
    deep_ep,
    deep_ep_available,
    free_all_ep_buffers,
)
from halo.distributed.expert_parallel.deepep.capacity import capacity_scope
from halo.distributed.expert_parallel.shadow_experts import shadow_experts
from halo.env import env_flag, env_int
from halo.kernels.gptoss_expert_ffn import EXPERT_GRAD_QUEUE
from halo.models.gradient_checkpointing import active_recompute_scope, in_backward_pass
from halo.runtime.collectives import barrier
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Dispatchers holding a claim, which teardown drops. Weak, so it follows each rank's garbage collector and never
# decides which buffers are freed or in what order.
_live_dispatchers: weakref.WeakValueDictionary = weakref.WeakValueDictionary()


def _deterministic_dispatch() -> bool:
    """HF's ``Trainer.__init__`` turns torch's deterministic mode on for ``full_determinism``;
    ``HALO_DEEPEP_DETERMINISTIC=1`` asks for DeepEP's prefix-sum token placement alone (a fixed receive order, so the
    experts' weight-gradient sums run in the same row order whatever the arrival timing)."""
    return torch.are_deterministic_algorithms_enabled() or env_flag("HALO_DEEPEP_DETERMINISTIC", False)


def _release_uninitialized_memory_fill() -> None:
    """Switch off ``fill_uninitialized_memory`` under deterministic mode, for the process: DeepEP asserts the two are
    not on together (the fill races its communication-stream allocations)."""
    if torch.are_deterministic_algorithms_enabled() and torch.utils.deterministic.fill_uninitialized_memory:
        torch.utils.deterministic.fill_uninitialized_memory = False
        if is_global_main_process():
            logger.warning(
                "Deterministic algorithms are on with an EP model: setting "
                "torch.utils.deterministic.fill_uninitialized_memory=False for the rest of the process, "
                "which DeepEP's dispatch and combine require under deterministic mode."
            )


# Received rows from which a layer's forward combine is timed for the expert-gradient queue: below it the step is
# bound by the host, and work put before a combine would only delay it.
_SLACK_MIN_ROWS = env_int("HALO_EP_SLACK_MIN_ROWS", 8192)
# What a combine takes with no rank to wait for, in ms: a constant and a share per received row (8x H200, NVLink:
# 1.4 ms at 54k rows of 3,072, 2.2 at 100k).
_COMBINE_BASE_MS = 0.4
_COMBINE_MS_PER_ROW = 2.0e-5


def _record_combine_wait(dispatcher, rows: int):
    """Open a timing of this layer's forward combine when the expert-gradient queue will want it."""
    if rows < _SLACK_MIN_ROWS or not EXPERT_GRAD_QUEUE.byte_budget or EXPERT_GRAD_QUEUE.fill <= 0.0:
        dispatcher.combine_wait = None
        return None
    start = torch.cuda.Event(enable_timing=True)
    start.record()
    return start


def _close_combine_wait(dispatcher, start, rows: int) -> None:
    if start is None:
        return
    end = torch.cuda.Event(enable_timing=True)
    end.record()
    dispatcher.combine_wait = (start, end, rows)


def _fill_combine_slack(dispatcher) -> None:
    """Before a layer's backward combine: run queued expert gradients for as long as the layer's forward combine waited
    on the busiest rank, which this one waits on again now. Every rank's forward ran the same combine, so each fills
    only its own wait and none arrives later than the busiest."""
    wait, dispatcher.combine_wait = getattr(dispatcher, "combine_wait", None), None
    if wait is None or not EXPERT_GRAD_QUEUE.tasks:
        return
    start, end, rows = wait
    if not end.query():
        return
    slack = start.elapsed_time(end) - (_COMBINE_BASE_MS + _COMBINE_MS_PER_ROW * rows)
    EXPERT_GRAD_QUEUE.run_for(slack)


def _mark_beside_transfer(rows: int):
    """Before a backward transfer of ``rows`` received rows goes out: the queue's mark for the pieces that will run
    beside it (:func:`_run_beside_transfer`), from the row count the combine waits are timed at; below it the step is
    bound by the host."""
    if rows < _SLACK_MIN_ROWS:
        return None
    return EXPERT_GRAD_QUEUE.mark_beside()


def _run_beside_transfer(mark, rows: int) -> None:
    """Once the transfer is out: queued expert weight-gradient pieces go to a side stream for about its span, where
    the transfer's kernel leaves most of the device idle."""
    if mark is not None:
        EXPERT_GRAD_QUEUE.run_beside(_COMBINE_BASE_MS + _COMBINE_MS_PER_ROW * rows, mark)


def _dispatch_backward(ctx, grad_recv_x: torch.Tensor, grad_recv_topk_weights) -> tuple[torch.Tensor, torch.Tensor]:
    """The gradient of a dispatch: a combine over the layout cached on ``ctx.handle``."""
    backend = ctx.dispatcher.backend
    shadow_index = getattr(ctx.dispatcher, "shadow_index", None)
    if shadow_index is not None:
        # The layer's expert nodes are done: its shadow's gradients start back to their owners beside the rest of the
        # backward (every rank reaches this point for every layer, in the same order).
        shadow_experts().return_layer(shadow_index)
    # Rows already laid out at the wire's stride go as they are; any other gradient is packed first.
    wire_rows = backend.wire_rows_of(grad_recv_x)
    grad = grad_recv_x.contiguous() if wire_rows is None else wire_rows
    _fill_combine_slack(ctx.dispatcher)
    mark = _mark_beside_transfer(grad.shape[0])
    grad_x, grad_topk_weights = backend.dispatch_backward(grad, grad_recv_topk_weights, ctx.handle)
    _run_beside_transfer(mark, grad.shape[0])
    if grad_x.dtype != ctx.input_dtype:
        grad_x = grad_x.to(ctx.input_dtype)
    return grad_x, grad_topk_weights


def _combine_backward(ctx, grad_combined_x: torch.Tensor) -> torch.Tensor:
    """The gradient of a combine: a dispatch over the layout cached on ``ctx.handle``."""
    grad_combined_x = grad_combined_x.contiguous()
    rows = getattr(ctx, "wire_rows", 0)
    mark = _mark_beside_transfer(rows)
    grad_x = ctx.dispatcher.backend.combine_backward(
        grad_combined_x, ctx.handle, keep_wire_width=getattr(ctx, "wire_width_input", False)
    )
    _run_beside_transfer(mark, rows)
    if grad_x.dtype != ctx.input_dtype:
        grad_x = grad_x.to(ctx.input_dtype)
    return grad_x


class DeepEPDispatchFunction(torch.autograd.Function):
    """DeepEP dispatch; its backward is a combine. The handle and receive counts pass through as non-tensor outputs."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, dispatcher):
        x = x.contiguous()
        topk_idx = topk_idx.contiguous().to(deep_ep().topk_idx_t)
        # DeepEP asserts contiguous float32 top-k weights.
        topk_weights = topk_weights.to(dtype=torch.float32).contiguous()
        recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = dispatcher.backend.dispatch_forward(
            x, topk_idx, topk_weights
        )
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        return recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts

    @staticmethod
    def backward(ctx, grad_recv_x, grad_recv_topk_idx, grad_recv_topk_weights, grad_handle, grad_recv_counts):
        grad_x, grad_topk_weights = _dispatch_backward(ctx, grad_recv_x, grad_recv_topk_weights)
        return grad_x, None, grad_topk_weights, None


class DeepEPCombineFunction(torch.autograd.Function):
    """DeepEP combine; its backward is a dispatch reusing the layout ``handle`` carries."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, topk_weights: torch.Tensor, handle: object, dispatcher):
        x = x.contiguous()
        topk_weights = topk_weights.to(dtype=torch.float32).contiguous()
        started = _record_combine_wait(dispatcher, x.shape[0])
        combined_x = dispatcher.backend.combine_forward(x, topk_weights, handle)
        _close_combine_wait(dispatcher, started, x.shape[0])
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        # Rows handed over at the wire's width take their gradient back at that width.
        ctx.wire_width_input = x.shape[-1] != dispatcher.hidden_dim
        ctx.wire_rows = x.shape[0]
        return combined_x

    @staticmethod
    def backward(ctx, grad_combined_x):
        return _combine_backward(ctx, grad_combined_x), None, None, None


class ReplayDispatchFunction(torch.autograd.Function):
    """A dispatch replayed from its cached results during the GC recompute; its backward is the combine."""

    @staticmethod
    def forward(
        ctx,
        x,
        topk_idx,
        topk_weights,
        dispatcher,
        cached_recv_x,
        cached_recv_topk_idx,
        cached_recv_topk_weights,
        cached_handle,
    ):
        ctx.dispatcher = dispatcher
        ctx.handle = cached_handle
        ctx.input_dtype = x.dtype
        return cached_recv_x, cached_recv_topk_idx, cached_recv_topk_weights, cached_handle

    @staticmethod
    def backward(ctx, grad_recv_x, grad_recv_topk_idx, grad_recv_topk_weights, grad_handle):
        grad_x, grad_topk_weights = _dispatch_backward(ctx, grad_recv_x, grad_recv_topk_weights)
        return grad_x, None, grad_topk_weights, None, None, None, None, None


class ReplayCombineFunction(torch.autograd.Function):
    """A combine replayed from its cached result during the GC recompute; its backward is the dispatch."""

    @staticmethod
    def forward(ctx, x, topk_weights, handle, dispatcher, cached_combined_x):
        ctx.dispatcher = dispatcher
        ctx.handle = handle
        ctx.input_dtype = x.dtype
        return cached_combined_x

    @staticmethod
    def backward(ctx, grad_combined_x):
        return _combine_backward(ctx, grad_combined_x), None, None, None, None


class DeepEPDispatcher:
    """One MoE layer's token dispatcher. At ``ep_size <= 1`` every expert is local (and DeepEP cannot run), so dispatch
    and combine are the identity and no backend is built."""

    def __init__(self, ep_config: EPConfig, num_experts: int, hidden_dim: int):
        self.ep_config = ep_config
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        # Under expert TP each ETP group dispatches within its own sub-EP group; without it this is the EP group.
        self.dispatch_group = ep_config.dispatch_ep_group
        self.ep_size = ep_config.ep_size
        self.spans_domains = ep_config.spans_domains
        self._noop = self.ep_size <= 1
        self._live = False
        self.backend: DeepEPBackend | None = None

        if self._noop:
            if is_global_main_process():
                logger.info(f"DeepEPDispatcher (noop): all experts local, ep_size={self.ep_size}")
            return
        if not deep_ep_available():
            raise ImportError(
                "DeepEP is required for Expert Parallelism but is not installed. "
                "See agent-docs/infrastructure/deepep.md for installation instructions."
            )
        self.backend = build_ep_backend(self, ep_config.ep_buffer_backend)

    @property
    def wire_hidden(self) -> int:
        """The row width the backend moves: the hidden width, or the width it pads rows to. A combine takes rows
        already at that width as they are."""
        return self.hidden_dim if self.backend is None else self.backend.wire_hidden

    def dispatch(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor, *, owner: nn.Module):
        """Dispatch tokens to their experts' ranks →
        ``(recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts)``; the identity in no-op mode. In a recompute
        scope the original pass caches its results under ``owner`` and the recompute replays them, since a second
        DeepEP dispatch invalidates the original backward's handle and corrupts every gradient."""
        if self._noop:
            return x, topk_idx, topk_weights, None, None
        scope = active_recompute_scope()
        if scope is None and owner.training and in_backward_pass():
            raise RuntimeError(
                f"{type(owner).__name__}: training forward inside backward with no EP checkpoint "
                f"scope — gradient checkpointing was re-enabled without install_recompute_scopes "
                f"(TRL's disable_gradient_checkpointing context manager re-installs a bare "
                f"checkpoint on exit). A second DeepEP dispatch here corrupts every gradient."
            )
        slot = scope.slot(owner, "dispatch") if scope is not None else None
        if scope is not None and scope.is_recompute:
            replayed = ReplayDispatchFunction.apply(
                x,
                topk_idx,
                topk_weights,
                self,
                slot["recv_x"],
                slot["recv_topk_idx"],
                slot["recv_topk_weights"],
                slot["handle"],
            )
            return (*replayed, slot["recv_counts"])
        self._ensure_buffer(x.shape[0], topk_idx.shape[1])
        recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = DeepEPDispatchFunction.apply(
            x, topk_idx, topk_weights, self
        )
        if slot is not None:
            # Detached aliases, not clones: DeepEP's copy epilogue lands every result in an allocator-owned
            # tensor (never a view of the shared arena) and nothing downstream writes into them in place.
            slot.update(
                recv_x=recv_x.detach(),
                recv_topk_idx=recv_topk_idx.detach() if recv_topk_idx is not None else None,
                recv_topk_weights=recv_topk_weights.detach() if recv_topk_weights is not None else None,
                handle=handle,
                recv_counts=recv_counts,
            )
        return recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts

    def _ensure_buffer(self, num_tokens: int, num_topk: int) -> None:
        """COLLECTIVE over the EP group."""
        _release_uninitialized_memory_fill()
        self.backend.ensure(num_tokens, num_topk, deterministic=_deterministic_dispatch())
        if not self._live:
            _live_dispatchers[id(self)] = self
            self._live = True

    def combine(
        self, x: torch.Tensor, topk_weights: torch.Tensor, handle: object, *, owner: nn.Module
    ) -> torch.Tensor:
        """Combine expert outputs back to their tokens' positions; the identity in no-op mode. Replayed under
        ``owner`` in a recompute like :meth:`dispatch`, since the combine writes the same shared buffer."""
        if self._noop:
            return x
        scope = active_recompute_scope()
        if scope is None:
            return DeepEPCombineFunction.apply(x, topk_weights, handle, self)
        slot = scope.slot(owner, "combine")
        if scope.is_recompute:
            return ReplayCombineFunction.apply(x, topk_weights, handle, self, slot["combined"])
        combined = DeepEPCombineFunction.apply(x, topk_weights, handle, self)
        slot["combined"] = combined.detach()
        return combined

    def destroy(self, *, free_buffer: bool = True) -> None:
        """Drop this layer's claim (idempotent). With ``free_buffer``, COLLECTIVE over the EP group: freed once no
        layer on any rank claims it, so call only from a rank-synchronized point."""
        if not self._live:
            return
        self._live = False  # first, against re-entry
        _live_dispatchers.pop(id(self), None)
        self.backend.destroy(free_buffer=free_buffer)

    def __del__(self, _is_finalizing=sys.is_finalizing):
        # Interpreter teardown can clear this module's globals before the finalizer runs, so the
        # shutdown probe is bound as a default; past it the CUDA context may already be gone.
        if _is_finalizing():
            return
        # Drop the claim only: freeing is a collective, and the garbage collector fires at a moment no
        # other rank agrees on. destroy_all_dispatchers() frees what this leaves, at a barriered teardown.
        with contextlib.suppress(Exception):
            self.destroy(free_buffer=False)


def destroy_all_dispatchers() -> None:
    """COLLECTIVE over the world. Free every DeepEP buffer; call before ``dist.destroy_process_group()``, as Gin frees
    through the group communicator (after it, ``cudaErrorIllegalAddress``). The leading barrier aligns ranks after
    rank-asymmetric work under the process-group timeout, instead of the device-side
    ``HALO_DEEPEP_GPU_TIMEOUT_SECONDS`` spin of ``buffer.destroy()``; a MoE-less pipeline stage enters it too.
    Dispatchers only drop claims and arenas free in build order, since live dispatchers depend on each rank's GC and a
    free on the last claim would spin ranks in different barriers."""
    barrier()
    for dispatcher in list(_live_dispatchers.values()):
        dispatcher.destroy(free_buffer=False)
    free_all_ep_buffers()
    # The capacity entries hold their EP groups, which would pin every communicator past teardown.
    capacity_scope.clear()
