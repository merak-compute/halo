"""Gradient all-reduce primitives for every post-backward sync path."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import NamedTuple

import torch
import torch.distributed as dist

from halo.env import env_positive_int
from halo.runtime.collectives import collective_device

# Flat-buffer cap for bucketed reduction: bounds the transient cat allocation while keeping collectives few.
GRAD_BUCKET_MB = env_positive_int("HALO_GRAD_BUCKET_MB", 256)
BUCKET_MAX_BYTES = GRAD_BUCKET_MB * 1024 * 1024
# Buckets in flight: after backward the only latency to hide is the sweep's own framing (cat, fp32
# upcast, scatter-back). Peak transient is this many flat buffers, 3x under ``fp32`` (bf16 flat + upcast).
BUCKET_MAX_INFLIGHT = 2


class _PendingChunk(NamedTuple):
    """One chunk's in-flight all-reduce: ``buf`` is ``flat`` or its fp32 upcast; ``scatter`` marks a
    concatenated ``flat`` that must be copied back into ``bucket``."""

    bucket: list[torch.Tensor]
    flat: torch.Tensor
    buf: torch.Tensor
    work: dist.Work
    scatter: bool


def _scale_and_write_back(buf: torch.Tensor, target: torch.Tensor, divisor: float | None) -> None:
    if divisor is not None:
        buf.div_(divisor)
    if buf is not target:
        target.copy_(buf)


def reduce_grad(
    grad: torch.Tensor,
    *,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    divisor: float | None = None,
    group: dist.ProcessGroup | None = None,
    fp32: bool = False,
) -> None:
    """All-reduce a gradient in place over ``group``, then divide by ``divisor`` if given. ``fp32`` reduces an fp32
    copy (FSDP2's ``reduce_dtype=fp32``), since a bf16 reduce loses ~10^4x precision."""
    t = grad if grad.is_contiguous() else grad.contiguous()
    buf = t.float() if fp32 and t.dtype != torch.float32 else t
    dist.all_reduce(buf, op=op, group=group)
    _scale_and_write_back(buf, t, divisor)
    if t is not grad:
        grad.copy_(t)


class SumAcrossGroup(torch.autograd.Function):
    """In-place SUM all-reduce in forward, identity backward, for a partial output each rank of ``group`` holds a share
    of (a rowwise TP linear's, expert-TP's combined MoE output). Hand it a tensor nothing else reads."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group):
        dist.all_reduce(x, group=group)
        ctx.mark_dirty(x)
        return x

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class SumGradAcrossGroup(torch.autograd.Function):
    """Identity forward; SUM all-reduce of the gradient in backward, for an activation whose consumers are sharded over
    ``group`` (expert-TP's MoE input, TP's MLA rope rows). A hook on the weight would re-reduce per micro-step."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, group):
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous()
        reduce_grad(grad, group=ctx.group)
        return grad, None


def agree_grad_presence(
    params: list[torch.nn.Parameter], group: dist.ProcessGroup | None = None
) -> list[torch.nn.Parameter]:
    """COLLECTIVE over ``group``: the ``params`` some rank has a gradient for, zero-filled where absent; the rest keep
    ``grad is None``. Grad presence is rank-local (a router tie-break, a text-only batch), so a sweep reducing only its
    own grads would skip a collective its peers enter. ``params`` must be the same list on every rank."""
    if not params:
        return []
    local = [p.grad is not None for p in params]
    device = collective_device()
    full = all(local)
    present = (
        torch.ones(len(params), dtype=torch.uint8, device=device)
        if full
        else torch.tensor(local, dtype=torch.uint8, device=device)
    )
    dist.all_reduce(present, op=dist.ReduceOp.MAX, group=group)
    if full:
        return list(params)
    entering = []
    for param, any_rank_has_grad in zip(params, present.tolist(), strict=True):
        if any_rank_has_grad:
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            entering.append(param)
    return entering


def _launch_flat_chunk(
    bucket: list[torch.Tensor], *, op: dist.ReduceOp, group: dist.ProcessGroup | None, fp32: bool
) -> _PendingChunk:
    """Flatten one same-dtype chunk and start its all-reduce. A lone contiguous gradient (a fused expert above the
    bucket cap) reduces in its own storage, since ``torch.cat`` would cost two full copies."""
    if len(bucket) == 1 and bucket[0].is_contiguous():
        flat, scatter = bucket[0].view(-1), False
    else:
        flat, scatter = torch.cat([g.reshape(-1) for g in bucket]), True
    buf = flat.float() if fp32 and flat.dtype != torch.float32 else flat
    work = dist.all_reduce(buf, op=op, group=group, async_op=True)
    return _PendingChunk(bucket, flat, buf, work, scatter)


def _finish_flat_chunk(pending: _PendingChunk, *, divisor: float | None) -> None:
    pending.work.wait()
    _scale_and_write_back(pending.buf, pending.flat, divisor)
    if not pending.scatter:
        return
    offset = 0
    for g in pending.bucket:
        n = g.numel()
        g.copy_(pending.flat[offset : offset + n].view_as(g))
        offset += n


def _bucket_chunks(grads: list[torch.Tensor]) -> list[list[torch.Tensor]]:
    """``grads`` in chunks of one dtype each, in order, of at most :data:`BUCKET_MAX_BYTES`."""
    by_dtype: dict[torch.dtype, list[torch.Tensor]] = defaultdict(list)
    for grad in grads:
        by_dtype[grad.dtype].append(grad)
    chunks: list[list[torch.Tensor]] = []
    for dtype in sorted(by_dtype, key=str):
        itemsize = torch.empty(0, dtype=dtype).element_size()
        max_numel = max(1, BUCKET_MAX_BYTES // itemsize)
        chunk: list[torch.Tensor] = []
        chunk_numel = 0
        for grad in by_dtype[dtype]:
            # A param above the cap forms its own chunk, never split, so offsets align.
            if chunk and chunk_numel + grad.numel() > max_numel:
                chunks.append(chunk)
                chunk, chunk_numel = [], 0
            chunk.append(grad)
            chunk_numel += grad.numel()
        if chunk:
            chunks.append(chunk)
    return chunks


class EarlyGradReducer:
    """Bucketed all-reduces started while a backward is still running, for gradients that are final before it ends.

    A layer hands over its parameters once nothing later in the backward adds to their gradients
    (:meth:`add_layer`); every ``layers_per_launch`` layers their gradients go out as :func:`reduce_grads_bucketed`
    would send them (the same flat buffer, ``fp32`` upcast, collective, divide and write-back per element), without
    the compute stream waiting: the transfer runs beside the layers still to run backward. The chunks in flight are
    written back when the next ones launch, by which time the transfer has finished, and the rest in
    :meth:`finish`, which the post-backward sweep calls and which names the gradients already reduced.

    Every rank must arm alike and hand over the same layers in the same order: the launches are collectives. A
    parameter without a gradient gets a zero one, as :func:`agree_grad_presence` gives it wherever a peer holds one."""

    def __init__(self):
        self._config: tuple | None = None
        self._waiting: list[torch.Tensor] = []
        self._waiting_layers = 0
        self._seen_layers = 0
        self._inflight: list[_PendingChunk] = []
        self._reduced: list[torch.Tensor] = []

    @property
    def armed(self) -> bool:
        return self._config is not None

    def arm(
        self,
        *,
        op: dist.ReduceOp,
        divisor: float | None,
        group: dist.ProcessGroup | None,
        fp32: bool,
        total_layers: int,
        layers_per_launch: int,
    ) -> None:
        """Start a step: a state left by a step that never reached :meth:`finish` is completed and dropped first."""
        self.finish()
        self._config = (op, divisor, group, fp32, total_layers, max(1, layers_per_launch))

    def add_layer(self, params: list[torch.nn.Parameter]) -> None:
        if self._config is None:
            return
        _op, _divisor, _group, _fp32, total_layers, layers_per_launch = self._config
        for param in params:
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            self._waiting.append(param.grad)
        self._waiting_layers += 1
        self._seen_layers += 1
        if self._waiting_layers >= layers_per_launch or self._seen_layers >= total_layers:
            self._launch()

    def _launch(self) -> None:
        op, _divisor, group, fp32, _total, _per_launch = self._config
        # The chunks launched a few layers ago have arrived by now: their write-back waits on nothing.
        self._finish_inflight()
        with torch.profiler.record_function("grad_sync.reduce_early"):
            for chunk in _bucket_chunks(self._waiting):
                self._inflight.append(_launch_flat_chunk(chunk, op=op, group=group, fp32=fp32))
        self._reduced.extend(self._waiting)
        self._waiting = []
        self._waiting_layers = 0

    def _finish_inflight(self) -> None:
        divisor = self._config[1]
        for pending in self._inflight:
            _finish_flat_chunk(pending, divisor=divisor)
        self._inflight = []

    def finish(self) -> set[int]:
        """COLLECTIVE wait. Write back what is in flight and disarm; returns the ``id`` of every gradient tensor
        reduced since :meth:`arm` (held until here, so no id was reused). Gradients handed over but not launched are
        left to the caller's own reduce."""
        if self._config is None:
            return set()
        self._finish_inflight()
        reduced = {id(grad) for grad in self._reduced}
        self._config = None
        self._waiting, self._reduced = [], []
        self._waiting_layers = self._seen_layers = 0
        return reduced


# One per process: the EP layers hand their parameters to it from their backward, the trainer arms and finishes it.
early_grad_reducer = EarlyGradReducer()


def reduce_grads_bucketed(
    grads: list[torch.Tensor],
    *,
    op: dist.ReduceOp = dist.ReduceOp.SUM,
    divisor: float | None = None,
    group: dist.ProcessGroup | None = None,
    fp32: bool = False,
    while_in_flight: Callable[[], None] | None = None,
) -> None:
    """Reduce many gradients in few collectives per dtype, numerically identical to :func:`reduce_grad` per tensor.
    Every rank of ``group`` must pass matching shapes in the same order so chunk boundaries line up.
    ``while_in_flight`` runs once, after the first collectives are launched and before any is waited on (or at once
    without gradients): device work it queues that reads none of ``grads`` runs beside the transfer."""
    if not grads:
        if while_in_flight is not None:
            while_in_flight()
        return
    chunks = _bucket_chunks(grads)

    with torch.profiler.record_function("grad_sync.reduce_bucketed"):
        inflight: list[_PendingChunk] = []
        for chunk in chunks:
            inflight.append(_launch_flat_chunk(chunk, op=op, group=group, fp32=fp32))
            if len(inflight) >= BUCKET_MAX_INFLIGHT:
                if while_in_flight is not None:
                    while_in_flight()
                    while_in_flight = None
                _finish_flat_chunk(inflight.pop(0), divisor=divisor)
        if while_in_flight is not None:
            while_in_flight()
        for pending in inflight:
            _finish_flat_chunk(pending, divisor=divisor)
