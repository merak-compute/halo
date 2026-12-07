"""The EP routers' gradient reduce held back for one bucketed collective per group at a scope's exit
(:func:`batched_router_grad_reduce`); the router-param hooks of ``grad_sync`` queue into it."""

from __future__ import annotations

import contextlib

import torch
import torch.distributed as dist

from halo.distributed.grad_reduce import reduce_grads_bucketed


class _RouterGradBatch:
    """Router gradients whose DP reduce a scope holds back for one bucketed collective at its exit. (From the fleet's
    j000051, agent-0.)"""

    def __init__(self) -> None:
        self.active = False
        self.pending: list[tuple[torch.Tensor, int, object, bool]] = []

    def flush(self) -> None:
        """COLLECTIVE over each pending group. One bucketed reduce per (group, divisor, precision), in hook order,
        which the backward's node order makes the same on every rank."""
        pending, self.pending = self.pending, []
        buckets: dict[tuple, list[torch.Tensor]] = {}
        settings: dict[tuple, tuple] = {}
        for grad, divisor, group, fp32 in pending:
            key = (id(group), divisor, fp32)
            buckets.setdefault(key, []).append(grad)
            settings[key] = (divisor, group, fp32)
        for key, grads in buckets.items():
            divisor, group, fp32 = settings[key]
            reduce_grads_bucketed(grads, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)


ROUTER_GRAD_BATCH = _RouterGradBatch()


@contextlib.contextmanager
def batched_router_grad_reduce(enabled: bool):
    """Within the scope the router-param hooks queue their gradient instead of reducing it inside the backward, and the
    scope's exit reduces them all in one collective per group: the same sums and divide per tensor
    (``reduce_grads_bucketed``), without a collective and its launch latency at every MoE layer of the backward. For a
    step whose router gradients nothing reads before the exit. An exception drops what is queued."""
    batch = ROUTER_GRAD_BATCH
    previous = batch.active
    batch.active = bool(enabled)
    try:
        yield
    except BaseException:
        batch.pending = []
        raise
    else:
        batch.flush()
    finally:
        batch.active = previous
