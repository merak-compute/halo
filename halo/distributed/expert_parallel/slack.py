"""Where an EP rank runs the expert gradients its backward queued (:class:`halo.kernels.gptoss_expert_ffn
.ExpertGradQueue`): in the time it would otherwise spend waiting for the busiest rank of a MoE layer. (The scheme is
the fleet's j000051, agent-0; these are the dispatcher's helpers for it.)

Each MoE layer's backward ends in the dispatch's backward, a DeepEP combine no rank can finish before the rank with the
most token-expert pairs has sent its own. The layer's forward ran the same combine after the same routing, so how long
a rank waited there (its forward combine's duration less what a combine takes with nobody to wait for) is how early it
is again in the backward. The forward combine is timed on device events, read in the backward without a host sync.

With ``HALO_EP_EXACT_SLACK`` the lead is instead computed from the rows themselves: every rank's routed rows per layer
are known on the host after the forward's dispatches, one all-reduce (MAX) at the step's first backward combine gives
the busiest rank's per layer, and a rank's lead before a layer's backward combine is the rows it is short of that
times what a row costs the backward. The measured wait runs 28 to 53 ms of gradients a step in leads that add up to
~17 ms (8x H200, 16,384 tokens a rank, busiest rank 1.12x the mean), so part of that work delays the combine."""

from __future__ import annotations

import torch
import torch.distributed as dist

from halo.env import env_flag, env_float, env_int
from halo.kernels.gptoss_expert_ffn import EXPERT_GRAD_QUEUE

# Received rows from which a layer's forward combine is timed for the expert-gradient queue: below it the step is
# bound by the host, and work put before a combine would only delay it.
_SLACK_MIN_ROWS = env_int("HALO_EP_SLACK_MIN_ROWS", 8192)
# What a combine takes with no rank to wait for, in ms: a constant and a share per received row (8x H200, NVLink:
# 1.4 ms at 54k rows of 3,072, 2.2 at 100k).
_COMBINE_BASE_MS = env_float("HALO_EP_COMBINE_BASE_MS", 0.4)
_COMBINE_MS_PER_ROW = 2.0e-5
# Milliseconds of a layer's backward, between its two DeepEP calls, per routed row (H200, 2,880-wide experts: three
# input-gradient GEMMs and three passes over the rows, ~95 ns).
_BACKWARD_MS_PER_ROW = env_float("HALO_EP_BACKWARD_MS_PER_ROW", 9.5e-5)


class _ExactSlack:
    """This rank's routed rows per dispatcher in the forward under way, in first-forward order (the same on every
    rank), and after the step's one all-reduce the busiest rank's."""

    def __init__(self) -> None:
        self.order: list[int] = []
        self.rows: dict[int, int] = {}
        self.busiest: dict[int, int] | None = None

    def record(self, dispatcher, rows: int) -> None:
        key = id(dispatcher)
        if key not in self.rows:
            self.order.append(key)
        self.rows[key] = rows
        self.busiest = None

    def forget(self, dispatcher) -> None:
        key = id(dispatcher)
        if key in self.rows:
            del self.rows[key]
            self.order.remove(key)
            self.busiest = None

    def lead_ms(self, dispatcher) -> float | None:
        """COLLECTIVE at a step's first call, which every rank makes at the same backward combine."""
        key = id(dispatcher)
        if key not in self.rows:
            return None
        if self.busiest is None:
            local = torch.tensor([self.rows[k] for k in self.order], dtype=torch.int64, device="cuda")
            dist.all_reduce(local, op=dist.ReduceOp.MAX, group=dispatcher.dispatch_group)
            self.busiest = dict(zip(self.order, local.tolist(), strict=True))
        return (self.busiest[key] - self.rows[key]) * _BACKWARD_MS_PER_ROW


_EXACT = _ExactSlack()


def exact_slack_enabled() -> bool:
    return env_flag("HALO_EP_EXACT_SLACK", False)


def record_routed_rows(dispatcher, rows: int, routed_slots: int) -> None:
    """After a forward dispatch: the ``rows`` this rank received for the layer (every slot of its experts). Kept from
    ``routed_slots`` (the slots this rank routed, a count every rank shares, so every rank keeps or drops the layer
    alike) of :data:`_SLACK_MIN_ROWS`."""
    if not (exact_slack_enabled() and EXPERT_GRAD_QUEUE.byte_budget and EXPERT_GRAD_QUEUE.fill > 0.0):
        return
    if routed_slots < _SLACK_MIN_ROWS:
        _EXACT.forget(dispatcher)
    else:
        _EXACT.record(dispatcher, rows)


def record_combine_wait(dispatcher, rows: int):
    """Open a timing of this layer's forward combine when the expert-gradient queue will want it."""
    if (
        rows < _SLACK_MIN_ROWS
        or not EXPERT_GRAD_QUEUE.byte_budget
        or EXPERT_GRAD_QUEUE.fill <= 0.0
        or exact_slack_enabled()
    ):
        dispatcher.combine_wait = None
        return None
    start = torch.cuda.Event(enable_timing=True)
    start.record()
    return start


def close_combine_wait(dispatcher, start, rows: int) -> None:
    if start is None:
        return
    end = torch.cuda.Event(enable_timing=True)
    end.record()
    dispatcher.combine_wait = (start, end, rows)


def fill_combine_slack(dispatcher) -> None:
    """Before a layer's backward combine: run queued expert gradients for as long as this rank is ahead of the busiest
    one, which it waits on at that combine. Every rank fills only its own lead, so none arrives later than the
    busiest."""
    wait, dispatcher.combine_wait = getattr(dispatcher, "combine_wait", None), None
    if exact_slack_enabled():
        # Asked whatever this rank has queued: the step's first call is a collective every rank must make.
        lead = _EXACT.lead_ms(dispatcher)
        if lead is not None and EXPERT_GRAD_QUEUE.tasks:
            EXPERT_GRAD_QUEUE.run_for(lead)
        return
    if wait is None or not EXPERT_GRAD_QUEUE.tasks:
        return
    start, end, rows = wait
    if not end.query():
        return
    slack = start.elapsed_time(end) - (_COMBINE_BASE_MS + _COMBINE_MS_PER_ROW * rows)
    EXPERT_GRAD_QUEUE.run_for(slack)
