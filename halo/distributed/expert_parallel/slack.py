"""Where an EP rank runs the expert gradients its backward queued (:class:`halo.kernels.gptoss_expert_ffn
.ExpertGradQueue`): in the time it would otherwise spend waiting for the busiest rank of a MoE layer. (The scheme is
the fleet's j000051, agent-0; these are the dispatcher's helpers for it.)

Each MoE layer's backward ends in the dispatch's backward, a DeepEP combine no rank can finish before the rank with the
most token-expert pairs has sent its own. The layer's forward ran the same combine after the same routing, so how long
a rank waited there (its forward combine's duration less what a combine takes with nobody to wait for) is how early it
is again in the backward. The forward combine is timed on device events, read in the backward without a host sync."""

from __future__ import annotations

import torch

from halo.env import env_float, env_int
from halo.kernels.gptoss_expert_ffn import EXPERT_GRAD_QUEUE

# Received rows from which a layer's forward combine is timed for the expert-gradient queue: below it the step is
# bound by the host, and work put before a combine would only delay it.
_SLACK_MIN_ROWS = env_int("HALO_EP_SLACK_MIN_ROWS", 8192)
# What a combine takes with no rank to wait for, in ms: a constant and a share per received row (8x H200, NVLink:
# 1.4 ms at 54k rows of 3,072, 2.2 at 100k).
_COMBINE_BASE_MS = env_float("HALO_EP_COMBINE_BASE_MS", 0.4)
_COMBINE_MS_PER_ROW = 2.0e-5


def record_combine_wait(dispatcher, rows: int):
    """Open a timing of this layer's forward combine when the expert-gradient queue will want it."""
    if rows < _SLACK_MIN_ROWS or not EXPERT_GRAD_QUEUE.byte_budget or EXPERT_GRAD_QUEUE.fill <= 0.0:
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
