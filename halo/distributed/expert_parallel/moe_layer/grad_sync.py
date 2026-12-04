"""Gradient sync for EP MoE layers: post-accumulate hooks on the FSDP-ignored router and replicated params. Expert
grads take no hook; their divide and cross-replica sum run once per optimizer step in the trainer's post-backward
sweep, which every rank enters."""

from __future__ import annotations

import contextlib
from collections.abc import Callable

import torch
import torch.distributed as dist
from accelerate.state import GradientState

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.grad_reduce import reduce_grad, reduce_grads_bucketed


def should_sync_gradients() -> bool:
    """True on the final accumulation step; also True when GradientState is uninitialized (no Accelerator)."""
    return GradientState().sync_gradients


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


def build_dp_average_grad_hook(ep_config: EPConfig) -> Callable[[torch.Tensor], None]:
    """Router-param hook: ``all_reduce(SUM)`` over the DP-scope group (under PP this stage's rank block),
    divided by its size ``stage_world_size``; queued for the scope's exit inside :func:`batched_router_grad_reduce`."""
    divisor, group, fp32 = ep_config.stage_world_size, ep_config.dp_scope_group, ep_config.fp32_grad_reduce

    def router_grad_hook(param):
        if param.grad is not None and should_sync_gradients():
            if ROUTER_GRAD_BATCH.active:
                ROUTER_GRAD_BATCH.pending.append((param.grad, divisor, group, fp32))
            else:
                reduce_grad(param.grad, op=dist.ReduceOp.SUM, divisor=divisor, group=group, fp32=fp32)

    return router_grad_hook


class EPGradSyncMixin:
    """The layer's grad-sync hooks, mixed into :class:`EPMoELayerBase`."""

    ep_config: EPConfig
    _grad_sync_hooks: list

    def reattach_dp_average_grad_hooks(self) -> int:
        """Hook the trainable router/replicated params again for PEFT ``modules_to_save``, which trains a copy the
        construction hooks never saw; returns how many."""
        return self._hook_dp_averaged_params()

    def synced_trainable_param_ids(self) -> set:
        """Ids of the trainable params this layer keeps DP/EP-consistent: all under the FSDP-sharded or deferred sweep,
        else the experts and adapters (the sweep's divide), router and replicated submodules (the router hook)."""
        trainable = {id(p) for p in self.parameters() if p.requires_grad}
        if not self.ep_config.uses_backward_grad_hooks:
            return trainable
        ids = {id(p) for _n, p in self.expert_named_params() if p.requires_grad}
        ids |= {id(p) for _n, p in self._dp_averaged_named_params() if p.requires_grad}
        return ids

    def _install_gradient_sync_hooks(self) -> None:
        self._hook_dp_averaged_params()

    def _hook_dp_averaged_params(self) -> int:
        # FSDP reduce-scatters fully replicated experts (ep_group_size==1, not pure ETP), and the deferred
        # sweep owns every cross-replica topology and PP rank block: a hook would double-sync or race it.
        if not (self.ep_config.uses_backward_grad_hooks and self.ep_config.has_grad_sync_peers):
            return 0
        dp_hook = build_dp_average_grad_hook(self.ep_config)
        trainable = [param for _, param in self._dp_averaged_named_params() if param.requires_grad]
        for param in trainable:
            self._grad_sync_hooks.append(param.register_post_accumulate_grad_hook(dp_hook))
        return len(trainable)

    def _dp_averaged_named_params(self) -> list:
        """What the router hook DP-averages: the live router, ``modules_to_save`` copy included, and replicas."""
        router = self._live_router_module()
        router_params = list(router.named_parameters()) if router is not None else []
        return router_params + self.replicated_named_params()
