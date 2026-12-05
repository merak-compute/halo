"""Readers for the toolkit's env knobs (``HALO_``/``DIST_``/``VLLM_``/``SGLANG_``/``NVLINK_``); launcher, HF and OS
variables are read raw at their owner. Also the scoped pin of a variable a library reads at each call. The body is
stdlib-only, but importing it runs ``halo/__init__.py``."""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import TypeGuard, overload

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

DEFAULT_NCCL_TIMEOUT_MINUTES = 30
# Past this fraction of the NCCL watchdog, a rollout straggler leaves the cancelled rank too little margin to unwind.
WATCHDOG_WARN_FRACTION = 0.8
# Hours, not minutes: store waits outlast one rank's download or packing, not a collective.
DEFAULT_STORE_TIMEOUT_HOURS = 4
# NFS's default ``acdirmax``: a cached negative lookup can hide a peer's new file this long.
DEFAULT_FS_PROBE_TIMEOUT_SECONDS = 60

# Per name, as some flags are read on every call.
_warned_flags: set[str] = set()


def _is_set(raw: str | None) -> TypeGuard[str]:
    """Absent and blank both read as unset: compose's ``${HALO_FOO:-}`` and a blank ``--env-file`` line export the name
    empty."""
    return raw is not None and bool(raw.strip())


def parse_flag(raw: str) -> bool | None:
    """Boolean spelling, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, any other value → None."""
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return None


def env_flag(name: str, default: bool = False) -> bool:
    """Boolean env var, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, unset → ``default``. Any other
    value warns once per name and falls back to ``default``, so a typo cannot flip a default-on knob off."""
    raw = os.environ.get(name)
    if not _is_set(raw):
        return default
    value = parse_flag(raw)
    if value is not None:
        return value
    if name not in _warned_flags:
        _warned_flags.add(name)
        logger.warning(f"Ignoring invalid {name}={raw!r} (expected 1/true/yes/on or 0/false/no/off); using {default}.")
    return default


@overload
def env_int(name: str, default: int) -> int: ...
@overload
def env_int(name: str, default: None) -> int | None: ...
def env_int(name: str, default: int | None) -> int | None:
    """Integer env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return int(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected an integer); using {default}.")
    return default


@overload
def env_float(name: str, default: float) -> float: ...
@overload
def env_float(name: str, default: None) -> float | None: ...
def env_float(name: str, default: float | None) -> float | None:
    """Float env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return float(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected a number); using {default}.")
    return default


def env_positive_int(name: str, default: int) -> int:
    """Integer env var that must be >= 1 (a ``0`` timeout would expire at once); else warns and falls back."""
    value = env_int(name, default)
    if value < 1:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive integer); using {default}.")
        return default
    return value


def env_non_negative_int(name: str, default: int) -> int:
    """Integer env var whose ``0`` means auto or off; a negative warns and falls back, as it would read as truthy."""
    value = env_int(name, default)
    if value < 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a non-negative integer); using {default}.")
        return default
    return value


def env_positive_float(name: str, default: float) -> float:
    """Float env var that must be positive; else warns and falls back."""
    value = env_float(name, default)
    if value <= 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive number); using {default}.")
        return default
    return value


def nccl_timeout() -> timedelta:
    return timedelta(minutes=env_positive_int("DIST_NCCL_TIMEOUT_MINUTES", DEFAULT_NCCL_TIMEOUT_MINUTES))


def ep_fold_expert_divide() -> bool:
    """Whether a single EP group's power-of-two DP divide of its expert gradients is left to an optimizer that takes
    it into its step (``AdamWBF16.defer_grad_divisor``) instead of a pass over them; ``HALO_EP_FOLD_EXPERT_DIVIDE=0``
    divides in the post-backward sweep. (From the fleet's j000122, agent-2.)"""
    return env_flag("HALO_EP_FOLD_EXPERT_DIVIDE", True)


def ep_beside_transfer() -> float:
    """The share of a backward DeepEP transfer's span a rank fills with queued expert weight-gradient GEMMs on a side
    stream (``halo/kernels/gptoss_expert_ffn.py``: ``ExpertGradQueue.run_beside``). Off (0) by default: on 8x H200 the
    pieces launched beside a transfer were still running two transfers later and the step took as long (gpt-oss-20b
    ep8 at 16,384 tokens a rank: 862 ms against 865; launched just before the transfer, 876 against 873), so the
    transfer's kernel does not leave the device to a second stream the way its SM count suggests."""
    return max(0.0, env_float("HALO_EP_BESIDE_TRANSFER", 0.0))


def ep_shadow_defer_grads() -> bool:
    """Whether a shadow expert's weight gradients go to the expert-gradient queue like the rank's own, and travel back
    to the expert's owner after the backward (``halo/kernels/gptoss_shadow_ffn.py``); ``HALO_EP_SHADOW_DEFER_GRADS=0``
    computes them inside the node and starts their return from the layer's dispatch backward."""
    return env_flag("HALO_EP_SHADOW_DEFER_GRADS", True)


def rank_numa_binding() -> bool:
    """Whether each rank binds itself to the CPUs of its GPU's NUMA node as it starts (``halo/runtime/numa.py``);
    ``HALO_RANK_NUMA_BINDING=0`` leaves its threads and memory where the scheduler puts them."""
    return env_flag("HALO_RANK_NUMA_BINDING", True)


def weight_sync_gather_ahead() -> int:
    """EP layers whose expert gather the RL weight sync issues ahead of the one being forwarded; ``0`` is in turn."""
    return env_non_negative_int("HALO_WEIGHT_SYNC_GATHER_AHEAD", 1)


def fused_head_loss_enabled() -> bool:
    """Whether a labelled training forward of a plain-head causal LM scores its supervised rows through the fused head
    loss (``halo/kernels/head_ce_loss.py``) instead of projecting every position to the vocabulary;
    ``HALO_FUSED_HEAD_LOSS=0`` keeps the model's own head and loss."""
    return env_flag("HALO_FUSED_HEAD_LOSS", True)


def gptoss_fused_expert_ffn() -> bool:
    """Whether a GptOss EP layer on the grouped path runs its routed experts through the fused FFN node
    (``halo/kernels/gptoss_expert_ffn.py``); ``HALO_GPTOSS_FUSED_FFN=0`` keeps the eager chain of grouped GEMMs, bias
    gathers and adds."""
    return env_flag("HALO_GPTOSS_FUSED_FFN", True)


def ep_defer_weight_grads() -> bool:
    """Whether the fused expert FFN leaves its experts' weight gradients to the trainer's expert-gradient queue, off
    the path every rank waits on at each MoE layer; ``HALO_EP_DEFER_WEIGHT_GRADS=0`` computes them inside the node."""
    return env_flag("HALO_EP_DEFER_WEIGHT_GRADS", True)


def ep_slack_fill() -> float:
    """The share of a layer's measured forward combine wait a rank spends on queued expert weight gradients before the
    layer's backward combine; ``HALO_EP_SLACK_FILL=0`` leaves them all to the end of the backward."""
    value = env_float("HALO_EP_SLACK_FILL", 1.0)
    return max(0.0, value)


def ep_batch_router_grad_reduce() -> bool:
    """Whether a trainer step reduces its EP routers' gradients in one bucketed collective after the backward instead
    of one per router parameter inside it (``halo/distributed/expert_parallel/moe_layer/grad_sync.py``);
    ``HALO_EP_BATCH_ROUTER_GRAD_REDUCE=0`` keeps the in-backward reduces."""
    return env_flag("HALO_EP_BATCH_ROUTER_GRAD_REDUCE", True)


def ep_defer_budget_bytes() -> int:
    """Bytes of operands the expert-gradient queue may keep alive past their backward nodes
    (``HALO_EP_DEFER_BUDGET_GIB``, 40 by default); past it the oldest queued gradients run at once, on the path the
    other ranks wait on. The operands of a layer are five row tensors where its forward had saved five, so a full
    queue at the backward's end holds about what the forward's saved activations held at its start: at 16,384 tokens a
    rank gpt-oss-20b's 24 layers queue ~40 GB and the step's peak (89 GiB) does not move (8x H200); 24 GiB there ran a
    quarter of the gradients in line and cost 2% of the step."""
    return env_non_negative_int("HALO_EP_DEFER_BUDGET_GIB", 40) * 2**30


def watchdog_bounded_seconds() -> float:
    """Longest a rank may block in one rollout call, since every peer waits at the next collective."""
    return nccl_timeout().total_seconds() * WATCHDOG_WARN_FRACTION


def store_timeout() -> timedelta:
    return timedelta(hours=env_positive_int("DIST_STORE_TIMEOUT_HOURS", DEFAULT_STORE_TIMEOUT_HOURS))


def fs_probe_timeout() -> timedelta:
    """How long a shared-storage rank polls for the filesystem probe's sentinel: at least the attribute-cache bound."""
    return timedelta(seconds=env_positive_int("DIST_FS_PROBE_TIMEOUT_SECONDS", DEFAULT_FS_PROBE_TIMEOUT_SECONDS))


@overload
def env_str(name: str, default: str) -> str: ...
@overload
def env_str(name: str, default: None = None) -> str | None: ...
def env_str(name: str, default: str | None = None) -> str | None:
    """As ``os.environ.get``: an empty value is returned; write ``env_str(name) or default`` to treat it as unset."""
    raw = os.environ.get(name)
    return default if raw is None else raw


@contextmanager
def env_pinned(name: str, value: str) -> Iterator[None]:
    """``name`` set to ``value`` for the scope, then restored, or removed if it was unset."""
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


# Toolkit scratch only (HF caches follow HF_HOME); ``or`` stops an exported-empty value resolving against the cwd.
HALO_DATA_ROOT = env_str("HALO_DATA_ROOT") or os.path.join(os.path.expanduser("~"), ".cache", "halo")


def data_path(*parts: str) -> str:
    return os.path.join(HALO_DATA_ROOT, *parts)


def torch_trace_dir() -> str:
    """Read at call time so a patched ``HALO_DATA_ROOT`` applies."""
    return data_path("profiling", "torch")


def is_accelerate_fsdp_launch() -> bool:
    return env_flag("ACCELERATE_USE_FSDP")


def is_accelerate_launch() -> bool:
    """``accelerate launch`` sets ``ACCELERATE_MIXED_PRECISION`` for every config; torchrun never does."""
    return env_str("ACCELERATE_MIXED_PRECISION") is not None or is_accelerate_fsdp_launch()
