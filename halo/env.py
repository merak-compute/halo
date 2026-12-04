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


def weight_sync_gather_ahead() -> int:
    """EP layers whose expert gather the RL weight sync issues ahead of the one being forwarded; ``0`` is in turn."""
    return env_non_negative_int("HALO_WEIGHT_SYNC_GATHER_AHEAD", 1)


def adamw_bf16_hopper_multi_launch() -> bool:
    """Whether AdamWBF16 steps many tensors per kernel launch on Hopper (sm_90), as it does on Blackwell; off
    (``HALO_ADAMW_BF16_HOPPER_MULTI_LAUNCH=0``), one tensor per launch."""
    return env_flag("HALO_ADAMW_BF16_HOPPER_MULTI_LAUNCH", True)


def fsdp_layers_per_unit(default: int) -> int:
    """Decoder layers per FSDP2 shard group under ZeRO-2 (``halo/distributed/fsdp.py``), ``HALO_FSDP_LAYERS_PER_UNIT``
    where set: fewer groups are fewer all-gathers and reduce-scatters a step, each a collective every rank must reach."""
    return env_positive_int("HALO_FSDP_LAYERS_PER_UNIT", default)


def fsdp_forward_prefetch() -> bool:
    """``HALO_FSDP_FORWARD_PREFETCH=1`` has a ZeRO-2 forward start every shard group's all-gather as it begins
    (``halo/distributed/fsdp.py``) instead of leaving each to the forward of its own layers. Off by default: on 8x H200
    (Gemma 4 26B-A4B, ep8) it measured no faster at 1,024 tokens (263 and 271 ms against 261) or at 8,192 a rank."""
    return env_flag("HALO_FSDP_FORWARD_PREFETCH", False)


def ep_defer_weight_grads() -> bool:
    """Whether an EP run computes its experts' weight gradients after the backward instead of inside it, where every
    rank waits at each MoE layer for the rank routing loaded most (``halo/kernels/grouped_mm.py``);
    ``HALO_EP_DEFER_WEIGHT_GRADS=0`` keeps them inside."""
    return env_flag("HALO_EP_DEFER_WEIGHT_GRADS", True)


def gc_freeze_after_first_step() -> bool:
    """Whether a distributed trainer freezes the objects alive after its first step out of the garbage collector's
    walks (``halo/trainers/distributed_trainer.py``); ``HALO_GC_FREEZE_AFTER_FIRST_STEP=0`` leaves them in."""
    return env_flag("HALO_GC_FREEZE_AFTER_FIRST_STEP", True)


def ep_defer_reserve() -> bool:
    """Whether the deferred weight gradients' byte budget is reserved in the device allocator once, at the first step
    that defers (``halo/trainers/distributed_trainer.py``); ``HALO_EP_DEFER_RESERVE=0`` lets the pool grow as steps
    need it."""
    return env_flag("HALO_EP_DEFER_RESERVE", True)


def ep_fold_expert_divide() -> bool:
    """Whether a single EP group's data-parallel divide of its expert gradients (by a power of two) rides the
    optimizer's deferred clip scale instead of a pass over them after every backward
    (``halo/trainers/parallelism/grad_sync.py``); ``HALO_EP_FOLD_EXPERT_DIVIDE=0`` keeps the pass."""
    return env_flag("HALO_EP_FOLD_EXPERT_DIVIDE", True)


def rms_norm_one_pass_backward() -> bool:
    """``HALO_RMS_NORM_ONE_PASS_BACKWARD=1`` runs a native RMSNorm's backward as one launch over its rows
    (``halo/kernels/rms_norm_backward.py``). Off by default: on an H200 torch's two-kernel backward is the faster
    (0.16 ms against 0.23 at 8,192 rows of 2,816; 0.23 against 0.48 at 131,072 rows of 256), at the same accuracy."""
    return env_flag("HALO_RMS_NORM_ONE_PASS_BACKWARD", False)


def rank_numa_binding() -> bool:
    """Whether each rank binds itself to the CPUs of its GPU's NUMA node as it starts (``halo/runtime/numa.py``);
    ``HALO_RANK_NUMA_BINDING=0`` leaves its threads and memory where the scheduler puts them."""
    return env_flag("HALO_RANK_NUMA_BINDING", True)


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
