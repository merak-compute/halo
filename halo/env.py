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


def lean_step_enabled() -> bool:
    """Whether a one-GPU SFT run takes the lean step (``halo/trainers/lean_sft_step.py``) where it applies."""
    return env_flag("HALO_LEAN_STEP", True)


def lean_step_graphs_enabled() -> bool:
    """Whether the lean step replays CUDA graphs for the batch shapes that fit without checkpointing."""
    return env_flag("HALO_LEAN_STEP_GRAPHS", True)


def lean_step_group_tokens() -> int:
    """The most tokens the lean step runs through the decoder at once when a batch holds several rows; a larger batch
    is run as groups of whole rows, each keeping its activations. ``0`` runs every batch whole."""
    return env_non_negative_int("HALO_LEAN_STEP_GROUP_TOKENS", 8192)


def lean_step_blocks_enabled() -> bool:
    """Whether the lean step runs a decoder layer it recognizes as two hand-written blocks
    (``halo/models/lean_decoder_blocks.py``), each keeping or recomputing its own activations."""
    return env_flag("HALO_LEAN_STEP_BLOCKS", True)


def lean_step_keep_inputs_enabled() -> bool:
    """Whether a decoder layer that keeps both its sets under the lean step's blocks also keeps what its adapters read
    (each projection's dropped input), where memory is left for it, instead of rebuilding it in the backward."""
    return env_flag("HALO_LEAN_STEP_KEEP_INPUTS", True)


def lean_step_low_rank_add_enabled() -> bool:
    """Whether the lean step's blocks form an adapter's input-gradient term (``grad_projected @ A``) inside the kernel
    that masks and adds it (``low_rank_dropouts_add_``), instead of a GEMM that writes it for that kernel to read."""
    return env_flag("HALO_LEAN_STEP_LOW_RANK_ADD", True)


def lean_step_fused_swiglu_enabled() -> bool:
    """Whether the lean step's MLP blocks run the SiLU-mul and the dropout of the adapter reading its product as one
    kernel in the forward, and that adapter's input-gradient add and the SiLU-mul's backward as one in the backward
    (:mod:`halo.kernels.seeded_swiglu`), instead of the separate kernels (same values)."""
    return env_flag("HALO_LEAN_STEP_FUSED_SWIGLU", True)


def lean_step_fused_lora_swiglu_enabled() -> bool:
    """Whether the lean step's MLP blocks add the gate and up adapters' terms inside the SiLU-mul kernel
    (:func:`halo.kernels.seeded_swiglu.lora_swiglu_dropout_`, same bits) instead of two ``addmm_`` passes before it."""
    return env_flag("HALO_LEAN_STEP_FUSED_LORA_SWIGLU", True)


def lean_step_batched_lora_enabled() -> bool:
    """Whether the lean step's blocks hold the adapter factors of the projections that read one tensor in one buffer
    and run their rank-r GEMMs batched (one launch for the group) instead of one launch a projection."""
    return env_flag("HALO_LEAN_STEP_BATCHED_LORA", True)


def lean_step_fused_residual_enabled() -> bool:
    """Whether the lean step's blocks add a block's last adapter term and its residual in one kernel
    (:func:`halo.kernels.seeded_dropout.lora_residual_add_`, same bits) instead of an ``addmm_`` and an ``add_``."""
    return env_flag("HALO_LEAN_STEP_FUSED_RESIDUAL", True)


def lean_step_fused_norm_rope_enabled() -> bool:
    """Whether the lean step's attention blocks run the query/key norms and the rotary embedding as one kernel each way
    (:mod:`halo.kernels.qk_norm_rope`) instead of Liger's three."""
    return env_flag("HALO_LEAN_STEP_FUSED_NORM_ROPE", True)


def lean_step_deferred_clip_enabled() -> bool:
    """Whether a run on the lean step hands its gradient clip's coefficient to an optimizer that applies it inside its
    own step (``defer_grad_scale``) instead of scaling every gradient in a pass of its own."""
    return env_flag("HALO_LEAN_STEP_DEFERRED_CLIP", True)


def lean_step_fused_head_enabled() -> bool:
    """Whether the lean step's head runs the one-kernel row cross-entropy once it has matched the eager chain."""
    return env_flag("HALO_LEAN_STEP_FUSED_HEAD", True)


def lean_step_lora_enabled() -> bool:
    """Whether a run on the lean step opts its plain LoRA layers into the four-kernel forward
    (``halo/models/lean_lora_forward.py``)."""
    return env_flag("HALO_LEAN_STEP_LORA", True)


def lean_step_budget_fraction() -> float:
    """The share of the device the lean step's block plan may fill (net of the memory outside the allocator), from
    which it sizes how many layers keep their sets and adapter inputs. Measured on an H100 at 32768-token rows: 0.85
    peaks at 62.5 GiB reserved, 0.93 at 68.4, 0.97 at 72.0 (the stock step itself peaks at 75.8 GiB at 65536
    tokens); each extra MLP set kept there saves ~5 ms a row."""
    return min(env_positive_float("HALO_LEAN_STEP_BUDGET_FRACTION", 0.95), 0.98)


def lean_step_defer_log_enabled() -> bool:
    """Whether a trainer on the lean step emits a training step's log (the history entry, the callbacks' ``on_log``)
    from the next step, once its kernels are queued, instead of between the two steps."""
    return env_flag("HALO_LEAN_STEP_DEFER_LOG", True)


def lean_step_warm_kernels_enabled() -> bool:
    """Whether the lean step's Triton kernels compile on side threads while the weights load
    (``halo/kernels/lean_warm_up.py``) instead of inside the first training step."""
    return env_flag("HALO_LEAN_STEP_WARM_KERNELS", True)


def lean_step_strict() -> bool:
    """Raise where the lean step would otherwise fall back to the stock step (a refusal, a failed capture)."""
    return env_flag("HALO_LEAN_STEP_STRICT", False)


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
