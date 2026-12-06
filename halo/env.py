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


def batch_fetch_ahead_enabled() -> bool:
    """Whether a trainer draws the next optimizer step's first batch once the current step's last backward is
    launched (the same batches in the same order), instead of between the steps, where the device waits for it."""
    return env_flag("HALO_BATCH_FETCH_AHEAD", True)


def deferred_progress_enabled() -> bool:
    """Whether transformers' progress bar updates and writes its log line while the device runs the next step
    (the same output, a fraction of a step later), instead of between the steps."""
    return env_flag("HALO_DEFERRED_PROGRESS", True)


def inkling2_fused_enabled() -> bool:
    """Whether Inkling-2-Mini's decoder layers run their per-token elementwise chains as the fused kernels of
    ``halo/kernels/inkling2_loop_fused.py`` (``halo/models/families/inkling2_loop_fused.py``)."""
    return env_flag("HALO_INKLING2_FUSED", True)


def inkling2_fused_min_row() -> int:
    """Row length (tokens) below which an Inkling-2-Mini call runs the family's stock forward instead of the fused
    kernels (``halo/models/families/inkling2_loop_fused.py``), bit for bit as with ``HALO_INKLING2_FUSED=0``. On
    rows this short the reference base is deterministic, so the kit's loss band has no width beyond its 5% floor, and a
    few tokens of the model flip by about 10 nats on any rounding change (stock eager attention against stock Flex
    does too): a fused call there can fail the kit with no fault of its own. 0 fuses every length."""
    return env_non_negative_int("HALO_INKLING2_FUSED_MIN_ROW", 1024)


def inkling2_fused_head_enabled() -> bool:
    """Whether Inkling-2-Mini's training forward scores its softcapped head through Liger's fused linear
    cross-entropy instead of materializing the fp32 ``[B, S, V]`` logits (``halo/models/families/inkling2_loop_fused.py``).
    """
    return env_flag("HALO_INKLING2_FUSED_HEAD", True)


def inkling2_band_attention_enabled() -> bool:
    """Whether Inkling-2-Mini's fused layers run their attention on the banded Triton kernel with the relative logits
    read in place, plus FA3 for a full layer's bias-free far part (``halo/kernels/inkling2_band_attention.py``),
    where no padding or packed document is in the batch; FlexAttention otherwise."""
    return env_flag("HALO_INKLING2_BAND_ATTENTION", True)


def inkling2_attention_stash_enabled() -> bool:
    """Whether a checkpointed Inkling-2-Mini call's recompute reuses the banded attention output (and log-normalizer)
    its first pass computed, held in the call's recompute scope, instead of running the attention kernels again."""
    return env_flag("HALO_INKLING2_ATTENTION_STASH", True)


def inkling2_moe_tail_enabled() -> bool:
    """Whether Inkling-2-Mini's grouped experts over frozen banks run SwiGLU, down projection and weighted combine as one
    autograd node holding only the [gate | up] projection (not the down projection's output too), in the calls that
    keep their activations on steps above 1024 tokens, so the checkpoint plan fits more of them
    (``halo/kernels/inkling2_loop_fused.py``)."""
    return env_flag("HALO_INKLING2_MOE_TAIL", True)


def inkling2_expert_gemm_enabled() -> bool:
    """Whether Inkling-2-Mini's frozen bf16 expert GEMMs run Halo's Triton grouped GEMM on steps with few routed rows
    per expert, where the bank's read rate bounds them (``halo/kernels/inkling2_expert_gemm.py``)."""
    return env_flag("HALO_INKLING2_EXPERT_GEMM", True)


def inkling2_sparse_router_enabled() -> bool:
    """Whether the backward of Inkling-2-Mini's router logits adds each token's top-k weight rows, in the order the
    dense fp32 GEMM over all experts meets them (the logits' gradient is zero at the others): the same bits."""
    return env_flag("HALO_INKLING2_SPARSE_ROUTER", True)


def inkling2_fast_router_enabled() -> bool:
    """Whether, above 4096 tokens a step, Inkling-2-Mini's fp32 router logits run on the tensor cores (bf16 input
    times the fp32 weight split into two bf16 parts, fp32 accumulation) instead of the fp32 GEMM on the input's fp32
    copy (``halo/kernels/inkling2_loop_fused.py``)."""
    return env_flag("HALO_INKLING2_FAST_ROUTER", False)


def inkling2_table_cross_entropy_enabled() -> bool:
    """Whether, above 1,024 tokens a step, Inkling-2-Mini's padded head runs its softcapped cross-entropy in Halo's
    kernel (vector loads and stores, the softcap and the exponential from a table over the bf16 values) instead of
    Liger's (``halo/kernels/inkling2_padded_head.py``)."""
    return env_flag("HALO_INKLING2_TABLE_CROSS_ENTROPY", True)


def inkling2_br_cuda_enabled() -> bool:
    """Whether, above 1,024 tokens a step, Inkling-2-Mini's block residuals (forward and backward) run as CUDA kernels
    that read each token's rows once (compiled at start-up; ``halo/kernels/inkling2_br_cuda.py``)."""
    return env_flag("HALO_INKLING2_BR_CUDA", True)


def inkling2_read_norm_enabled() -> bool:
    """Whether, where those CUDA kernels run, a one-query residual read and the weighted RMS norm that alone reads
    it run as one kernel each way, the read's fp32 row staying in shared memory
    (``halo/kernels/inkling2_br_cuda.py``)."""
    return env_flag("HALO_INKLING2_READ_NORM", True)


def inkling2_router_top_k_enabled() -> bool:
    """Whether Inkling-2-Mini's router selects its top-k experts in Halo's kernel from 4,096 tokens (the indices
    ``torch.topk(sorted=False)`` returns, in its order)."""
    return env_flag("HALO_INKLING2_ROUTER_TOP_K", True)


def inkling2_moe_gather_enabled() -> bool:
    """Whether that grouped GEMM reads the routed rows of its [gate | up] product in place, through the sort's
    index, instead of from a permuted copy of the tokens (the same product; one pass over the routed rows less)."""
    return env_flag("HALO_INKLING2_MOE_GATHER", True)


def inkling2_lean_kept_calls_enabled() -> bool:
    """Whether, on a step above 4096 tokens (where the checkpoint plan cannot keep every decoder call), the calls that
    keep their activations hold less and rebuild it, bit for bit, in the backward: the message-gate logits and the fp32
    residual reads (mixed attention and MLP inputs, the looped passes' messages), so the plan keeps more calls
    (``halo/models/families/inkling2_loop_fused.py``)."""
    return env_flag("HALO_INKLING2_LEAN_KEPT_CALLS", True)


def inkling2_padded_head_enabled() -> bool:
    """Whether Inkling-2-Mini's fused head runs its GEMMs on a 64-aligned zero-padded copy of the frozen head weight in
    2,048-row chunks, with Liger's cross-entropy kernel on the unpadded columns (``halo/kernels/inkling2_padded_head.py``).
    """
    return env_flag("HALO_INKLING2_PADDED_HEAD", True)


def inkling2_cuda_graphs_enabled() -> bool:
    """Whether Inkling-2-Mini's embedding and decoder run as captured CUDA graphs (forward and backward) at a short,
    unpadded shape whose decoder calls all keep their activations (``halo/models/families/inkling2_loop_fused.py``)."""
    return env_flag("HALO_INKLING2_CUDA_GRAPHS", True)


def inkling2_split_expert_gemm_enabled() -> bool:
    """Whether Inkling-2-Mini's grouped expert GEMMs above 4,096 tokens sort the routed rows with the large experts
    first and run those in torch's grouped GEMM, the small ones in Halo's (``halo/kernels/inkling2_expert_gemm.py``)."""
    return env_flag("HALO_INKLING2_SPLIT_EXPERT_GEMM", True)


def inkling2_checkpoint_plan_enabled() -> bool:
    """Whether Inkling-2-Mini's checkpointed decoder calls keep their activations, the last calls first, where a
    measured first step shows the device holds them (``halo/models/families/inkling2_loop_fused.py``)."""
    return env_flag("HALO_INKLING2_CHECKPOINT_PLAN", True)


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
