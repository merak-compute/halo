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


def mamba_triton_scan_enabled() -> bool:
    """Whether Nemotron-H's Mamba-2 scan runs as the Triton kernels of ``halo/kernels/mamba2_ssd.py`` (each packed
    document from a zero state, read off ``seq_idx``) instead of the PyTorch scan per document."""
    return env_flag("HALO_MAMBA_TRITON_SCAN", True)


def adamw_bf16_hopper_multi_launch() -> bool:
    """Whether AdamWBF16 steps many tensors per kernel launch on Hopper (sm_90), as it does on Blackwell; off, one
    tensor per launch."""
    return env_flag("HALO_ADAMW_BF16_HOPPER_MULTI_LAUNCH", True)


def ep_shared_overlap_override() -> bool | None:
    """``HALO_EP_SHARED_OVERLAP`` where it is set (the shared-expert FFN beside the dispatch, or not), else None: the
    EP layer's family decides."""
    return env_flag("HALO_EP_SHARED_OVERLAP") if _is_set(os.environ.get("HALO_EP_SHARED_OVERLAP")) else None


def ep_router_sweep_enabled() -> bool:
    """Whether a single EP group averages its router and replicated gradients once after the backward, bucketed,
    instead of in one in-backward collective per tensor."""
    return env_flag("HALO_EP_ROUTER_SWEEP", True)


def wide_head_loss_enabled() -> bool:
    """Whether a training forward's fused head loss runs in a few wide chunks (``halo/kernels/wide_head_loss.py``);
    off, Liger's fused linear cross-entropy takes it. On 8x H100 (Nemotron 3.5 Lightning, ep8): 0.28 -> 0.25 s a step
    at 1,024 tokens, 0.41 -> 0.37 at 4,096, 2.12 -> 2.10 at 3 x 8,192, the same step-1 loss."""
    return env_flag("HALO_WIDE_HEAD_LOSS", True)


def trained_rows_head_enabled() -> bool:
    """Whether that wide-chunk head projects only the rows whose shifted label is trained (a completions-only run
    ignores every prompt token), gathered before the head and scattered back by the gather's backward; off, every
    row is projected and an ignored one contributes zeros."""
    return env_flag("HALO_HEAD_TRAINED_ROWS", True)


def fused_relu_squared_enabled() -> bool:
    """Whether Nemotron-H's expert and shared-expert ``relu²`` runs as one kernel a pass
    (``halo/kernels/relu_squared.py``); off, the eager ReLU and square."""
    return env_flag("HALO_FUSED_RELU2", True)


def nemotron_lean_ffn_enabled() -> bool:
    """Whether Nemotron-H's EP layers run their routed experts and shared expert as one autograd node each
    (``halo/kernels/lean_expert_ffn.py``), which saves only its input rows and the up projection's output and lets a
    checkpoint recompute stop there; off, the eager chain of gather, GEMMs, ``relu²`` and unpermute."""
    return env_flag("HALO_NEMOTRON_LEAN_FFN", True)


def gc_keep_budget_gib(device_gib: float) -> float:
    """The allocated GiB a rank's step may reach when checkpointed Nemotron-H layers keep their activations instead
    of recomputing them (``halo/models/gradient_checkpointing.py``, ``KeepPlan``): 75.5% of the device by default,
    about 60 GiB on an 80 GB H100. ``0`` checkpoints every layer, as the run's config asks."""
    value = env_float("HALO_GC_KEEP_BUDGET_GIB", None)
    if value is None:
        return 0.755 * device_gib
    return max(0.0, value)


def mamba_kernel_warm_up_enabled() -> bool:
    """Whether Nemotron-H's Triton kernels compile on side threads while the weights load
    (``halo/kernels/nemotron_h_warm_up.py``) instead of inside the first training step."""
    return env_flag("HALO_MAMBA_KERNEL_WARM_UP", True)


def mamba_fused_norm_enabled() -> bool:
    """Whether Nemotron-H's gated group norm runs as one Triton kernel each way (``halo/kernels/gated_rms_norm.py``)."""
    return env_flag("HALO_MAMBA_FUSED_NORM", True)


def mamba_fused_dt_prep_enabled() -> bool:
    """Whether the Triton scan's time-step preparation (bias add, softplus, clamp, ``dt * A``, its chunk cumsum and the
    decay a chunk's state keeps) runs as one kernel each way inside the scan's autograd node
    (``halo/kernels/mamba2_ssd.py``), the same ops in the same order, instead of about fifteen PyTorch ops forward and
    twenty backward per Mamba layer."""
    return env_flag("HALO_MAMBA_FUSED_DT_PREP", True)


def gc_keep_order(default: tuple[str, ...]) -> tuple[str, ...]:
    """The block types the Nemotron-H keep plan keeps first, in order (``HALO_GC_KEEP_ORDER``, comma-separated, e.g.
    ``full_attention,linear_attention``); unlisted types follow."""
    raw = os.environ.get("HALO_GC_KEEP_ORDER")
    if not _is_set(raw):
        return default
    return tuple(part.strip() for part in raw.split(",") if part.strip())


def fsdp_layers_per_unit(default: int) -> int:
    """Decoder layers per FSDP2 shard group under ZeRO-2 (``halo/distributed/fsdp.py``), ``HALO_FSDP_LAYERS_PER_UNIT``
    where set: fewer groups, fewer hooks and collectives a step."""
    return env_positive_int("HALO_FSDP_LAYERS_PER_UNIT", default)


def nemotron_tc_router_enabled() -> bool:
    """Whether Nemotron-H's EP router logits run their forward on the bf16 tensor cores with an fp32 output instead of
    an fp32 GEMM of the upcast operands (``halo/kernels/sigmoid_topk.py``, ``RouterLogits``). Single H100: logits
    within 1.5e-5, no token's top-6 set changed over 16,384 rows, 0.37 -> 0.04 ms a call at 16,384 tokens."""
    return env_flag("HALO_NEMOTRON_TC_ROUTER", True)


def nemotron_fused_routing_enabled() -> bool:
    """Whether Nemotron-H's EP layers run the routing after the router's fp32 logits (sigmoid, the selection bias,
    top-k, gather, renormalization, scaling) as one Triton kernel each way (``halo/kernels/sigmoid_topk.py``)."""
    return env_flag("HALO_NEMOTRON_FUSED_ROUTING", True)


def ep_early_combine_backward_enabled() -> bool:
    """Whether a checkpointed Nemotron-H MoE layer starts its combine's backward (a DeepEP dispatch of the layer
    output's gradient) on DeepEP's stream as its recompute begins, beside the recompute, instead of after it; the
    reentrant checkpoint then hands the recompute the outputs' gradients."""
    return env_flag("HALO_EP_EARLY_COMBINE_BWD", True)


def ep_wire_output_enabled() -> bool:
    """Whether Nemotron-H's lean routed experts write their output and their rows' gradient as rows at DeepEP's padded
    wire width (zero padding), which the transport then sends without its padding copy
    (``halo/kernels/lean_expert_ffn.py``, ``gather_reduce_rows_wire``)."""
    return env_flag("HALO_EP_WIRE_OUTPUT", True)


def ep_early_dp_reduce_layers() -> int:
    """How many Nemotron-H MoE layers' router and shared-expert gradients go out together in one bucketed all-reduce
    while the backward is still running, as soon as those layers have run theirs
    (``halo/distributed/grad_reduce.py``, ``EarlyGradReducer``): the transfer then runs beside the rest of the
    backward instead of after it, inside the clip. ``0`` leaves them all to the post-backward sweep."""
    return env_non_negative_int("HALO_EP_EARLY_DP_REDUCE_LAYERS", 4)


def recompute_output_grads_enabled() -> bool:
    """Whether the reentrant checkpoint hands a recompute its outputs' gradients (for the early combine backward)."""
    return ep_early_combine_backward_enabled()


def recompute_skip_outputs_enabled() -> bool:
    """Whether a checkpoint recompute skips the forward of a block's last projections (Nemotron-H's Mamba
    ``out_proj``, attention ``o_proj`` and shared-expert ``down_proj``), whose values the recompute's backward never
    reads: their autograd node keeps the input and weight and computes the same two gradient GEMMs
    (``halo/models/recompute_skip.py``)."""
    return env_flag("HALO_RECOMPUTE_SKIP_OUTPUTS", True)


def mamba_ssd_precision() -> str:
    """The products' precision in those kernels: ``split`` (the default: a bf16-born operand whole and the other as
    two tf32 parts, fp32 to within the PyTorch scan's own rounding), ``tf32x3`` (three tf32 products each, the same
    accuracy), ``ieee`` (fp32 on the FMA units, 25x slower) or ``tf32`` (about 1e-4 off)."""
    value = (os.environ.get("HALO_MAMBA_SSD_PRECISION") or "split").strip().lower()
    return value if value in ("split", "ieee", "tf32x3", "tf32") else "split"


def mamba_fused_state_pass_enabled() -> bool:
    """Whether the Triton scan forms each chunk's own state inside the pass that carries the states over the chunks,
    forward and backward (``halo/kernels/mamba2_ssd.py``, ``_chunk_state_pass_fwd`` / ``_dstate_pass_bwd``), instead of
    writing the chunks' own states to memory and reading them back in a second kernel. One H100, one layer, forward /
    forward+backward: 16,384 tokens 1.58 / 5.33 -> 1.26 / 4.89 ms, 3 x 8,192 2.19 / 7.58 -> 1.70 / 6.85, the same
    output and gradients within 1e-5 (the decay's gradient summed in another order); 8x H100 at 16,384 tokens a step
    took ~1.105 s against ~1.13."""
    return env_flag("HALO_MAMBA_FUSED_STATE_PASS", True)


def mamba_ssd_backward_precision() -> str:
    """The products' precision in the scan's backward kernels (``HALO_MAMBA_SSD_BWD_PRECISION``), the same choices;
    ``tf32`` by default: one tensor-core pass per product where ``split`` takes two or three. The gradients those
    kernels write for ``x``, ``B``, ``C`` and the time step are stored in bf16, whose rounding (2^-9) is four times
    tf32's (2^-11); the forward, whose output the loss reads, keeps :func:`mamba_ssd_precision`."""
    value = (os.environ.get("HALO_MAMBA_SSD_BWD_PRECISION") or "tf32").strip().lower()
    return value if value in ("split", "ieee", "tf32x3", "tf32") else "tf32"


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
