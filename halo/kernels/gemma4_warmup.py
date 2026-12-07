"""Compile the Triton kernels Halo's Gemma 4 path adds while the weights load, on a side thread."""

# A fresh process compiles each Triton kernel on first use, a second or so apiece, and that is start-up time every
# launch pays. The kernels here (chunked wide-head attention, the fused softcap head, the exact RoPE, the multi-tensor
# AdamWBF16 step) need no model state, so they compile on a daemon thread started before the checkpoint loads, beside
# the load's I/O; the post-load warm-up joins it, so no rank compiles one mid-step. A failure is logged and the kernel
# compiles at first use instead. ``HALO_GEMMA4_BACKGROUND_WARMUP=0`` turns the thread off.

from __future__ import annotations

import logging
import threading

import torch

from halo.env import env_flag

logger = logging.getLogger(__name__)

_thread: threading.Thread | None = None
_errors: list[BaseException] = []


def background_warmup_enabled() -> bool:
    return env_flag("HALO_GEMMA4_BACKGROUND_WARMUP", True)


def _warm_adam(device: torch.device) -> None:
    from halo.optimizers import adamw_bf16 as adam  # noqa: PLC0415

    if adam._tensors_per_launch(device) <= 1:
        return
    tensors = tuple(torch.zeros(4096, device=device, dtype=torch.bfloat16) for _ in range(4))
    update = adam._FusedUpdate(tensors[0], tensors, (0.9, 0.999, 0.0, 1.0, 1e-8, 1.0, 0.1, 0.001), 1, (True,) * 5)
    scale = torch.ones((), device=device, dtype=torch.float32)
    for skip in (torch.zeros((), device=device, dtype=torch.bool), None):
        adam._fused_adam_bf16_step([update], scale, skip)


def _run(device_index: int) -> None:
    try:
        torch.cuda.set_device(device_index)
        device = torch.device(f"cuda:{device_index}")
        from halo.kernels.rope_exact import warm_exact_rope_kernel  # noqa: PLC0415
        from halo.kernels.softcap_head_loss import warm_softcap_head_kernels  # noqa: PLC0415
        from halo.kernels.wide_head_attention import warm_wide_causal_kernels  # noqa: PLC0415
        from halo.models.attention.sdpa_flex_sliding import wide_causal_enabled  # noqa: PLC0415
        from halo.models.gemma4_head import fused_softcap_head_enabled  # noqa: PLC0415
        from halo.models.gemma4_rope import exact_rope_enabled  # noqa: PLC0415

        if wide_causal_enabled():
            warm_wide_causal_kernels(device, torch.bfloat16)
        if fused_softcap_head_enabled():
            warm_softcap_head_kernels(device, torch.bfloat16)
        if exact_rope_enabled():
            warm_exact_rope_kernel(device)
        from halo.kernels.flash_window_attention import flash_window_available, warm_flash_window  # noqa: PLC0415
        from halo.models.attention.sdpa_flex_sliding import flash_window_enabled  # noqa: PLC0415

        if flash_window_enabled() and flash_window_available():
            warm_flash_window(device)
        # No device synchronize: a compile completes on the host before its launch, and a device-wide wait could sit
        # behind the loader's collectives on the main thread.
        _warm_adam(device)
    except BaseException as error:  # noqa: BLE001 — reported at the join; the kernels then compile at first use
        _errors.append(error)


def start_gemma4_kernel_warmup() -> None:
    """Start the warm-up thread once per process, on this rank's current CUDA device."""
    global _thread
    if _thread is not None or not background_warmup_enabled() or not torch.cuda.is_available():
        return
    _thread = threading.Thread(
        target=_run, args=(torch.cuda.current_device(),), name="halo-gemma4-kernel-warmup", daemon=True
    )
    _thread.start()


def join_gemma4_kernel_warmup() -> bool:
    """Wait for the thread; True when it compiled everything (False if none ran or it failed)."""
    if _thread is None:
        return False
    _thread.join()
    if _errors:
        logger.warning(f"Gemma 4 kernel warm-up thread failed ({_errors[0]!r}); its kernels compile at first use.")
        return False
    return True
