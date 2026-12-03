"""Nemotron-H's Triton kernels (the Mamba-2 scan and the gated norm) compiled on side threads while the weights load.

Each kernel compiles on its first launch in a process, a second or so apiece, about fifteen of them one after the
other inside the first training step otherwise. Every kernel is launched once, forward and backward, on zeros of the
checkpoint's widths and in the layout a training forward hands it (the conv's channel-first output transposed, which
a padding mask's multiply keeps), so Triton specializes them as the training launches do: every length the row
measures is a multiple of 16, as this one is. A kernel this misses, or a failure here, costs nothing but the compile
the first step would have paid anyway. Measured on one H100: a cold first mixer forward and backward took 8.7 s, and
0.3 s after the warm-up.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from halo.env import mamba_kernel_warm_up_enabled

logger = logging.getLogger(__name__)

_TOKENS = 1024
_threads: list[threading.Thread] = []


def _widths(config) -> tuple[int, int, int, int, int, int]:
    heads, head_dim = config.mamba_num_heads, config.mamba_head_dim
    groups, state = config.n_groups, config.ssm_state_size
    inner = heads * head_dim
    return heads, head_dim, groups, state, inner, inner + 2 * groups * state


def _scan_job(config, device: torch.device):
    """The scan over the conv's output as the mixer hands it: channel-first, transposed to [batch, tokens, width]."""

    def scan() -> None:
        from halo.kernels import mamba2_ssd  # noqa: PLC0415

        torch.cuda.set_device(device)
        heads, head_dim, groups, state, inner, conv_dim = _widths(config)
        bf16 = torch.bfloat16
        with torch.inference_mode(False), torch.enable_grad():
            conv = torch.zeros(1, conv_dim, _TOKENS, device=device, dtype=bf16).transpose(1, 2).requires_grad_(True)
            x, b, c = torch.split(conv, [inner, groups * state, groups * state], dim=-1)
            dt = torch.zeros(1, _TOKENS, heads, device=device, dtype=bf16, requires_grad=True)
            d = torch.zeros(heads, device=device, dtype=bf16, requires_grad=True)
            dt_bias = torch.zeros(heads, device=device, dtype=bf16, requires_grad=True)
            y = mamba2_ssd.mamba2_chunk_scan_documents(
                x.view(1, _TOKENS, heads, head_dim),
                dt,
                -torch.ones(heads, device=device, dtype=torch.float32),
                b.view(1, _TOKENS, groups, state),
                c.view(1, _TOKENS, groups, state),
                d,
                dt_bias,
                True,
                (0.0, float("inf")),
                torch.zeros(1, _TOKENS, device=device, dtype=torch.int32),
            )
            y.sum().backward()
        torch.cuda.synchronize(device)

    return scan


def _norm_job(config, device: torch.device):
    """The gated norm over the scan's fp32 output, its gate a slice of ``in_proj``'s output."""

    def norm() -> None:
        from halo.kernels import gated_rms_norm  # noqa: PLC0415

        torch.cuda.set_device(device)
        heads, _, groups, _, inner, conv_dim = _widths(config)
        bf16 = torch.bfloat16
        with torch.inference_mode(False), torch.enable_grad():
            projected = torch.zeros(1, _TOKENS, inner + conv_dim + heads, device=device, dtype=bf16, requires_grad=True)
            gate = projected[..., :inner]
            y = torch.zeros(1, _TOKENS, inner, device=device, dtype=torch.float32, requires_grad=True)
            weight = torch.ones(inner, device=device, dtype=bf16, requires_grad=True)
            out = gated_rms_norm.gated_rms_norm(y, gate, weight, inner // groups, 1e-5, bf16)
            out.float().sum().backward()
        torch.cuda.synchronize(device)

    return norm


def _warm(config, device: torch.device) -> None:
    started = time.perf_counter()
    jobs = [_scan_job(config, device), _norm_job(config, device)]

    def guarded(job) -> None:
        try:
            job()
        except Exception as error:  # noqa: BLE001 — a failed warm-up leaves the compile to the first step
            logger.info(f"Nemotron-H kernel warm-up: {job.__name__} raised {type(error).__name__}: {str(error)[:300]}")

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        list(pool.map(guarded, jobs))
    logger.info(f"Nemotron-H kernel warm-up: {len(jobs)} kernel families compiled in {time.perf_counter() - started:.1f} s.")


def start_nemotron_h_kernel_warm_up(model_config) -> None:
    """Start compiling on a daemon thread, once per process, for a CUDA process whose model has Mamba layers."""
    if _threads or not mamba_kernel_warm_up_enabled() or not torch.cuda.is_available():
        return
    config = model_config.get_text_config() if hasattr(model_config, "get_text_config") else model_config
    if not all(
        hasattr(config, name) for name in ("mamba_num_heads", "mamba_head_dim", "n_groups", "ssm_state_size")
    ):
        return
    # The launcher's local rank: the process may not have selected its device yet, and device 0 would take every
    # rank's warm-up.
    local_rank = os.environ.get("LOCAL_RANK")
    index = int(local_rank) % torch.cuda.device_count() if local_rank is not None else torch.cuda.current_device()
    device = torch.device("cuda", index)
    thread = threading.Thread(target=_warm, args=(config, device), daemon=True, name="nemotron-h-warm-up")
    _threads.append(thread)
    thread.start()


def join_nemotron_h_kernel_warm_up() -> None:
    """Wait for a started warm-up, so the first step compiles nothing a side thread is half way through. The model's
    patched forwards call it; the warm-up calls the kernels directly, never through them."""
    if _threads and _threads[0].is_alive():
        _threads[0].join()
