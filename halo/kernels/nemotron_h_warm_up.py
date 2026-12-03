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

import json
import logging
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch

from halo.env import mamba_kernel_warm_up_enabled, mamba_kernel_warm_up_separate_process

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


def _relu_squared_job(config, device: torch.device):
    """The experts' and shared expert's ``relu²``, as their bf16 GEMM outputs hand it."""

    def relu2() -> None:
        from halo.env import fused_relu_squared_enabled  # noqa: PLC0415
        from halo.kernels.relu_squared import relu_squared  # noqa: PLC0415

        if not fused_relu_squared_enabled():
            return
        torch.cuda.set_device(device)
        with torch.inference_mode(False), torch.enable_grad():
            width = getattr(config, "moe_intermediate_size", None) or 1024
            # A plane of many blocks and one shorter than a block: each takes kernels of its own.
            for rows in (16, 1):
                activated = torch.zeros(rows, width, device=device, dtype=torch.bfloat16, requires_grad=True)
                torch.autograd.grad(relu_squared(activated).sum(), activated)
        torch.cuda.synchronize(device)

    return relu2


def _lean_ffn_job(config, device: torch.device):
    """The routed experts' fused backward kernel, on rows of the experts' intermediate width."""

    def lean_ffn() -> None:
        from halo.env import nemotron_lean_ffn_enabled  # noqa: PLC0415
        from halo.kernels import lean_expert_ffn  # noqa: PLC0415

        if not nemotron_lean_ffn_enabled():
            return
        torch.cuda.set_device(device)
        width = getattr(config, "moe_intermediate_size", None) or 1024
        rows, bf16 = 16, torch.bfloat16
        u = torch.zeros(rows, width, device=device, dtype=bf16)
        lean_expert_ffn._routed_bwd_kernel[(rows,)](
            u,
            torch.zeros_like(u),
            torch.zeros(rows, device=device, dtype=bf16),
            torch.empty_like(u),
            torch.empty_like(u),
            torch.empty(rows, device=device, dtype=torch.float32),
            width,
            1.0,
            BLOCK=lean_expert_ffn._BLOCK_M,
        )
        torch.cuda.synchronize(device)

    return lean_ffn


def _routing_job(config, device: torch.device):
    """The fused routing kernels, forward and backward, at the router's width and top-k with one selection bias (the
    adopted native correction bias), as the EP layers launch them."""

    def routing() -> None:
        from halo.env import nemotron_fused_routing_enabled  # noqa: PLC0415
        from halo.kernels import sigmoid_topk  # noqa: PLC0415

        experts = getattr(config, "n_routed_experts", None)
        top_k = getattr(config, "num_experts_per_tok", None)
        if not nemotron_fused_routing_enabled() or not experts or not top_k:
            return
        torch.cuda.set_device(device)
        with torch.inference_mode(False), torch.enable_grad():
            logits = torch.zeros(16, experts, device=device, dtype=torch.float32, requires_grad=True)
            if not sigmoid_topk.supports(logits, top_k):
                return
            bias = torch.zeros(experts, device=device, dtype=torch.float32)
            norm = bool(getattr(config, "norm_topk_prob", True))
            _, weights = sigmoid_topk.sigmoid_topk(logits, bias, None, top_k, norm, 1.0, 1e-20)
            torch.autograd.grad(weights.sum(), logits)
        torch.cuda.synchronize(device)

    return routing


def _jobs(config, device: torch.device) -> list:
    return [
        _scan_job(config, device),
        _norm_job(config, device),
        _relu_squared_job(config, device),
        _lean_ffn_job(config, device),
        _routing_job(config, device),
    ]


def _warm(config, device: torch.device) -> None:
    started = time.perf_counter()
    jobs = _jobs(config, device)

    def guarded(job) -> None:
        try:
            job()
        except Exception as error:  # noqa: BLE001 — a failed warm-up leaves the compile to the first step
            logger.info(f"Nemotron-H kernel warm-up: {job.__name__} raised {type(error).__name__}: {str(error)[:300]}")

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        list(pool.map(guarded, jobs))
    logger.info(f"Nemotron-H kernel warm-up: {len(jobs)} kernel families compiled in {time.perf_counter() - started:.1f} s.")


_CONFIG_FIELDS = (
    "mamba_num_heads",
    "mamba_head_dim",
    "n_groups",
    "ssm_state_size",
    "moe_intermediate_size",
    "n_routed_experts",
    "num_experts_per_tok",
    "norm_topk_prob",
)
# The longest the first kernel call waits for a warm-up process before compiling in this one.
_PROCESS_WAIT_SECONDS = 180.0
_processes: list[subprocess.Popen] = []


def start_nemotron_h_kernel_warm_up(model_config) -> None:
    """Start compiling, once per process, for a CUDA process whose model has Mamba layers: in a Python process of its
    own by default (``HALO_MAMBA_KERNEL_WARM_UP_PROCESS``), which fills the Triton disk cache this process then reads,
    so the compile takes none of this process's interpreter while the weights load; else on a daemon thread."""
    if _threads or _processes or not mamba_kernel_warm_up_enabled() or not torch.cuda.is_available():
        return
    config = model_config.get_text_config() if hasattr(model_config, "get_text_config") else model_config
    if not all(hasattr(config, name) for name in _CONFIG_FIELDS[:4]):
        return
    # The launcher's local rank: the process may not have selected its device yet, and device 0 would take every
    # rank's warm-up.
    local_rank = os.environ.get("LOCAL_RANK")
    index = int(local_rank) % torch.cuda.device_count() if local_rank is not None else torch.cuda.current_device()
    if mamba_kernel_warm_up_separate_process():
        dims = {name: getattr(config, name, None) for name in _CONFIG_FIELDS}
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
        try:
            _processes.append(
                subprocess.Popen(
                    [sys.executable, "-m", "halo.kernels.nemotron_h_warm_up", json.dumps({"device": index, **dims})],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            )
            return
        except OSError as error:
            logger.info(f"Nemotron-H kernel warm-up process did not start ({error}); warming on a thread.")
    device = torch.device("cuda", index)
    thread = threading.Thread(target=_warm, args=(config, device), daemon=True, name="nemotron-h-warm-up")
    _threads.append(thread)
    thread.start()


def join_nemotron_h_kernel_warm_up() -> None:
    """Wait for a started warm-up, so the first step compiles nothing a side thread or process is half way through.
    The model's patched forwards call it; the warm-up calls the kernels directly, never through them."""
    if _threads and _threads[0].is_alive():
        _threads[0].join()
    if _processes and _processes[0].returncode is None:
        started = time.perf_counter()
        try:
            code = _processes[0].wait(timeout=_PROCESS_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            _processes[0].kill()
            code = "killed"
        logger.info(
            f"Nemotron-H kernel warm-up process exited ({code}); the first kernel call waited "
            f"{time.perf_counter() - started:.1f} s for it."
        )


def _main(argv: list[str]) -> int:
    """The warm-up process: every kernel family once, one after the other, on the device the trainer's rank uses."""
    spec = json.loads(argv[0])
    config = SimpleNamespace(**{name: spec.get(name) for name in _CONFIG_FIELDS})
    device = torch.device("cuda", int(spec["device"]))
    torch.cuda.set_device(device)
    failed = 0
    for job in _jobs(config, device):
        try:
            job()
        except Exception:  # noqa: BLE001 — the trainer compiles what this could not
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
