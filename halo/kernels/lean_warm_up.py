"""The lean SFT step's Triton kernels compiled on side threads while the weights load, so the first step finds them
built. Every kernel is launched once on a few rows of the checkpoint's widths, through the wrapper the blocks call. A
kernel this misses, or a failure here, costs nothing but the compile in the first step it would have taken anyway."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from halo.env import lean_step_blocks_enabled, lean_step_enabled, lean_step_warm_kernels_enabled
from halo.runtime.ranks import get_global_world_size

logger = logging.getLogger(__name__)

_ROWS = 64
_THREADS = 8
_thread: list[threading.Thread] = []


def _jobs(config, rank: int, p: float, device: torch.device) -> list:
    from halo.kernels.glimmer_kernels import (  # noqa: PLC0415
        SOURCE_GATE,
        SOURCE_SWIGLU,
        dropout_project,
        dropout_project_grad,
        gate_backward_,
        gate_dropout,
        lora_add_,
        qk_norm_rope,
        qk_norm_rope_backward_,
        rms_norm,
        rms_norm_backward,
        rms_norm_residual,
        softcap_cross_entropy_,
    )
    from halo.kernels.seeded_dropout import low_rank_dropouts_add_, salt_of, seeded_dropouts  # noqa: PLC0415
    from halo.kernels.seeded_swiglu import lora_swiglu_dropout_, swiglu_backward_, swiglu_dropout  # noqa: PLC0415

    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    hidden, wide, vocab = text.hidden_size, text.intermediate_size, text.vocab_size
    heads = text.num_attention_heads
    kv_heads = getattr(text, "num_key_value_heads", None) or heads
    head_dim = getattr(text, "head_dim", None) or hidden // heads
    dtype = torch.bfloat16
    seed = torch.zeros(1, dtype=torch.int64, device=device)
    salts = tuple(salt_of(index) for index in range(3))

    def zeros(*shape, kind=dtype):
        return torch.zeros(*shape, dtype=kind, device=device)

    def norms():
        x, weight = zeros(_ROWS, hidden), zeros(hidden)
        rms_norm(x, weight, 1e-5)
        rms_norm_residual(x, weight, 1e-8, x.clone())
        rms_norm_backward(x.clone(), x, weight, 1e-5)
        grad = x.clone()
        rms_norm_backward(grad, x, weight, 1e-5, skip=x.clone(), out=grad)

    def dropouts():
        if p > 0.0:
            for count in (3, 2, 1):
                seeded_dropouts(zeros(_ROWS, hidden), seed, salts[:count], p)

    def low_rank_adds():
        if p > 0.0:
            for count in (3, 2):
                lefts, rights = (zeros(_ROWS, rank),) * count, (zeros(rank, hidden),) * count
                low_rank_dropouts_add_(zeros(_ROWS, hidden), lefts, rights, seed, salts[:count], p)

    def qk():
        q, k = zeros(_ROWS, heads * head_dim), zeros(_ROWS, kv_heads * head_dim)
        cos = zeros(1, _ROWS, head_dim)
        for rope in (True, False):
            c = cos if rope else None
            qk_norm_rope(q, k, c, c, _ROWS, heads, kv_heads, head_dim, 1e-5, 3.87)
            qk_norm_rope_backward_(q.clone(), k.clone(), q, k, c, c, _ROWS, heads, kv_heads, head_dim, 1e-5, 3.87)

    def gate():
        lora_add_(zeros(_ROWS, hidden), zeros(_ROWS, rank), zeros(hidden, rank), 2.0)
        a, g = zeros(_ROWS, heads * head_dim), zeros(_ROWS, heads * head_dim)
        gate_dropout(a, g, seed, salts[0], p)
        gate_dropout(a, g, seed, salts[0], p, with_out=p == 0.0)
        gate_backward_(a.clone(), zeros(_ROWS, rank), zeros(rank, heads * head_dim), a, g.clone(), seed, salts[0], p)

    def swiglu_forward():
        lora_swiglu_dropout_(
            zeros(_ROWS, wide), zeros(_ROWS, wide), (zeros(_ROWS, rank),) * 2, (zeros(wide, rank),) * 2, (1.0, 1.0),
            seed, salts[0], p, True,
        )
        lora_swiglu_dropout_(
            zeros(_ROWS, wide), zeros(_ROWS, wide), (zeros(_ROWS, rank),) * 2, (zeros(wide, rank),) * 2, (1.0, 1.0),
            seed, salts[0], p, complete_only=True,
        )
        if p > 0.0:
            swiglu_dropout(zeros(_ROWS, wide), zeros(_ROWS, wide), seed, salts[0], p, with_product=False)

    def swiglu_back():
        swiglu_backward_(
            zeros(_ROWS, wide), zeros(_ROWS, rank), zeros(rank, wide), zeros(_ROWS, wide), zeros(_ROWS, wide), seed,
            salts[0], p,
        )

    def head():
        softcap_cross_entropy_(
            zeros(_ROWS, vocab), torch.zeros(_ROWS, dtype=torch.int64, device=device), zeros(1, kind=torch.float32),
            0.2, 20.0,
        )

    def optimizer():
        from halo.optimizers.adamw_bf16 import AdamWBF16  # noqa: PLC0415

        params = [torch.nn.Parameter(zeros(rank, hidden)) for _ in range(2)]
        for param in params:
            param.grad = torch.zeros_like(param)
        step = AdamWBF16([{"params": params, "param_names": ["a", "b"]}], weight_decay=0.0)
        step.defer_grad_scale(zeros((), kind=torch.float32))
        step.skip_next_step_if(zeros((), kind=torch.bool))
        step.step()

    def projections():
        x = zeros(_ROWS, hidden)
        dropout_project((x,), (zeros(rank, hidden),) * 3, seed, salts, p)
        dropout_project((x,), (zeros(rank, hidden),) * 2, seed, salts[:2], p)
        dropout_project((x,), (zeros(rank, hidden),), seed, salts[:1], p)

    def projection_grads():
        x = zeros(_ROWS, hidden)
        dropout_project_grad((x,), (zeros(_ROWS, rank),) * 3, seed, salts, p)
        dropout_project_grad((x,), (zeros(_ROWS, rank),) * 2, seed, salts[:2], p)

    def gated_projections():
        a = zeros(_ROWS, heads * head_dim)
        dropout_project_grad((a, a.clone()), (zeros(_ROWS, rank),), seed, salts[:1], p, SOURCE_GATE)
        wide_in = zeros(_ROWS, wide)
        dropout_project_grad((wide_in, wide_in.clone()), (zeros(_ROWS, rank),), seed, salts[:1], p, SOURCE_SWIGLU)
        dropout_project((wide_in, wide_in.clone()), (zeros(rank, wide),), seed, salts[:1], p, SOURCE_SWIGLU)

    return [
        norms, dropouts, low_rank_adds, qk, gate, swiglu_forward, swiglu_back, head, optimizer, projections,
        projection_grads, gated_projections,
    ]


def _guarded(job) -> None:
    try:
        job()
    except Exception as error:  # noqa: BLE001 — a warm-up that fails leaves the compile to the first step
        logger.info(f"Lean kernel warm-up: {job.__name__} raised {type(error).__name__}: {str(error)[:300]}")


def _warm(model: str, revision: str | None, trust_remote_code: bool, rank: int, p: float) -> None:
    started = time.perf_counter()
    try:
        from transformers import AutoConfig  # noqa: PLC0415

        config = AutoConfig.from_pretrained(model, revision=revision, trust_remote_code=trust_remote_code)
        device = torch.device("cuda", torch.cuda.current_device())
        jobs = _jobs(config, rank, p, device)
    except Exception as error:  # noqa: BLE001 — as above
        logger.info(f"Lean kernel warm-up skipped: {type(error).__name__}: {str(error)[:300]}")
        return
    with ThreadPoolExecutor(max_workers=_THREADS) as pool:
        list(pool.map(_guarded, jobs))
    torch.cuda.synchronize()
    logger.info(f"Lean kernel warm-up: {len(jobs)} kernel families compiled in {time.perf_counter() - started:.1f} s.")


def start_lean_kernel_warm_up(model_config) -> None:
    """Start compiling on a daemon thread, once per process, for a run the lean step's blocks may take: one CUDA
    process training LoRA adapters. ``model_config`` is the script's ``ModelArguments``."""
    if _thread or not (lean_step_enabled() and lean_step_blocks_enabled() and lean_step_warm_kernels_enabled()):
        return
    if not getattr(model_config, "use_peft", False) or get_global_world_size() != 1 or not torch.cuda.is_available():
        return
    try:
        args = (
            model_config.model_name_or_path,
            model_config.model_revision,
            bool(getattr(model_config, "trust_remote_code", False)),
            int(model_config.lora_r),
            float(model_config.lora_dropout or 0.0),
        )
    except (AttributeError, TypeError, ValueError):
        return
    _thread.append(threading.Thread(target=_warm, args=args, daemon=True))
    _thread[0].start()


def join_lean_kernel_warm_up() -> None:
    """Wait for a started warm-up, so the first step compiles nothing a side thread is half way through."""
    if _thread and _thread[0].is_alive():
        _thread[0].join()
