"""The lean SFT step's Triton kernels compiled on side threads while the weights load, so the first step finds them
built: each compiles in a few tenths of a second, a dozen and a half of them one after the other inside the first
step otherwise. Every kernel is launched once on a few rows of the checkpoint's widths, through the wrapper the blocks
call, which selects the variant a training pass selects. A kernel this misses, or a failure here, costs nothing but
the compile in the first step it would have taken anyway."""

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
# Token counts on either side of the row counts at which the query/key norms change kernels.
_NORM_TOKENS = (1024, 4096)
_thread: list[threading.Thread] = []


def _jobs(config, rank: int, p: float, device: torch.device) -> list:
    from halo.kernels.qk_norm_rope import qk_norm_rope, qk_norm_rope_backward_  # noqa: PLC0415
    from halo.kernels.rms_norm_backward import rms_norm_backward_  # noqa: PLC0415
    from halo.kernels.row_cross_entropy import row_cross_entropy_  # noqa: PLC0415
    from halo.kernels.seeded_dropout import (  # noqa: PLC0415
        lora_residual_add_,
        low_rank_dropouts_add_,
        salt_of,
        seeded_dropouts,
    )
    from halo.kernels.seeded_swiglu import (  # noqa: PLC0415
        lora_swiglu_dropout_,
        low_rank_dropout_add_swiglu_backward_,
    )

    hidden, wide, vocab = config.hidden_size, config.intermediate_size, config.vocab_size
    heads = config.num_attention_heads
    kv_heads = getattr(config, "num_key_value_heads", None) or heads
    head_dim = getattr(config, "head_dim", None) or hidden // heads
    dtype = torch.bfloat16
    seed = torch.zeros(1, dtype=torch.int64, device=device)
    salts = tuple(salt_of(index) for index in range(3))

    def zeros(*shape, kind=dtype):
        return torch.zeros(*shape, dtype=kind, device=device)

    def dropouts():
        for count in (3, 2, 1):
            seeded_dropouts(zeros(_ROWS, hidden), seed, salts[:count], p)

    def low_rank_adds():
        for count in (3, 2, 1):
            lefts, rights = (zeros(_ROWS, rank),) * count, (zeros(rank, hidden),) * count
            low_rank_dropouts_add_(zeros(_ROWS, hidden), lefts, rights, seed, salts[:count], p)

    def residual_add():
        lora_residual_add_(zeros(_ROWS, hidden), zeros(_ROWS, rank), zeros(hidden, rank), 1.0, zeros(_ROWS, hidden))

    def swiglu_forward():
        for with_product in (True, False):
            lora_swiglu_dropout_(
                zeros(_ROWS, wide),
                zeros(_ROWS, wide),
                (zeros(_ROWS, rank),) * 2,
                (zeros(wide, rank),) * 2,
                (1.0, 1.0),
                seed,
                salts[0],
                p,
                with_product,
            )

    def swiglu_backward():
        low_rank_dropout_add_swiglu_backward_(
            zeros(_ROWS, wide), zeros(_ROWS, rank), zeros(rank, wide), zeros(_ROWS, wide), zeros(_ROWS, wide), seed,
            salts[0], p,
        )

    def norm_rope(tokens: int):
        def run():
            q_raw, k_raw = zeros(tokens, heads * head_dim), zeros(tokens, kv_heads * head_dim)
            weight, cos = zeros(head_dim), zeros(1, tokens, head_dim)
            _, _, q_rstd, k_rstd = qk_norm_rope(q_raw, k_raw, weight, weight, 1e-6, 1e-6, 0.0, cos, cos, 1, head_dim)
            if tokens == _NORM_TOKENS[0]:
                qk_norm_rope_backward_(
                    q_raw, k_raw, q_raw.clone(), k_raw.clone(), weight, weight, q_rstd, k_rstd, 0.0, cos, cos, 1,
                    head_dim,
                )

        return run

    def norms():
        from liger_kernel.ops.rms_norm import rms_norm_backward, rms_norm_forward  # noqa: PLC0415

        x, weight = zeros(_ROWS, hidden), zeros(hidden)
        rms_norm_backward_(zeros(_ROWS, hidden), x, weight, zeros(_ROWS, kind=torch.float32), 0.0, x)
        # The model's own norms (every block's first op and the final norm's two) as its Liger modules launch them.
        y, x, rstd, block, warps, mode = rms_norm_forward(x, weight, 1e-6, 0.0, "llama", None)
        rms_norm_backward(y, x, weight, rstd, 0.0, mode, block, warps, True, None)

    def head():
        row_cross_entropy_(
            zeros(_ROWS, vocab), torch.zeros(_ROWS, dtype=torch.int64, device=device), zeros(1, kind=torch.float32)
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

    return [
        dropouts, low_rank_adds, residual_add, swiglu_forward, swiglu_backward,
        *(norm_rope(tokens) for tokens in _NORM_TOKENS), norms, head, optimizer,
    ]  # fmt: skip


def _guarded(job) -> None:
    try:
        job()
    except Exception as error:  # noqa: BLE001 — a warm-up that fails leaves the compile to the first step
        logger.info(f"Lean kernel warm-up: {job.__name__} raised {type(error).__name__}: {str(error)[:200]}")


def _warm(model: str, revision: str | None, trust_remote_code: bool, rank: int, p: float) -> None:
    started = time.perf_counter()
    try:
        from transformers import AutoConfig  # noqa: PLC0415

        config = AutoConfig.from_pretrained(model, revision=revision, trust_remote_code=trust_remote_code)
        device = torch.device("cuda", torch.cuda.current_device())
        jobs = _jobs(config, rank, p, device)
    except Exception as error:  # noqa: BLE001 — as above
        logger.info(f"Lean kernel warm-up skipped: {type(error).__name__}: {str(error)[:200]}")
        return
    with ThreadPoolExecutor(max_workers=_THREADS) as pool:
        list(pool.map(_guarded, jobs))
    logger.info(f"Lean kernel warm-up: {len(jobs)} kernel families compiled in {time.perf_counter() - started:.1f} s.")


def start_lean_kernel_warm_up(model_config) -> None:
    """Start compiling on a daemon thread, once per process, for a run the lean step's blocks may take: one CUDA
    process training LoRA adapters. ``model_config`` is the script's ``ModelArguments``."""
    if _thread or not (lean_step_enabled() and lean_step_blocks_enabled() and lean_step_warm_kernels_enabled()):
        return
    if not getattr(model_config, "use_peft", False) or get_global_world_size() != 1 or not torch.cuda.is_available():
        return
    args = (
        model_config.model_name_or_path,
        model_config.model_revision,
        bool(getattr(model_config, "trust_remote_code", False)),
        int(model_config.lora_r),
        float(model_config.lora_dropout),
    )
    _thread.append(threading.Thread(target=_warm, args=args, daemon=True))
    _thread[0].start()


def join_lean_kernel_warm_up() -> None:
    """Wait for a started warm-up, so the first step compiles nothing a side thread is half way through."""
    if _thread and _thread[0].is_alive():
        _thread[0].join()
