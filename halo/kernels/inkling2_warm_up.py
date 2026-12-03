"""Inkling 2's fused kernels (:mod:`halo.kernels.inkling2_fused`, and the softcapped SwiGLU of
:mod:`halo.kernels.fused_glu`) compiled on side threads while the weights load, so the first training step finds them
built. Each kernel is launched once, forward and backward, on a few rows of the checkpoint's widths and in the dtypes
the decoder hands it, through the wrapper the model calls. A kernel this misses, or a failure here, costs nothing but
the compile in the first step, which it would have taken anyway."""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from halo.env import inkling2_fused_kernels_enabled

logger = logging.getLogger(__name__)

_MODEL_TYPES = ("inkling2", "inkling2_text", "inkling2_loop", "inkling2_loop_text")
_ROWS = 32
_THREADS = 8
_thread: list[threading.Thread] = []


def _jobs(text_config, device: torch.device, dtype: torch.dtype) -> list:
    from halo.kernels import inkling2_fused as fused  # noqa: PLC0415
    from halo.kernels.fused_glu import GluCombine  # noqa: PLC0415

    hidden = int(text_config.hidden_size)
    wide = int(text_config.moe_intermediate_size)
    kv_width = int(text_config.swa_num_key_value_heads) * int(text_config.swa_head_dim)
    eps = float(text_config.rms_norm_eps)

    def rand(*shape, kind=dtype, grad=True):
        return torch.zeros(*shape, dtype=kind, device=device, requires_grad=grad)

    def glu():
        combine = GluCombine.softcapped_silu(float(text_config.mlp_gate_softcap), float(text_config.mlp_up_softcap))
        gate_up = rand(_ROWS, 2 * wide)
        combine.packed(gate_up).sum().backward()
        with torch.no_grad():
            combine.packed(gate_up)

    def moe_tail():
        from halo.kernels.moe_frozen_tail import frozen_glu_tail  # noqa: PLC0415
        from halo.kernels.moe_permute import build_inv_map  # noqa: PLC0415

        top_k = 8
        combine = GluCombine.softcapped_silu(float(text_config.mlp_gate_softcap), float(text_config.mlp_up_softcap))
        gate_up, weights = rand(_ROWS, 2 * wide), rand(_ROWS)
        down = rand(1, wide, hidden, grad=False)
        offs = torch.full((1,), _ROWS, dtype=torch.int32, device=device)
        sorted_token_idx = torch.arange(_ROWS // top_k, device=device).repeat_interleave(top_k)
        inv_map = build_inv_map(sorted_token_idx, _ROWS // top_k, top_k)
        frozen_glu_tail(gate_up, down, offs, weights, sorted_token_idx, inv_map, combine).sum().backward()

    def residual(queries: int, partial_dtype: torch.dtype):
        def job():
            blocks, partial = rand(1, _ROWS, 2, hidden), rand(1, _ROWS, hidden, kind=partial_dtype)
            query = rand(queries, hidden, kind=torch.float32, grad=False)
            fused.block_residual(blocks, partial, query, eps).sum().backward()

        job.__name__ = f"residual_{queries}_{str(partial_dtype).rsplit('.', 1)[-1]}"
        return job

    def gate():
        hidden_states, message = rand(1, _ROWS, hidden, kind=torch.float32), rand(1, _ROWS, hidden, kind=torch.float32)
        fused.norm_cat(hidden_states, message, eps, dtype).sum().backward()
        logits = rand(1, _ROWS, hidden)
        fused.gate_blend(logits, logits, hidden_states, message).sum().backward()

    def conv(channels: int, kernel_size: int):
        def job():
            states = rand(1, _ROWS, channels)
            taps = rand(channels, 1, kernel_size, grad=False)
            fused.short_conv(states, taps, None).sum().backward()

        job.__name__ = f"conv_{channels}_{kernel_size}"
        return job

    def head_norms(heads: int, head_dim: int):
        def job():
            scale = rand(heads, head_dim, grad=False)
            position_scale = rand(_ROWS, kind=torch.float32, grad=False)
            for with_scale in (True, False):
                states = rand(1, _ROWS, heads, head_dim)
                fused.head_norm(
                    states, fused.NORM_L2_CLIP, scale=scale if with_scale else None, threshold=1.0
                ).sum().backward()
            states = rand(1, _ROWS, heads, head_dim)
            fused.head_norm(
                states, fused.NORM_L2_CLIP, scale=scale, position_scale=position_scale, threshold=1.0
            ).sum().backward()
            states = rand(1, _ROWS, heads, head_dim)
            fused.head_norm(states, fused.NORM_RMS, eps=eps).sum().backward()

        job.__name__ = f"head_norms_{head_dim}"
        return job

    def gated():
        attn, logits = rand(1, _ROWS, hidden), rand(1, _ROWS, hidden)
        fused.gated_output(attn, logits).sum().backward()

    def head():
        from halo.kernels.head_cross_entropy import softcap_cross_entropy_  # noqa: PLC0415

        vocab = int(getattr(text_config, "unpadded_vocab_size", None) or text_config.vocab_size)
        cap = getattr(text_config, "final_logit_softcapping", None)
        logits = rand(4, vocab, grad=False)
        targets = torch.zeros(4, dtype=torch.int64, device=device)
        scale = torch.ones(1, dtype=torch.float32, device=device)
        softcap_cross_entropy_(logits, targets, scale, None if cap is None else float(cap))

    def attention(heads: int, kv_heads: int, head_dim: int, extent: int, window: int | None):
        def job():
            from halo.kernels import inkling2_attention as fast  # noqa: PLC0415

            # Whole tiles, as every row length the kernels' unmasked variant serves.
            seq = 256
            operands = (
                rand(1, seq, heads, head_dim),
                rand(1, seq, kv_heads, head_dim),
                rand(1, seq, kv_heads, head_dim),
                rand(1, seq, heads, int(text_config.d_rel)),
                rand(int(text_config.d_rel), extent, grad=False),
                rand(1, seq, heads),
            )
            attend = fast._RelativeAttention.apply
            out, raw, lse = attend(*operands, head_dim**-0.5, window, None)
            out.sum().backward()
            # The recompute of a checkpointed call, which takes the forward's ``(raw, lse)``.
            attend(*operands, head_dim**-0.5, window, (raw, lse))

        job.__name__ = f"attention_{'sliding' if window else 'full'}"
        return job

    jobs = [
        attention(
            int(text_config.swa_num_attention_heads),
            int(text_config.swa_num_key_value_heads),
            int(text_config.swa_head_dim),
            int(text_config.sliding_window_size),
            int(text_config.sliding_window_size),
        ),
        attention(
            int(text_config.num_attention_heads),
            int(text_config.num_key_value_heads),
            int(text_config.head_dim),
            int(text_config.rel_extent),
            None,
        ),
        glu,
        moe_tail,
        residual(1, dtype),
        residual(1, torch.float32),
        residual(3, dtype),
        residual(4, dtype),
        gate,
        conv(hidden, int(text_config.conv_kernel_size)),
        head_norms(int(text_config.swa_num_attention_heads), int(text_config.swa_head_dim)),
        head_norms(int(text_config.swa_num_attention_heads), int(text_config.d_rel)),
        gated,
        head,
    ]
    if int(text_config.sconv_kernel_size) != int(text_config.conv_kernel_size):
        jobs.append(conv(kv_width, int(text_config.sconv_kernel_size)))
    return jobs


def _guarded(job) -> None:
    try:
        job()
    except Exception as error:  # noqa: BLE001 — a warm-up that fails leaves the compile to the first step
        logger.info(f"Inkling 2 kernel warm-up: {job.__name__} raised {type(error).__name__}: {str(error)[:300]}")


def _warm(model: str, revision: str | None, trust_remote_code: bool) -> None:
    started = time.perf_counter()
    try:
        from transformers import AutoConfig  # noqa: PLC0415

        config = AutoConfig.from_pretrained(model, revision=revision, trust_remote_code=trust_remote_code)
        text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
        if getattr(config, "model_type", None) not in _MODEL_TYPES:
            return
        device = torch.device("cuda", torch.cuda.current_device())
        jobs = _jobs(text_config, device, torch.bfloat16)
    except Exception as error:  # noqa: BLE001 — as above
        logger.info(f"Inkling 2 kernel warm-up skipped: {type(error).__name__}: {str(error)[:300]}")
        return
    with ThreadPoolExecutor(max_workers=_THREADS) as pool:
        list(pool.map(_guarded, jobs))
    torch.cuda.synchronize()
    logger.info(
        f"Inkling 2 kernel warm-up: {len(jobs)} kernel families compiled in {time.perf_counter() - started:.1f} s."
    )


def start_inkling2_kernel_warm_up(model_config) -> None:
    """Start compiling on a daemon thread, once per process, where the run's checkpoint may be an Inkling 2 (the
    thread reads its config and returns for any other family). ``model_config`` is the script's ``ModelArguments``."""
    if _thread or not inkling2_fused_kernels_enabled() or not torch.cuda.is_available():
        return
    try:
        args = (
            model_config.model_name_or_path,
            getattr(model_config, "model_revision", None),
            bool(getattr(model_config, "trust_remote_code", False)),
        )
    except (AttributeError, TypeError, ValueError):
        return
    if "inkling" not in str(args[0]).lower():
        # A local path may name the family nowhere; its kernels then compile in the first step.
        return
    _thread.append(threading.Thread(target=_warm, args=args, daemon=True, name="inkling2-kernel-warm-up"))
    _thread[0].start()


def join_inkling2_kernel_warm_up() -> None:
    """Wait for a started warm-up, so the first step compiles nothing a side thread is half way through."""
    if _thread and _thread[0].is_alive():
        _thread[0].join()
