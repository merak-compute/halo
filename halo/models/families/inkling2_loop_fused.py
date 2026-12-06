"""Inkling-2-Mini's decoder layers on the fused kernels of :mod:`halo.kernels.inkling2_loop_fused`.

The layer, its attention and the block / message residuals compute what the family's patched forwards compute
(:mod:`halo.models.families.inkling2`), with each per-token elementwise chain (norms, clips, the short convolutions
and the residual adds around them, the message gates, the output gate, the softcapped SwiGLU) one kernel forward and
one backward. A call the kernels do not cover (a KV cache, a padding or convolution mask, packed documents, an eager
attention, a trained weight the kernels hold frozen, a dtype other than bf16) runs the patched forward it wraps.
``HALO_INKLING2_FUSED=0`` leaves every class as the family's patches left it."""

from __future__ import annotations

import functools
import gc
import logging
import math
import sys
import threading
import time

import torch
import torch.nn.functional as F
import transformers.models.inkling2_loop.modeling_inkling2_loop as loop_modeling

from halo.env import (
    inkling2_attention_stash_enabled,
    inkling2_band_attention_enabled,
    inkling2_checkpoint_plan_enabled,
    inkling2_cuda_graphs_enabled,
    inkling2_fused_enabled,
    inkling2_fused_head_enabled,
    inkling2_fused_min_row,
    inkling2_lean_kept_calls_enabled,
    inkling2_moe_gather_enabled,
    inkling2_moe_tail_enabled,
    inkling2_expert_gemm_enabled,
    inkling2_fast_router_enabled,
    inkling2_padded_head_enabled,
    inkling2_read_norm_enabled,
    inkling2_table_cross_entropy_enabled,
    inkling2_router_top_k_enabled,
    inkling2_sparse_router_enabled,
)
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward

logger = logging.getLogger(__name__)

_MARK = "_halo_inkling2_fused"
_FROZEN_ATTR = "_halo_fused_frozen"
_POSITION_SCALE_ATTR = "_halo_fused_position_scale"
_NO_TAPS_ATTR = "_halo_fused_no_taps"

_LOOP_PARAMS = (
    "hidden_states",
    "block_states",
    "messages",
    "attention_mask",
    "relative_distance",
    "conv_mask",
    "cache",
    "cache_offset",
)
_PLAIN_PARAMS = ("hidden_states", "block_states", "attention_mask", "relative_distance", "conv_mask", "cache")

# Whether the call running on this thread has rows shorter than inkling2_fused_min_row(): set by the head and by each
# decoder-layer call (which a checkpoint's recompute calls again, on the backward's thread), read by every fused path.
_ROW = threading.local()


def _fused_on() -> bool:
    """Whether a fused path may serve the current call: the kernels on, and its rows not below the stock length."""
    return inkling2_fused_enabled() and not getattr(_ROW, "stock", False)


class _row_scope:
    """Marks the calls inside as running rows of ``length`` tokens (None: unknown, the enclosing scope stands)."""

    def __init__(self, length):
        self.stock = None if length is None else 0 < length < inkling2_fused_min_row()

    def __enter__(self):
        self.previous = getattr(_ROW, "stock", False)
        if self.stock is not None:
            _ROW.stock = self.stock
        return self

    def __exit__(self, *exc):
        _ROW.stock = self.previous
        return False


def _row_length(tensor) -> int | None:
    """The row length of a ``[B, S, ...]`` hidden state or ``[B, S]`` ids."""
    if isinstance(tensor, torch.Tensor) and tensor.dim() >= 2:
        return int(tensor.shape[1])
    return None


# The (text config, device) whose kernels are still to be compiled, and whether a warm-up was noted in this process.
_WARM_PENDING: list[tuple] = []
_WARM_NOTED: list[bool] = []


def finish_inkling2_loop_fused_warm_up() -> None:
    """Compile the fused kernels now, on threads this one starts and waits for. The compiles must not overlap a
    write to ``os.environ`` by the main thread (a C-level ``getenv`` racing it reads freed memory: three slow-tier
    launches segfaulted so), and the model load and the accelerator's set-up both write it; with the main thread
    waiting here, nothing does. Called before the trainer builds its accelerator, and by the first fused call. The
    time before the measured steps is not scored, so nothing is gained by overlapping the load."""
    if not _WARM_PENDING:
        return
    text, device = _WARM_PENDING.pop()
    from halo.kernels import inkling2_br_cuda  # noqa: PLC0415

    # The CUDA block residual's library, built in the background since the config was seen.
    inkling2_br_cuda.finish_build()
    threads = [
        threading.Thread(target=_warm, args=(jobs, device), daemon=True, name="inkling2-fused-warm-up")
        for jobs in _warm_jobs(text, device)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def _kernels():
    from halo.kernels import inkling2_loop_fused  # noqa: PLC0415 - Triton loads with the first fused call

    if _WARM_PENDING and threading.current_thread() is threading.main_thread():
        finish_inkling2_loop_fused_warm_up()
    return inkling2_loop_fused


def _warm_jobs(text, device: torch.device) -> list:
    """Every kernel variant a forward and backward of Inkling-2-Mini launches, once, on 64 tokens of zeros: the same
    dtypes, layouts and integer divisibilities as a run whose token counts are multiples of 16."""
    from halo.kernels import inkling2_loop_fused as k  # noqa: PLC0415

    hidden = text.hidden_size
    width = text.moe_intermediate_size
    heads, kv_heads, head_dim = text.num_attention_heads, text.num_key_value_heads, text.head_dim
    d_rel = text.d_rel
    conv_k = text.conv_kernel_size
    sconv_k = getattr(text, "sconv_kernel_size", conv_k)
    tokens = 64
    bf16, fp32 = torch.bfloat16, torch.float32

    def z(*shape, dtype=bf16, grad=True):
        return torch.zeros(shape, device=device, dtype=dtype, requires_grad=grad)

    def run(out, inputs):
        # The node's own backward, on this thread: its kernels are all the warm-up is after, the autograd engine
        # would run it on its device thread (one for every warm-up thread), and no backward of the warm-up then
        # runs there while the main thread sets the run up.
        out.grad_fn.apply(torch.zeros_like(out))

    def swiglu():
        gu = z(tokens, 2 * width)
        run(k.softcapped_swiglu_packed(gu, text.mlp_gate_softcap, text.mlp_up_softcap), [gu])
        # The router's backward over the selected experts.
        experts = getattr(text, "num_experts", None) or 128
        flat = z(tokens, hidden)
        logits = k.router_logits(flat, z(experts, hidden, dtype=fp32, grad=False))
        logits.grad_fn.indices = torch.zeros((tokens, text.num_experts_per_tok), device=device, dtype=torch.int64)
        run(logits, [flat])
        # The tensor-core logits of the steps above 4,096 tokens (both tiles).
        for large in (False, True):
            k.router_fast(flat.detach(), z(experts, hidden, dtype=fp32, grad=False), large)

    def residuals():
        combos = [(0, True, 1, fp32)]
        for n in range(1, 5):
            combos += [(n, False, 1, bf16), (n, False, 1, fp32), (n, False, 3, bf16), (n, True, 1, fp32)]
        for n, extra, queries, partial_dtype in combos:
            blocks = z(1, tokens, n, hidden)
            ext = z(1, tokens, hidden) if extra else None
            partial = z(1, tokens, hidden, dtype=partial_dtype)
            out = k.block_residual(blocks, ext, partial, z(queries, hidden, grad=False), 1e-6)
            run(out, [t for t in (blocks, ext, partial) if t is not None])
        # The message read: one finished block of a three-block stack, against the previous pass's hidden state.
        stack = z(1, tokens, 3, hidden)
        partial = z(1, tokens, hidden)
        run(k.block_residual(stack[..., 2:, :], None, partial, z(4, hidden, grad=False), 1e-6), [stack, partial])

    def convolutions():
        weight = z(hidden, conv_k, grad=False)
        x, add, residual = z(1, tokens, hidden), z(1, tokens, hidden), z(1, tokens, hidden, dtype=fp32)
        run(k.conv_residual_fp32(x, weight, add), [x, add])
        run(k.conv_residual_fp32(x, weight, None), [x])
        run(k.conv_residual_out(x, weight, residual), [x, residual])
        normed = z(1, tokens, hidden, dtype=fp32)
        run(k.rms_norm_cast(normed, z(hidden, grad=False), 1e-6, bf16), [normed])
        run(k.rms_norm_cast(normed, z(hidden, grad=False), 1e-6, bf16, "out"), [normed])

    def head_norms():
        position_scale = torch.ones(tokens, device=device, dtype=fp32)
        for dim in (head_dim, d_rel):
            x = z(1, tokens, heads * dim)
            scale = z(heads, dim, grad=False)
            run(k.head_norm(x, heads, k.NORM_L2_CLIP, scale=scale, threshold=1.0), [x])
            run(k.head_norm(x, heads, k.NORM_L2_CLIP, scale=scale, position_scale=position_scale, threshold=1.0), [x])
            run(k.head_norm(x, heads, k.NORM_L2_CLIP, scale=scale, threshold=1.0, from_out=True), [x])
        weight = z(kv_heads * head_dim, sconv_k, grad=False)
        x = z(1, tokens, kv_heads * head_dim)
        for from_out in (False, True):
            run(k.head_norm(x, kv_heads, k.NORM_L2_CLIP, conv_weight=weight, threshold=1.0, from_out=from_out), [x])
            run(k.head_norm(x, kv_heads, k.NORM_RMS, conv_weight=weight, eps=1e-6, from_out=from_out), [x])
        static = z(sconv_k, kv_heads * head_dim, grad=False)
        dynamic = z(1, tokens, kv_heads * sconv_k)
        for norm, kwargs in ((k.NORM_L2_CLIP, {"threshold": 1.0}), (k.NORM_RMS, {"eps": 1e-6})):
            out = k.head_norm(x, kv_heads, norm, conv_weight=static, dynamic_weight=dynamic, **kwargs)
            run(out, [x, dynamic])

    def gates():
        attn, gate = z(1, tokens, heads * head_dim), z(1, tokens, heads * head_dim)
        run(k.gated_output(attn, gate), [attn, gate])
        hidden_states = z(1, tokens, hidden, dtype=fp32)
        messages = z(1, tokens, 4, hidden, dtype=fp32)
        run(k.message_norm_cat(hidden_states, messages.select(-2, 1), 1e-6, bf16), [hidden_states, messages])
        projected = z(1, tokens, 2 * hidden)
        out = k.message_combine(projected, hidden_states, messages.select(-2, 1))
        run(out, [projected, hidden_states, messages])
        # The one-node gate the layers run (its fused backward kernel).
        down, stacked = z(64, 2 * hidden, grad=False), z(2 * hidden, 64, grad=False)
        weight = z(hidden, grad=False)
        for relaxed in (False, True):
            gate_args = (hidden_states, messages.select(-2, 1), down, stacked, weight, 1e-6, 1e-6, bf16)
            run(k.message_gate_norm(*gate_args, relaxed=relaxed), [])
        # Two gates of one hidden row: the second's backward adds the first's gradient in its kernel.
        sink = k.RowSink()
        pair = [k.message_gate_norm(*gate_args, relaxed=True, h_sink=sink) for _ in range(2)]
        run(pair[1], [])
        run(pair[0], [])

    def band():
        if not inkling2_band_attention_enabled():
            return
        from halo.kernels.inkling2_band_attention import band_attention  # noqa: PLC0415

        extent = text.rel_extent
        # One length per forward tile config (at most LARGE_TOKENS tokens, and above it with the far part).
        for length, full in ((extent, False), (extent + 128, False), (extent + 128, True)):
            if full and not _fa3_available():
                continue
            q = z(1, length, heads, head_dim)
            k_, v_ = z(1, length, kv_heads, head_dim), z(1, length, kv_heads, head_dim)
            rel_states, sinks = z(1, length, heads, d_rel), z(1, length, heads)
            proj = z(d_rel, extent, grad=False)
            out = band_attention(q, k_, v_, rel_states, proj, sinks, head_dim**-0.5, extent, full)
            run(out, [q, k_, v_, rel_states, sinks])

    def moe_tail():
        if not inkling2_moe_tail_enabled():
            return
        from halo.kernels.moe_permute import build_inv_map  # noqa: PLC0415

        top_k, rows_per_token = text.num_experts_per_tok, tokens
        routed = rows_per_token * top_k
        gate_up = z(routed, 2 * width)
        down = z(2, width, hidden, grad=False)
        offs = torch.tensor([routed // 2, routed], device=device, dtype=torch.int32)
        weights = z(routed)
        sorted_token_idx = torch.arange(routed, device=device) % rows_per_token
        inv_map = build_inv_map(sorted_token_idx, rows_per_token, top_k)
        out = k.frozen_moe_tail(
            gate_up, down, offs, weights, sorted_token_idx, inv_map, text.mlp_gate_softcap, text.mlp_up_softcap
        )
        run(out, [gate_up, weights])
        from halo.kernels.moe_permute import gather_rows  # noqa: PLC0415

        gather_rows(torch.zeros(rows_per_token, hidden, device=device, dtype=bf16), sorted_token_idx)

    def expert_gemm():
        if not inkling2_expert_gemm_enabled():
            return
        from halo.kernels import inkling2_expert_gemm as eg  # noqa: PLC0415

        # One binary per kernel serves every K, N divisible by 16 (the expert count is compiled in).
        experts = getattr(text, "num_experts", None) or getattr(text, "n_routed_experts", None) or 128
        weight = torch.zeros((experts, 128, 256), device=device, dtype=bf16)
        offs = torch.arange(1, experts + 1, device=device, dtype=torch.int32)
        eg.gmm(torch.zeros((experts, 128), device=device, dtype=bf16), weight, offs)
        eg.gmm(torch.zeros((experts, 128), device=device, dtype=bf16), weight, offs, index=torch.arange(experts, device=device))
        eg.gmm_t(torch.zeros((experts, 256), device=device, dtype=bf16), weight, offs)
        wide = torch.zeros((experts, 256, 256), device=device, dtype=bf16)
        eg.gmm_t(torch.zeros((experts, 256), device=device, dtype=bf16), wide, offs, eg.BWD_CONFIG_WIDE)
        eg.gmm_t(torch.zeros((experts, 256), device=device, dtype=bf16), weight, offs, eg.BWD_CONFIG_SMALL)

    def head():
        if not inkling2_fused_head_enabled():
            return
        _install_flce_backward_without_sync()
        import liger_kernel.ops.fused_linear_cross_entropy as flce  # noqa: PLC0415

        grad = torch.zeros(tokens, hidden, device=device, dtype=bf16)
        flce.fused_linear_cross_entropy_backward(torch.ones((), device=device), grad, None, None)

    def relaxed_read(queries, n, extra, partial_dtype, added, summed):
        """One block-residual backward variant of the steps above _EXACT_MAX_TOKENS: split rows for several queries,
        a linked gradient ``added`` in the kernel, the block states' gradient ``summed`` onto a sink's."""
        ext = z(1, tokens, hidden) if extra else None
        link = [torch.zeros(tokens, hidden, device=device, dtype=bf16)] if added else None
        sink = k.GradSink().register()
        if summed:
            sink.register().buffer = torch.zeros(1, tokens, n, hidden, device=device, dtype=bf16)
        partial = z(1, tokens, hidden, dtype=partial_dtype)
        query = z(queries, hidden, grad=False)
        out = k.block_residual(z(1, tokens, n, hidden), ext, partial, query, 1e-6, link, queries > 1, sink, True)
        rows = out if queries > 1 else (out,)
        rows[0].grad_fn.apply(*[torch.zeros_like(row) for row in rows])

    def relaxed_inputs():
        # The attention input's reads: one query (sliding) with and without the linked hidden-state gradient, three
        # (full); and the message reads' four.
        for n in (2, 4):
            for summed in (False, True):
                relaxed_read(1, n, False, bf16, False, summed)
                relaxed_read(1, n, False, bf16, True, summed)
                relaxed_read(3, n, False, bf16, True, summed)
        for summed in (False, True):
            relaxed_read(4, 2, False, bf16, False, summed)

    def relaxed_mlp():
        # The MLP input's reads, with the linked residual gradient.
        for n in (2, 4):
            for extra in (False, True):
                for summed in (False, True):
                    relaxed_read(1, n, extra, fp32, True, summed)

    # One group a thread. The jobs of a group share kernel functions; of the groups only the first and the last two
    # do (other variants of the block-residual backward kernel). Timed with three threads running together: residuals
    # 11.7 s, band 5.8, convolutions 4.6, head_norms 4.0, the rest ~1 each; the weights load in ~18 s.
    return [
        [residuals],
        [convolutions, head_norms, gates],
        [band, expert_gemm, swiglu, moe_tail, head],
        [relaxed_inputs],
        [relaxed_mlp],
    ]


def _warm(jobs: list, device: torch.device) -> None:
    started = time.perf_counter()
    try:
        with torch.cuda.device(device):
            for job in jobs:
                try:
                    job()
                except Exception as error:  # noqa: BLE001 - a failed warm-up leaves the compile to the first call
                    logger.info(f"Inkling-2-Mini fused warm-up: {job.__name__} raised {type(error).__name__}: {error}")
            torch.cuda.synchronize(device)
    except Exception as error:  # noqa: BLE001 - as above
        logger.info(f"Inkling-2-Mini fused warm-up skipped: {type(error).__name__}: {error}")
        return
    names = ", ".join(job.__name__ for job in jobs)
    logger.info(f"Inkling-2-Mini fused kernels ({names}) compiled in {time.perf_counter() - started:.1f} s")


def start_inkling2_loop_fused_warm_up(config) -> None:
    """Note an Inkling-2-Mini config on CUDA whose fused kernels to compile, once per process;
    :func:`finish_inkling2_loop_fused_warm_up` compiles them (five threads, ~13 s; one thread took 24 s)."""
    if _WARM_NOTED or not inkling2_fused_enabled() or not torch.cuda.is_available():
        return
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    if getattr(text, "model_type", None) != "inkling2_loop_text":
        return
    _WARM_NOTED.append(True)
    _WARM_PENDING.append((text, torch.device("cuda", torch.cuda.current_device())))
    from halo.kernels import inkling2_br_cuda  # noqa: PLC0415

    # nvcc in a process of its own while the weights load (see inkling2_br_cuda).
    inkling2_br_cuda.start_build()


def _frozen(module: torch.nn.Module, params) -> bool:
    flag = module.__dict__.get(_FROZEN_ATTR)
    if flag is None:
        flag = all(not p.requires_grad for p in params)
        module.__dict__[_FROZEN_ATTR] = flag
    return flag


def _layer_frozen(layer) -> bool:
    """The weights the kernels read as constants take no gradient: the convolution taps, the residual queries, the
    projection scales and the message gates."""

    def params():
        attn = layer.self_attn
        yield layer.mlp_input.query
        if layer.attention_input is not None:
            yield layer.attention_input.query
        yield layer.post_attention_convolution.conv1d.weight
        yield layer.post_mlp_convolution.conv1d.weight
        yield attn.q_proj.norm.scale
        yield attn.relative_position_bias.norm.scale
        if attn.is_sliding:
            yield attn.k_proj.sconv.conv1d.weight
            yield attn.v_proj.sconv.conv1d.weight
        for name in ("q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"):
            gate = getattr(layer, name, None)
            if gate is not None:
                yield gate.down_proj.weight
                yield gate.forget_gate_proj.weight
                yield gate.message_gate_proj.weight

    return _frozen(layer, params())


def _no_document_taps(position_ids: torch.Tensor | None, layer) -> bool:
    """One row of consecutive positions per batch row: no convolution tap crosses a document start. Cached on the
    forward's ``position_ids``."""
    if position_ids is None or position_ids.dim() != 2:
        return False
    cached = getattr(position_ids, _NO_TAPS_ATTR, None)
    if cached is None:
        from halo.models.families.inkling2 import crossing_taps  # noqa: PLC0415
        from halo.models.segment_markers import positions_restart  # noqa: PLC0415

        if position_ids.shape[0] != 1:
            cached = not positions_restart(position_ids)
        else:
            sizes = {layer.post_attention_convolution.conv_kernel_size, layer.post_mlp_convolution.conv_kernel_size}
            attn = layer.self_attn
            sizes.add(attn.k_proj.sconv.conv_kernel_size)
            cached = not any(crossing_taps(position_ids, size) for size in sizes)
        setattr(position_ids, _NO_TAPS_ATTR, cached)
    return cached


def _position_scale(log_scale, position_ids: torch.Tensor, batch: int, length: int) -> torch.Tensor:
    """``Inkling2LoopLogScale``'s per-token factor, ``[batch * length]`` fp32, cached on ``position_ids``."""
    key = (batch, length, float(log_scale.log_scaling_alpha), float(log_scale.log_scaling_n_floor))
    cache = getattr(position_ids, _POSITION_SCALE_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _POSITION_SCALE_ATTR, cache)
    scale = cache.get(key)
    if scale is None:
        with torch.no_grad():
            scale = 1.0 + log_scale.log_scaling_alpha * torch.log(
                ((position_ids + 1).float() / log_scale.log_scaling_n_floor).clamp(min=1.0)
            )
            scale = scale.expand(batch, length).reshape(-1).contiguous()
        cache[key] = scale
    return scale


def _conv_weight(conv) -> torch.Tensor:
    weight = conv.conv1d.weight
    return weight.reshape(weight.shape[0], weight.shape[-1])


def _gate_weight(gate) -> torch.Tensor:
    """``[forget_gate_proj; message_gate_proj]`` stacked once (both frozen), one GEMM for both projections."""
    forget, message = gate.forget_gate_proj.weight, gate.message_gate_proj.weight
    key = (forget.data_ptr(), message.data_ptr(), forget.dtype, forget.device)
    cached = gate.__dict__.get("_halo_fused_gate_weight")
    if cached is None or cached[0] != key:
        with torch.no_grad():
            stacked = torch.cat([forget, message], dim=0).contiguous()
        cached = (key, stacked)
        gate.__dict__["_halo_fused_gate_weight"] = cached
    return cached[1]


def _message_gate(gate, hidden: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """The family's ``_message_gate_forward``: fp32 ``(1 - tanh(F g)) * h + tanh(M g) * m`` with
    ``g = down([rms(h) | rms(m)])``."""
    k = _kernels()
    down = gate.down_proj.weight
    gate_in = k.message_norm_cat(hidden, message, gate.norm.eps, down.dtype)
    stacked = _gate_weight(gate)
    projected = F.linear(F.linear(gate_in, down).to(stacked.dtype), stacked)
    return k.message_combine(projected, hidden, message)


_ALL_ONES_ATTR = "_halo_fused_all_ones"
_FA3: list[bool] = []


def _fa3_available() -> bool:
    if not _FA3:
        try:
            from flash_attn_interface import _flash_attn_backward, _flash_attn_forward  # noqa: F401, PLC0415

            _FA3.append(torch.cuda.get_device_capability()[0] == 9)
        except Exception:  # noqa: BLE001 - no FA3 build: full layers keep FlexAttention
            _FA3.append(False)
    return _FA3[0]


def _band_covers(attn, query: torch.Tensor, attention_mask, extent: int) -> bool:
    """The banded kernel's case: no padding (one document per row is the layer's own check), the band equal to the
    relative extent (a sliding layer's window is its extent), bf16 head-dim-128 states, and FA3 for a full layer's
    far part."""
    if not inkling2_band_attention_enabled() or query.dtype != torch.bfloat16 or query.shape[-1] not in (64, 128):
        return False
    from halo.kernels.inkling2_band_attention import sheared_logits_cover  # noqa: PLC0415

    if not sheared_logits_cover(attn.relative_position_bias.proj):
        return False
    if attn.is_sliding and attn.sliding_window != extent:
        return False
    if not attn.is_sliding and query.shape[1] > extent and not _fa3_available():
        return False
    if attention_mask is not None:
        if not isinstance(attention_mask, torch.Tensor) or attention_mask.dim() != 2:
            return False
        all_ones = getattr(attention_mask, _ALL_ONES_ATTR, None)
        if all_ones is None:
            all_ones = bool(attention_mask.bool().all())
            setattr(attention_mask, _ALL_ONES_ATTR, all_ones)
        if not all_ones:
            return False
    return True


def _linear_parts(linear):
    """``(base weight, LoRA A, LoRA B, scaling)`` of a bias-free ``nn.Linear`` (A, B and scaling None) or of a PEFT
    LoRA linear in its plain training state (one active adapter, unmerged, no DoRA, identity dropout, no LoRA bias);
    None for anything else."""
    if type(linear) is torch.nn.Linear:
        return (linear.weight, None, None, None) if linear.bias is None else None
    base = getattr(linear, "base_layer", None)
    if type(base) is not torch.nn.Linear or base.bias is not None:
        return None
    if getattr(linear, "merged", False) or getattr(linear, "disable_adapters", False):
        return None
    adapters = list(getattr(linear, "active_adapters", None) or [])
    if len(adapters) != 1:
        return None
    name = adapters[0]
    modules_a, modules_b = getattr(linear, "lora_A", None), getattr(linear, "lora_B", None)
    if modules_a is None or modules_b is None or name not in modules_a or name not in modules_b:
        return None
    lora_a, lora_b = modules_a[name], modules_b[name]
    if type(lora_a) is not torch.nn.Linear or type(lora_b) is not torch.nn.Linear:
        return None
    dropouts = getattr(linear, "lora_dropout", None)
    if dropouts is None or name not in dropouts or name not in getattr(linear, "scaling", {}):
        return None
    if lora_a.bias is not None or lora_b.bias is not None:
        return None
    if (getattr(linear, "use_dora", None) or {}).get(name, False):
        return None
    if (getattr(linear, "lora_bias", None) or {}).get(name, False):
        return None
    if not isinstance(dropouts[name], torch.nn.Identity):
        return None
    return base.weight, lora_a.weight, lora_b.weight, linear.scaling[name]


# Above this many tokens per step, the full layers' K/V dynamic short convolution and norm run as one kernel pair
# (~50 ms of generic fp32 ops per 16k-token step), the projections reading one input as one autograd node
# (_ProjectionGroup) and the weighted norms with their cast as one kernel; at and below it, the modules' own ops.
# Every size takes them (measured: 1024x1 0.19 -> 0.18 s, 4096x1 0.46 -> 0.42 s, 16384x1 1.99 -> 1.78 s).
_LARGE_STEP_TOKENS = 0


def _dynamic_key_value(proj, x: torch.Tensor, norm: int):
    """A full layer's ``KeyValueProjection.forward`` (linear, dynamic short convolution, L2 clip or RMS norm) through
    the fused per-head kernel, ``[B, heads, S, D]``; None where the shape is small or the modules are not the plain
    frozen ones it covers."""
    if x.shape[0] * x.shape[1] <= _LARGE_STEP_TOKENS:
        return None
    sconv = getattr(proj, "sconv", None)
    static = getattr(sconv, "static_weight", None)
    weight_proj = getattr(sconv, "weight_proj", None)
    head_dim = getattr(proj, "head_dim", None)
    if not isinstance(static, torch.Tensor) or not isinstance(weight_proj, torch.nn.Linear) or head_dim is None:
        return None
    heads, kernel = getattr(sconv, "num_heads", None), getattr(sconv, "conv_kernel_size", None)
    if heads is None or kernel is None or static.requires_grad or weight_proj.weight.requires_grad:
        return None
    if static.dim() != 2 or tuple(static.shape) != (kernel, heads * head_dim):
        return None
    if weight_proj.out_features != heads * kernel or x.dtype != torch.bfloat16:
        return None
    k = _kernels()
    grouped = _projection_group(x, [proj.linear, weight_proj])
    states, dynamic = grouped if grouped is not None else (proj.linear(x), weight_proj(x))
    if states.dtype != x.dtype or dynamic.dtype != x.dtype or states.shape[-1] != heads * head_dim:
        return None
    if norm == k.NORM_L2_CLIP:
        threshold = getattr(proj.norm, "threshold", None)
        if threshold is None:
            return None
        out = k.head_norm(states, heads, norm, conv_weight=static, dynamic_weight=dynamic, threshold=threshold)
    else:
        eps = getattr(proj.norm, "eps", None)
        if eps is None:
            return None
        out = k.head_norm(states, heads, norm, conv_weight=static, dynamic_weight=dynamic, eps=eps)
    return out.transpose(1, 2)


# Output width up to which a projection's term of the input gradient joins the stacked GEMM (rel 384, sink 24,
# k / v 1024 against q and the output gate at 3072: stacking those would copy more than their own pass moves).
_NARROW_PROJECTION = 1024


def _power_of_two(value: float) -> bool:
    return value > 0 and math.frexp(value)[0] == 0.5


class _ProjectionGroup(torch.autograd.Function):
    """``[x @ W.T (+ (x @ A.T) @ B.T * scaling)]`` for frozen weights ``W`` and LoRA ``A``/``B`` (or none) reading one
    input: the LoRA term accumulated into the frozen projection's output by the GEMM itself, and in the backward every
    projection's input gradient accumulated into one buffer, where autograd would add each LoRA term and each consumer's
    gradient as a separate elementwise pass."""

    @staticmethod
    def forward(ctx, x, parts, *lora_weights):
        flat = x.reshape(-1, x.shape[-1])
        # Above the exact steps, the adapters' A sides as one stacked GEMM each way (each is a pass over the input,
        # and in the backward over the input gradient: ~9 passes of 75 MB a call at 16,384 tokens with four adapters).
        adapters = [part[1] for part in parts if part[1] is not None]
        merged = len(adapters) > 1 and flat.shape[0] > _EXACT_MAX_TOKENS
        if merged:
            low_all = torch.mm(flat, torch.cat(adapters, dim=0).t())
            merged_lows = iter(low_all.split([a.shape[0] for a in adapters], dim=1))
        outs, lows = [], []
        for weight, lora_a, lora_b, scaling in parts:
            out = torch.mm(flat, weight.t())
            if lora_a is not None:
                low = next(merged_lows) if merged else torch.mm(flat, lora_a.t())
                out.addmm_(low, lora_b.t(), alpha=scaling)
                lows.append(low)
            outs.append(out.view(*x.shape[:-1], weight.shape[0]))
        ctx.save_for_backward(flat, *([low_all] if merged else lows))
        ctx.parts = parts
        ctx.merged = merged
        ctx.x_shape = x.shape
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grads):
        flat, *lows = ctx.saved_tensors
        parts = ctx.parts
        merged = ctx.merged
        if merged:
            lows = lows[0].split([part[1].shape[0] for part in parts if part[1] is not None], dim=1)
        d_x = None
        lora_grads = []
        pending = []  # (position of the adapter's A gradient, d_low, A), merged
        # Above the exact steps, the narrow projections' terms of the input gradient as one stacked GEMM: each term
        # on its own is a read and a write of the [rows, H] gradient (five of them a call with shared k / v).
        relaxed = flat.shape[0] > _EXACT_MAX_TOKENS
        narrow = []  # (gradient, weight) of the stacked terms
        lows_iter = iter(lows)
        for (weight, lora_a, lora_b, scaling), grad in zip(parts, grads, strict=True):
            low = next(lows_iter) if lora_a is not None else None
            if grad is None:
                if lora_a is not None:
                    lora_grads += [None, None]
                continue
            g = grad.reshape(-1, grad.shape[-1])
            if relaxed and weight.shape[0] <= _NARROW_PROJECTION:
                narrow.append((g, weight))
            elif d_x is None:
                d_x = torch.mm(g, weight)
            else:
                d_x.addmm_(g, weight)
            if lora_a is not None:
                if _power_of_two(scaling):
                    # The GEMM scales by a power of two exactly, before it rounds: the bits of the product scaled
                    # after it, in one launch instead of two (sbx/lorab.py).
                    d_low = g.new_empty((g.shape[0], lora_b.shape[1])).addmm_(g, lora_b, beta=0.0, alpha=scaling)
                    d_b = g.new_empty((g.shape[1], low.shape[1])).addmm_(g.t(), low, beta=0.0, alpha=scaling)
                else:
                    d_low = torch.mm(g, lora_b).mul_(scaling)
                    d_b = torch.mm(g.t(), low).mul_(scaling)
                if merged:
                    pending.append((len(lora_grads), d_low, lora_a))
                    lora_grads += [None, d_b]
                else:
                    d_a = torch.mm(d_low.t(), flat)
                    if relaxed:
                        narrow.append((d_low, lora_a))
                    elif d_x is None:
                        d_x = torch.mm(d_low, lora_a)
                    else:
                        d_x.addmm_(d_low, lora_a)
                    lora_grads += [d_a, d_b]
        if pending:
            d_low_all = torch.cat([d_low for _, d_low, _ in pending], dim=1)
            d_a_all = torch.mm(d_low_all.t(), flat)
            narrow.append((d_low_all, torch.cat([lora_a for _, _, lora_a in pending], dim=0)))
            start = 0
            for position, _, lora_a in pending:
                lora_grads[position] = d_a_all[start : start + lora_a.shape[0]]
                start += lora_a.shape[0]
        if narrow:
            if len(narrow) == 1:
                g, weight = narrow[0]
            else:
                g = torch.cat([term for term, _ in narrow], dim=1)
                weight = torch.cat([w for _, w in narrow], dim=0)
            if d_x is None:
                d_x = torch.mm(g, weight)
            else:
                d_x.addmm_(g, weight)
        if d_x is not None:
            d_x = d_x.view(ctx.x_shape)
        return (d_x, None, *lora_grads)


def _projection_group(x: torch.Tensor, linears) -> list | None:
    """``[linear(x) for linear in linears]`` through :class:`_ProjectionGroup` above the fused-path token count, for
    plain bias-free or plain-LoRA linears with frozen bf16 weights; None otherwise (the modules run as they are)."""
    if x.dim() != 3 or x.shape[0] * x.shape[1] <= _LARGE_STEP_TOKENS or x.dtype != torch.bfloat16:
        return None
    parts = [_linear_parts(linear) for linear in linears]
    if any(part is None for part in parts):
        return None
    lora = []
    for weight, lora_a, lora_b, _ in parts:
        if weight.requires_grad or weight.dtype != x.dtype:
            return None
        if lora_a is not None:
            if lora_a.dtype != x.dtype or lora_b.dtype != x.dtype:
                return None
            lora += [lora_a, lora_b]
    parts = tuple((w, a, b, None if s is None else float(s)) for w, a, b, s in parts)
    return list(_ProjectionGroup.apply(x, parts, *lora))


def _attention(attn, q_in, k_in, v_in, attention_mask, position_ids, extra, hold=None):
    """``Inkling2Loop{Sliding,Full}Attention.forward`` with the compact relative logits, through o_proj. ``hold``:
    whether the relative logits are held for the backward (None: the band kernel's own token rule)."""
    k = _kernels()
    batch, length, _ = q_in.shape
    full = not attn.is_sliding
    q_norm = attn.q_proj.norm
    rel = attn.relative_position_bias
    position_scale = _position_scale(q_norm.log_scale, position_ids, batch, length) if full else None
    shared = not full and k_in is q_in and v_in is q_in
    linears = [attn.q_proj.linear, rel.linear, attn.sink_proj, attn.o_proj.gate_proj]
    if shared:
        linears += [attn.k_proj.linear, attn.v_proj.linear]
    grouped = _projection_group(q_in, linears)
    if grouped is not None:
        q_lin, rel_lin, sink_logits, gate = grouped[:4]
        k_lin, v_lin = (grouped[4], grouped[5]) if shared else (None, None)
    else:
        q_lin, rel_lin = attn.q_proj.linear(q_in), rel.linear(q_in)
        sink_logits, gate = attn.sink_proj(q_in), attn.o_proj.gate_proj(q_in)
        k_lin = v_lin = None
    if full:
        query = k.head_norm(
            q_lin,
            attn.num_heads,
            k.NORM_L2_CLIP,
            scale=q_norm.scale,
            position_scale=position_scale,
            threshold=q_norm.l2_clip.threshold,
        )
        key_states = _dynamic_key_value(attn.k_proj, k_in, k.NORM_L2_CLIP)
        if key_states is None:
            key_states = attn.k_proj(k_in)
        value_states = _dynamic_key_value(attn.v_proj, v_in, k.NORM_RMS)
        if value_states is None:
            value_states = attn.v_proj(v_in)
        rel_states = k.head_norm(
            rel_lin,
            rel.num_heads,
            k.NORM_L2_CLIP,
            scale=rel.norm.scale,
            position_scale=_position_scale(rel.norm.log_scale, position_ids, batch, length),
            threshold=rel.norm.l2_clip.threshold,
        )
    else:
        # A lean call's norms do not hold their inputs (the projections' outputs, 7.6 kB a token that nothing else
        # holds): their backward works from the outputs the attention holds anyway.
        lean = _LEAN[0]
        query = k.head_norm(
            q_lin, attn.num_heads, k.NORM_L2_CLIP, scale=q_norm.scale, threshold=q_norm.threshold, from_out=lean
        )
        key_states = k.head_norm(
            k_lin if k_lin is not None else attn.k_proj.linear(k_in),
            attn.num_key_value_heads,
            k.NORM_L2_CLIP,
            conv_weight=_conv_weight(attn.k_proj.sconv),
            threshold=attn.k_proj.norm.threshold,
            from_out=lean,
        ).transpose(1, 2)
        value_states = k.head_norm(
            v_lin if v_lin is not None else attn.v_proj.linear(v_in),
            attn.num_key_value_heads,
            k.NORM_RMS,
            conv_weight=_conv_weight(attn.v_proj.sconv),
            eps=attn.v_proj.norm.eps,
            from_out=lean,
        ).transpose(1, 2)
        rel_states = k.head_norm(
            rel_lin, rel.num_heads, k.NORM_L2_CLIP, scale=rel.norm.scale, threshold=rel.norm.threshold, from_out=lean
        )
    if _band_covers(attn, query, attention_mask, rel.proj.shape[-1]):
        from halo.kernels.inkling2_band_attention import band_attention  # noqa: PLC0415

        # A checkpointed call's recompute takes the attention output its first pass left in the call's recompute
        # scope instead of running the attention again; the backward reads it as it would the recomputed one.
        scope = active_recompute_scope() if inkling2_attention_stash_enabled() else None
        stash = scope.slot(attn, "band_attention") if scope is not None and scope.grad_enabled else None
        out = band_attention(
            query,
            key_states.transpose(1, 2),
            value_states.transpose(1, 2),
            rel_states,
            rel.proj,
            sink_logits,
            attn.scaling,
            rel.rel_extent,
            full,
            stash,
            hold,
        )
        out = out.reshape(batch, length, -1)
        return _output_projection(attn.o_proj.linear, k.gated_output(out, gate))
    position_bias = (rel_states @ rel.proj).transpose(1, 2)
    sinks = sink_logits.transpose(1, 2).unsqueeze(-1)
    out, _ = inkling2_relative_flex_attention(
        attn,
        query.transpose(1, 2),
        key_states,
        value_states,
        attention_mask,
        attn.scaling,
        dropout=0.0 if not attn.training else attn.attention_dropout,
        sliding_window=attn.sliding_window,
        position_bias=position_bias,
        sinks=sinks,
        position_ids=position_ids,
        **extra,
    )
    out = out.reshape(batch, length, -1)
    return _output_projection(attn.o_proj.linear, k.gated_output(out, gate))


def _output_projection(linear, x: torch.Tensor) -> torch.Tensor:
    grouped = _projection_group(x, [linear])
    return grouped[0] if grouped is not None else linear(x)


def _fused_norm_covers(norm, x: torch.Tensor, min_tokens: int) -> bool:
    weight = getattr(norm, "weight", None)
    return (
        type(norm) is loop_modeling.Inkling2LoopRMSNorm
        and isinstance(weight, torch.Tensor)
        and not weight.requires_grad
        and getattr(norm, "variance_epsilon", None) is not None
        and x.dim() == 3
        and x.dtype == torch.float32
        and x.shape[0] * x.shape[1] > min_tokens
        and weight.shape == x.shape[-1:]
    )


def _read_norm_covers(k, norm, blocks: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, dtype) -> bool:
    """Whether a one-query residual read and the family's weighted RMS norm after it (frozen weight, nothing else
    reading the row) run as the kernels' one node."""
    weight = getattr(norm, "weight", None)
    return (
        inkling2_read_norm_enabled()
        and type(norm) is loop_modeling.Inkling2LoopRMSNorm
        and isinstance(weight, torch.Tensor)
        and getattr(norm, "variance_epsilon", None) is not None
        and blocks.dim() == partial.dim() + 1
        and k.block_residual_norm_covers(blocks, partial, query, weight, dtype)
    )


def _norm_cast(norm, x: torch.Tensor, dtype: torch.dtype, lazy=None, from_out: bool = True) -> torch.Tensor:
    """``norm(x).to(dtype)``; above the fused-path token count, for the family's weighted RMS norm with a frozen weight
    on an fp32 ``[B, S, H]`` input, one kernel each way. ``lazy`` (``(LazyResidual, row)``, a lean call): ``x`` is that
    row of a residual the node rebuilds in its backward instead of holding."""
    if _fused_norm_covers(norm, x, _LARGE_STEP_TOKENS):
        # A lean call's norm neither holds nor rebuilds its input: the backward works from the output (with no message
        # gate reading the residual, the call's backward then never reruns its residual kernel: 48 of 119 reruns).
        # ``from_out`` False (an output nothing else holds, on a step without the room): the rebuilt input.
        mode = None if lazy is None else ("out" if from_out else lazy[0].register(lazy[1]))
        return _kernels().rms_norm_cast(x, norm.weight, norm.variance_epsilon, dtype, mode)
    return norm(x).to(dtype)


# Tokens per step above which a message gate and the norm after it run as one node (its gradient sums differ in
# order from autograd's where one hidden state feeds several gates; 1024x1 keeps the separate nodes).
_GATE_NORM_MIN_TOKENS = 0


def _gate_norm(
    gate, hidden: torch.Tensor, message: torch.Tensor, norm, dtype: torch.dtype, h_lazy=None, m_lazy=None, h_sink=None
) -> torch.Tensor:
    """``norm(_message_gate(gate, hidden, message)).to(dtype)``, as one node above ``_GATE_NORM_MIN_TOKENS``. In a lean
    call the node holds neither the gate logits nor, where given (``(LazyResidual, row)``), ``hidden`` / ``message``."""
    down = gate.down_proj.weight
    if (
        _fused_norm_covers(norm, hidden, _GATE_NORM_MIN_TOKENS)
        and message.dtype == torch.float32
        and not down.requires_grad
        and getattr(gate.down_proj, "bias", None) is None
    ):
        k = _kernels()
        lean = _LEAN[0]
        return k.message_gate_norm(
            hidden,
            message,
            down,
            _gate_weight(gate),
            norm.weight,
            gate.norm.eps,
            norm.variance_epsilon,
            dtype,
            lean,
            h_lazy[0].register(h_lazy[1]) if lean and h_lazy is not None else None,
            m_lazy[0].register(m_lazy[1]) if lean and m_lazy is not None else None,
            hidden.numel() // hidden.shape[-1] > _EXACT_MAX_TOKENS,
            h_sink,
        )
    return _norm_cast(norm, _message_gate(gate, hidden, message), dtype)


_SINK_ATTR = "_halo_grad_sink"
_PARTIAL_SINK_ATTR = "_halo_partial_sink"


def _block_sink(blocks: torch.Tensor, relaxed: bool):
    """``blocks``' gradient sink (see the kernels' ``GradSink``), registered for one more block-residual node; None
    in the exact steps, without a graph, or for an empty stack."""
    if not relaxed or blocks.shape[-2] == 0 or not blocks.requires_grad or not torch.is_grad_enabled():
        return None
    sink = getattr(blocks, _SINK_ATTR, None)
    if sink is None:
        sink = _kernels().GradSink()
        setattr(blocks, _SINK_ATTR, sink)
    return sink.register()


def _only_row(residual: torch.Tensor) -> torch.Tensor:
    """Row 0 of a one-query residual read as a view both ways: ``select``'s backward zero-fills a ``[.., 1, H]``
    gradient and copies the row into it (two passes over an fp32 hidden state per read), ``squeeze``'s reshapes."""
    return residual.squeeze(-2) if residual.shape[-2] == 1 else residual.select(-2, 0)


def _fused_layer(layer, hidden_states, block_states, messages, attention_mask, position_ids, extra):
    k = _kernels()
    dtype = hidden_states.dtype
    block_residual = hidden_states
    full = not layer.self_attn.is_sliding
    has_messages = messages is not None
    # A lean call (see _LEAN) rebuilds its fp32 residual reads in the backward from the residuals' own inputs.
    lean = _LEAN[0]
    relaxed = hidden_states.shape[0] * hidden_states.shape[1] > _EXACT_MAX_TOKENS
    message_lazy = mixed_lazy = mlp_lazy = hidden_link = fused_in = None
    # What the plan's spare room pays for in a lean call (see _CheckpointPlan.extras).
    norm_out, hold_reads, hold = _PLAN.extras(layer, hidden_states) if lean else (False, False, _PLAN.holds_logits())
    # Whether this call's residual reads are rebuilt in the backward rather than held.
    lazy_reads = lean and not (has_messages and hold_reads)
    if has_messages:
        # The residual's own row tensors where it handed them over (their gradients then reach its backward as they
        # are; unbind's backward would first stack them into one [B, S, 4, H] fp32 gradient).
        rows = getattr(messages, _MESSAGE_ROWS_ATTR, None)
        q_msg, k_msg, v_msg, mlp_msg = rows if rows is not None else messages.unbind(-2)
        source = getattr(messages, _MESSAGE_SOURCE_ATTR, None) if lean else None
        if source is not None:
            message_lazy = k.LazyResidual(*source, relaxed=relaxed)

    def row(lazy, index: int):
        return None if lazy is None else (lazy, index)

    if layer.attention_input is None:
        q_h = k_h = v_h = hidden_states
    else:
        attention_input = layer.attention_input
        mixed_args = (block_states, None, hidden_states, attention_input.query, attention_input.norm.eps)
        if lazy_reads:
            mixed_lazy = k.LazyResidual(*mixed_args, relaxed=relaxed)
        # Above the exact steps, autograd's own passes go into this node's backward kernel: the hidden state's
        # other gradient (from the convolution after the attention, which adds it back) and the block states' sum.
        if relaxed and not layer.is_block_boundary:
            hidden_link = []
        links = {"link": hidden_link, "sink": _block_sink(block_states, relaxed), "relaxed": relaxed}
        if (
            relaxed
            and not full
            and not has_messages
            and _read_norm_covers(k, layer.input_layernorm, block_states, hidden_states, attention_input.query, dtype)
        ):
            # The read and the norm that alone reads it, as one node (see the kernels' _BlockResidualNorm).
            norm = layer.input_layernorm
            fused_in = k.block_residual_norm(
                block_states, None, hidden_states, attention_input.query, norm.weight, norm.variance_epsilon, dtype,
                attention_input.norm.eps, link=hidden_link, sink=links["sink"],
            )
            q_h = k_h = v_h = None
        elif full and relaxed and attention_input.query.numel() == 3 * hidden_states.shape[-1]:
            q_h, k_h, v_h = k.block_residual(*mixed_args, split=True, **links)
        elif full:
            q_h, k_h, v_h = k.block_residual(*mixed_args, **links).unbind(-2)
        else:
            q_h = k_h = v_h = _only_row(k.block_residual(*mixed_args, **links))
    q_row, k_row, v_row = (0, 1, 2) if full else (0, 0, 0)
    if full:
        if has_messages:
            q_in = _gate_norm(
                layer.q_message_gate, q_h, q_msg, layer.q_input_layernorm, dtype, row(mixed_lazy, 0), row(message_lazy, 0)
            )
            k_in = _gate_norm(
                layer.k_message_gate, k_h, k_msg, layer.k_input_layernorm, dtype, row(mixed_lazy, 1), row(message_lazy, 1)
            )
            v_in = _gate_norm(
                layer.v_message_gate, v_h, v_msg, layer.v_input_layernorm, dtype, row(mixed_lazy, 2), row(message_lazy, 2)
            )
        else:
            q_in = _norm_cast(layer.q_input_layernorm, q_h, dtype, row(mixed_lazy, q_row))
            k_in = _norm_cast(layer.k_input_layernorm, k_h, dtype, row(mixed_lazy, k_row))
            v_in = _norm_cast(layer.v_input_layernorm, v_h, dtype, row(mixed_lazy, v_row))
    elif has_messages:
        norm = layer.input_layernorm
        # The three gates read one hidden row: above the exact steps its gradient is summed in their kernels.
        sink = k.RowSink() if relaxed and q_h.requires_grad and torch.is_grad_enabled() else None
        q_in = _gate_norm(layer.q_message_gate, q_h, q_msg, norm, dtype, row(mixed_lazy, 0), row(message_lazy, 0), sink)
        k_in = _gate_norm(layer.k_message_gate, k_h, k_msg, norm, dtype, row(mixed_lazy, 0), row(message_lazy, 1), sink)
        v_in = _gate_norm(layer.v_message_gate, v_h, v_msg, norm, dtype, row(mixed_lazy, 0), row(message_lazy, 2), sink)
    elif fused_in is not None:
        q_in = k_in = v_in = fused_in
    else:
        q_in = k_in = v_in = _norm_cast(layer.input_layernorm, q_h, dtype, row(mixed_lazy, 0))
    attn_out = _attention(layer.self_attn, q_in, k_in, v_in, attention_mask, position_ids, extra, hold)
    post_attention = _conv_weight(layer.post_attention_convolution)
    if layer.is_block_boundary:
        residual = k.conv_residual_fp32(attn_out, post_attention, None)
        extra_block = block_residual
    else:
        residual = k.conv_residual_fp32(attn_out, post_attention, block_residual, hidden_link)
        extra_block = None
    mlp_input = layer.mlp_input
    mlp_args = (block_states, extra_block, residual, mlp_input.query, mlp_input.norm.eps)
    # The residual has two readers, this block residual (as its partial state) and the layer's last node: the latter
    # leaves its gradient in ``link`` and the former's backward kernel adds it, instead of a cast and an add by autograd.
    link = [] if relaxed else None
    mlp_sink = _block_sink(block_states, relaxed)
    post_norm = layer.post_attention_layernorm
    if (
        relaxed
        and not has_messages
        and _read_norm_covers(k, post_norm, block_states, residual, mlp_input.query, dtype)
    ):
        # The MLP input's read and its norm as one node, with the read's linked residual gradient.
        moe_in = k.block_residual_norm(
            block_states, extra_block, residual, mlp_input.query, post_norm.weight, post_norm.variance_epsilon, dtype,
            mlp_input.norm.eps, link=link, sink=mlp_sink,
        )
        _ROUTE_SHAPE[0] = (hidden_states.shape[0], hidden_states.shape[1])
        moe_out = layer.mlp(moe_in)
        return k.conv_residual_out(moe_out, _conv_weight(layer.post_mlp_convolution), residual, link)
    mlp_h = _only_row(k.block_residual(*mlp_args, link=link, sink=mlp_sink, relaxed=relaxed))
    if lazy_reads:
        mlp_lazy = k.LazyResidual(*mlp_args, relaxed=relaxed)
    if has_messages:
        moe_in = _gate_norm(
            layer.mlp_message_gate,
            mlp_h,
            mlp_msg,
            layer.post_attention_layernorm,
            dtype,
            row(mlp_lazy, 0),
            row(message_lazy, 3),
        )
    else:
        moe_in = _norm_cast(layer.post_attention_layernorm, mlp_h, dtype, row(mlp_lazy, 0), norm_out)
    _ROUTE_SHAPE[0] = (hidden_states.shape[0], hidden_states.shape[1])
    moe_out = layer.mlp(moe_in)
    return k.conv_residual_out(moe_out, _conv_weight(layer.post_mlp_convolution), residual, link)


def _bind(params: tuple[str, ...], args: tuple, kwargs: dict) -> dict | None:
    if len(args) > len(params):
        return None
    bound = dict(zip(params, args, strict=False))
    for name in params:
        if name in kwargs:
            if name in bound:
                return None
            bound[name] = kwargs[name]
    bound["extra"] = {key: value for key, value in kwargs.items() if key not in params}
    return bound


def _covers(layer, bound: dict) -> bool:
    hidden = bound.get("hidden_states")
    extra = bound["extra"]
    if bound.get("cache") is not None or extra.get("past_key_values") is not None:
        return False
    if bound.get("conv_mask") is not None or bound.get("block_states") is None:
        return False
    if not isinstance(hidden, torch.Tensor) or hidden.dtype != torch.bfloat16 or not hidden.is_cuda:
        return False
    if hidden.dim() != 3 or extra.get("output_attentions"):
        return False
    attn = layer.self_attn
    if attn.config._attn_implementation != INKLING2_RELATIVE_FLEX or (attn.training and attn.attention_dropout):
        return False
    if not _no_document_taps(extra.get("position_ids"), layer):
        return False
    return _layer_frozen(layer)


def _layer_forward(upstream, params: tuple[str, ...]):
    def call(self, *args, **kwargs):
        bound = _bind(params, args, kwargs) if _fused_on() else None
        if bound is None or not _covers(self, bound):
            args, kwargs = _real_messages(args, kwargs)
            return upstream(self, *args, **kwargs)
        extra = dict(bound["extra"])
        position_ids = extra.pop("position_ids")
        return _fused_layer(
            self,
            bound["hidden_states"],
            bound["block_states"],
            bound.get("messages"),
            bound.get("attention_mask"),
            position_ids,
            extra,
        )

    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        with _row_scope(_row_length(args[0] if args else kwargs.get("hidden_states"))):
            return call(self, *args, **kwargs)

    setattr(forward, _MARK, True)
    return forward


class _CheckpointPlan:
    """How many of a training forward's last decoder-layer calls run without the reentrant checkpoint, so their
    backward reuses the forward's activations instead of recomputing them, per (batch, length).

    The first step at a shape keeps its last call alone and measures what it keeps (against its checkpointed
    neighbour) and the step's peak, which give a first, conservative plan (that call is a full-attention one, which
    keeps the most of the plain layers). The second step runs that plan and measures what each kept call keeps and the
    step's peak; from the third on, the plan extends backwards over as many calls as the device holds, each costed as
    the largest measured call of its kind (full or sliding attention, with or without messages). A shape whose
    measurement did not finish keeps its last plan, or none."""

    # Left free of the allocator's peak: other allocations, the allocator's own slack and the optimizer's first step.
    # (The unchanged source itself peaks at 137.7 GiB reserved of the card's 139.8 at 4096x5; with 6 GiB + 3% the
    # plan stopped at 45 of 48 calls at 16384x1, 3 calls / ~5 GiB short.)
    _MARGIN_BYTES = 2 << 30
    _MARGIN_FRACTION = 0.015
    # Over the measured call in the first plan, which costs every kept call as that one.
    _FIRST_FACTOR = 1.15
    # Over the largest measured call of a kind, for calls of that kind the second step did not keep.
    _EXTEND_FACTOR = 1.05
    # What a call added by the second step is taken to hold, of its measured delta, in the estimate of the room the
    # final plan leaves (see _finish).
    _HELD_FACTOR = 0.90
    # Over a call's relative-logits buffer, for the calls of a ``full`` shape that hold theirs (see _settle_full).
    _HOLD_LOGITS_FACTOR = 1.25
    # Steps after the final plan that may add calls from the peak the plan really reached: the second step costs a
    # call as its allocation delta while it runs, ~15% over what it holds afterwards (1.83 vs 1.56 GiB at 16384x1).
    _REFINE_STEPS = 2

    def __init__(self):
        self.calls = 0
        self.total = 0
        self.keep = 0
        self.tokens = None
        # Keyed by (batch, length): 2048x8 and 16384x1 hold as many tokens and not the same activations.
        self.plans: dict[tuple[int, int], int] = {}
        self.final: set[tuple[int, int]] = set()
        self.details: dict[tuple[int, int], tuple] = {}
        self.first_details: dict[tuple[int, int], tuple] = {}
        self.kinds: list[tuple[bool, bool]] = []
        self.measure: dict | None = None
        # (calls kept, peak, bytes per call) of the last measured step, the refinements made, and, once the plan is
        # settled, the bytes its measured peak left under the budget.
        self.peaks: dict[tuple[int, int], tuple] = {}
        self.refined: dict[tuple[int, int], int] = {}
        self.spare: dict[tuple[int, int], int] = {}
        self.settled: set[tuple[int, int]] = set()
        self.costs: dict[tuple[int, int], tuple] = {}
        # Shapes above the lean threshold whose kept calls are not lean after all (see _settle).
        self.full: set[tuple[int, int]] = set()
        # Of such a shape, how many of its last calls also hold their relative logits (see _settle_full).
        self.hold_logits: dict[tuple[int, int], int] = {}
        self.hidden = 0

    def begin(self, layer, hidden: torch.Tensor) -> None:
        config = layer.self_attn.config
        loop = config.loop_layer_index_end - config.loop_layer_index_start
        self.total = config.num_hidden_layers + loop * (config.loop_num_passes - 1)
        self.calls = 0
        self.tokens = (hidden.shape[0], hidden.shape[1])
        self.hidden = hidden.shape[-1]
        self.measure = None
        if not inkling2_checkpoint_plan_enabled():
            self.keep = 0
            return
        planned = self.plans.get(self.tokens)
        if self.tokens in self.final:
            self.keep = planned
            # Above the captured shapes, the steps after the final plan measure what it really left (_settle).
            if (
                planned
                and self.tokens not in self.settled
                and hidden.requires_grad
                and hidden.shape[0] * hidden.shape[1] > _GRAPH_MAX_TOKENS
            ):
                tokens = self.tokens
                hidden.register_hook(lambda grad: self._settle(tokens))
            elif self.tokens in self.full and self.tokens not in self.hold_logits and hidden.requires_grad:
                # The first step whose calls are not lean: what it leaves decides how many hold their logits too.
                tokens = self.tokens
                hidden.register_hook(lambda grad: self._settle_full(tokens))
            return
        self.keep = 1 if planned is None else planned
        self.measure = {"tokens": self.tokens, "deltas": {}, "phase": 1 if planned is None else 2}
        if hidden.requires_grad:
            measure = self.measure
            hidden.register_hook(lambda grad: self._finish(measure))

    def keeps(self, kind: tuple[bool, bool]) -> bool:
        index = self.calls
        self.calls += 1
        if len(self.kinds) < self.total:
            self.kinds.append(kind)
        return index >= self.total - self.keep

    def measuring(self, index: int) -> bool:
        if self.measure is None:
            return False
        if self.measure["phase"] == 1:
            return index >= self.total - 2
        return index >= self.total - self.keep

    def record(self, index: int, delta: int) -> None:
        if self.measure is not None:
            self.measure["deltas"][index] = delta

    def _budget(self) -> int:
        free, total = torch.cuda.mem_get_info()
        outside = max(0, total - free - torch.cuda.memory_reserved())
        return total - outside - self._MARGIN_BYTES - int(self._MARGIN_FRACTION * total)

    def _finish(self, measure: dict) -> None:
        tokens, deltas = measure["tokens"], measure["deltas"]
        if tokens in self.final:
            return
        peak, budget = torch.cuda.max_memory_allocated(), self._budget()
        if measure["phase"] == 1:
            kept, checked = deltas.get(self.total - 1), deltas.get(self.total - 2)
            if kept is None or checked is None:
                return
            extra = max(kept - checked, 1) * self._FIRST_FACTOR
            keep = min(self.total, int(max(0, budget - peak) // extra))
            self.plans[tokens] = keep
            self.details[tokens] = ("first", keep, kept, checked, peak, budget)
            self.first_details[tokens] = self.details[tokens]
            if keep == 0 or keep == self.total:
                self.final.add(tokens)
        else:
            first = self.total - self.keep
            if len(self.kinds) < self.total or any(index not in deltas for index in range(first, self.total)):
                return
            largest: dict[tuple[bool, bool], int] = {}
            for index in range(first, self.total):
                kind = self.kinds[index]
                largest[kind] = max(largest.get(kind, 0), deltas[index])
            fallback = max(largest.values(), default=1)
            room, keep, added = budget - peak, self.keep, 0.0
            for index in range(first - 1, -1, -1):
                cost = largest.get(self.kinds[index], fallback) * self._EXTEND_FACTOR
                if cost > room:
                    break
                room -= cost
                added += cost
                keep += 1
            if room < 0:
                keep = max(0, keep - 1)
            self.plans[tokens] = keep
            self.final.add(tokens)
            if keep == self.total:
                # What the estimate leaves, until the next step measures it (the third step already spends it). This
                # step measured with the band attention's idle logits buffer in its peak; the steps after it lend
                # that buffer at the peak (see _planned_forward), so its bytes are room too.
                band = sys.modules.get("halo.kernels.inkling2_band_attention")
                idle = band.idle_logits_bytes() if band is not None and tokens[0] * tokens[1] > _GRAPH_MAX_TOKENS else 0
                # The added calls were costed at their running allocation delta and a margin (what decides whether
                # they are kept); held, they take less (16.5 GiB for twelve costed at 19.9 at 16,384 tokens: 0.87
                # of the delta). The estimate of what the plan leaves counts them at _HELD_FACTOR of it, so the
                # first step of the final plan already holds what the steps after it do (8.9 GiB by the full cost,
                # under the 11.0 the held residual reads ask for; 12.2 measured a step later).
                held = added * (1.0 - self._HELD_FACTOR / self._EXTEND_FACTOR)
                self.spare[tokens] = int(max(room, 0) + held) + idle
            # The next step holds more than any before it (the added calls, the extras): have the allocator take that
            # memory from the device now, in a step that is still settling, not in the first step of the final plan
            # (2048x8: 1.134 s for that step against 1.112 for the ones after it).
            norm, reads, hold = self._extras(tokens)
            norm_cost, reads_cost, bias_cost = self.costs.get(tokens, (0, 0, 0))
            more = (keep - self.keep) * fallback + norm * norm_cost + reads * reads_cost + hold * bias_cost
            grow = min(peak + more, budget) - torch.cuda.memory_reserved()
            if grow > (256 << 20):
                try:
                    torch.empty(int(grow), dtype=torch.uint8, device="cuda")
                except RuntimeError:  # no such block to be had: the step allocates as it goes
                    pass
            self.peaks[tokens] = (self.keep, peak, fallback)
            self.details[tokens] = ("final", keep, fallback, peak, budget)
        logger.info(
            f"Inkling-2-Mini checkpoint plan at batch x length {tokens}: {self.plans[tokens]} of {self.total} decoder "
            f"calls keep their activations (peak {peak / 2**30:.1f} GiB measured, budget {budget / 2**30:.1f} GiB)"
        )

    def _settle(self, tokens: tuple[int, int]) -> None:
        """After a step under the final plan: add the calls its measured peak leaves room for (at most
        _REFINE_STEPS times, each costed at what the calls added last really took), then record the room left."""
        if tokens in self.settled:
            return
        peak, budget = torch.cuda.max_memory_allocated(), self._budget()
        keep, before, steps = self.plans[tokens], self.peaks.get(tokens), self.refined.get(tokens, 0)
        if keep < self.total and before is not None and steps < self._REFINE_STEPS:
            kept_before, peak_before, unit = before
            if keep > kept_before:
                unit = max((peak - peak_before) / (keep - kept_before), 0.5 * unit)
            more = int(max(0, budget - peak) // (unit * self._EXTEND_FACTOR))
            if steps + 1 < self._REFINE_STEPS:
                # Half of them first: the calls further back are not the kind the last ones were (at 4096x5 five
                # more cost 1.68 GiB each where the 22 before them averaged 1.37); the last step costs them anew.
                more = (more + 1) // 2
            if more > 0:
                self.plans[tokens] = min(self.total, keep + more)
                self.peaks[tokens] = (keep, peak, unit)
                self.refined[tokens] = steps + 1
                self.details[tokens] = ("refined", self.plans[tokens], int(unit), peak, budget)
                return
        # The measured step already spent the estimate's room on these: they are in its peak.
        norm, reads, hold = self._extras(tokens)
        norm_cost, reads_cost, bias_cost = self.costs.get(tokens, (0, 0, 0))
        self.spare[tokens] = int(budget - peak + norm * norm_cost + reads * reads_cost + hold * bias_cost)
        self.settled.add(tokens)
        # With room for everything the lean calls rebuild (and a fifth more), they hold it instead: per token and
        # call, in hidden-size bytes, the fp32 residual reads (4 per row), and with messages their 16 and the four
        # gates' 32 of logits. 8192x1 has it (28 of 45 GiB spare); no 16,384-token shape does.
        if keep == self.total and len(self.kinds) >= self.total:
            units = sum((16 if full else 8) + (48 if messages else 0) for full, messages in self.kinds)
            if self.spare[tokens] >= 1.2 * units * self.hidden * tokens[0] * tokens[1]:
                self.full.add(tokens)

    def _settle_full(self, tokens: tuple[int, int]) -> None:
        """After the first step of a shape whose calls hold everything they would rebuild (``full``): the room its
        measured peak leaves, in relative-logits buffers of one call (and a quarter more), is how many of its last
        calls hold theirs from the forward instead of building them again in the backward (8192x1: 24 GiB left,
        0.47 GiB a call, 0.2 ms a build)."""
        if tokens in self.hold_logits:
            return
        peak, budget = torch.cuda.max_memory_allocated(), self._budget()
        per_call = self.costs.get(tokens, (0, 0, 0))[2] / max(self.total, 1)
        room = max(0, budget - peak)
        self.hold_logits[tokens] = int(min(self.total, room // (self._HOLD_LOGITS_FACTOR * per_call))) if per_call else 0

    def holds_logits(self) -> bool | None:
        """Whether the decoder call running now (not a lean one) holds its relative logits; None leaves it to the
        attention's own rule (the steps that run as graphs hold them)."""
        count = self.hold_logits.get(self.tokens, 0)
        return True if count and self.calls - 1 >= self.total - count else None

    def _extras(self, tokens) -> tuple[bool, bool, bool]:
        spare, costs = self.spare.get(tokens, 0), self.costs.get(tokens, (0, 0, 0))
        # (1.15: the third step's estimated room at 16,384 tokens is 11.0 to 11.3 GiB for the first two's 9.4, and
        # the step after it measures 11.9.)
        return tuple(spare >= 1.15 * sum(costs[: count + 1]) for count in range(3))

    def extras(self, layer, hidden: torch.Tensor) -> tuple[bool, bool, bool]:
        """What the running shape's plan left room for (and a fifth more) in its lean calls, the cheapest per
        millisecond first: the MLP input norm's output held for its backward (nothing else holds it; the calls
        without messages), the fp32 residual reads of the calls with messages held instead of rebuilt (4 hidden-size
        bytes a row a token), the relative logits held from forward to backward."""
        if self.tokens not in self.costs:
            attn = layer.self_attn
            count = hidden.shape[0] * hidden.shape[1]
            width = count * hidden.shape[-1]
            plain = sum(1 for _, messages in self.kinds if not messages)
            reads = sum(16 if full else 8 for full, messages in self.kinds if messages)
            logits = self.total * count * attn.num_heads * (attn.relative_position_bias.proj.shape[-1] + 256) * 2
            if inkling2_read_norm_enabled() and _kernels().read_norm_serves(hidden):
                # Those calls' MLP read and norm are one node, which works from the read's inputs: nothing to hold.
                plain = 0
            self.costs[self.tokens] = (plain * width * 2, reads * width, logits)
        return self._extras(self.tokens)


_PLAN = _CheckpointPlan()

# Whether the decoder call running now is lean: it keeps its activations on a step above _LEAN_MIN_TOKENS tokens (the
# steps whose plan cannot keep every call), so its fused nodes leave the message-gate logits and the fp32 residual
# reads (mixed attention and MLP inputs, messages) unheld and rebuild them, bit for bit, in the backward.
_LEAN = [False]
_LEAN_MIN_TOKENS = 4096
_MESSAGE_SOURCE_ATTR = "_halo_message_source"
_MESSAGE_ROWS_ATTR = "_halo_message_rows"
# Tokens per step up to which every node keeps the exact arithmetic of the tree before it: 1024x1 is reproducible to
# the bit (losses 1.27838 1.09037 0.94943 0.84384 0.61560) and any last-bit change re-rolls its trajectory against a
# 0.5% band. The split residual rows and the in-kernel residual gradient add are not bit-identical there (the
# backward kernel's products contract differently around the row select and the extra add), so they run above it.
_EXACT_MAX_TOKENS = 1024


def _real_messages(args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """``args`` / ``kwargs`` of a looped layer with the messages as a tensor in the autograd graph: the message
    residual's split rows stacked (the tensor it returned beside them carries their values but no graph)."""
    messages = args[2] if len(args) > 2 else kwargs.get("messages")
    rows = getattr(messages, _MESSAGE_ROWS_ATTR, None) if isinstance(messages, torch.Tensor) else None
    if rows is None:
        return args, kwargs
    stacked = torch.stack(rows, dim=-2)
    if len(args) > 2:
        return (*args[:2], stacked, *args[3:]), kwargs
    return args, {**kwargs, "messages": stacked}


def _planned_forward(inner):
    """The outermost forward of a decoder-layer class: transformers' checkpointing call, or the layer run directly for
    the calls :data:`_PLAN` keeps."""

    @functools.wraps(inner)
    def forward(self, *args, **kwargs):
        if not (self.gradient_checkpointing and self.training and torch.is_grad_enabled()):
            return inner(self, *args, **kwargs)
        hidden = args[0] if args else kwargs.get("hidden_states")
        with _row_scope(_row_length(hidden)):
            if not _fused_on():
                # Rows below the stock length: every call checkpointed, as the family's own layers are.
                args, kwargs = _real_messages(args, kwargs)
                return self._gradient_checkpointing_func(functools.partial(inner, self, **kwargs), *args)
        if self.self_attn.layer_idx == 0 and isinstance(hidden, torch.Tensor):
            _PLAN.begin(self, hidden)
        index = _PLAN.calls
        messages = args[2] if len(args) > 2 else kwargs.get("messages")
        keep = _PLAN.keeps((not self.self_attn.is_sliding, isinstance(messages, torch.Tensor)))
        measuring = _PLAN.measuring(index)
        before = torch.cuda.memory_allocated() if measuring else 0
        if keep:
            # On a step too large to keep every call, a kept call holds less and rebuilds it in the backward.
            lean = (
                inkling2_lean_kept_calls_enabled()
                and isinstance(hidden, torch.Tensor)
                and hidden.dim() == 3
                and hidden.shape[0] * hidden.shape[1] > _LEAN_MIN_TOKENS
                and _PLAN.tokens not in _PLAN.full
            )
            previous, _LEAN[0] = _LEAN[0], lean
            # The forward's last calls run at the step's memory peak: the band attention's pooled logits buffer is
            # not left idle through their MLPs (see trim_pooled_logits for the head and the backward). Not on a step
            # that measures what a call holds: the buffer freed inside a call would count against its activations
            # (at 16,384 tokens a kept call measured 0.73 GB instead of 1.75 and the first plan kept every call).
            lend = index >= _PLAN.total - 2 and _PLAN.measure is None
            band = sys.modules.get("halo.kernels.inkling2_band_attention") if lend else None
            if band is not None:
                band.LEND[0] = _PLAN.tokens[0] * _PLAN.tokens[1] > _GRAPH_MAX_TOKENS
            try:
                out = inner(self, *args, **kwargs)
            finally:
                _LEAN[0] = previous
                if band is not None:
                    band.LEND[0] = False
        else:
            args, kwargs = _real_messages(args, kwargs)
            out = self._gradient_checkpointing_func(functools.partial(inner, self, **kwargs), *args)
        if measuring:
            _PLAN.record(index, torch.cuda.memory_allocated() - before)
        return out

    setattr(forward, _MARK, True)
    forward._halo_inner = inner
    return forward


def _residual_covers(module, block_states, partial) -> bool:
    return (
        _fused_on()
        and isinstance(partial, torch.Tensor)
        and partial.is_cuda
        and block_states.is_cuda
        and block_states.dim() == partial.dim() + 1
        and partial.dtype in (torch.bfloat16, torch.float32)
        and block_states.dtype in (torch.bfloat16, torch.float32)
        and _frozen(module, [module.query])
    )


def _block_residual_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, block_states, partial_block_states):
        if not _residual_covers(self, block_states, partial_block_states):
            return upstream(self, block_states, partial_block_states)
        out = _kernels().block_residual(block_states, None, partial_block_states, self.query, self.norm.eps)
        return out.unbind(-2)

    setattr(forward, _MARK, True)
    return forward


def _message_residual_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, block_states, partial_block_states, loop_layer_idx):
        if not _residual_covers(self, block_states, partial_block_states):
            return upstream(self, block_states, partial_block_states, loop_layer_idx)
        query = self.query[loop_layer_idx]
        args = (block_states, None, partial_block_states, query, self.norm.eps)
        count = partial_block_states.numel() // partial_block_states.shape[-1]
        # The same tiles with and without a graph: the CUDA-graph capture holds its replay to a no-grad forward.
        relaxed = count > _EXACT_MAX_TOKENS
        if torch.is_grad_enabled() and query.dim() == 2 and 1 < query.shape[0] <= 4 and relaxed:
            # The rows as tensors of their own for the fused layer (the only reader of the messages); ``out`` is the
            # same buffer as ``[.., K, H]`` and carries no graph: _real_messages restacks the rows for any other path.
            # The partial state (the previous pass's hidden state) is read by every looped layer's messages of the
            # pass: its gradient is summed in these nodes' kernels too.
            partial_sink = None
            if partial_block_states.requires_grad:
                partial_sink = getattr(partial_block_states, _PARTIAL_SINK_ATTR, None)
                if partial_sink is None:
                    partial_sink = _kernels().RowSink()
                    setattr(partial_block_states, _PARTIAL_SINK_ATTR, partial_sink)
            rows = _kernels().block_residual(
                *args, split=True, sink=_block_sink(block_states, True), relaxed=True, partial_sink=partial_sink
            )
            first = rows[0]
            out = torch.empty(0, device=first.device, dtype=first.dtype)
            out = out.set_(first.untyped_storage(), first.storage_offset(), (len(rows), *first.shape)).movedim(0, -2)
            setattr(out, _MESSAGE_ROWS_ATTR, rows)
        else:
            out = _kernels().block_residual(*args, relaxed=relaxed)
        # What a lean decoder call rebuilds these messages from in its backward, instead of holding them.
        setattr(out, _MESSAGE_SOURCE_ATTR, args)
        return out

    setattr(forward, _MARK, True)
    return forward


# Routed tokens above which a kept call's grouped experts run the frozen tail: it frees memory on the steps whose
# checkpoint plan is short of it, and at 4096x1 it is also ~1% faster (no down output written for the backward).
_LARGE_MOE_TOKENS = 1024


def _tail_covers(layer, tokens: torch.Tensor, output_dtype, recv_counts) -> bool:
    """The frozen MoE tail's case: one process's grouped experts (no dispatch counts), bf16, no expert LoRA or
    low-precision path, the fused [gate | up] layout with Mini's softcapped SwiGLU and a frozen down projection."""
    if not (_fused_on() and inkling2_moe_tail_enabled()):
        return False
    if recv_counts is not None or getattr(layer, "ep_size", 1) > 1 or not getattr(layer, "_use_grouped_mm", False):
        return False
    if getattr(layer, "_lowp", None) is not None or not getattr(layer, "_stores_fused_glu", False):
        return False
    if getattr(layer, "_expert_adapters_enabled", False) and getattr(layer, "_expert_lora_attrs", None):
        return False
    down = getattr(layer, "down_proj", None)
    return (
        isinstance(getattr(layer, "act_fn", None), loop_modeling.Inkling2LoopSoftcappedSwiGLU)
        and isinstance(down, torch.Tensor)
        and not down.requires_grad
        and down.dtype == output_dtype == torch.bfloat16
        and tokens.is_cuda
        and tokens.shape[0] > 0
    )


def _gathers_in_gemm(layer, tokens: torch.Tensor, experts: torch.Tensor, output_dtype, recv_counts) -> bool:
    """Whether the grouped experts' one reader of the sorted rows is Halo's Triton [gate | up] GEMM (the conditions
    of ``_expert_base_proj``'s hook, known before the sort), which then gathers them itself: one process, the fused
    [gate | up] layout, no expert LoRA (its dropout reads the rows too) or low-precision path, a frozen bf16 bank."""
    if not (_fused_on() and inkling2_expert_gemm_enabled() and inkling2_moe_gather_enabled()):
        return False
    if recv_counts is not None or getattr(layer, "ep_size", 1) > 1 or not getattr(layer, "_use_grouped_mm", False):
        return False
    if getattr(layer, "_lowp", None) is not None or not getattr(layer, "_stores_fused_glu", False):
        return False
    if getattr(layer, "_expert_adapters_enabled", False) and getattr(layer, "_expert_lora_attrs", None):
        return False
    weight = getattr(layer, "gate_up_proj", None)
    if not isinstance(weight, torch.Tensor) or weight.requires_grad or tokens.dim() != 2:
        return False
    if not (weight.dtype == output_dtype == tokens.dtype):
        return False
    from halo.kernels import inkling2_expert_gemm as expert_gemm  # noqa: PLC0415

    if not expert_gemm.covers(tokens, weight):
        return False
    if experts.numel() <= min(expert_gemm.FWD_MAX_ROWS, _EXPERT_GEMM_MAX_ROWS):
        return True
    # Above it only a split sort's gate/up GEMM reads in place (inkling2_expert_gemm.SPLIT_READS_IN_PLACE).
    return expert_gemm.SPLIT_READS_IN_PLACE and _splits_gemm(layer, tokens, experts, output_dtype, recv_counts)


def _splits_gemm(layer, tokens: torch.Tensor, experts: torch.Tensor, output_dtype, recv_counts) -> bool:
    """Whether the call's routed rows are sorted in the split order (large experts first) for its grouped GEMMs:
    one process, the fused [gate | up] layout over frozen bf16 banks with no expert LoRA or low-precision path, so
    every grouped GEMM of the call is ``_expert_base_proj``'s hook or the frozen tail, which know the order."""
    if not _fused_on():
        return False
    if recv_counts is not None or getattr(layer, "ep_size", 1) > 1 or not getattr(layer, "_use_grouped_mm", False):
        return False
    if getattr(layer, "_lowp", None) is not None or not getattr(layer, "_stores_fused_glu", False):
        return False
    if getattr(layer, "_expert_adapters_enabled", False) and getattr(layer, "_expert_lora_attrs", None):
        return False
    if tokens.dtype != output_dtype or type(layer)._expert_base_proj is not _EXPERT_BASE_PROJ[0]:
        return False
    from halo.kernels import inkling2_expert_gemm as expert_gemm  # noqa: PLC0415

    banks = [getattr(layer, "gate_up_proj", None), getattr(layer, "down_proj", None)]
    return expert_gemm.splits(tokens, experts.numel(), banks)


# ``_expert_base_proj`` as _install_expert_gemm left it: a subclass that overrides it keeps the plain sort.
_EXPERT_BASE_PROJ: list = [None]


def _install_moe_tail(ep_cls) -> None:
    if getattr(ep_cls._compute_experts_grouped, _MARK, False):
        return
    upstream = ep_cls._compute_experts_grouped

    @functools.wraps(upstream)
    def _compute_experts_grouped(self, tokens, experts, weights, output_dtype, *, recv_counts):
        from halo.kernels import moe_permute, moe_route_sort  # noqa: PLC0415

        # The tokens have two readers, the router's logits and the sort's gather, and both nodes run in every
        # backward (the experts' output needs the routed rows and the routing weights): the first leaves its
        # gradient for the second to add in its kernel, where autograd would sum the two in a pass of its own.
        route = self.__dict__.pop(_ROUTE_ATTR, None)
        link = None
        if route is not None and route[0] is tokens and tokens.requires_grad and torch.is_grad_enabled():
            link = moe_permute.SharedGradient()
            moe_permute.GATHER_LINK[0] = link
        defer = _gathers_in_gemm(self, tokens, experts, output_dtype, recv_counts)
        # ``defer``: the sort's gather leaves its output unwritten, the [gate | up] GEMM reads the rows in place.
        moe_permute.DEFER_GATHER[0] = defer
        if _splits_gemm(self, tokens, experts, output_dtype, recv_counts):
            from halo.kernels.inkling2_expert_gemm import SPLIT_BELOW  # noqa: PLC0415

            # The sort puts the large experts first: see inkling2_expert_gemm.SPLIT_BELOW.
            moe_route_sort.SPLIT_BELOW[0] = SPLIT_BELOW
        try:
            out = _grouped(self, tokens, experts, weights, output_dtype, recv_counts)
        finally:
            moe_route_sort.SPLIT_BELOW[0] = 0
            moe_permute.DEFER_GATHER[0] = False
            if defer:
                moe_permute.materialize_gather(None)
            taken = link is not None and moe_permute.GATHER_LINK[0] is None
            moe_permute.GATHER_LINK[0] = None
        if taken:
            # A gather node was built with the link: the router's node shares it.
            route[1].link = link
        return out

    def _grouped(self, tokens, experts, weights, output_dtype, recv_counts):
        # Only in a call that keeps its activations, on a step large enough to be short of memory for them: the tail
        # holds the [gate | up] projection alone (not the down projection's output too), so more calls fit. A
        # checkpointed call runs the separate nodes (measured no faster with the tail there).
        if (
            active_recompute_scope() is not None
            or not torch.is_grad_enabled()
            or tokens.shape[0] <= _LARGE_MOE_TOKENS
            or not _tail_covers(self, tokens, output_dtype, recv_counts)
        ):
            return upstream(self, tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        sorted_tokens, offs, sorted_token_idx, sorted_weights, _, inv_map = self._sort_tokens_for_grouped_mm(
            tokens, experts, weights, recv_counts=recv_counts
        )
        with torch.amp.autocast("cuda", dtype=output_dtype):
            gate_up = self._expert_base_proj(sorted_tokens, "gate_up_proj", offs, output_dtype)
        stash = None
        act = self.act_fn
        return _kernels().frozen_moe_tail(
            gate_up.contiguous(),
            self.down_proj.to(output_dtype),
            offs,
            sorted_weights.to(output_dtype),
            sorted_token_idx,
            inv_map,
            act.gate_softcap.softcap,
            act.up_softcap.softcap,
            stash,
        )

    setattr(_compute_experts_grouped, _MARK, True)
    ep_cls._compute_experts_grouped = _compute_experts_grouped


# Routed rows up to which a frozen bf16 expert GEMM takes Halo's Triton grouped GEMM (4,096 tokens at top-8; its
# backward to 2,048): there it streams the bank faster than torch's, bit for bit the same.
_EXPERT_GEMM_MAX_ROWS = 32768


def _expert_gemm_covers(self, x: torch.Tensor, weight, offs, out_dtype) -> bool:
    return (
        x.shape[0] <= _EXPERT_GEMM_MAX_ROWS
        and offs is not None
        and _fused_on()
        and inkling2_expert_gemm_enabled()
        and getattr(self, "_lowp", None) is None
        and isinstance(weight, torch.Tensor)
        and not weight.requires_grad
        and weight.dtype == out_dtype == x.dtype
    )


def _install_expert_gemm(ep_cls) -> None:
    if getattr(ep_cls._expert_base_proj, _MARK, False):
        return
    upstream = ep_cls._expert_base_proj

    @functools.wraps(upstream)
    def _expert_base_proj(self, x, weight_attr, offs, out_dtype):
        from halo.kernels import moe_permute, moe_route_sort  # noqa: PLC0415

        weight = getattr(self, weight_attr, None)
        # The routed rows of a deferred gather (see _gathers_in_gemm): read in place by the kernel.
        source = moe_permute.deferred_gather(x)
        if offs is not None and getattr(offs, moe_route_sort.SMALL_ENDS_ATTR, None) is not None:
            # A split sort (see _splits_gemm, which checked the bank): only this module's GEMMs know its order.
            from halo.kernels import inkling2_expert_gemm as expert_gemm  # noqa: PLC0415

            out = expert_gemm.frozen_grouped_mm(x, weight, offs, source)
            if source is not None:
                moe_permute.materialize_gather(None)
            return out
        if _expert_gemm_covers(self, x, weight, offs, out_dtype):
            from halo.kernels import inkling2_expert_gemm as expert_gemm  # noqa: PLC0415

            if expert_gemm.covers(x, weight):
                out = expert_gemm.frozen_grouped_mm(x, weight, offs, source)
                if source is not None:
                    moe_permute.materialize_gather(None)
                return out
        if source is not None:
            moe_permute.materialize_gather(x)
        return upstream(self, x, weight_attr, offs, out_dtype)

    setattr(_expert_base_proj, _MARK, True)
    ep_cls._expert_base_proj = _expert_base_proj
    _EXPERT_BASE_PROJ[0] = _expert_base_proj


# Rows from which the router's top-k runs in Halo's kernel (0.106 -> 0.016 ms at 16,384 rows, 0.030 -> 0.017 at
# 4,096, the same indices in the same order; below it torch's is as fast).
_TOP_K_MIN_ROWS = 4096


def _route_tokens(layer, logits: torch.Tensor):
    """``layer.route_tokens_to_experts(logits)``; for the plain group-limited router at one group, the same
    operations with the top-k selection in :func:`top_k_indices` (torch's single-block top-k is a sort-sized kernel
    per row)."""
    from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import (  # noqa: PLC0415
        EPGroupLimitedMoELayerBase as base,
    )

    experts = logits.shape[-1]
    if not (
        inkling2_router_top_k_enabled()
        and logits.dim() == 2
        and logits.dtype == torch.float32
        and logits.shape[0] >= _TOP_K_MIN_ROWS
        and experts & (experts - 1) == 0
        and experts <= 1024
        and getattr(layer, "n_group", 0) == 1
        and isinstance(getattr(layer, "top_k", None), int)
        and type(layer).route_tokens_to_experts is base.route_tokens_to_experts
        and type(layer)._group_limited_topk is base._group_limited_topk
    ):
        return layer.route_tokens_to_experts(logits)
    # route_tokens_to_experts and _group_limited_topk at one group, line for line but for the selection.
    scores = layer._routing_scores(logits)
    select = layer._selection_scores(scores)
    if select.dtype != torch.float32:
        return layer._group_limited_topk(select, scores)
    indices = _kernels().top_k_indices(select.contiguous(), layer.top_k)
    indices = layer._apply_routing_replay(indices)
    weights = scores.gather(1, indices)
    if layer.norm_topk_prob:
        weights = layer._renormalize_topk_weights(weights)
    return indices, weights * layer.routed_scaling_factor


def _install_router(ep_cls) -> None:
    if getattr(ep_cls._route_hidden_states, _MARK, False):
        return
    upstream = ep_cls._route_hidden_states

    @functools.wraps(upstream)
    def _route_hidden_states(self, flat, **kwargs):
        # ``route_tokens_to_experts(_router_logits(flat))`` with the logits from a node whose backward adds the
        # selected experts' weight rows: the routing weights are gathered at the top-k indices and nothing else reads
        # these logits, so their gradient is zero at every other expert.
        gate = getattr(self, "gate", None)
        weight = getattr(gate, "weight", None)
        # Above ROUTER_FAST_MIN_TOKENS the node's tensor-core logits serve every call, with a graph or not: a
        # checkpointed call's first pass and its recompute route alike (agent-1, j000260). Only for rows longer than
        # _ROUTER_FAST_MIN_LENGTH: at 1024x16 these logits raised the losses of steps 5-8 by 1-2% (0.9848 against
        # 0.9749 over steps 2-8), where 2048x8, 4096x5, 8192x1/2 and 16384x1 moved by 0.1%.
        batch, length = _ROUTE_SHAPE[0]
        fast = (
            inkling2_fast_router_enabled()
            and flat.dim() == 2
            and flat.shape[0] > _kernels().ROUTER_FAST_MIN_TOKENS
            and batch * length == flat.shape[0]
            and length >= _ROUTER_FAST_MIN_LENGTH
        )
        if not (
            _fused_on()
            and inkling2_sparse_router_enabled()
            and (fast or (torch.is_grad_enabled() and flat.requires_grad))
            and flat.is_cuda
            and flat.dim() == 2
            and isinstance(weight, torch.Tensor)
            and weight.dim() == 2
            and not weight.requires_grad
            and getattr(gate, "bias", None) is None
            and type(self)._router_logits is _ROUTER_LOGITS[0]
        ):
            return upstream(self, flat, **kwargs)
        logits = _kernels().router_logits(flat, weight, fast)
        indices, weights = _route_tokens(self, logits)
        if logits.grad_fn is not None and indices.dim() == 2:
            logits.grad_fn.indices = indices
            # For the grouped experts' gather of the same tokens (see _compute_experts_grouped below).
            self.__dict__[_ROUTE_ATTR] = (flat, logits.grad_fn)
        return indices, weights

    setattr(_route_hidden_states, _MARK, True)
    _ROUTER_LOGITS[0] = ep_cls._router_logits
    ep_cls._route_hidden_states = _route_hidden_states


# The ``_router_logits`` the node above stands for (``F.linear(flat.float(), gate.weight.float())``): a subclass that
# overrides it keeps its own.
_ROUTER_LOGITS: list = [None]
# (batch, length) of the fused decoder call whose MLP is running (set by _fused_layer), and the row length from which
# its router may take the tensor-core logits.
_ROUTE_SHAPE: list = [(0, 0)]
_ROUTER_FAST_MIN_LENGTH = 2048
_ROUTE_ATTR = "_halo_route"


def _install_glu(ep_cls) -> None:
    if getattr(ep_cls._glu_combine_packed, _MARK, False):
        return
    upstream = ep_cls._glu_combine_packed

    @functools.wraps(upstream)
    def _glu_combine_packed(self, gate_up):
        act = getattr(self, "act_fn", None)
        if (
            _fused_on()
            and isinstance(act, loop_modeling.Inkling2LoopSoftcappedSwiGLU)
            and gate_up.is_cuda
            and gate_up.dtype == torch.bfloat16
        ):
            return _kernels().softcapped_swiglu_packed(gate_up, act.gate_softcap.softcap, act.up_softcap.softcap)
        return upstream(self, gate_up)

    setattr(_glu_combine_packed, _MARK, True)
    ep_cls._glu_combine_packed = _glu_combine_packed


def _head_covers(model, labels, logits_to_keep, pixel_values, kwargs) -> bool:
    head = getattr(model, "lm_head", None)
    return (
        _fused_on()
        and inkling2_fused_head_enabled()
        and model.training
        and torch.is_grad_enabled()
        and labels is not None
        and pixel_values is None
        and kwargs.get("mm_encoder_outputs") is None
        and not kwargs.get("output_router_logits")
        and isinstance(logits_to_keep, int)
        and logits_to_keep == 0
        and type(head) is torch.nn.Linear
        and head.bias is None
        and not head.weight.requires_grad
        and head.weight.is_cuda
        and getattr(model.config.get_text_config(), "final_logit_softcapping", None) is not None
    )


class _TextStack(torch.nn.Module):
    """The embedding and the text decoder of a composite Inkling-2-Mini, ``input_ids -> last hidden state``, as one
    module for :func:`torch.cuda.make_graphed_callables`; positions are the fixed ``arange`` of the shape."""

    def __init__(self, composite, position_ids: torch.Tensor):
        super().__init__()
        self.embedding = composite.get_input_embeddings()
        self.text = composite.language_model
        self.position_ids = position_ids

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        embeds = self.embedding(input_ids)
        return self.text(inputs_embeds=embeds, position_ids=self.position_ids, use_cache=False).last_hidden_state


_GRAPHED: dict = {}
_GRAPH_BUFFERS: dict = {}
_GRAPHS_OFF: list[str] = []
# A captured shape's activations stay in its graph pool for the run; past this many tokens a step is device-bound.
_GRAPH_MAX_TOKENS = 4096


def _graph_position_ids(batch: int, length: int, device: torch.device) -> torch.Tensor:
    """``arange`` positions for every row, known to hold one document: no convolution tap crosses a start."""
    from halo.models.families.inkling2 import _CROSSING_TAPS_ATTR  # noqa: PLC0415

    positions = torch.arange(length, device=device).unsqueeze(0).expand(batch, -1).contiguous()
    setattr(positions, _NO_TAPS_ATTR, True)
    if batch == 1:
        setattr(positions, _CROSSING_TAPS_ATTR, {})
    return positions


def _release_graphs() -> None:
    """Drop the captured graphs and return their pool. A graphed module's forward closure refers back to the module,
    so only the cycle collector frees it, and with it the pool's activations."""
    if _GRAPHED:
        from halo.kernels.inkling2_band_attention import drop_pooled_logits  # noqa: PLC0415

        _GRAPHED.clear()
        _GRAPH_BUFFERS.clear()
        drop_pooled_logits()
        gc.collect()
        torch.cuda.empty_cache()
        # The step's peak began with the pool held: the next shape's checkpoint plan measures from here.
        torch.cuda.reset_peak_memory_stats()



def _graphed_stack(model, input_ids, kwargs):
    """A graphed ``input_ids -> last hidden state`` for this batch, or None for the eager forward. Only for a shape
    whose checkpoint plan keeps every decoder call (no checkpoint to replay), a step bound by the host (few tokens),
    and a batch with no padding; the capture is held to the eager forward of the same batch bit for bit."""
    if _GRAPHS_OFF or not inkling2_cuda_graphs_enabled():
        return None
    if input_ids is None or input_ids.dim() != 2 or not input_ids.is_cuda:
        return None
    batch, length = input_ids.shape
    key = (batch, length)
    if _GRAPHED and key not in _GRAPHED:
        # Another shape: its graph pool would sit in this shape's memory plan.
        _release_graphs()
    if key not in _PLAN.final or _PLAN.plans.get(key) != _PLAN.total or _PLAN.total == 0:
        return None
    if batch * length > _GRAPH_MAX_TOKENS:
        return None
    benign = {"attention_mask", "use_cache", "output_attentions", "output_hidden_states", "return_dict"}
    if any(name not in benign for name, value in kwargs.items() if value is not None):
        return None
    if kwargs.get("output_attentions") or kwargs.get("output_hidden_states"):
        return None
    mask = kwargs.get("attention_mask")
    if mask is not None and not bool(mask.bool().all()):
        return None
    graphed = _GRAPHED.get(key)
    if graphed is not None:
        return graphed
    try:
        stack = _TextStack(model.model, _graph_position_ids(batch, length, input_ids.device))
        sample = input_ids.clone()
        graphed = torch.cuda.make_graphed_callables(stack, (sample,), num_warmup_iters=3)
        with torch.no_grad():
            eager = model.model(input_ids=input_ids, position_ids=stack.position_ids, use_cache=False).last_hidden_state
            replayed = graphed(input_ids)
            agrees = torch.equal(eager, replayed)
        if not agrees:
            raise RuntimeError("the captured forward differs from the eager one")
    except Exception as error:  # noqa: BLE001 - any capture problem keeps the eager step
        _GRAPHS_OFF.append(f"{type(error).__name__}: {error}")
        logger.warning(f"Inkling-2-Mini CUDA graphs off: {_GRAPHS_OFF[0][:300]}")
        _release_graphs()
        return None
    logger.info(f"Inkling-2-Mini decoder captured as CUDA graphs at batch x length {key}")
    from halo.kernels.inkling2_band_attention import pooled_logits  # noqa: PLC0415

    _GRAPHED[key] = graphed
    # The graphs replay over the band attention's pooled logits buffers and the routers' cached fp32 weights: held
    # for as long as the graphs are.
    _GRAPH_BUFFERS[key] = pooled_logits() + _kernels().fp32_weights()
    return graphed


def _install_flce_backward_without_sync() -> None:
    """Liger's fused linear cross-entropy backward skips scaling its stored gradient when ``grad_output`` equals 1.0,
    which it tests with ``torch.equal`` against a new device tensor: a host sync at the start of every backward, which
    in a host-bound step leaves the device idle while the backward's first kernels are launched. Scaling by 1.0 is
    exact, so the replacement always scales, with Liger's own kernel."""
    import liger_kernel.ops.fused_linear_cross_entropy as flce  # noqa: PLC0415

    current = flce.fused_linear_cross_entropy_backward
    if getattr(current, _MARK, False) or not hasattr(flce, "element_mul_kernel"):
        return

    def fused_linear_cross_entropy_backward(grad_output, grad_input, grad_weight, grad_bias):
        warps = 16 if flce.is_hip() else 32
        rows, width = grad_input.shape
        block = min(flce.MAX_FUSED_SIZE, triton_next_power_of_2(width))
        flce.element_mul_kernel[(rows,)](
            grad_input, grad_input.stride(-2), grad_output, width, BLOCK_SIZE=block, num_warps=warps
        )
        if grad_weight is not None:
            rows, width = grad_weight.shape
            flce.element_mul_kernel[(rows,)](
                grad_weight, grad_weight.stride(-2), grad_output, width, BLOCK_SIZE=block, num_warps=warps
            )
        if grad_bias is not None:
            flce.element_mul_kernel[(grad_bias.shape[0],)](
                grad_bias, grad_bias.stride(-1), grad_output, 1, BLOCK_SIZE=block, num_warps=warps
            )
        return grad_input, grad_weight, grad_bias

    setattr(fused_linear_cross_entropy_backward, _MARK, True)
    flce.fused_linear_cross_entropy_backward = fused_linear_cross_entropy_backward


def triton_next_power_of_2(n: int) -> int:
    return 1 << (max(n, 1) - 1).bit_length()


def _head_forward(upstream):
    """``Inkling2LoopForConditionalGeneration.forward`` for a training step with labels: the softcapped cross-entropy
    through Liger's fused linear cross-entropy (row chunks of the head GEMM, the softcap and the loss gradient in one
    kernel), so neither the ``[B, S, V]`` logits nor their fp32 copies exist; the token accuracy comes with it. Every
    other call runs the model's own head."""

    def call(self, input_ids=None, pixel_values=None, *args, **kwargs):
        labels = kwargs.get("labels")
        logits_to_keep = kwargs.get("logits_to_keep", 0)
        if args or not _head_covers(self, labels, logits_to_keep, pixel_values, kwargs):
            return upstream(self, input_ids, pixel_values, *args, **kwargs)
        from liger_kernel.transformers.model.loss_utils import (  # noqa: PLC0415
            LigerForCausalLMLoss,
            unpack_cross_entropy_result,
        )
        from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast  # noqa: PLC0415

        _install_flce_backward_without_sync()
        kwargs = dict(kwargs)
        labels = kwargs.pop("labels")
        kwargs.pop("logits_to_keep", None)
        shift_labels = kwargs.pop("shift_labels", None)
        num_items_in_batch = kwargs.pop("num_items_in_batch", None)
        padded_head = shift_labels is None and num_items_in_batch is None and inkling2_padded_head_enabled()
        targets = count = None
        if padded_head:
            from halo.kernels.inkling2_padded_head import head_count, head_targets  # noqa: PLC0415

            # Its host read-back happens before the decoder is queued, not between the decoder and the head; what
            # else the targets take is queued behind the decoder's launch.
            count = head_count(labels)
        graphed = _graphed_stack(self, input_ids, kwargs) if pixel_values is None else None
        if graphed is not None:
            hidden = graphed(input_ids)
            outputs = None
        else:
            outputs = self.model(input_ids=input_ids, pixel_values=pixel_values, **kwargs)
            hidden = outputs.last_hidden_state
            if hidden.shape[0] * hidden.shape[1] > _GRAPH_MAX_TOKENS:
                from halo.kernels.inkling2_band_attention import trim_pooled_logits  # noqa: PLC0415

                # The band attention's idle logits buffer would sit in the step's peak (the head, the first backward).
                trim_pooled_logits(lend=not _PLAN._extras(_PLAN.tokens)[2])
        text = self.config.get_text_config()
        if padded_head:
            from halo.kernels.inkling2_padded_head import padded_head_cross_entropy  # noqa: PLC0415

            targets = head_targets(labels, count=count)
            loss, token_accuracy = padded_head_cross_entropy(
                hidden,
                self.lm_head.weight,
                labels,
                text.final_logit_softcapping,
                targets=targets,
                table=inkling2_table_cross_entropy_enabled(),
            )
        else:
            result = LigerForCausalLMLoss(
                hidden_states=hidden,
                lm_head_weight=self.lm_head.weight,
                labels=labels,
                shift_labels=shift_labels,
                hidden_size=self.lm_head.weight.shape[-1],
                num_items_in_batch=num_items_in_batch,
                final_logit_softcapping=text.final_logit_softcapping,
                return_token_accuracy=True,
            )
            loss, _, token_accuracy, *_ = unpack_cross_entropy_result(result)
        return LigerMoeCausalLMOutputWithPast(
            loss=loss,
            aux_loss=None,
            token_accuracy=token_accuracy,
            logits=None,
            cache=getattr(outputs, "cache", None),
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
            router_logits=getattr(outputs, "router_logits", None),
        )

    @functools.wraps(upstream)
    def forward(self, input_ids=None, pixel_values=None, *args, **kwargs):
        with _row_scope(_row_length(input_ids)):
            return call(self, input_ids, pixel_values, *args, **kwargs)

    setattr(forward, _MARK, True)
    return forward


def install_inkling2_loop_fused() -> None:
    """Wrap Inkling-2-Mini's decoder layers, residual reads and expert combine; idempotent, and re-wraps a class whose
    forward another patch replaced since. Runs before every model load, so a previous launch's captured graphs, which
    hold its model and their pool, are dropped before the next model is built."""
    _release_graphs()
    if not inkling2_fused_enabled():
        return
    for name, params in (
        ("SlidingDecoderLayer", _PLAIN_PARAMS),
        ("FullDecoderLayer", _PLAIN_PARAMS),
        ("SlidingLoopDecoderLayer", _LOOP_PARAMS),
        ("FullLoopDecoderLayer", _LOOP_PARAMS),
    ):
        cls = getattr(loop_modeling, f"Inkling2Loop{name}")
        if not getattr(cls.forward, _MARK, False):
            # The wrapped forward is transformers' checkpointing wrapper, which checkpoints only as the outermost
            # forward; under ours it runs its layer directly, and ours makes the checkpoint call itself.
            cls.forward = _planned_forward(_layer_forward(cls.forward, params))
    residual = loop_modeling.Inkling2LoopBlockAttentionResidual
    if not getattr(residual.forward, _MARK, False):
        patch_layer_forward(residual, _block_residual_forward(residual.forward))
    message = loop_modeling.Inkling2LoopMessageAttentionResidual
    if not getattr(message.forward, _MARK, False):
        patch_layer_forward(message, _message_residual_forward(message.forward))
    from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer  # noqa: PLC0415

    _install_glu(EPInkling2LoopMoELayer)
    _install_router(EPInkling2LoopMoELayer)
    _install_moe_tail(EPInkling2LoopMoELayer)
    _install_expert_gemm(EPInkling2LoopMoELayer)
    head_cls = loop_modeling.Inkling2LoopForConditionalGeneration
    if not getattr(head_cls.forward, _MARK, False):
        head_cls.forward = _head_forward(head_cls.forward)
