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
    inkling2_lazy_residuals_enabled,
    inkling2_lean_kept_calls_enabled,
    inkling2_merged_projections_enabled,
    inkling2_moe_tail_enabled,
    inkling2_padded_head_enabled,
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


_WARM_UP: list[threading.Thread] = []


def _kernels():
    from halo.kernels import inkling2_loop_fused  # noqa: PLC0415 - Triton loads with the first fused call

    if _WARM_UP and _WARM_UP[0].is_alive() and threading.current_thread() is not _WARM_UP[0]:
        # The first fused call waits for the warm-up rather than compile a kernel it is half way through.
        _WARM_UP[0].join()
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
        torch.autograd.grad(out, inputs, torch.zeros_like(out))

    def swiglu():
        gu = z(tokens, 2 * width)
        run(k.softcapped_swiglu_packed(gu, text.mlp_gate_softcap, text.mlp_up_softcap), [gu])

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

    def head_norms():
        position_scale = torch.ones(tokens, device=device, dtype=fp32)
        for dim in (head_dim, d_rel):
            x = z(1, tokens, heads * dim)
            scale = z(heads, dim, grad=False)
            run(k.head_norm(x, heads, k.NORM_L2_CLIP, scale=scale, threshold=1.0), [x])
            run(k.head_norm(x, heads, k.NORM_L2_CLIP, scale=scale, position_scale=position_scale, threshold=1.0), [x])
        weight = z(kv_heads * head_dim, sconv_k, grad=False)
        x = z(1, tokens, kv_heads * head_dim)
        run(k.head_norm(x, kv_heads, k.NORM_L2_CLIP, conv_weight=weight, threshold=1.0), [x])
        run(k.head_norm(x, kv_heads, k.NORM_RMS, conv_weight=weight, eps=1e-6), [x])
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
        rank = getattr(text, "loop_gate_rank", 64)
        down, stacked = z(rank, 2 * hidden, grad=False), z(2 * hidden, rank, grad=False)
        out = k.lean_message_gate(
            hidden_states, messages.select(-2, 1), down, stacked, z(hidden, grad=False), 1e-6, 1e-6, bf16, False
        )
        run(out, [hidden_states, messages])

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

    def head():
        if not inkling2_fused_head_enabled():
            return
        _install_flce_backward_without_sync()
        import liger_kernel.ops.fused_linear_cross_entropy as flce  # noqa: PLC0415

        grad = torch.zeros(tokens, hidden, device=device, dtype=bf16)
        flce.fused_linear_cross_entropy_backward(torch.ones((), device=device), grad, None, None)

    return [swiglu, residuals, convolutions, head_norms, gates, band, moe_tail, head]


def _warm(text, device: torch.device) -> None:
    started = time.perf_counter()
    try:
        with torch.cuda.device(device):
            for job in _warm_jobs(text, device):
                try:
                    job()
                except Exception as error:  # noqa: BLE001 - a failed warm-up leaves the compile to the first call
                    logger.info(f"Inkling-2-Mini fused warm-up: {job.__name__} raised {type(error).__name__}: {error}")
            torch.cuda.synchronize(device)
    except Exception as error:  # noqa: BLE001 - as above
        logger.info(f"Inkling-2-Mini fused warm-up skipped: {type(error).__name__}: {error}")
        return
    logger.info(f"Inkling-2-Mini fused kernels compiled in {time.perf_counter() - started:.1f} s")


def start_inkling2_loop_fused_warm_up(config) -> None:
    """Compile the fused kernels on a side thread while the weights load, once per process, for an Inkling-2-Mini
    config on CUDA."""
    if _WARM_UP or not inkling2_fused_enabled() or not torch.cuda.is_available():
        return
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    if getattr(text, "model_type", None) != "inkling2_loop_text":
        return
    device = torch.device("cuda", torch.cuda.current_device())
    thread = threading.Thread(target=_warm, args=(text, device), daemon=True, name="inkling2-fused-warm-up")
    _WARM_UP.append(thread)
    thread.start()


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


# Set while a decoder call that keeps its activations runs its forward at a shape the device does not hold in full
# (:class:`_CheckpointPlan`): its nodes then hold less and rebuild it in the backward (the message gates' projections and
# combined states, the expert down projection's output), so the plan keeps more calls. Every other call (a shape that
# fits whole, a checkpointed call's passes) runs the nodes that hold what their backward reads.
_LEAN: list[bool] = [False]
# The opposite case, set while a kept call runs at a shape that fits whole with room to spare: its attention holds the
# relative logits for its backward instead of rebuilding them (the same values, so the same arithmetic).
_HOLD_BIAS: list[bool] = [False]
# Per token per call, the relative logits in their largest (sheared) layout: (extent 1024 + 128) x 24 heads, bf16.
_HOLD_BIAS_BYTES_PER_TOKEN = 1152 * 24 * 2
_HOLD_BIAS_ROOM_FACTOR = 1.5


_MESSAGE_SOURCE_ATTR = "_halo_fused_message_source"
# Row length above which every message gate and the norm after it run as one node (:func:`_message_gate_norm`). The
# node is bit for bit the separate nodes, but where one hidden state feeds several gates autograd then adds their
# gradients in another association, which at 1024x1 (a loss trajectory that repeats exactly, and moves 1% with any
# rounding change) took the steps 2-5 mean loss from 0.8810 to 0.8884. Rows longer than the relative extent do not
# repeat from run to run as it is (the far part's FA3 backward), so they take the node; at 1,024 tokens a row, only
# the lean calls do, as before.
_GATE_NODE_MIN_LENGTH = 1024


def _message_gate_norm(
    gate, norm, hidden: torch.Tensor, message: torch.Tensor, dtype: torch.dtype, h_lazy=None, m_lazy=None
) -> torch.Tensor:
    """``norm(message_gate(hidden, message)).to(dtype)``: for the family's weighted RMS norm with a frozen weight on
    fp32 ``[B, S, H]`` states, one node (the same kernels and GEMMs, each input's two gradients summed in the norm
    kernel instead of by autograd). In a lean call it holds only its inputs and the rank-``r`` gate activations, or,
    where ``hidden`` / ``message`` is a row of a lazily rebuilt residual (``(LazyResidual, row)``), not even those."""
    weight = getattr(norm, "weight", None)
    eps = getattr(norm, "variance_epsilon", None)
    lean = _LEAN[0]
    if (
        (lean or hidden.shape[1] > _GATE_NODE_MIN_LENGTH)
        and type(norm) is loop_modeling.Inkling2LoopRMSNorm
        and isinstance(weight, torch.Tensor)
        and not weight.requires_grad
        and eps is not None
        and hidden.dim() == 3
        and hidden.dtype == torch.float32
        and message.dtype == torch.float32
        and message.shape == hidden.shape
        and weight.shape == hidden.shape[-1:]
    ):
        # (The combine fused with the norm in one kernel each way measured no faster: 1.424 vs 1.430 s at 16384x1.)
        return _kernels().lean_message_gate(
            hidden,
            message,
            gate.down_proj.weight,
            _gate_weight(gate),
            weight,
            gate.norm.eps,
            eps,
            dtype,
            lean,
            h_lazy if lean else None,
            m_lazy if lean else None,
        )
    return _norm_cast(norm, _message_gate(gate, hidden, message), dtype)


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


def _merge_enabled() -> bool:
    return inkling2_merged_projections_enabled()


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


def _merged_linears(owner, group: str, x: torch.Tensor, linears) -> list | None:
    """``[linear(x) for linear in linears]`` as one GEMM over their stacked frozen weights and one over their stacked
    LoRA A, each LoRA B and scaling applied as PEFT does (``base + B(A(x)) * scaling``); a split, so the backward cats
    the gradients once instead of summing one per consumer. None where a linear is not a plain or plain-LoRA one."""
    parts = [_linear_parts(linear) for linear in linears]
    if any(part is None for part in parts):
        return None
    if any(part[0].requires_grad or part[0].dtype != x.dtype for part in parts):
        return None
    if any(part[1] is not None and part[1].dtype != x.dtype for part in parts):
        return None
    key = tuple((part[0].data_ptr(), tuple(part[0].shape)) for part in parts)
    attr = f"_halo_merged_{group}"
    cached = owner.__dict__.get(attr)
    if cached is None or cached[0] != key:
        with torch.no_grad():
            stacked = torch.cat([part[0] for part in parts], dim=0).contiguous()
        cached = (key, stacked, [part[0].shape[0] for part in parts])
        owner.__dict__[attr] = cached
    _, stacked, sizes = cached
    outs = list(torch.split(F.linear(x, stacked), sizes, dim=-1))
    adapted = [index for index, part in enumerate(parts) if part[1] is not None]
    if adapted:
        lora_a = torch.cat([parts[index][1] for index in adapted], dim=0)
        down = torch.split(F.linear(x, lora_a), [parts[index][1].shape[0] for index in adapted], dim=-1)
        for low, index in zip(down, adapted, strict=True):
            _, _, lora_b, scaling = parts[index]
            outs[index] = outs[index] + F.linear(low, lora_b) * scaling
    return outs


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


class _ProjectionGroup(torch.autograd.Function):
    """``[x @ W.T (+ (x @ A.T) @ B.T * scaling)]`` for frozen weights ``W`` and LoRA ``A``/``B`` (or none) reading one
    input: the LoRA term accumulated into the frozen projection's output by the GEMM itself, and in the backward every
    projection's input gradient accumulated into one buffer, where autograd would add each LoRA term and each consumer's
    gradient as a separate elementwise pass."""

    @staticmethod
    def forward(ctx, x, parts, *lora_weights):
        flat = x.reshape(-1, x.shape[-1])
        outs, lows = [], []
        for weight, lora_a, lora_b, scaling in parts:
            out = torch.mm(flat, weight.t())
            if lora_a is not None:
                low = torch.mm(flat, lora_a.t())
                out.addmm_(low, lora_b.t(), alpha=scaling)
                lows.append(low)
            outs.append(out.view(*x.shape[:-1], weight.shape[0]))
        ctx.save_for_backward(flat, *lows)
        ctx.parts = parts
        ctx.x_shape = x.shape
        return tuple(outs)

    @staticmethod
    def backward(ctx, *grads):
        flat, *lows = ctx.saved_tensors
        parts = ctx.parts
        d_x = None
        lora_grads = []
        lows_iter = iter(lows)
        for (weight, lora_a, lora_b, scaling), grad in zip(parts, grads, strict=True):
            low = next(lows_iter) if lora_a is not None else None
            if grad is None:
                if lora_a is not None:
                    lora_grads += [None, None]
                continue
            g = grad.reshape(-1, grad.shape[-1])
            if d_x is None:
                d_x = torch.mm(g, weight)
            else:
                d_x.addmm_(g, weight)
            if lora_a is not None:
                d_low = torch.mm(g, lora_b).mul_(scaling)
                d_b = torch.mm(g.t(), low).mul_(scaling)
                d_a = torch.mm(d_low.t(), flat)
                d_x.addmm_(d_low, lora_a)
                lora_grads += [d_a, d_b]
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


def _attention(attn, q_in, k_in, v_in, attention_mask, position_ids, extra):
    """``Inkling2Loop{Sliding,Full}Attention.forward`` with the compact relative logits, through o_proj."""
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
    merged = _merged_linears(attn, "shared" if shared else "query", q_in, linears) if _merge_enabled() else None
    if merged is not None:
        q_lin, rel_lin, sink_logits, gate = merged[:4]
        k_lin, v_lin = (merged[4], merged[5]) if shared else (None, None)
    else:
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
            lean=_LEAN[0],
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
        query = k.head_norm(
            q_lin, attn.num_heads, k.NORM_L2_CLIP, scale=q_norm.scale, threshold=q_norm.threshold, lean=_LEAN[0]
        )
        key_states = k.head_norm(
            k_lin if k_lin is not None else attn.k_proj.linear(k_in),
            attn.num_key_value_heads,
            k.NORM_L2_CLIP,
            conv_weight=_conv_weight(attn.k_proj.sconv),
            threshold=attn.k_proj.norm.threshold,
        ).transpose(1, 2)
        value_states = k.head_norm(
            v_lin if v_lin is not None else attn.v_proj.linear(v_in),
            attn.num_key_value_heads,
            k.NORM_RMS,
            conv_weight=_conv_weight(attn.v_proj.sconv),
            eps=attn.v_proj.norm.eps,
        ).transpose(1, 2)
        rel_states = k.head_norm(
            rel_lin, rel.num_heads, k.NORM_L2_CLIP, scale=rel.norm.scale, threshold=rel.norm.threshold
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
            _HOLD_BIAS[0],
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


def _norm_cast(norm, x: torch.Tensor, dtype: torch.dtype, lazy=None) -> torch.Tensor:
    """``norm(x).to(dtype)``; above the fused-path token count, for the family's weighted RMS norm with a frozen weight
    on an fp32 ``[B, S, H]`` input, one kernel each way. ``lazy`` (``(LazyResidual, row)``, a lean call): ``x`` is that
    residual's row, rebuilt in the backward instead of held."""
    weight = getattr(norm, "weight", None)
    eps = getattr(norm, "variance_epsilon", None)
    if (
        type(norm) is loop_modeling.Inkling2LoopRMSNorm
        and isinstance(weight, torch.Tensor)
        and not weight.requires_grad
        and eps is not None
        and x.dim() == 3
        and x.dtype == torch.float32
        and x.shape[0] * x.shape[1] > _LARGE_STEP_TOKENS
        and weight.shape == x.shape[-1:]
    ):
        if lazy is not None:
            return _kernels().lean_rms_norm_cast(x, weight, eps, dtype, lazy)
        return _kernels().rms_norm_cast(x, weight, eps, dtype)
    return norm(x).to(dtype)


def _fused_layer(layer, hidden_states, block_states, messages, attention_mask, position_ids, extra):
    k = _kernels()
    dtype = hidden_states.dtype
    block_residual = hidden_states
    full = not layer.self_attn.is_sliding
    has_messages = messages is not None
    # A lean call's nodes do not hold the fp32 residual reads (the mixed attention and MLP inputs, the messages) from
    # the forward: each is rebuilt once in the backward from the inputs its own node holds (LazyResidual).
    lean = _LEAN[0] and inkling2_lazy_residuals_enabled()
    message_lazy = mixed_lazy = mlp_lazy = None

    def row(lazy, index: int):
        return None if lazy is None else (lazy, index)

    if has_messages:
        q_msg, k_msg, v_msg, mlp_msg = messages.unbind(-2)
        source = getattr(messages, _MESSAGE_SOURCE_ATTR, None) if lean else None
        if source is not None and messages.dtype == torch.float32:
            message_lazy = k.LazyResidual(*source, uses=4)
            if _PLAN.measure is not None:
                _PLAN.measure["message_bytes"] = messages.numel() * messages.element_size()
    if layer.attention_input is None:
        q_h = k_h = v_h = hidden_states
    else:
        attention_input = layer.attention_input
        mixed = k.block_residual(block_states, None, hidden_states, attention_input.query, attention_input.norm.eps)
        if lean:
            mixed_lazy = k.LazyResidual(
                block_states,
                None,
                hidden_states,
                attention_input.query,
                attention_input.norm.eps,
                uses=3 if full or has_messages else 1,
            )
        if full:
            q_h, k_h, v_h = mixed.unbind(-2)
        else:
            q_h = k_h = v_h = mixed.select(-2, 0)
    # The row of ``mixed`` each of q, k and v reads: its own on a full layer, the one row on a sliding layer.
    rows = (0, 1, 2) if full else (0, 0, 0)
    if full and has_messages:
        q_in = _message_gate_norm(
            layer.q_message_gate, layer.q_input_layernorm, q_h, q_msg, dtype, row(mixed_lazy, 0), row(message_lazy, 0)
        )
        k_in = _message_gate_norm(
            layer.k_message_gate, layer.k_input_layernorm, k_h, k_msg, dtype, row(mixed_lazy, 1), row(message_lazy, 1)
        )
        v_in = _message_gate_norm(
            layer.v_message_gate, layer.v_input_layernorm, v_h, v_msg, dtype, row(mixed_lazy, 2), row(message_lazy, 2)
        )
    elif full:
        q_in = _norm_cast(layer.q_input_layernorm, q_h, dtype, row(mixed_lazy, 0))
        k_in = _norm_cast(layer.k_input_layernorm, k_h, dtype, row(mixed_lazy, 1))
        v_in = _norm_cast(layer.v_input_layernorm, v_h, dtype, row(mixed_lazy, 2))
    elif has_messages:
        norm = layer.input_layernorm
        q_in = _message_gate_norm(
            layer.q_message_gate, norm, q_h, q_msg, dtype, row(mixed_lazy, rows[0]), row(message_lazy, 0)
        )
        k_in = _message_gate_norm(
            layer.k_message_gate, norm, k_h, k_msg, dtype, row(mixed_lazy, rows[1]), row(message_lazy, 1)
        )
        v_in = _message_gate_norm(
            layer.v_message_gate, norm, v_h, v_msg, dtype, row(mixed_lazy, rows[2]), row(message_lazy, 2)
        )
    else:
        q_in = k_in = v_in = _norm_cast(layer.input_layernorm, q_h, dtype, row(mixed_lazy, 0))
    attn_out = _attention(layer.self_attn, q_in, k_in, v_in, attention_mask, position_ids, extra)
    post_attention = _conv_weight(layer.post_attention_convolution)
    if layer.is_block_boundary:
        residual = k.conv_residual_fp32(attn_out, post_attention, None)
        extra_block = block_residual
    else:
        residual = k.conv_residual_fp32(attn_out, post_attention, block_residual)
        extra_block = None
    mlp_input = layer.mlp_input
    mlp_h = k.block_residual(block_states, extra_block, residual, mlp_input.query, mlp_input.norm.eps).select(-2, 0)
    if lean:
        mlp_lazy = k.LazyResidual(block_states, extra_block, residual, mlp_input.query, mlp_input.norm.eps, uses=1)
    if has_messages:
        mlp_in = _message_gate_norm(
            layer.mlp_message_gate,
            layer.post_attention_layernorm,
            mlp_h,
            mlp_msg,
            dtype,
            row(mlp_lazy, 0),
            row(message_lazy, 3),
        )
    else:
        mlp_in = _norm_cast(layer.post_attention_layernorm, mlp_h, dtype, row(mlp_lazy, 0))
    moe_out = layer.mlp(mlp_in)
    return k.conv_residual_out(moe_out, _conv_weight(layer.post_mlp_convolution), residual)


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
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        bound = _bind(params, args, kwargs) if inkling2_fused_enabled() else None
        if bound is None or not _covers(self, bound):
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
    _MARGIN_BYTES = 6 << 30
    _MARGIN_FRACTION = 0.03
    # Over the measured call in the first plan, which costs every kept call as that one.
    _FIRST_FACTOR = 1.15
    # Over the largest measured call of a kind, for calls of that kind the second step did not keep.
    _EXTEND_FACTOR = 1.05
    # Steps after the second whose measured peak may add calls to a lean shape's plan, up to _REFINE_RESERVE_BYTES
    # under the budget. The second step's costs are each call's allocation while it ran, more than it holds once the
    # forward has moved on, so that plan stops short: at 16384x1 on H200 it keeps 42 of 48 calls at a 121.4 GiB peak
    # under a 128.9 GiB budget. Forced counts there: 42 calls 1.420 s, 45 calls 1.400 s (125.5 GiB), 47 calls 1.388 s
    # (128.1 GiB).
    _REFINE_STEPS = 2
    _REFINE_RESERVE_BYTES = 3 << 29

    def __init__(self):
        self.calls = 0
        self.total = 0
        self.keep = 0
        self.tokens = None
        # Keyed by (batch, length): 2048x8 and 16384x1 hold as many tokens and not the same activations.
        self.plans: dict[tuple[int, int], int] = {}
        self.final: set[tuple[int, int]] = set()
        # The shapes whose first plan kept fewer than every call: their kept calls run lean (:data:`_LEAN`) from the
        # second step on, which is the step that measures what each kept call holds.
        self.lean_shapes: set[tuple[int, int]] = set()
        self.lean = False
        # The shapes that keep every call with room for every call's relative logits too (:data:`_HOLD_BIAS`).
        self.hold_shapes: set[tuple[int, int]] = set()
        self.hold = False
        # A lean shape's measured costs (largest call per kind, fallback, message bytes) and refinement steps taken.
        self.costs: dict[tuple[int, int], tuple] = {}
        self.refined: dict[tuple[int, int], int] = {}
        self.details: dict[tuple[int, int], tuple] = {}
        self.kinds: list[tuple[bool, bool]] = []
        self.measure: dict | None = None

    def begin(self, layer, hidden: torch.Tensor) -> None:
        config = layer.self_attn.config
        loop = config.loop_layer_index_end - config.loop_layer_index_start
        self.total = config.num_hidden_layers + loop * (config.loop_num_passes - 1)
        self.calls = 0
        self.tokens = (hidden.shape[0], hidden.shape[1])
        self.measure = None
        self.lean = self.tokens in self.lean_shapes
        self.hold = self.tokens in self.hold_shapes
        if not inkling2_checkpoint_plan_enabled():
            self.keep = 0
            return
        planned = self.plans.get(self.tokens)
        if self.tokens in self.final:
            self.keep = planned
            return
        self.keep = 1 if planned is None else planned
        phase = 1 if planned is None else 3 if self.tokens in self.costs else 2
        self.measure = {"tokens": self.tokens, "deltas": {}, "phase": phase}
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
        if self.measure is None or self.measure["phase"] == 3:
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

    def _extend(self, keep: int, room: float, costs: tuple) -> int:
        """``keep`` grown backwards over the calls ``room`` bytes hold, each costed as the largest measured call of
        its kind (less the messages a kept lean call stops holding); one fewer where the peak already passed the
        budget."""
        largest, fallback, message_bytes = costs
        for index in range(self.total - keep - 1, -1, -1):
            cost = largest.get(self.kinds[index], fallback) * self._EXTEND_FACTOR
            if self.kinds[index][1]:
                cost = max(cost - message_bytes, 0.5 * cost)
            if cost > room:
                break
            room -= cost
            keep += 1
        if room < 0:
            keep = max(0, keep - 1)
        return keep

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
            if keep == 0 or keep == self.total:
                self.final.add(tokens)
            if keep < self.total and inkling2_lean_kept_calls_enabled():
                self.lean_shapes.add(tokens)
            held = self.total * tokens[0] * tokens[1] * _HOLD_BIAS_BYTES_PER_TOKEN
            if keep == self.total and budget - peak - self.total * extra >= _HOLD_BIAS_ROOM_FACTOR * held:
                self.hold_shapes.add(tokens)
        elif measure["phase"] == 2:
            first = self.total - self.keep
            if len(self.kinds) < self.total or any(index not in deltas for index in range(first, self.total)):
                return
            largest: dict[tuple[bool, bool], int] = {}
            for index in range(first, self.total):
                kind = self.kinds[index]
                largest[kind] = max(largest.get(kind, 0), deltas[index])
            fallback = max(largest.values(), default=1)
            # A checkpointed call with messages holds them as its checkpoint's input; kept lean, it rebuilds them in
            # the backward instead (LazyResidual), so keeping it frees that much.
            costs = (largest, fallback, measure.get("message_bytes", 0))
            keep = self._extend(self.keep, budget - peak, costs)
            self.plans[tokens] = keep
            self.details[tokens] = ("final", keep, fallback, peak, budget)
            if tokens in self.lean_shapes and 0 < keep < self.total and self._REFINE_STEPS > 0:
                # Costed at the largest call of each kind plus a margin, the plan leaves room: the next steps add
                # the calls their own measured peaks still allow.
                self.costs[tokens] = costs
                self.refined[tokens] = 0
            else:
                self.final.add(tokens)
        else:
            costs = self.costs[tokens]
            room = budget - peak
            if room >= self._REFINE_RESERVE_BYTES:
                keep = self._extend(self.keep, room - self._REFINE_RESERVE_BYTES, costs)
            else:
                # Inside the reserve: no call added; past the budget, one fewer.
                keep = self.keep if room >= 0 else max(0, self.keep - 1)
            self.refined[tokens] += 1
            if keep <= self.keep or keep == self.total or self.refined[tokens] >= self._REFINE_STEPS:
                self.final.add(tokens)
            self.plans[tokens] = keep
            self.details[tokens] = ("final", keep, costs[1], peak, budget)
        logger.info(
            f"Inkling-2-Mini checkpoint plan at batch x length {tokens}: {self.plans[tokens]} of {self.total} decoder "
            f"calls keep their activations (peak {peak / 2**30:.1f} GiB measured, budget {budget / 2**30:.1f} GiB)"
        )


_PLAN = _CheckpointPlan()


def _planned_forward(inner):
    """The outermost forward of a decoder-layer class: transformers' checkpointing call, or the layer run directly for
    the calls :data:`_PLAN` keeps."""

    @functools.wraps(inner)
    def forward(self, *args, **kwargs):
        if not (self.gradient_checkpointing and self.training and torch.is_grad_enabled()):
            return inner(self, *args, **kwargs)
        hidden = args[0] if args else kwargs.get("hidden_states")
        if self.self_attn.layer_idx == 0 and isinstance(hidden, torch.Tensor):
            _PLAN.begin(self, hidden)
        index = _PLAN.calls
        messages = args[2] if len(args) > 2 else kwargs.get("messages")
        keep = _PLAN.keeps((not self.self_attn.is_sliding, isinstance(messages, torch.Tensor)))
        measuring = _PLAN.measuring(index)
        before = torch.cuda.memory_allocated() if measuring else 0
        if keep and _PLAN.lean:
            _LEAN[0] = True
            try:
                out = inner(self, *args, **kwargs)
            finally:
                _LEAN[0] = False
        elif keep:
            _HOLD_BIAS[0] = _PLAN.hold
            try:
                out = inner(self, *args, **kwargs)
            finally:
                _HOLD_BIAS[0] = False
        else:
            out = self._gradient_checkpointing_func(functools.partial(inner, self, **kwargs), *args)
        if measuring:
            _PLAN.record(index, torch.cuda.memory_allocated() - before)
        return out

    setattr(forward, _MARK, True)
    forward._halo_inner = inner
    return forward


def _residual_covers(module, block_states, partial) -> bool:
    return (
        inkling2_fused_enabled()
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
        messages = _kernels().block_residual(block_states, None, partial_block_states, query, self.norm.eps)
        # What a lean decoder call rebuilds its messages from in the backward, instead of holding them.
        setattr(messages, _MESSAGE_SOURCE_ATTR, (block_states, None, partial_block_states, query, self.norm.eps))
        return messages

    setattr(forward, _MARK, True)
    return forward


def _tail_covers(layer, tokens: torch.Tensor, output_dtype, recv_counts) -> bool:
    """The frozen MoE tail's case: one process's grouped experts (no dispatch counts), bf16, no expert LoRA or
    low-precision path, the fused [gate | up] layout with Mini's softcapped SwiGLU and a frozen down projection."""
    if not (inkling2_fused_enabled() and inkling2_moe_tail_enabled()):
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


def _install_moe_tail(ep_cls) -> None:
    if getattr(ep_cls._compute_experts_grouped, _MARK, False):
        return
    upstream = ep_cls._compute_experts_grouped

    @functools.wraps(upstream)
    def _compute_experts_grouped(self, tokens, experts, weights, output_dtype, *, recv_counts):
        # Only in a lean call (one that keeps its activations at a shape the device does not hold in full): the separate
        # nodes hold the down projection's [routed rows, H] output from the forward to the backward for the routing
        # weights' gradient (36.9 kB a token and call), which the tail takes from the activation it rebuilds anyway, to
        # that gradient's rounding. Every other call runs the separate nodes: a shape that fits whole keeps its
        # gradients bit for bit, and a checkpointed call holds nothing between its passes (the tail with a stash
        # measured no faster there).
        if (
            not _LEAN[0]
            or active_recompute_scope() is not None
            or not torch.is_grad_enabled()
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


def _install_glu(ep_cls) -> None:
    if getattr(ep_cls._glu_combine_packed, _MARK, False):
        return
    upstream = ep_cls._glu_combine_packed

    @functools.wraps(upstream)
    def _glu_combine_packed(self, gate_up):
        act = getattr(self, "act_fn", None)
        if (
            inkling2_fused_enabled()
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
        inkling2_fused_head_enabled()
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
        _GRAPHED.clear()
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
    _GRAPHED[key] = graphed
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

    @functools.wraps(upstream)
    def forward(self, input_ids=None, pixel_values=None, *args, **kwargs):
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
        graphed = _graphed_stack(self, input_ids, kwargs) if pixel_values is None else None
        if graphed is not None:
            hidden = graphed(input_ids)
            outputs = None
        else:
            outputs = self.model(input_ids=input_ids, pixel_values=pixel_values, **kwargs)
            hidden = outputs.last_hidden_state
        text = self.config.get_text_config()
        if shift_labels is None and num_items_in_batch is None and inkling2_padded_head_enabled():
            from halo.kernels.inkling2_padded_head import padded_head_cross_entropy  # noqa: PLC0415

            loss, token_accuracy = padded_head_cross_entropy(
                hidden, self.lm_head.weight, labels, text.final_logit_softcapping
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
    _install_moe_tail(EPInkling2LoopMoELayer)
    head_cls = loop_modeling.Inkling2LoopForConditionalGeneration
    if not getattr(head_cls.forward, _MARK, False):
        head_cls.forward = _head_forward(head_cls.forward)
