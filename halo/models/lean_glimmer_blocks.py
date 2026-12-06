"""A LoRA-adapted Muse Glimmer decoder layer's training pass as two autograd nodes, the attention block and the MLP
block, each with a hand-written backward over fused kernels (:mod:`halo.kernels.glimmer_kernels`,
:mod:`halo.kernels.seeded_dropout`, :mod:`halo.kernels.seeded_swiglu`), the model's own attention function and cuBLAS
GEMMs. The layer computes

    x = x + n2(o(attention(rope(qknorm(q(n1 x)) * s), rope(qknorm(k(n1 x))), v(n1 x)) * sigmoid(g(n1 x))))
    x = x + n4(down(silu(gate(n3 x)) * up(n3 x)))

each adapted projection ``W x + scaling * B A dropout(x)``. A block keeps only what its backward cannot rebuild in a
kernel or two (the attention kernel's tensors, the raw query and key projections, the gate projection and the output
projection's result; or the MLP's gate and up projections and the down projection's result); the norms' outputs and
every LoRA dropout's mask and dropped copy are rebuilt from a seed. A block that does not keep its set recomputes it in
its backward, as a checkpoint would, but per block. Forward values follow the eager layer's rounding (each bf16 op
rounded where the eager op writes a bf16 tensor); the dropout masks differ by their generator, and the backward by
rounding order. A layer is taken only when it is exactly this shape (:func:`install_lean_blocks`); any call a block
does not cover runs the layer's own forward."""

from __future__ import annotations

import contextlib
import logging
from types import MethodType

import torch
import torch.nn as nn

from halo.env import lean_step_fa3_enabled
from halo.kernels.glimmer_kernels import (
    SOURCE_GATE,
    SOURCE_PLAIN,
    SOURCE_SWIGLU,
    can_dropout_project,
    can_lora_add,
    can_qk_norm_rope,
    dropout_project,
    dropout_project_grad,
    lora_add_,
    gate_backward_,
    gate_dropout,
    qk_norm_rope,
    qk_norm_rope_backward_,
    rms_norm,
    rms_norm_backward,
    rms_norm_residual,
)
from halo.kernels.seeded_dropout import (
    can_add_low_rank_dropouts,
    low_rank_dropouts_add_,
    salt_of,
    seeded_dropouts,
)
from halo.kernels.seeded_swiglu import can_fuse_lora_swiglu, lora_swiglu_dropout_, swiglu_backward_, swiglu_dropout
from halo.models.attention.selection import flash_attention_deterministic

logger = logging.getLogger(__name__)

_STATE_ATTR = "_halo_lean_blocks"
_SALTS_PER_LAYER = 8
_ATTENTION_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
_MLP_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


class BlockRun:
    """What the blocks of one decoder pass share: the seed their dropouts read (a one-element int64 device tensor,
    advanced by the caller between passes), whether the dropouts are on, which layers keep which set, and the bytes
    of the last set of each kind a block built without keeping it."""

    def __init__(self, seed: torch.Tensor, layers: int):
        self.seed = seed
        self.dropout = True
        # FlashAttention 3 for the blocks' attention where installed (``HALO_LEAN_STEP_FA3``).
        self.fa3 = lean_step_fa3_enabled()
        # Host offload of MLP sets (:mod:`halo.models.lean_offload`), set by a plan that offloads.
        self.offloader = None
        self.accumulate = False
        self.grads_in_place = True
        self.keep_attention = [False] * layers
        self.keep_mlp = [False] * layers
        self.attention_bytes = 0
        self.mlp_bytes = 0
        # Unused here (the blocks rebuild their adapters' inputs); kept for the step's plan arithmetic.
        self.keep_inputs = [False] * layers
        self.attention_inputs_bytes = 0
        self.mlp_inputs_bytes = 0
        self.recompute_inputs = True

    def keep(self, attention_layers: int, mlp_layers: int, input_layers: int = 0) -> None:
        """The last ``attention_layers`` layers keep their attention set and the last ``mlp_layers`` their MLP set:
        the last, as the backward frees their sets before the first recompute needs room."""
        count = len(self.keep_attention)
        self.keep_attention = [index >= count - attention_layers for index in range(count)]
        self.keep_mlp = [index >= count - mlp_layers for index in range(count)]


class _Adapted:
    """One adapted projection: the frozen base weight, the adapter's modules, its scale, its dropout and its salt."""

    __slots__ = ("weight", "down", "up", "scaling", "p", "salt")

    def __init__(self, weight, down, up, scaling: float, p: float, salt: int):
        self.weight, self.down, self.up, self.scaling, self.p, self.salt = weight, down, up, scaling, p, salt

    def factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.down.weight, self.up.weight


class _Norm:
    __slots__ = ("weight", "eps")

    def __init__(self, module: nn.Module):
        self.weight = module.weight
        self.eps = float(module.eps)


class _LayerState:
    """One decoder layer as the blocks read it. ``run`` is set for the duration of a decoder pass that takes the
    blocks."""

    def __init__(self, index: int, layer: nn.Module, projections: dict[str, _Adapted]):
        attention = layer.self_attn
        config = attention.config
        self.index = index
        self.attention = attention
        self.head_dim = int(attention.head_dim)
        self.q_heads = int(config.num_attention_heads)
        self.kv_heads = int(config.num_key_value_heads)
        self.n1 = _Norm(layer.input_layernorm)
        self.n2 = _Norm(layer.post_attention_layernorm)
        self.n3 = _Norm(layer.pre_feedforward_layernorm)
        self.n4 = _Norm(layer.post_feedforward_layernorm)
        self.qk_eps = float(attention.qk_norm.eps)
        self.qk_scale = float(attention.qk_scale_factor)
        self.gate_weight = attention.gate_proj.weight
        self.q, self.k, self.v, self.o = (projections[name] for name in _ATTENTION_PROJECTIONS)
        self.gate, self.up, self.down = (projections[name] for name in _MLP_PROJECTIONS)
        self.dtype = self.q.weight.dtype
        self.run: BlockRun | None = None

    def attention_function(self):
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: PLC0415

        return ALL_ATTENTION_FUNCTIONS[self.attention.config._attn_implementation]

    def attention_factors(self) -> tuple[torch.Tensor, ...]:
        return (*self.q.factors(), *self.k.factors(), *self.v.factors(), *self.o.factors())

    def mlp_factors(self) -> tuple[torch.Tensor, ...]:
        return (*self.gate.factors(), *self.up.factors(), *self.down.factors())


_FA3: list = []


def _fa3_function():
    """FlashAttention 3's ``flash_attn_func`` where the image has it (Hopper), else ``None``."""
    if not _FA3:
        try:
            from flash_attn_interface import flash_attn_func  # noqa: PLC0415 — optional dependency

            major, _ = torch.cuda.get_device_capability()
            _FA3.append(flash_attn_func if major == 9 else None)
        except Exception:  # noqa: BLE001 — any import failure leaves the model's own attention function
            _FA3.append(None)
    return _FA3[0]


def _as_dtype(factors, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    """The adapter factors in the activations' dtype: PEFT may keep them in fp32 (``autocast_adapter_dtype``); the
    blocks then run the rank-r products in the activations' dtype and autograd casts the gradients back."""
    return tuple(factor if factor.dtype == dtype else factor.to(dtype) for factor in factors)


def _rate(adapted: _Adapted, run: BlockRun) -> float:
    return adapted.p if run.dropout else 0.0


def _dropped(x: torch.Tensor, adapteds: tuple[_Adapted, ...], run: BlockRun) -> tuple[torch.Tensor, ...]:
    """``dropout(x)`` as each of the projections ``adapteds`` reads it, ``x`` itself where a dropout is off: one kernel
    for all of them where they drop at one rate."""
    rates = [_rate(adapted, run) for adapted in adapteds]
    if not any(rates):
        return (x,) * len(adapteds)
    if len(set(rates)) == 1:
        return seeded_dropouts(x, run.seed, tuple(adapted.salt for adapted in adapteds), rates[0])
    return tuple(
        seeded_dropouts(x, run.seed, (adapted.salt,), rate)[0] if rate > 0.0 else x
        for adapted, rate in zip(adapteds, rates, strict=True)
    )


def _lora_add_(out: torch.Tensor, projected: torch.Tensor, up: torch.Tensor, scaling: float) -> torch.Tensor:
    """``out + (projected @ up.T) * scaling`` as PEFT rounds it: the rank-r product rounded, scaled and rounded,
    then added and rounded (one kernel where it applies)."""
    if can_lora_add(out, projected, up):
        return lora_add_(out, projected, up, scaling)
    term = torch.mm(projected, up.t())
    if scaling != 1.0:
        term.mul_(scaling)
    return out.add_(term)


def _project(x: torch.Tensor, dropped: torch.Tensor, adapted: _Adapted, down: torch.Tensor, up: torch.Tensor):
    """``W x + scaling * B A dropped`` of ``[rows, in]`` rows and the rank-r projection ``A dropped``."""
    projected = torch.mm(dropped, down.t())
    out = torch.mm(x, adapted.weight.t())
    return _lora_add_(out, projected, up, adapted.scaling), projected


def _weight_grad(param: torch.Tensor, left: torch.Tensor, right: torch.Tensor, alpha: float, run: BlockRun):
    """``alpha * left @ right``, the gradient of the adapter factor ``param``: added into ``param.grad`` inside the
    GEMM (``None`` returned) where the run accumulates and one is in place, else formed."""
    held = param.grad if run.accumulate else None
    if held is not None and held.dtype == left.dtype and held.is_contiguous() and held.shape == param.shape:
        held.addmm_(left, right, alpha=alpha)
        return None
    if alpha == 1.0 or param.dtype != left.dtype:
        out = torch.mm(left, right)
        return out if alpha == 1.0 else out.mul_(alpha)
    return torch.addmm(param, left, right, beta=0, alpha=alpha)


def _factor_grads(grad: torch.Tensor, dropped: torch.Tensor, projected: torch.Tensor, adapted: _Adapted, up, run):
    """``(grad of the rank-r projection, grad of A, grad of B)`` of :func:`_project` from the ``[rows, out]`` gradient
    of its output."""
    grad_projected = torch.addmm(projected, grad, up, beta=0, alpha=adapted.scaling)
    grad_up = _weight_grad(adapted.up.weight, grad.t(), projected, adapted.scaling, run)
    grad_down = _weight_grad(adapted.down.weight, grad_projected.t(), dropped, 1.0, run)
    return grad_projected, grad_down, grad_up


def _add_low_rank_(acc: torch.Tensor, grads_projected, downs, adapteds, run: BlockRun) -> torch.Tensor:
    """``acc += sum_j dropout_j^T(grads_projected[j] @ downs[j])``: the adapters' shares of their input's gradient."""
    rates = [_rate(adapted, run) for adapted in adapteds]
    if len(set(rates)) == 1 and can_add_low_rank_dropouts(acc, tuple(grads_projected), tuple(downs)):
        return low_rank_dropouts_add_(
            acc, tuple(grads_projected), tuple(downs), run.seed, tuple(a.salt for a in adapteds), rates[0]
        )
    for grad_projected, down, adapted, rate in zip(grads_projected, downs, adapteds, rates, strict=True):
        if rate > 0.0:
            low_rank_dropouts_add_(acc, (grad_projected,), (down,), run.seed, (adapted.salt,), rate)
        else:
            acc.addmm_(grad_projected, down)
    return acc


# Up to this many rows the forward takes the fused dropout + rank-r projection kernel. In isolation it beat a dropout
# kernel and cuBLAS at 1024 rows (0.058 against 0.095 ms for q/k/v) and lost from 4096 on (0.216 against 0.143 ms), but
# inside the step it gained nothing at 1024 (its split-K partial sums), so it is off. The gradient kernel wins at every
# size measured (0.111 against 0.144 ms at 4096 rows, 0.378 against 0.497 at 16384) and is always taken.
_FUSED_PROJECTION_MAX_ROWS = 0


def _source_values(sources: tuple[torch.Tensor, ...], source: int, run: BlockRun) -> torch.Tensor:
    """The tensor the adapters read, materialized (the fallback of the fused projections)."""
    if source == SOURCE_PLAIN:
        return sources[0]
    if source == SOURCE_GATE:
        return gate_dropout(sources[0], sources[1], run.seed, 0, 0.0)[0]
    return torch.nn.functional.silu(sources[0]) * sources[1]


def _uniform_rate(adapteds: tuple[_Adapted, ...], run: BlockRun) -> float | None:
    rates = {_rate(adapted, run) for adapted in adapteds}
    return rates.pop() if len(rates) == 1 else None


def _projections(sources, adapteds, downs, run: BlockRun, source: int = SOURCE_PLAIN) -> tuple[torch.Tensor, ...]:
    """Each adapter's rank-r projection ``A_j dropout_j(x)`` of the tensor ``sources`` give: one kernel for all the
    adapters reading it, the dropped copies formed on its tiles; else the dropped copies and a GEMM each."""
    rate = _uniform_rate(adapteds, run)
    rows = sources[0].shape[0]
    if rate is not None and rows <= _FUSED_PROJECTION_MAX_ROWS and can_dropout_project(sources, downs):
        return dropout_project(sources, downs, run.seed, tuple(a.salt for a in adapteds), rate, source)
    if source == SOURCE_SWIGLU and rate:
        dropped = (swiglu_dropout(sources[0], sources[1], run.seed, adapteds[0].salt, rate, with_product=False)[1],)
    elif source == SOURCE_GATE and rate:
        dropped = (gate_dropout(sources[0], sources[1], run.seed, adapteds[0].salt, rate, with_out=False)[1],)
    else:
        dropped = _dropped(_source_values(sources, source, run), adapteds, run)
    return tuple(torch.mm(d, down.t()) for d, down in zip(dropped, downs, strict=True))


def _held_add(param: torch.Tensor, grad: torch.Tensor, run: BlockRun):
    """``grad`` added into ``param.grad`` (``None`` returned) where the run accumulates and one is in place."""
    held = param.grad if run.accumulate else None
    if held is not None and held.shape == grad.shape:
        held.add_(grad)
        return None
    return grad


def _down_grads(sources, grads_projected, adapteds, downs, run: BlockRun, source: int = SOURCE_PLAIN) -> tuple:
    """Each adapter's down-factor gradient ``grad_projected_j.T @ dropout_j(x)``, the dropped copies formed on the
    tiles of one kernel for all the adapters reading ``x``; else materialized and a GEMM each."""
    rate = _uniform_rate(adapteds, run)
    if rate is not None and can_dropout_project(sources, downs):
        grads = dropout_project_grad(sources, tuple(grads_projected), run.seed, tuple(a.salt for a in adapteds), rate,
                                     source)
        return tuple(_held_add(adapted.down.weight, grad, run) for adapted, grad in zip(adapteds, grads, strict=True))
    dropped = _dropped(_source_values(sources, source, run), adapteds, run)
    return tuple(
        _weight_grad(adapted.down.weight, grad.t(), d, 1.0, run)
        for adapted, grad, d in zip(adapteds, grads_projected, dropped, strict=True)
    )


def _up_grads(grad: torch.Tensor, projected: torch.Tensor, adapted: _Adapted, up, run: BlockRun):
    """``(grad of the rank-r projection, grad of B)`` from the ``[rows, out]`` gradient of an adapted output."""
    grad_projected = torch.addmm(projected, grad, up, beta=0, alpha=adapted.scaling)
    return grad_projected, _weight_grad(adapted.up.weight, grad.t(), projected, adapted.scaling, run)


class _AttentionKept:
    __slots__ = ("q_raw", "k_raw", "g", "q_leaf", "k_leaf", "v_leaf", "out", "o_out", "projected", "token_major")

    def __init__(self, q_raw, k_raw, g, q_leaf, k_leaf, v_leaf, out, o_out, projected):
        self.q_raw, self.k_raw, self.g = q_raw, k_raw, g
        self.q_leaf, self.k_leaf, self.v_leaf, self.out = q_leaf, k_leaf, v_leaf, out
        self.o_out, self.projected = o_out, projected
        self.token_major = False

    def nbytes(self) -> int:
        tensors = (self.q_raw, self.k_raw, self.g, self.q_leaf, self.k_leaf, self.v_leaf, self.out, self.o_out)
        return sum(t.numel() * t.element_size() for t in (*tensors, *self.projected))


class _MlpKept:
    __slots__ = ("gate", "up", "m_out", "projected")

    def __init__(self, gate, up, m_out, projected):
        self.gate, self.up, self.m_out, self.projected = gate, up, m_out, projected

    def nbytes(self, with_output: bool = True) -> int:
        tensors = (self.gate, self.up, *self.projected) + ((self.m_out,) if with_output else ())
        return sum(t.numel() * t.element_size() for t in tensors if t is not None)


def _attention_pass(state: _LayerState, run: BlockRun, hidden, cos, sin, kwargs: dict, factors: tuple, with_output):
    """The attention block's output ``hidden + n2(o(...))`` (``None`` without ``with_output``) and the set its
    backward reads."""
    batch, length, width = hidden.shape
    rows = batch * length
    x = hidden.reshape(rows, width)
    q_down, q_up, k_down, k_up, v_down, v_up, o_down, o_up = factors
    normed = rms_norm(x, state.n1.weight, state.n1.eps)
    q_projected, k_projected, v_projected = _projections(
        (normed,), (state.q, state.k, state.v), (q_down, k_down, v_down), run
    )
    q_raw = _lora_add_(torch.mm(normed, state.q.weight.t()), q_projected, q_up, state.q.scaling)
    k_raw = _lora_add_(torch.mm(normed, state.k.weight.t()), k_projected, k_up, state.k.scaling)
    v = _lora_add_(torch.mm(normed, state.v.weight.t()), v_projected, v_up, state.v.scaling)
    g = torch.mm(normed, state.gate_weight.t())
    del normed
    q, k = qk_norm_rope(
        q_raw, k_raw, cos, sin, length, state.q_heads, state.kv_heads, state.head_dim, state.qk_eps, state.qk_scale
    )
    head_dim = state.head_dim
    attention = state.attention
    fa3 = _fa3_function() if run.fa3 else None
    token_major = fa3 is not None
    if token_major:
        # FlashAttention 3 on the token-major [B, S, heads, head_dim] views, the span transformers' wrapper attends:
        # causal, and (window - 1) tokens back on a sliding layer; deterministic where the run asks for it, as that
        # wrapper reads FLASH_ATTENTION_DETERMINISTIC.
        q = q.view(batch, length, -1, head_dim)
        k = k.view(batch, length, -1, head_dim)
        v = v.view(batch, length, -1, head_dim)
        window = attention.sliding_window
        window_size = (window - 1, window - 1) if window is not None and length > window else (-1, -1)
        with torch.enable_grad():
            q_leaf, k_leaf, v_leaf = (tensor.detach().requires_grad_(True) for tensor in (q, k, v))
            out = fa3(
                q_leaf, k_leaf, v_leaf, softmax_scale=attention.scaling, causal=True, window_size=window_size,
                deterministic=flash_attention_deterministic(),
            )
            if isinstance(out, tuple):
                out = out[0]
    else:
        q = q.view(batch, length, -1, head_dim).transpose(1, 2)
        k = k.view(batch, length, -1, head_dim).transpose(1, 2)
        v = v.view(batch, length, -1, head_dim).transpose(1, 2)
        with torch.enable_grad():
            q_leaf, k_leaf, v_leaf = (tensor.detach().requires_grad_(True) for tensor in (q, k, v))
            out = state.attention_function()(
                attention,
                q_leaf,
                k_leaf,
                v_leaf,
                None,
                dropout=0.0,
                scaling=attention.scaling,
                sliding_window=attention.sliding_window,
                **kwargs,
            )[0]
    attended = out.detach().reshape(rows, -1)
    if not attended.is_contiguous():
        attended = attended.contiguous()
    rate = _rate(state.o, run)
    if rows > _FUSED_PROJECTION_MAX_ROWS and rate > 0.0:
        # The gated product and its dropped copy from one kernel, the projection on cuBLAS.
        gated, o_dropped = gate_dropout(attended, g, run.seed, state.o.salt, rate)
        o_projected = torch.mm(o_dropped, o_down.t())
        del o_dropped
    else:
        gated = gate_dropout(attended, g, run.seed, state.o.salt, 0.0)[0]
        (o_projected,) = _projections((gated,), (state.o,), (o_down,), run)
    o_out = _lora_add_(torch.mm(gated, state.o.weight.t()), o_projected, o_up, state.o.scaling)
    del gated
    result = None
    if with_output:
        result = rms_norm_residual(o_out, state.n2.weight, state.n2.eps, x).view(batch, length, width)
    kept = _AttentionKept(
        q_raw, k_raw, g, q_leaf, k_leaf, v_leaf, out, o_out, (q_projected, k_projected, v_projected, o_projected)
    )
    kept.token_major = token_major
    return result, kept


def _attention_backward(state: _LayerState, run: BlockRun, hidden, cos, sin, kept: _AttentionKept, grad_out, factors,
                        needs_input: bool):
    batch, length, width = hidden.shape
    rows = batch * length
    x = hidden.reshape(rows, width)
    grad = grad_out.reshape(rows, width)
    if not grad.is_contiguous():
        grad = grad.contiguous()
    q_down, q_up, k_down, k_up, v_down, v_up, o_down, o_up = factors
    q_projected, k_projected, v_projected, o_projected = kept.projected

    # The post-attention norm, then the output projection and its adapter.
    grad_o = rms_norm_backward(grad, kept.o_out, state.n2.weight, state.n2.eps)
    kept.o_out = None
    attended = kept.out.detach().reshape(rows, -1)
    if not attended.is_contiguous():
        attended = attended.contiguous()
    rate = _rate(state.o, run)
    grad_o_projected, grad_o_up = _up_grads(grad_o, o_projected, state.o, o_up, run)
    # Before the gate's backward overwrites ``g``: the dropped gated product is rebuilt from ``attended`` and ``g``.
    (grad_o_down,) = _down_grads((attended, kept.g), (grad_o_projected,), (state.o,), (o_down,), run, SOURCE_GATE)
    grad_gated = torch.mm(grad_o, state.o.weight)
    del grad_o
    if rate > 0.0 and can_add_low_rank_dropouts(grad_gated, (grad_o_projected,), (o_down,)):
        grad_attended, grad_g = gate_backward_(
            grad_gated, grad_o_projected, o_down, attended, kept.g, run.seed, state.o.salt, rate
        )
    else:
        _add_low_rank_(grad_gated, (grad_o_projected,), (o_down,), (state.o,), run)
        grad_attended, grad_g = gate_backward_(grad_gated, None, None, attended, kept.g, run.seed, state.o.salt, 0.0)
    del grad_o_projected, attended
    kept.g = None
    grad_q, grad_k, grad_v = torch.autograd.grad(
        kept.out, (kept.q_leaf, kept.k_leaf, kept.v_leaf), grad_attended.view(kept.out.shape)
    )
    del grad_attended
    kept.out = kept.q_leaf = kept.k_leaf = kept.v_leaf = None
    if not kept.token_major:
        grad_q, grad_k, grad_v = (grad.transpose(1, 2) for grad in (grad_q, grad_k, grad_v))
    grad_q = grad_q.reshape(rows, -1)
    grad_k = grad_k.reshape(rows, -1)
    grad_v = grad_v.reshape(rows, -1)
    grad_q = grad_q if grad_q.is_contiguous() else grad_q.contiguous()
    grad_k = grad_k if grad_k.is_contiguous() else grad_k.contiguous()
    grad_v = grad_v if grad_v.is_contiguous() else grad_v.contiguous()
    qk_norm_rope_backward_(
        grad_q, grad_k, kept.q_raw, kept.k_raw, cos, sin, length, state.q_heads, state.kv_heads, state.head_dim,
        state.qk_eps, state.qk_scale,
    )
    kept.q_raw = kept.k_raw = None

    readers = (state.q, state.k, state.v)
    normed = rms_norm(x, state.n1.weight, state.n1.eps)
    grad_q_projected, grad_q_up = _up_grads(grad_q, q_projected, state.q, q_up, run)
    grad_k_projected, grad_k_up = _up_grads(grad_k, k_projected, state.k, k_up, run)
    grad_v_projected, grad_v_up = _up_grads(grad_v, v_projected, state.v, v_up, run)
    grad_q_down, grad_k_down, grad_v_down = _down_grads(
        (normed,), (grad_q_projected, grad_k_projected, grad_v_projected), readers, (q_down, k_down, v_down), run
    )
    del normed
    grad_hidden = None
    if needs_input:
        grad_normed = torch.mm(grad_q, state.q.weight)
        grad_normed.addmm_(grad_k, state.k.weight)
        grad_normed.addmm_(grad_v, state.v.weight)
        grad_normed.addmm_(grad_g, state.gate_weight)
        del grad_q, grad_k, grad_v, grad_g
        _add_low_rank_(
            grad_normed, (grad_q_projected, grad_k_projected, grad_v_projected), (q_down, k_down, v_down), readers, run
        )
        grad_hidden = rms_norm_backward(grad_normed, x, state.n1.weight, state.n1.eps, skip=grad, out=grad_normed)
        grad_hidden = grad_hidden.view(batch, length, width)
    factor_grads = (grad_q_down, grad_q_up, grad_k_down, grad_k_up, grad_v_down, grad_v_up, grad_o_down, grad_o_up)
    return grad_hidden, factor_grads


def _mlp_pass(
    state: _LayerState, run: BlockRun, hidden, factors: tuple, with_output, complete_only: bool = False,
    out_buffers: tuple[torch.Tensor, torch.Tensor] | None = None,
):
    """The MLP block's output ``hidden + n4(down(...))`` (``None`` without ``with_output``) and the set its backward
    reads. ``complete_only`` (a backward that holds the down projection's result) rebuilds the adapted gate and up
    projections alone: no SiLU product, no down projection. ``out_buffers`` receive the gate and up projections (an
    offloading layer's ring slot)."""
    batch, length, width = hidden.shape
    rows = batch * length
    x = hidden.reshape(rows, width)
    gate_down, gate_up, up_down, up_up, down_down, down_up = factors
    normed = rms_norm(x, state.n3.weight, state.n3.eps)
    gate_projected, up_projected = _projections((normed,), (state.gate, state.up), (gate_down, up_down), run)
    if out_buffers is not None:
        gate = torch.mm(normed, state.gate.weight.t(), out=out_buffers[0])
        up = torch.mm(normed, state.up.weight.t(), out=out_buffers[1])
    else:
        gate = torch.mm(normed, state.gate.weight.t())
        up = torch.mm(normed, state.up.weight.t())
    del normed
    rate = _rate(state.down, run)
    if complete_only:
        if can_fuse_lora_swiglu(gate, up, (gate_projected, up_projected), (gate_up, up_up)):
            lora_swiglu_dropout_(
                gate, up, (gate_projected, up_projected), (gate_up, up_up), (state.gate.scaling, state.up.scaling),
                run.seed, state.down.salt, rate, complete_only=True,
            )
        else:
            _lora_add_(gate, gate_projected, gate_up, state.gate.scaling)
            _lora_add_(up, up_projected, up_up, state.up.scaling)
        return None, _MlpKept(gate, up, None, (gate_projected, up_projected, None))
    down_in = None
    if can_fuse_lora_swiglu(gate, up, (gate_projected, up_projected), (gate_up, up_up)):
        # Past the fused projection's rows, the product's dropped copy comes from the SiLU-mul kernel itself.
        dropped_rate = rate if rows > _FUSED_PROJECTION_MAX_ROWS else 0.0
        product, down_in = lora_swiglu_dropout_(
            gate, up, (gate_projected, up_projected), (gate_up, up_up), (state.gate.scaling, state.up.scaling),
            run.seed, state.down.salt, dropped_rate, with_product=True,
        )
    else:
        _lora_add_(gate, gate_projected, gate_up, state.gate.scaling)
        _lora_add_(up, up_projected, up_up, state.up.scaling)
        product = torch.nn.functional.silu(gate) * up
    if down_in is not None:
        down_projected = torch.mm(down_in, down_down.t())
        del down_in
    else:
        (down_projected,) = _projections((product,), (state.down,), (down_down,), run)
    m_out = _lora_add_(torch.mm(product, state.down.weight.t()), down_projected, down_up, state.down.scaling)
    del product
    result = None
    if with_output:
        result = rms_norm_residual(m_out, state.n4.weight, state.n4.eps, x).view(batch, length, width)
    return result, _MlpKept(gate, up, m_out, (gate_projected, up_projected, down_projected))


def _mlp_backward(state: _LayerState, run: BlockRun, hidden, kept: _MlpKept, grad_out, factors, needs_input: bool):
    batch, length, width = hidden.shape
    rows = batch * length
    x = hidden.reshape(rows, width)
    grad = grad_out.reshape(rows, width)
    if not grad.is_contiguous():
        grad = grad.contiguous()
    gate_down, gate_up, up_down, up_up, down_down, down_up = factors
    gate_projected, up_projected, down_projected = kept.projected
    gate, up = kept.gate, kept.up
    kept.gate = kept.up = None

    grad_m = rms_norm_backward(grad, kept.m_out, state.n4.weight, state.n4.eps)
    kept.m_out = None
    rate = _rate(state.down, run)
    # The dropped product the down adapter read is rebuilt on the fused kernels' tiles from the kept gate and up,
    # before the SiLU-mul's backward overwrites them.
    if down_projected is None:
        (down_projected,) = _projections((gate, up), (state.down,), (down_down,), run, SOURCE_SWIGLU)
    grad_down_projected, grad_down_up = _up_grads(grad_m, down_projected, state.down, down_up, run)
    (grad_down_down,) = _down_grads(
        (gate, up), (grad_down_projected,), (state.down,), (down_down,), run, SOURCE_SWIGLU
    )
    grad_product = torch.mm(grad_m, state.down.weight)
    del grad_m
    if can_add_low_rank_dropouts(grad_product, (grad_down_projected,), (down_down,)):
        grad_gate, grad_up = swiglu_backward_(
            grad_product, grad_down_projected, down_down, gate, up, run.seed, state.down.salt, rate
        )
    else:
        _add_low_rank_(grad_product, (grad_down_projected,), (down_down,), (state.down,), run)
        grad_gate, grad_up = swiglu_backward_(grad_product, None, None, gate, up, run.seed, state.down.salt, 0.0)
    del grad_product, grad_down_projected, gate, up

    readers = (state.gate, state.up)
    normed = rms_norm(x, state.n3.weight, state.n3.eps)
    grad_gate_projected, grad_gate_up = _up_grads(grad_gate, gate_projected, state.gate, gate_up, run)
    grad_up_projected, grad_up_up = _up_grads(grad_up, up_projected, state.up, up_up, run)
    grad_gate_down, grad_up_down = _down_grads(
        (normed,), (grad_gate_projected, grad_up_projected), readers, (gate_down, up_down), run
    )
    del normed
    grad_hidden = None
    if needs_input:
        grad_normed = torch.mm(grad_gate, state.gate.weight)
        grad_normed.addmm_(grad_up, state.up.weight)
        del grad_gate, grad_up
        _add_low_rank_(grad_normed, (grad_gate_projected, grad_up_projected), (gate_down, up_down), readers, run)
        grad_hidden = rms_norm_backward(grad_normed, x, state.n3.weight, state.n3.eps, skip=grad, out=grad_normed)
        grad_hidden = grad_hidden.view(batch, length, width)
    return grad_hidden, (grad_gate_down, grad_gate_up, grad_up_down, grad_up_up, grad_down_down, grad_down_up)


class _AttentionBlock(torch.autograd.Function):
    """``forward(hidden, state, run, cos, sin, kwargs, *adapter factors)``."""

    @staticmethod
    def forward(ctx, hidden, state, run, cos, sin, kwargs, *factors):
        keep = run.keep_attention[state.index]
        out, kept = _attention_pass(state, run, hidden, cos, sin, kwargs, _as_dtype(factors, state.dtype), True)
        if keep:
            ctx.kept = kept
        else:
            run.attention_bytes = kept.nbytes()
            ctx.kept = None
        ctx.call = (state, run, cos, sin, kwargs)
        ctx.save_for_backward(hidden, *factors)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        state, run, cos, sin, kwargs = ctx.call
        hidden, *factors = ctx.saved_tensors
        factors = _as_dtype(factors, state.dtype)
        kept, ctx.kept = ctx.kept, None
        if kept is None:
            kept = _attention_pass(state, run, hidden, cos, sin, kwargs, factors, False)[1]
        grad_hidden, factor_grads = _attention_backward(
            state, run, hidden, cos, sin, kept, grad_out, factors, ctx.needs_input_grad[0]
        )
        return (grad_hidden, None, None, None, None, None, *factor_grads)


class _MlpBlock(torch.autograd.Function):
    """``forward(hidden, state, run, *adapter factors)``."""

    @staticmethod
    def forward(ctx, hidden, state, run, *factors):
        keep = run.keep_mlp[state.index]
        out, kept = _mlp_pass(state, run, hidden, _as_dtype(factors, state.dtype), True)
        if keep:
            ctx.kept = kept
        else:
            run.mlp_bytes = kept.nbytes()
            ctx.kept = None
        ctx.call = (state, run)
        ctx.save_for_backward(hidden, *factors)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        state, run = ctx.call
        hidden, *factors = ctx.saved_tensors
        factors = _as_dtype(factors, state.dtype)
        kept, ctx.kept = ctx.kept, None
        if kept is None:
            kept = _mlp_pass(state, run, hidden, factors, False)[1]
        grad_hidden, factor_grads = _mlp_backward(state, run, hidden, kept, grad_out, factors, ctx.needs_input_grad[0])
        return (grad_hidden, None, None, *factor_grads)


class _LayerBlock(torch.autograd.Function):
    """The whole layer as one node: ``forward(hidden, state, run, cos, sin, kwargs, *attention factors, *MLP
    factors)``. It saves the layer's input and the MLP's down projection result (``n4``'s input) always, and each
    block's set where the run keeps it; the residual between the blocks is rebuilt in the backward from the input
    and the attention's output projection result, bit for bit, instead of being held."""

    @staticmethod
    def forward(ctx, hidden, state, run, cos, sin, kwargs, *factors):
        attention_factors = _as_dtype(factors[:8], state.dtype)
        mlp_factors = _as_dtype(factors[8:], state.dtype)
        middle, kept_attention = _attention_pass(state, run, hidden, cos, sin, kwargs, attention_factors, True)
        index = state.index
        buffers = None
        if run.offloader is not None and not run.keep_mlp[index]:
            batch, length, _ = hidden.shape
            buffers = run.offloader.buffers(
                index, (batch * length, state.gate.weight.shape[0]), hidden.dtype, hidden.device
            )
        out, kept_mlp = _mlp_pass(state, run, middle, mlp_factors, True, out_buffers=buffers)
        del middle
        if run.keep_attention[index]:
            ctx.kept_attention = kept_attention
        else:
            run.attention_bytes = kept_attention.nbytes()
            ctx.kept_attention = None
        ctx.m_out = kept_mlp.m_out
        offloader = run.offloader
        if run.keep_mlp[index]:
            ctx.kept_mlp = kept_mlp
        elif offloader is not None and offloader.offloads(index):
            # The gate and up projections go to the host; the rank-r projections stay.
            offloader.save(index, kept_mlp.gate, kept_mlp.up)
            kept_mlp.gate = kept_mlp.up = None
            ctx.kept_mlp = kept_mlp
        else:
            run.mlp_bytes = kept_mlp.nbytes(with_output=False)
            ctx.kept_mlp = None
        ctx.call = (state, run, cos, sin, kwargs)
        ctx.save_for_backward(hidden, *factors)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        state, run, cos, sin, kwargs = ctx.call
        hidden, *factors = ctx.saved_tensors
        attention_factors = _as_dtype(factors[:8], state.dtype)
        mlp_factors = _as_dtype(factors[8:], state.dtype)
        kept_attention, ctx.kept_attention = ctx.kept_attention, None
        kept_mlp, ctx.kept_mlp = ctx.kept_mlp, None
        m_out, ctx.m_out = ctx.m_out, None
        offloader = run.offloader
        if offloader is not None:
            # The layer below's set comes back while this layer's backward runs.
            offloader.prefetch(state.index - 1)
            if kept_mlp is not None and kept_mlp.gate is None:
                kept_mlp.gate, kept_mlp.up = offloader.fetch(state.index)
        if kept_attention is None:
            kept_attention = _attention_pass(state, run, hidden, cos, sin, kwargs, attention_factors, False)[1]
        batch, length, width = hidden.shape
        middle = rms_norm_residual(
            kept_attention.o_out, state.n2.weight, state.n2.eps, hidden.reshape(batch * length, width)
        ).view(batch, length, width)
        if kept_mlp is None:
            kept_mlp = _mlp_pass(state, run, middle, mlp_factors, False, complete_only=True)[1]
        kept_mlp.m_out = m_out
        del m_out
        grad_middle, mlp_grads = _mlp_backward(state, run, middle, kept_mlp, grad_out, mlp_factors, True)
        del middle, kept_mlp
        grad_hidden, attention_grads = _attention_backward(
            state, run, hidden, cos, sin, kept_attention, grad_middle, attention_factors, ctx.needs_input_grad[0]
        )
        return (grad_hidden, None, None, None, None, None, *attention_grads, *mlp_grads)


def _lean_layer_forward(self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None,
                        cache=None, **kwargs):
    """The layer through its two blocks while a :class:`BlockRun` is set on it, its own forward otherwise."""
    state = self.__dict__.get(_STATE_ATTR)
    run = state.run if state is not None else None
    if (
        run is None
        or not torch.is_grad_enabled()
        or attention_mask is not None
        or cache is not None
        or kwargs.get("past_key_values") is not None
        or not isinstance(hidden_states, torch.Tensor)
        or hidden_states.dim() != 3
        or hidden_states.dtype != state.dtype
        or (position_embeddings is not None and not isinstance(position_embeddings, tuple))
    ):
        return type(self).forward(
            self, hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask,
            position_ids=position_ids, cache=cache, **kwargs,
        )
    passed = {name: value for name, value in kwargs.items() if name not in ("past_key_values", "use_cache")}
    if position_ids is not None:
        passed["position_ids"] = position_ids
    cos, sin = position_embeddings if position_embeddings is not None else (None, None)
    if hidden_states.grad_fn is None:
        hidden_states = hidden_states.detach()
    return _LayerBlock.apply(
        hidden_states, state, run, cos, sin, passed, *state.attention_factors(), *state.mlp_factors()
    )


def _plain_adapter(module: nn.Module, dtype: torch.dtype, salt: int) -> _Adapted | None:
    """``module`` as an adapted projection when it is a PEFT ``lora.Linear`` with one active plain adapter over a
    frozen bias-free ``nn.Linear``, every tensor in ``dtype``; else ``None``."""
    from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: PLC0415

    if type(module) is not LoraLinear or module.disable_adapters or module.merged:
        return None
    if getattr(module, "fan_in_fan_out", False) or len(module.active_adapters) != 1:
        return None
    adapter = module.active_adapters[0]
    base = module.base_layer
    if type(base) is not nn.Linear or base.bias is not None or base.weight.requires_grad:
        return None
    if adapter not in module.lora_A or adapter in getattr(module, "lora_variant", {}):
        return None
    if getattr(module, "use_dora", {}).get(adapter, False):
        return None
    down, up = module.lora_A[adapter], module.lora_B[adapter]
    if type(down) is not nn.Linear or type(up) is not nn.Linear or down.bias is not None or up.bias is not None:
        return None
    if base.weight.dtype != dtype or not base.weight.is_cuda:
        return None
    if down.weight.dtype != up.weight.dtype or down.weight.dtype not in (dtype, torch.float32):
        return None
    dropout = module.lora_dropout[adapter]
    if isinstance(dropout, nn.Identity):
        p = 0.0
    elif type(dropout) is nn.Dropout and 0.0 <= dropout.p < 1.0:
        p = float(dropout.p)
    else:
        return None
    return _Adapted(base.weight, down, up, float(module.scaling[adapter]), p, salt)


def _describe_layer(index: int, layer: nn.Module, dtype: torch.dtype) -> _LayerState | None:
    """``layer`` as the blocks read it, or ``None`` when it is not the shape they compute."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: PLC0415

    if type(layer).__name__ != "MuseGlimmerTextDecoderLayer":
        return None
    attention, mlp = getattr(layer, "self_attn", None), getattr(layer, "mlp", None)
    if attention is None or mlp is None or type(mlp).__name__ != "MuseGlimmerTextMLP":
        return None
    if getattr(mlp.config, "hidden_activation", None) != "silu":
        return None
    norms = [getattr(layer, name, None) for name in (
        "input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"
    )]
    if any(norm is None or type(norm).__name__ != "MuseGlimmerTextCenteredRMSNorm" for norm in norms):
        return None
    if any(norm.weight.requires_grad or not norm.weight.is_cuda or not norm.weight.is_contiguous() for norm in norms):
        return None
    qk_norm = getattr(attention, "qk_norm", None)
    if qk_norm is None or getattr(qk_norm, "with_scale", True):
        return None
    gate = getattr(attention, "gate_proj", None)
    if type(gate) is not nn.Linear or gate.bias is not None or gate.weight.requires_grad or gate.weight.dtype != dtype:
        return None
    config = attention.config
    implementation = getattr(config, "_attn_implementation", None)
    if implementation in (None, "eager") or implementation not in ALL_ATTENTION_FUNCTIONS:
        return None
    if getattr(attention, "attention_dropout", 0.0):
        return None
    if getattr(config, "attention_bias", False):
        return None
    projections = {}
    for slot, name in enumerate(_ATTENTION_PROJECTIONS + _MLP_PROJECTIONS):
        owner = attention if name in _ATTENTION_PROJECTIONS else mlp
        adapted = _plain_adapter(getattr(owner, name, None), dtype, salt_of(index * _SALTS_PER_LAYER + slot))
        if adapted is None:
            return None
        projections[name] = adapted
    state = _LayerState(index, layer, projections)
    heads_ok = all(
        value >= 1 and value & (value - 1) == 0 for value in (state.q_heads, state.kv_heads, state.head_dim)
    )
    if not heads_ok or state.q.weight.shape[0] != state.q_heads * state.head_dim:
        return None
    return state


def install_lean_blocks(layers: list[nn.Module]) -> list[_LayerState] | None:
    """Bind the two-block forward on every layer of ``layers`` and return their states, or ``None`` (and nothing
    bound) when a layer is not the shape the blocks compute. A bound layer runs its own forward until a
    :class:`BlockRun` is set on it (:func:`running_blocks`)."""
    if not layers:
        return None
    first = getattr(getattr(layers[0], "self_attn", None), "q_proj", None)
    weight = getattr(getattr(first, "base_layer", None), "weight", None)
    if weight is None or not weight.is_cuda:
        return None
    states = []
    for index, layer in enumerate(layers):
        state = _describe_layer(index, layer, weight.dtype)
        if state is None:
            logger.info(f"Lean Glimmer blocks off: decoder layer {index} is not the shape they compute.")
            return None
        states.append(state)
    for layer, state in zip(layers, states, strict=True):
        layer.__dict__[_STATE_ATTR] = state
        layer.forward = MethodType(_lean_layer_forward, layer)
    return states


@contextlib.contextmanager
def running_blocks(layers: list[nn.Module], states: list[_LayerState], run: BlockRun):
    """The decoder pass inside takes the blocks under ``run``: no layer checkpoints itself, as each block keeps or
    recomputes its own set."""
    flags = [layer.gradient_checkpointing for layer in layers]
    for layer, state in zip(layers, states, strict=True):
        layer.gradient_checkpointing = False
        state.run = run
    try:
        yield
    finally:
        for layer, state, flag in zip(layers, states, flags, strict=True):
            layer.gradient_checkpointing = flag
            state.run = None


def blocks_qk_check(state: _LayerState, rows: int, device) -> bool:
    """Whether the fused q/k kernel takes this layer's shapes (used by the warm-up)."""
    q = torch.empty(rows, state.q_heads * state.head_dim, device=device, dtype=state.dtype)
    k = torch.empty(rows, state.kv_heads * state.head_dim, device=device, dtype=state.dtype)
    return can_qk_norm_rope(q, k, state.q_heads, state.kv_heads, state.head_dim)
