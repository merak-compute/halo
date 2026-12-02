"""A LoRA-adapted pre-norm decoder layer's training pass as two autograd nodes, the attention block and the MLP block,
each with a hand-written backward over the kernels the layer already runs (the Liger RMSNorm, RoPE and SiLU-mul ops,
the model's attention function, cuBLAS GEMMs). What changes is what a block keeps between its forward and its backward,
and how often a tensor is passed over:

- A block keeps only what its backward cannot rebuild in a kernel or two: the attention kernel's own tensors and the
  projections the query/key norms read, or the MLP's gate and up projections. The norms' outputs, the SiLU product
  and every LoRA dropout's mask and dropped copy are rebuilt (:mod:`halo.kernels.seeded_dropout` draws a mask from a
  seed), where autograd keeps them all: about half the bytes per token of the eager layer.
- A block that does not keep its set recomputes it in its backward, as a checkpoint would, but per block: a layer can
  keep its attention (the costly part to recompute on a long row) and recompute its MLP, and a recomputed MLP never
  runs its last projection.
- The input gradient of a projection accumulates in the GEMMs (``addmm_``) and the adapter's share through the
  dropout's backward and the sum in one kernel.

The function is the layer's own: ``h + o(attention(q, k, v))`` then ``h + down(silu(gate) * up)``, each projection
``W x + scaling * B A dropout(x)``. Values differ from the eager layer by rounding order, and the dropout masks by
their generator. A layer is taken only when it is exactly this shape (:func:`install_lean_blocks`); any call a block
does not cover runs the layer's own forward."""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from types import MethodType

import torch
import torch.nn as nn

from halo.kernels.rms_norm_backward import rms_norm_backward_
from halo.kernels.seeded_dropout import salt_of, seeded_dropout, seeded_dropout_add_

logger = logging.getLogger(__name__)

_STATE_ATTR = "_halo_lean_blocks"
# Dropouts a layer draws: one per adapted projection.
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
        self.keep_attention = [False] * layers
        self.keep_mlp = [False] * layers
        self.attention_bytes = 0
        self.mlp_bytes = 0

    def keep(self, attention_layers: int, mlp_layers: int) -> None:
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


class _LayerState:
    """One decoder layer as the blocks read it. ``run`` is set for the duration of a decoder pass that takes the
    blocks."""

    def __init__(self, index: int, layer: nn.Module, projections: dict[str, _Adapted]):
        attention = layer.self_attn
        self.index = index
        self.attention = attention
        self.head_dim = attention.head_dim
        self.norm1, self.norm2 = layer.input_layernorm, layer.post_attention_layernorm
        self.q_norm, self.k_norm = attention.q_norm, attention.k_norm
        self.q, self.k, self.v, self.o = (projections[name] for name in _ATTENTION_PROJECTIONS)
        self.gate, self.up, self.down = (projections[name] for name in _MLP_PROJECTIONS)
        self.dtype = self.q.weight.dtype
        self.run: BlockRun | None = None

    def attention_function(self):
        """The registered function the attention module itself would call now."""
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: PLC0415

        return ALL_ATTENTION_FUNCTIONS[self.attention.config._attn_implementation]

    def attention_factors(self) -> tuple[torch.Tensor, ...]:
        return (*self.q.factors(), *self.k.factors(), *self.v.factors(), *self.o.factors())

    def mlp_factors(self) -> tuple[torch.Tensor, ...]:
        return (*self.gate.factors(), *self.up.factors(), *self.down.factors())


@dataclass
class _AttentionKept:
    """What an attention block's backward reads: the raw query and key projections and their norms' scales, the
    attention call's graph (its leaves and its output, which hold the kernel's saved tensors) and the rank-r
    projections of the four adapters."""

    q_raw: torch.Tensor
    k_raw: torch.Tensor
    q_scale: tuple
    k_scale: tuple
    q_leaf: torch.Tensor
    k_leaf: torch.Tensor
    v_leaf: torch.Tensor
    out: torch.Tensor
    projected: tuple[torch.Tensor, ...]

    def nbytes(self) -> int:
        tensors = (self.q_raw, self.k_raw, self.q_leaf, self.k_leaf, self.v_leaf, self.out, *self.projected)
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


@dataclass
class _MlpKept:
    """The gate and up projections and the rank-r projections of the three adapters."""

    gate: torch.Tensor
    up: torch.Tensor
    projected: tuple[torch.Tensor, ...]

    def nbytes(self) -> int:
        tensors = (self.gate, self.up, *self.projected)
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


def _rms_forward(x: torch.Tensor, norm: nn.Module) -> tuple[torch.Tensor, tuple]:
    """``norm(x)`` over the last dim through Liger's kernel, and what its backward takes beside ``x``."""
    from liger_kernel.ops.rms_norm import rms_norm_forward  # noqa: PLC0415 — optional dependency

    y, _, rstd, block_size, num_warps, casting_mode = rms_norm_forward(
        x, norm.weight, norm.variance_epsilon, norm.offset, norm.casting_mode, norm.row_mode
    )
    return y, (rstd, block_size, num_warps, casting_mode)


def _rms_backward_(grad: torch.Tensor, x: torch.Tensor, norm: nn.Module, scale: tuple) -> torch.Tensor:
    """The gradient of ``norm``'s input, written over ``grad``: the norm's weight is frozen, so its gradient, which
    Liger's backward reduces beside this one, is never formed."""
    return rms_norm_backward_(grad, x, norm.weight, scale[0], norm.offset)


def _project(x: torch.Tensor, adapted: _Adapted, down: torch.Tensor, up: torch.Tensor, run: BlockRun):
    """``W x + scaling * B A dropout(x)`` of ``[rows, in]`` rows and the rank-r projection ``A dropout(x)``.

    The base product is rounded to the activations' dtype before the adapter's product is added, as PEFT's forward
    rounds it: an adapter term under half a unit in the last place of the base output is then lost, as it is there.
    Accumulating the base product onto the adapter's instead keeps such terms on average, which is the more exact sum
    and measurably another training run: the loss of the first steps after initialization falls 2% faster
    (measured at 1024, 16384 and 65536 tokens)."""
    p = adapted.p if run.dropout else 0.0
    dropped = seeded_dropout(x, run.seed, adapted.salt, p) if p > 0.0 else x
    projected = torch.mm(dropped, down.t())
    del dropped
    out = torch.mm(x, adapted.weight.t())
    out.addmm_(projected, up.t(), alpha=adapted.scaling)
    return out, projected


def _project_backward(
    grad: torch.Tensor,
    x: torch.Tensor,
    projected: torch.Tensor,
    adapted: _Adapted,
    down: torch.Tensor,
    up: torch.Tensor,
    run: BlockRun,
    grad_x: torch.Tensor | None,
    needs_input: bool = True,
):
    """``(grad of A, grad of B, grad of x)`` of :func:`_project` from the ``[rows, out]`` gradient of its output. The
    input's gradient is added to ``grad_x`` where one is given (the projections that read one tensor share it)."""
    p = adapted.p if run.dropout else 0.0
    # The scale rides the GEMMs (``beta=0`` ignores the first operand, which only gives the shape).
    grad_projected = torch.addmm(projected, grad, up, beta=0, alpha=adapted.scaling)
    grad_up = torch.addmm(up, grad.t(), projected, beta=0, alpha=adapted.scaling)
    dropped = seeded_dropout(x, run.seed, adapted.salt, p) if p > 0.0 else x
    grad_down = torch.mm(grad_projected.t(), dropped)
    del dropped
    if needs_input:
        if grad_x is None:
            grad_x = torch.mm(grad, adapted.weight)
        else:
            grad_x.addmm_(grad, adapted.weight)
        if p > 0.0:
            seeded_dropout_add_(grad_x, torch.mm(grad_projected, down), run.seed, adapted.salt, p)
        else:
            grad_x.addmm_(grad_projected, down)
    return grad_down, grad_up, grad_x


def _attention_pass(state: _LayerState, run: BlockRun, hidden, cos, sin, kwargs: dict, factors: tuple):
    """The attention block's output ``hidden + o(attention(...))`` and the set its backward reads."""
    from liger_kernel.ops.rope import rope_forward  # noqa: PLC0415 — optional dependency

    batch, length, width = hidden.shape
    head_dim = state.head_dim
    x = hidden.reshape(batch * length, width)
    q_down, q_up, k_down, k_up, v_down, v_up, o_down, o_up = factors
    normed, _ = _rms_forward(x, state.norm1)
    q_raw, q_projected = _project(normed, state.q, q_down, q_up, run)
    k_raw, k_projected = _project(normed, state.k, k_down, k_up, run)
    v, v_projected = _project(normed, state.v, v_down, v_up, run)
    del normed
    q, q_scale = _rms_forward(q_raw.view(-1, head_dim), state.q_norm)
    k, k_scale = _rms_forward(k_raw.view(-1, head_dim), state.k_norm)
    q = q.view(batch, length, -1, head_dim).transpose(1, 2)
    k = k.view(batch, length, -1, head_dim).transpose(1, 2)
    v = v.view(batch, length, -1, head_dim).transpose(1, 2)
    q, k = rope_forward(q, k, cos, sin)[:2]
    attention = state.attention
    with torch.enable_grad():
        # Leaves of a graph that holds the attention call alone: its backward is the kernel's own.
        q_leaf, k_leaf, v_leaf = (tensor.detach().requires_grad_(True) for tensor in (q, k, v))
        out = state.attention_function()(
            attention,
            q_leaf,
            k_leaf,
            v_leaf,
            None,
            dropout=0.0,
            scaling=attention.scaling,
            sliding_window=getattr(attention, "sliding_window", None),
            **kwargs,
        )[0]
    attended = out.detach().reshape(batch * length, -1)
    result, o_projected = _project(attended, state.o, o_down, o_up, run)
    result.add_(x)
    kept = _AttentionKept(
        q_raw, k_raw, q_scale, k_scale, q_leaf, k_leaf, v_leaf, out, (q_projected, k_projected, v_projected, o_projected)
    )
    return result.view(batch, length, width), kept


def _attention_backward(
    state: _LayerState, run: BlockRun, hidden, cos, sin, kept: _AttentionKept, grad_out, factors: tuple, needs_input: bool
):
    from liger_kernel.ops.rope import rope_backward  # noqa: PLC0415 — optional dependency

    batch, length, width = hidden.shape
    rows, head_dim = batch * length, state.head_dim
    x = hidden.reshape(rows, width)
    grad = grad_out.reshape(rows, width)
    q_down, q_up, k_down, k_up, v_down, v_up, o_down, o_up = factors
    q_projected, k_projected, v_projected, o_projected = kept.projected

    attended = kept.out.detach().reshape(rows, -1)
    grad_o_down, grad_o_up, grad_attended = _project_backward(
        grad, attended, o_projected, state.o, o_down, o_up, run, None
    )
    del attended
    grad_q, grad_k, grad_v = torch.autograd.grad(
        kept.out, (kept.q_leaf, kept.k_leaf, kept.v_leaf), grad_attended.view(kept.out.shape)
    )
    del grad_attended
    kept.out = kept.q_leaf = kept.k_leaf = kept.v_leaf = None
    grad_q, grad_k = rope_backward(grad_q, grad_k, cos, sin)[:2]
    grad_q = _rms_backward_(
        grad_q.transpose(1, 2).reshape(-1, head_dim), kept.q_raw.view(-1, head_dim), state.q_norm, kept.q_scale
    ).view(rows, -1)
    grad_k = _rms_backward_(
        grad_k.transpose(1, 2).reshape(-1, head_dim), kept.k_raw.view(-1, head_dim), state.k_norm, kept.k_scale
    ).view(rows, -1)
    grad_v = grad_v.transpose(1, 2).reshape(rows, -1)
    kept.q_raw = kept.k_raw = None

    normed, scale = _rms_forward(x, state.norm1)
    grad_q_down, grad_q_up, grad_normed = _project_backward(
        grad_q, normed, q_projected, state.q, q_down, q_up, run, None, needs_input
    )
    del grad_q
    grad_k_down, grad_k_up, grad_normed = _project_backward(
        grad_k, normed, k_projected, state.k, k_down, k_up, run, grad_normed, needs_input
    )
    del grad_k
    grad_v_down, grad_v_up, grad_normed = _project_backward(
        grad_v, normed, v_projected, state.v, v_down, v_up, run, grad_normed, needs_input
    )
    del grad_v, normed
    grad_hidden = None
    if needs_input:
        grad_hidden = _rms_backward_(grad_normed, x, state.norm1, scale)
        grad_hidden.add_(grad)
        grad_hidden = grad_hidden.view(batch, length, width)
    factor_grads = (grad_q_down, grad_q_up, grad_k_down, grad_k_up, grad_v_down, grad_v_up, grad_o_down, grad_o_up)
    return grad_hidden, factor_grads


def _mlp_pass(state: _LayerState, run: BlockRun, hidden, factors: tuple):
    """The MLP block's output ``hidden + down(silu(gate) * up)`` and the set its backward reads."""
    from liger_kernel.ops.swiglu import swiglu_forward  # noqa: PLC0415 — optional dependency

    batch, length, width = hidden.shape
    x = hidden.reshape(batch * length, width)
    gate_down, gate_up, up_down, up_up, down_down, down_up = factors
    normed, _ = _rms_forward(x, state.norm2)
    gate, gate_projected = _project(normed, state.gate, gate_down, gate_up, run)
    up, up_projected = _project(normed, state.up, up_down, up_up, run)
    del normed
    activated = swiglu_forward(gate, up)[2]
    result, down_projected = _project(activated, state.down, down_down, down_up, run)
    del activated
    result.add_(x)
    return result.view(batch, length, width), _MlpKept(gate, up, (gate_projected, up_projected, down_projected))


def _mlp_backward(state: _LayerState, run: BlockRun, hidden, kept: _MlpKept, grad_out, factors: tuple, needs_input: bool):
    from liger_kernel.ops.swiglu import swiglu_backward, swiglu_forward  # noqa: PLC0415 — optional dependency

    batch, length, width = hidden.shape
    rows = batch * length
    x = hidden.reshape(rows, width)
    grad = grad_out.reshape(rows, width)
    gate_down, gate_up, up_down, up_up, down_down, down_up = factors
    gate_projected, up_projected, down_projected = kept.projected
    gate, up = kept.gate, kept.up
    kept.gate = kept.up = None

    activated = swiglu_forward(gate, up)[2]
    grad_down_down, grad_down_up, grad_activated = _project_backward(
        grad, activated, down_projected, state.down, down_down, down_up, run, None
    )
    del activated
    # Written over the gate and up projections themselves.
    grad_gate, grad_up = swiglu_backward(gate, up, grad_activated)
    del grad_activated, gate, up
    normed, scale = _rms_forward(x, state.norm2)
    grad_gate_down, grad_gate_up, grad_normed = _project_backward(
        grad_gate, normed, gate_projected, state.gate, gate_down, gate_up, run, None, needs_input
    )
    del grad_gate
    grad_up_down, grad_up_up, grad_normed = _project_backward(
        grad_up, normed, up_projected, state.up, up_down, up_up, run, grad_normed, needs_input
    )
    del grad_up, normed
    grad_hidden = None
    if needs_input:
        grad_hidden = _rms_backward_(grad_normed, x, state.norm2, scale)
        grad_hidden.add_(grad)
        grad_hidden = grad_hidden.view(batch, length, width)
    return grad_hidden, (grad_gate_down, grad_gate_up, grad_up_down, grad_up_up, grad_down_down, grad_down_up)


class _AttentionBlock(torch.autograd.Function):
    """``forward(hidden, state, run, cos, sin, kwargs, *adapter factors)``."""

    @staticmethod
    def forward(ctx, hidden, state, run, cos, sin, kwargs, *factors):
        out, kept = _attention_pass(state, run, hidden, cos, sin, kwargs, factors)
        if run.keep_attention[state.index]:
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
        kept, ctx.kept = ctx.kept, None
        if kept is None:
            kept = _attention_pass(state, run, hidden, cos, sin, kwargs, factors)[1]
        grad_hidden, factor_grads = _attention_backward(
            state, run, hidden, cos, sin, kept, grad_out, factors, ctx.needs_input_grad[0]
        )
        return (grad_hidden, None, None, None, None, None, *factor_grads)


class _MlpBlock(torch.autograd.Function):
    """``forward(hidden, state, run, *adapter factors)``."""

    @staticmethod
    def forward(ctx, hidden, state, run, *factors):
        out, kept = _mlp_pass(state, run, hidden, factors)
        if run.keep_mlp[state.index]:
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
        kept, ctx.kept = ctx.kept, None
        if kept is None:
            kept = _mlp_pass(state, run, hidden, factors)[1]
        grad_hidden, factor_grads = _mlp_backward(
            state, run, hidden, kept, grad_out, factors, ctx.needs_input_grad[0]
        )
        return (grad_hidden, None, None, *factor_grads)


def _lean_layer_forward(self, hidden_states, *args, **kwargs):
    """The layer through its two blocks while a :class:`BlockRun` is set on it, its own forward otherwise."""
    state = self.__dict__.get(_STATE_ATTR)
    run = state.run if state is not None else None
    position_embeddings = kwargs.get("position_embeddings")
    if (
        run is None
        or args
        or not torch.is_grad_enabled()
        or kwargs.get("attention_mask") is not None
        or kwargs.get("cache") is not None
        or kwargs.get("past_key_values") is not None
        or not isinstance(position_embeddings, tuple)
        or not isinstance(hidden_states, torch.Tensor)
        or hidden_states.dim() != 3
        or hidden_states.dtype != state.dtype
    ):
        return type(self).forward(self, hidden_states, *args, **kwargs)
    passed = {
        name: value
        for name, value in kwargs.items()
        if name not in ("position_embeddings", "attention_mask", "cache", "past_key_values")
    }
    cos, sin = position_embeddings
    if hidden_states.grad_fn is None:
        # A leaf: the frozen embedding's output, which a checkpointing setup may have marked as requiring a gradient
        # only so that a checkpoint's outputs carry one. Nothing reads its gradient, so the block forms none.
        hidden_states = hidden_states.detach()
    hidden_states = _AttentionBlock.apply(hidden_states, state, run, cos, sin, passed, *state.attention_factors())
    return _MlpBlock.apply(hidden_states, state, run, *state.mlp_factors())


def _plain_adapter(module: nn.Module, dtype: torch.dtype, salt: int) -> _Adapted | None:
    """``module`` as an adapted projection when it is a PEFT ``lora.Linear`` with one active plain adapter over a
    frozen bias-free ``nn.Linear``, every tensor in ``dtype``; else ``None``."""
    from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: PLC0415 — optional dependency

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
    down, up = module.lora_A[adapter], module.lora_B[adapter]
    if type(down) is not nn.Linear or type(up) is not nn.Linear or down.bias is not None or up.bias is not None:
        return None
    if not (base.weight.dtype == down.weight.dtype == up.weight.dtype == dtype) or not base.weight.is_cuda:
        return None
    dropout = module.lora_dropout[adapter]
    if isinstance(dropout, nn.Identity):
        p = 0.0
    elif type(dropout) is nn.Dropout and 0.0 <= dropout.p < 1.0:
        p = float(dropout.p)
    else:
        return None
    return _Adapted(base.weight, down, up, float(module.scaling[adapter]), p, salt)


def _liger_norm(norm: nn.Module) -> bool:
    return all(hasattr(norm, name) for name in ("weight", "variance_epsilon", "offset", "casting_mode", "row_mode"))


def _describe_layer(index: int, layer: nn.Module, dtype: torch.dtype) -> _LayerState | None:
    """``layer`` as the blocks read it, or ``None`` when it is not the shape they compute."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: PLC0415

    attention, mlp = getattr(layer, "self_attn", None), getattr(layer, "mlp", None)
    norms = [getattr(layer, "input_layernorm", None), getattr(layer, "post_attention_layernorm", None)]
    if attention is None or mlp is None:
        return None
    norms += [getattr(attention, "q_norm", None), getattr(attention, "k_norm", None)]
    if any(norm is None or not _liger_norm(norm) for norm in norms):
        return None
    if mlp._get_name() != "LigerSwiGLUMLP" or not isinstance(getattr(attention, "head_dim", None), int):
        return None
    config = getattr(attention, "config", None)
    implementation = getattr(config, "_attn_implementation", None)
    if implementation in (None, "eager") or implementation not in ALL_ATTENTION_FUNCTIONS:
        return None
    if getattr(attention, "attention_dropout", 0.0) or not hasattr(attention, "scaling"):
        return None
    projections = {}
    for slot, name in enumerate(_ATTENTION_PROJECTIONS + _MLP_PROJECTIONS):
        owner = attention if name in _ATTENTION_PROJECTIONS else mlp
        adapted = _plain_adapter(getattr(owner, name, None), dtype, salt_of(index * _SALTS_PER_LAYER + slot))
        if adapted is None:
            return None
        projections[name] = adapted
    return _LayerState(index, layer, projections)


def install_lean_blocks(layers: list[nn.Module]) -> list[_LayerState] | None:
    """Bind the two-block forward on every layer of ``layers`` and return their states, or ``None`` (and nothing
    bound) when a layer is not the shape the blocks compute or Liger's ops are not installed. A bound layer runs its
    own forward until a :class:`BlockRun` is set on it (:func:`running_blocks`)."""
    try:
        import liger_kernel.ops.rms_norm  # noqa: F401, PLC0415
        import liger_kernel.ops.rope  # noqa: F401, PLC0415
        import liger_kernel.ops.swiglu  # noqa: F401, PLC0415
    except ImportError:
        return None
    if not layers:
        return None
    first = getattr(getattr(layers[0], "self_attn", None), "q_proj", None)
    weight = getattr(getattr(first, "base_layer", None), "weight", None)
    if weight is None:
        return None
    states = []
    for index, layer in enumerate(layers):
        state = _describe_layer(index, layer, weight.dtype)
        if state is None:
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
