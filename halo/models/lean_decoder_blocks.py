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
- Where memory is left, a layer that keeps both sets also keeps what its adapters read (each projection's dropped
  input), and its backward then rebuilds nothing.
- The input gradient of a projection accumulates in the GEMMs (``addmm_``); the adapters' shares are formed, passed
  through their dropouts' backward and summed in one kernel, for all the projections that read one tensor.
- The SiLU product and the dropped copy the down projection's adapter reads are written by one kernel, and that
  adapter's share of the product's gradient joins the SiLU-mul's backward (:mod:`halo.kernels.seeded_swiglu`): the
  widest tensors of the layer are passed over once less in each direction.

The function is the layer's own: ``h + o(attention(q, k, v))`` then ``h + down(silu(gate) * up)``, each projection
``W x + scaling * B A dropout(x)``. The forward's values are the eager layer's bit for bit with the dropouts off (each
sum is rounded where PEFT rounds it); the dropout masks differ by their generator, and the backward by rounding
order. A layer is taken only when it is exactly this shape (:func:`install_lean_blocks`); any call a block does not
cover runs the layer's own forward."""

from __future__ import annotations

import contextlib
import logging
from dataclasses import dataclass
from types import MethodType

import torch
import torch.nn as nn

from halo.env import (
    lean_step_batched_lora_enabled,
    lean_step_fused_lora_swiglu_enabled,
    lean_step_fused_norm_rope_enabled,
    lean_step_fused_residual_enabled,
    lean_step_fused_swiglu_enabled,
    lean_step_low_rank_add_enabled,
)
from halo.kernels.qk_norm_rope import can_fuse_qk_norm_rope, qk_norm_rope, qk_norm_rope_backward_
from halo.kernels.rms_norm_backward import rms_norm_backward_
from halo.kernels.seeded_dropout import (
    can_add_lora_residual,
    can_add_low_rank_dropouts,
    lora_residual_add_,
    low_rank_dropouts_add_,
    salt_of,
    seeded_dropout,
    seeded_dropout_add_,
    seeded_dropouts,
    seeded_dropouts_add_,
)
from halo.kernels.seeded_swiglu import (
    can_add_low_rank_dropout_into_swiglu_backward,
    can_fuse_lora_swiglu,
    can_fuse_swiglu,
    lora_swiglu_dropout_,
    low_rank_dropout_add_swiglu_backward_,
    swiglu_dropout,
)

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
        self.low_rank_add = lean_step_low_rank_add_enabled()
        self.fused_swiglu = lean_step_fused_swiglu_enabled()
        self.fused_norm_rope = lean_step_fused_norm_rope_enabled()
        self.fused_lora_swiglu = lean_step_fused_lora_swiglu_enabled()
        self.fused_residual = lean_step_fused_residual_enabled()
        self.batched = lean_step_batched_lora_enabled()
        self.keep_attention = [False] * layers
        self.keep_mlp = [False] * layers
        self.keep_inputs = [False] * layers
        self.attention_bytes = 0
        self.mlp_bytes = 0
        # Of the adapter inputs each block builds (:class:`_AdapterInputs`), beside the sets above.
        self.attention_inputs_bytes = 0
        self.mlp_inputs_bytes = 0
        # Whether a block that recomputes its set hands its backward the adapter inputs that recompute built. Off for
        # a pass whose peak a plan is sized from: holding them through one block's backward moves the allocator's
        # reserved bytes more than its peak (27.0 against 23.2 GiB at 32768 tokens), which a budget scaled by that
        # ratio reads as fragmentation.
        self.recompute_inputs = True

    def keep(self, attention_layers: int, mlp_layers: int, input_layers: int = 0) -> None:
        """The last ``attention_layers`` layers keep their attention set and the last ``mlp_layers`` their MLP set:
        the last, as the backward frees their sets before the first recompute needs room. The last ``input_layers``
        of them keep with each set the adapter inputs its backward would otherwise rebuild."""
        count = len(self.keep_attention)
        self.keep_attention = [index >= count - attention_layers for index in range(count)]
        self.keep_mlp = [index >= count - mlp_layers for index in range(count)]
        self.keep_inputs = [index >= count - input_layers for index in range(count)]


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
        self.norm_rope_fusable = _llama_head_norms(self.q_norm, self.k_norm, self.head_dim, self.dtype)
        self.run: BlockRun | None = None

    def attention_function(self):
        """The registered function the attention module itself would call now."""
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS  # noqa: PLC0415

        return ALL_ATTENTION_FUNCTIONS[self.attention.config._attn_implementation]

    def attention_factors(self) -> tuple[torch.Tensor, ...]:
        return (*self.q.factors(), *self.k.factors(), *self.v.factors(), *self.o.factors())

    def mlp_factors(self) -> tuple[torch.Tensor, ...]:
        return (*self.gate.factors(), *self.up.factors(), *self.down.factors())


def _llama_head_norms(q_norm: nn.Module, k_norm: nn.Module, head_dim: int, dtype: torch.dtype) -> bool:
    """Whether the query and key norms are what :mod:`halo.kernels.qk_norm_rope` computes: Liger norms in the llama
    casting mode over one head, one offset, weights of the activations' dtype."""
    try:
        from liger_kernel.ops.rms_norm import _str_to_casting_mode  # noqa: PLC0415 — optional dependency
    except ImportError:
        return False
    llama = _str_to_casting_mode.get("llama")
    for norm in (q_norm, k_norm):
        mode = norm.casting_mode
        mode = _str_to_casting_mode.get(mode, mode) if isinstance(mode, str) else getattr(mode, "value", mode)
        weight = norm.weight
        if mode != llama or weight is None or weight.shape != (head_dim,) or weight.dtype != dtype:
            return False
        if not weight.is_contiguous() or not isinstance(norm.offset, (int, float)):
            return False
    return float(q_norm.offset) == float(k_norm.offset)


def _fused_norm_rope(state: _LayerState, run: BlockRun, q_raw, k_raw, cos, sin, batch: int, length: int) -> bool:
    """Whether this pass's query/key norms and rotary embedding take the fused kernels."""
    return (
        run.fused_norm_rope
        and state.norm_rope_fusable
        and can_fuse_qk_norm_rope(q_raw, k_raw, cos, state.head_dim)
        and cos.dtype == q_raw.dtype
        and sin.shape == cos.shape
        and sin.stride() == cos.stride()
        and sin.dtype == cos.dtype
        and cos.shape[0] in (1, batch)
        and cos.shape[1] == length
    )


@dataclass
class _AdapterInputs:
    """What a block's adapters read, as they read it (each projection's ``dropout`` of its input, the input itself
    where the dropout is off), and the scale of the norm ahead of the block's first projections. A backward handed
    these rebuilds nothing: without them it reruns that norm, the SiLU product and every dropout."""

    dropped: tuple[torch.Tensor, ...]
    scale: tuple


def _storage_bytes(tensors: tuple[torch.Tensor, ...], shared: tuple[torch.Tensor, ...] = ()) -> int:
    """The bytes ``tensors`` hold, each storage counted once and none that a tensor of ``shared`` holds too."""
    held = {tensor.untyped_storage()._cdata for tensor in shared}
    sizes = {
        tensor.untyped_storage()._cdata: tensor.untyped_storage().nbytes()
        for tensor in tensors
        if tensor.untyped_storage()._cdata not in held
    }
    return sum(sizes.values())


def _stacked(tensors: tuple[torch.Tensor, ...]) -> torch.Tensor | None:
    """One ``[n, ...]`` view of ``tensors`` where they are the consecutive slices of one buffer (the outputs of a
    multi-output kernel or a batched GEMM, restacked adapter factors), else ``None``."""
    first = tensors[0]
    storage, start, step = first.untyped_storage()._cdata, first.storage_offset(), first.numel()
    for index, tensor in enumerate(tensors):
        if (
            tensor.shape != first.shape
            or not tensor.is_contiguous()
            or tensor.untyped_storage()._cdata != storage
            or tensor.storage_offset() != start + index * step
        ):
            return None
    return first.as_strided((len(tensors), *first.shape), (step, *first.stride()))


def _restack(params: list[nn.Parameter]) -> None:
    """Move same-shaped parameters into the consecutive slices of one buffer, which each then holds in place of its
    own storage, so that a batched GEMM takes them as one operand without a copy."""
    if len({(param.shape, param.dtype, param.device) for param in params}) != 1:
        return
    buffer = torch.stack([param.data for param in params])
    for index, param in enumerate(params):
        param.data = buffer[index]


@dataclass
class _AttentionKept:
    """What an attention block's backward reads: the raw query and key projections and their norms' scales, the
    attention call's graph (its leaves and its output, which hold the kernel's saved tensors) and the rank-r
    projections of the four adapters; with ``inputs``, also what the four adapters read."""

    q_raw: torch.Tensor
    k_raw: torch.Tensor
    q_scale: tuple
    k_scale: tuple
    q_leaf: torch.Tensor
    k_leaf: torch.Tensor
    v_leaf: torch.Tensor
    out: torch.Tensor
    projected: tuple[torch.Tensor, ...]
    inputs: _AdapterInputs | None = None
    inputs_bytes: int = 0

    def nbytes(self) -> int:
        tensors = (self.q_raw, self.k_raw, self.q_leaf, self.k_leaf, self.v_leaf, self.out, *self.projected)
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)


@dataclass
class _MlpKept:
    """The gate and up projections and the rank-r projections of the three adapters; with ``inputs``, also what the
    three adapters read."""

    gate: torch.Tensor
    up: torch.Tensor
    projected: tuple[torch.Tensor, ...]
    inputs: _AdapterInputs | None = None
    inputs_bytes: int = 0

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


def _rms_backward_(
    grad: torch.Tensor, x: torch.Tensor, norm: nn.Module, scale: tuple, skip: torch.Tensor | None = None
) -> torch.Tensor:
    """The gradient of ``norm``'s input, written over ``grad``, plus ``skip`` (the gradient arriving around the
    norm's branch): the norm's weight is frozen, so its gradient, which Liger's backward reduces beside this one, is
    never formed."""
    return rms_norm_backward_(grad, x, norm.weight, scale[0], norm.offset, skip)


def _project(x: torch.Tensor, projected: torch.Tensor, adapted: _Adapted, up: torch.Tensor) -> torch.Tensor:
    """``W x + scaling * B projected`` of ``[rows, in]`` rows, ``projected`` the adapter's rank-r projection
    ``A dropout(x)`` (:func:`_projections`).

    The base product is rounded to the activations' dtype before the adapter's product is added, as PEFT's forward
    rounds it: an adapter term under half a unit in the last place of the base output is then lost, as it is there.
    Accumulating the base product onto the adapter's instead keeps such terms on average, which is the more exact sum
    and measurably another training run: the loss of the first steps after initialization falls 2% faster
    (measured at 1024, 16384 and 65536 tokens)."""
    return torch.mm(x, adapted.weight.t()).addmm_(projected, up.t(), alpha=adapted.scaling)


def _projections(dropped: tuple[torch.Tensor, ...], downs: tuple[torch.Tensor, ...], run: BlockRun) -> tuple:
    """Each adapter's rank-r projection ``A dropped``: one batched GEMM where the dropped inputs are the slices of one
    buffer and the factors of another (:func:`_stacked`), which a pass of a few thousand rows spends on launches."""
    if run.batched and len(dropped) > 1:
        rows, factors = _stacked(dropped), _stacked(downs)
        if rows is not None and factors is not None:
            return torch.bmm(rows, factors.transpose(1, 2)).unbind(0)
    return tuple(torch.mm(rows, down.t()) for rows, down in zip(dropped, downs, strict=True))


def _project_onto(residual, x, dropped, adapted: _Adapted, down, up, run: BlockRun):
    """``residual + _project(x, A dropped, ...)`` and the rank-r projection ``A dropped``: the adapter's term and the
    residual join the base product in one kernel where it takes them (the same bits)."""
    projected = torch.mm(dropped, down.t())
    out = torch.mm(x, adapted.weight.t())
    if run.fused_residual and can_add_lora_residual(out, projected, up, residual):
        lora_residual_add_(out, projected, up, adapted.scaling, residual)
    else:
        out.addmm_(projected, up.t(), alpha=adapted.scaling).add_(residual)
    return out, projected


def _dropped(x: torch.Tensor, adapteds: tuple[_Adapted, ...], run: BlockRun) -> tuple[torch.Tensor, ...]:
    """``dropout(x)`` as each of the projections ``adapteds`` reads it, ``x`` itself where a dropout is off: one kernel
    for all of them where they drop at one rate, each under its own mask."""
    rates = [adapted.p if run.dropout else 0.0 for adapted in adapteds]
    if not any(rates):
        return (x,) * len(adapteds)
    if len(set(rates)) == 1:
        return seeded_dropouts(x, run.seed, tuple(adapted.salt for adapted in adapteds), rates[0])
    return tuple(
        seeded_dropout(x, run.seed, adapted.salt, rate) if rate > 0.0 else x
        for adapted, rate in zip(adapteds, rates, strict=True)
    )


def _factor_grads(grad: torch.Tensor, dropped: torch.Tensor, projected: torch.Tensor, adapted: _Adapted, up):
    """``(grad of the rank-r projection, grad of A, grad of B)`` of :func:`_project` from the ``[rows, out]`` gradient
    of its output. The scale rides the GEMMs (``beta=0`` ignores the first operand, which only gives the shape)."""
    grad_projected = torch.addmm(projected, grad, up, beta=0, alpha=adapted.scaling)
    grad_up = torch.addmm(up, grad.t(), projected, beta=0, alpha=adapted.scaling)
    grad_down = torch.mm(grad_projected.t(), dropped)
    return grad_projected, grad_down, grad_up


# The most rows at which the rank-r projections' gradients of two wide outputs take one batched GEMM (measured on an
# H100: 28% faster at 1024 rows, slower than two past 8192).
_BATCHED_PROJECTION_GRAD_ROWS = 8192


def _factor_grads_of(
    grads: tuple[torch.Tensor, ...],
    dropped: tuple[torch.Tensor, ...],
    projected: tuple[torch.Tensor, ...],
    adapteds: tuple[_Adapted, ...],
    ups: tuple[torch.Tensor, ...],
    run: BlockRun,
) -> tuple[tuple, tuple, tuple]:
    """:func:`_factor_grads` for the adapters reading one tensor, as ``(grads of the rank-r projections, grads of
    the A factors, grads of the B factors)``: batched GEMMs wherever the operands of a kind are the slices of one
    buffer (:func:`_stacked`), the same products one launch each otherwise."""
    count, scaling = len(grads), adapteds[0].scaling
    wide = factors = kept = None
    if run.batched and count > 1 and all(adapted.scaling == scaling for adapted in adapteds):
        wide, factors, kept = _stacked(grads), _stacked(ups), _stacked(projected)
    if wide is not None and factors is not None and kept is not None:
        grads_up = torch.baddbmm(factors, wide.transpose(1, 2), kept, beta=0, alpha=scaling).unbind(0)
    else:
        wide = None
        grads_up = tuple(
            torch.addmm(up, grad.t(), rows, beta=0, alpha=adapted.scaling)
            for up, grad, rows, adapted in zip(ups, grads, projected, adapteds, strict=True)
        )
    if wide is not None and wide.shape[1] <= _BATCHED_PROJECTION_GRAD_ROWS:
        buffer = torch.baddbmm(kept, wide, factors, beta=0, alpha=scaling)
    else:
        buffer = projected[0].new_empty((count, *projected[0].shape))
        for index, (grad, up, adapted) in enumerate(zip(grads, ups, adapteds, strict=True)):
            buffer[index].addmm_(grad, up, beta=0, alpha=adapted.scaling)
    grads_projected = buffer.unbind(0)
    rows = _stacked(dropped) if run.batched and count > 1 else None
    if rows is not None:
        grads_down = torch.bmm(buffer.transpose(1, 2), rows).unbind(0)
    else:
        grads_down = tuple(torch.mm(grad.t(), rows) for grad, rows in zip(grads_projected, dropped, strict=True))
    return grads_projected, grads_down, grads_up


def _input_grad(
    grads: tuple[torch.Tensor, ...],
    grads_projected: tuple[torch.Tensor, ...],
    adapteds: tuple[_Adapted, ...],
    downs: tuple[torch.Tensor, ...],
    run: BlockRun,
) -> torch.Tensor:
    """The gradient of the tensor the projections ``adapteds`` read, from the gradients of their outputs and of their
    rank-r projections: the base terms accumulate in the GEMMs, the adapters' pass their dropouts' backward and join
    the sum in one kernel where they drop at one rate."""
    grad_x = torch.mm(grads[0], adapteds[0].weight)
    for grad, adapted in zip(grads[1:], adapteds[1:], strict=True):
        grad_x.addmm_(grad, adapted.weight)
    rates = [adapted.p if run.dropout else 0.0 for adapted in adapteds]
    if any(rates) and len(set(rates)) == 1:
        salts = tuple(adapted.salt for adapted in adapteds)
        if run.low_rank_add and can_add_low_rank_dropouts(grad_x, grads_projected, downs):
            # The rank-r products formed inside the kernel that masks and adds them: never written, never reread.
            low_rank_dropouts_add_(grad_x, grads_projected, downs, run.seed, salts, rates[0])
            return grad_x
        terms = tuple(torch.mm(grad_projected, down) for grad_projected, down in zip(grads_projected, downs, strict=True))
        seeded_dropouts_add_(grad_x, terms, run.seed, salts, rates[0])
        return grad_x
    for grad_projected, down, adapted, rate in zip(grads_projected, downs, adapteds, rates, strict=True):
        if rate > 0.0:
            seeded_dropout_add_(grad_x, torch.mm(grad_projected, down), run.seed, adapted.salt, rate)
        else:
            grad_x.addmm_(grad_projected, down)
    return grad_x


def _activated(state: _LayerState, run: BlockRun, gate, up, with_product: bool):
    """``(silu(gate) * up, what the down projection's adapter reads of it)``, the product ``None`` where
    ``with_product`` is off and the adapter's dropout on (its dropped copy is then all a caller needs): one kernel
    for both where the dropout is on."""
    from liger_kernel.ops.swiglu import swiglu_forward  # noqa: PLC0415 — optional dependency

    rate = state.down.p if run.dropout else 0.0
    if rate > 0.0 and run.fused_swiglu and can_fuse_swiglu(gate, up):
        return swiglu_dropout(gate, up, run.seed, state.down.salt, rate, with_product)
    activated = swiglu_forward(gate, up)[2]
    return activated, _dropped(activated, (state.down,), run)[0]


def _attention_pass(
    state: _LayerState,
    run: BlockRun,
    hidden,
    cos,
    sin,
    kwargs: dict,
    factors: tuple,
    with_inputs: bool,
    with_output: bool = True,
):
    """The attention block's output ``hidden + o(attention(...))`` and the set its backward reads, with what its
    adapters read where ``with_inputs``. Without ``with_output`` (a backward rebuilding its set) the output is
    ``None`` and the output projection's base product, which no backward reads, is not formed."""
    from liger_kernel.ops.rope import rope_forward  # noqa: PLC0415 — optional dependency

    batch, length, width = hidden.shape
    head_dim = state.head_dim
    x = hidden.reshape(batch * length, width)
    q_down, q_up, k_down, k_up, v_down, v_up, o_down, o_up = factors
    normed, scale = _rms_forward(x, state.norm1)
    qkv_dropped = _dropped(normed, (state.q, state.k, state.v), run)
    q_projected, k_projected, v_projected = _projections(qkv_dropped, (q_down, k_down, v_down), run)
    q_raw = _project(normed, q_projected, state.q, q_up)
    k_raw = _project(normed, k_projected, state.k, k_up)
    v = _project(normed, v_projected, state.v, v_up)
    inputs_bytes = _storage_bytes(qkv_dropped)
    if not with_inputs:
        qkv_dropped = None
    del normed
    if _fused_norm_rope(state, run, q_raw, k_raw, cos, sin, batch, length):
        q, k, q_rstd, k_rstd = qk_norm_rope(
            q_raw,
            k_raw,
            state.q_norm.weight,
            state.k_norm.weight,
            state.q_norm.variance_epsilon,
            state.k_norm.variance_epsilon,
            state.q_norm.offset,
            cos,
            sin,
            batch,
            head_dim,
            bool(state.q_norm.row_mode),
            bool(state.k_norm.row_mode),
        )
        # What the backward reads of each norm: its rstd, as Liger's forward returns it first.
        q_scale, k_scale = (q_rstd,), (k_rstd,)
        q = q.view(batch, length, -1, head_dim).transpose(1, 2)
        k = k.view(batch, length, -1, head_dim).transpose(1, 2)
        v = v.view(batch, length, -1, head_dim).transpose(1, 2)
    else:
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
    o_dropped = _dropped(attended, (state.o,), run)[0]
    if with_output:
        result, o_projected = _project_onto(x, attended, o_dropped, state.o, o_down, o_up, run)
        result = result.view(batch, length, width)
    else:
        result, o_projected = None, torch.mm(o_dropped, o_down.t())
    inputs_bytes += _storage_bytes((o_dropped,), shared=(out,))
    kept = _AttentionKept(
        q_raw,
        k_raw,
        q_scale,
        k_scale,
        q_leaf,
        k_leaf,
        v_leaf,
        out,
        (q_projected, k_projected, v_projected, o_projected),
        _AdapterInputs((*qkv_dropped, o_dropped), scale) if with_inputs else None,
        inputs_bytes,
    )
    return result, kept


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

    inputs, kept.inputs = kept.inputs, None
    attended = kept.out.detach().reshape(rows, -1)
    o_dropped = inputs.dropped[3] if inputs is not None else _dropped(attended, (state.o,), run)[0]
    grad_o_projected, grad_o_down, grad_o_up = _factor_grads(grad, o_dropped, o_projected, state.o, o_up)
    del attended, o_dropped
    grad_attended = _input_grad((grad,), (grad_o_projected,), (state.o,), (o_down,), run)
    del grad_o_projected
    grad_q, grad_k, grad_v = torch.autograd.grad(
        kept.out, (kept.q_leaf, kept.k_leaf, kept.v_leaf), grad_attended.view(kept.out.shape)
    )
    del grad_attended
    kept.out = kept.q_leaf = kept.k_leaf = kept.v_leaf = None
    if _fused_norm_rope(state, run, kept.q_raw, kept.k_raw, cos, sin, batch, length):
        # Token-major, as the attention kernel wrote them; a copy only where it did not.
        grad_q = grad_q.transpose(1, 2).reshape(rows, -1).contiguous()
        grad_k = grad_k.transpose(1, 2).reshape(rows, -1).contiguous()
        grad_q, grad_k = qk_norm_rope_backward_(
            grad_q,
            grad_k,
            kept.q_raw,
            kept.k_raw,
            state.q_norm.weight,
            state.k_norm.weight,
            kept.q_scale[0],
            kept.k_scale[0],
            state.q_norm.offset,
            cos,
            sin,
            batch,
            head_dim,
        )
    else:
        grad_q, grad_k = rope_backward(grad_q, grad_k, cos, sin)[:2]
        grad_q = _rms_backward_(
            grad_q.transpose(1, 2).reshape(-1, head_dim), kept.q_raw.view(-1, head_dim), state.q_norm, kept.q_scale
        ).view(rows, -1)
        grad_k = _rms_backward_(
            grad_k.transpose(1, 2).reshape(-1, head_dim), kept.k_raw.view(-1, head_dim), state.k_norm, kept.k_scale
        ).view(rows, -1)
    grad_v = grad_v.transpose(1, 2).reshape(rows, -1)
    kept.q_raw = kept.k_raw = None

    readers = (state.q, state.k, state.v)
    if inputs is not None:
        (q_dropped, k_dropped, v_dropped), scale = inputs.dropped[:3], inputs.scale
        inputs = None
    else:
        normed, scale = _rms_forward(x, state.norm1)
        q_dropped, k_dropped, v_dropped = _dropped(normed, readers, run)
        del normed
    grads = (grad_q, grad_k, grad_v)
    grads_projected, (grad_q_down, grad_k_down, grad_v_down), (grad_q_up, grad_k_up, grad_v_up) = _factor_grads_of(
        grads, (q_dropped, k_dropped, v_dropped), (q_projected, k_projected, v_projected), readers, (q_up, k_up, v_up), run
    )
    del q_dropped, k_dropped, v_dropped
    grad_hidden = None
    if needs_input:
        grad_normed = _input_grad(grads, grads_projected, readers, (q_down, k_down, v_down), run)
        del grads, grad_q, grad_k, grad_v
        grad_hidden = _rms_backward_(grad_normed, x, state.norm1, scale, grad).view(batch, length, width)
    factor_grads = (grad_q_down, grad_q_up, grad_k_down, grad_k_up, grad_v_down, grad_v_up, grad_o_down, grad_o_up)
    return grad_hidden, factor_grads


def _mlp_pass(state: _LayerState, run: BlockRun, hidden, factors: tuple, with_inputs: bool, with_output: bool = True):
    """The MLP block's output ``hidden + down(silu(gate) * up)`` and the set its backward reads, with what its
    adapters read where ``with_inputs``. Without ``with_output`` (a backward rebuilding its set) the output is
    ``None`` and the down projection's base product, a third of the block's forward GEMM work that no backward
    reads, is not formed."""
    batch, length, width = hidden.shape
    x = hidden.reshape(batch * length, width)
    gate_down, gate_up, up_down, up_up, down_down, down_up = factors
    normed, scale = _rms_forward(x, state.norm2)
    gate_up_dropped = _dropped(normed, (state.gate, state.up), run)
    rate = state.down.p if run.dropout else 0.0
    # The base products and rank-r projections as _project forms them; the adapters' terms are added below. The two
    # products are the halves of one buffer, so that their gradients, written over them, batch too.
    gate_projected, up_projected = _projections(gate_up_dropped, (gate_down, up_down), run)
    gate_weight, up_weight = state.gate.weight, state.up.weight
    if run.batched and gate_weight.shape == up_weight.shape:
        gate, up = normed.new_empty((2, normed.shape[0], gate_weight.shape[0])).unbind(0)
        torch.mm(normed, gate_weight.t(), out=gate)
        torch.mm(normed, up_weight.t(), out=up)
    else:
        gate, up = torch.mm(normed, gate_weight.t()), torch.mm(normed, up_weight.t())
    inputs_bytes = _storage_bytes(gate_up_dropped)
    if not with_inputs:
        gate_up_dropped = None
    del normed
    if (
        rate > 0.0
        and run.fused_swiglu
        and run.fused_lora_swiglu
        and can_fuse_lora_swiglu(gate, up, (gate_projected, up_projected), (gate_up, up_up))
    ):
        # The two adapters' terms join the products inside the SiLU-mul kernel, which writes the sums back.
        activated, down_dropped = lora_swiglu_dropout_(
            gate,
            up,
            (gate_projected, up_projected),
            (gate_up, up_up),
            (state.gate.scaling, state.up.scaling),
            run.seed,
            state.down.salt,
            rate,
            with_output,
        )
    else:
        gate.addmm_(gate_projected, gate_up.t(), alpha=state.gate.scaling)
        up.addmm_(up_projected, up_up.t(), alpha=state.up.scaling)
        activated, down_dropped = _activated(state, run, gate, up, with_output)
    if with_output:
        result, down_projected = _project_onto(x, activated, down_dropped, state.down, down_down, down_up, run)
        result = result.view(batch, length, width)
    else:
        result, down_projected = None, torch.mm(down_dropped, down_down.t())
    del activated
    inputs_bytes += _storage_bytes((down_dropped,))
    kept = _MlpKept(
        gate,
        up,
        (gate_projected, up_projected, down_projected),
        _AdapterInputs((*gate_up_dropped, down_dropped), scale) if with_inputs else None,
        inputs_bytes,
    )
    return result, kept


def _mlp_backward(state: _LayerState, run: BlockRun, hidden, kept: _MlpKept, grad_out, factors: tuple, needs_input: bool):
    from liger_kernel.ops.swiglu import swiglu_backward  # noqa: PLC0415 — optional dependency

    batch, length, width = hidden.shape
    rows = batch * length
    x = hidden.reshape(rows, width)
    grad = grad_out.reshape(rows, width)
    gate_down, gate_up, up_down, up_up, down_down, down_up = factors
    gate_projected, up_projected, down_projected = kept.projected
    gate, up = kept.gate, kept.up
    kept.gate = kept.up = None

    inputs, kept.inputs = kept.inputs, None
    if inputs is not None:
        down_dropped = inputs.dropped[2]
    else:
        down_dropped = _activated(state, run, gate, up, False)[1]
    grad_down_projected, grad_down_down, grad_down_up = _factor_grads(
        grad, down_dropped, down_projected, state.down, down_up
    )
    del down_dropped
    # Both gradients are written over the gate and up projections themselves.
    rate = state.down.p if run.dropout else 0.0
    if (
        rate > 0.0
        and run.fused_swiglu
        and run.low_rank_add
        # The product's gradient has the gate's shape, dtype and layout.
        and can_add_low_rank_dropout_into_swiglu_backward(gate, grad_down_projected, down_down, gate, up)
    ):
        # The adapter's share joins the base product inside the kernel that runs the SiLU-mul's backward.
        grad_activated = torch.mm(grad, state.down.weight)
        grad_gate, grad_up = low_rank_dropout_add_swiglu_backward_(
            grad_activated, grad_down_projected, down_down, gate, up, run.seed, state.down.salt, rate
        )
    else:
        grad_activated = _input_grad((grad,), (grad_down_projected,), (state.down,), (down_down,), run)
        grad_gate, grad_up = swiglu_backward(gate, up, grad_activated)
    del grad_activated, grad_down_projected, gate, up
    readers = (state.gate, state.up)
    if inputs is not None:
        (gate_dropped, up_dropped), scale = inputs.dropped[:2], inputs.scale
        inputs = None
    else:
        normed, scale = _rms_forward(x, state.norm2)
        gate_dropped, up_dropped = _dropped(normed, readers, run)
        del normed
    grads = (grad_gate, grad_up)
    grads_projected, (grad_gate_down, grad_up_down), (grad_gate_up, grad_up_up) = _factor_grads_of(
        grads, (gate_dropped, up_dropped), (gate_projected, up_projected), readers, (gate_up, up_up), run
    )
    del gate_dropped, up_dropped
    grad_hidden = None
    if needs_input:
        grad_normed = _input_grad(grads, grads_projected, readers, (gate_down, up_down), run)
        del grads, grad_gate, grad_up
        grad_hidden = _rms_backward_(grad_normed, x, state.norm2, scale, grad).view(batch, length, width)
    return grad_hidden, (grad_gate_down, grad_gate_up, grad_up_down, grad_up_up, grad_down_down, grad_down_up)


class _AttentionBlock(torch.autograd.Function):
    """``forward(hidden, state, run, cos, sin, kwargs, *adapter factors)``."""

    @staticmethod
    def forward(ctx, hidden, state, run, cos, sin, kwargs, *factors):
        keep = run.keep_attention[state.index]
        out, kept = _attention_pass(
            state, run, hidden, cos, sin, kwargs, factors, keep and run.keep_inputs[state.index]
        )
        if keep:
            ctx.kept = kept
        else:
            run.attention_bytes, run.attention_inputs_bytes = kept.nbytes(), kept.inputs_bytes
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
            # With the adapters' inputs, which the pass builds anyway and the backward below then does not rebuild.
            kept = _attention_pass(state, run, hidden, cos, sin, kwargs, factors, run.recompute_inputs, False)[1]
        grad_hidden, factor_grads = _attention_backward(
            state, run, hidden, cos, sin, kept, grad_out, factors, ctx.needs_input_grad[0]
        )
        return (grad_hidden, None, None, None, None, None, *factor_grads)


class _MlpBlock(torch.autograd.Function):
    """``forward(hidden, state, run, *adapter factors)``."""

    @staticmethod
    def forward(ctx, hidden, state, run, *factors):
        keep = run.keep_mlp[state.index]
        out, kept = _mlp_pass(state, run, hidden, factors, keep and run.keep_inputs[state.index])
        if keep:
            ctx.kept = kept
        else:
            run.mlp_bytes, run.mlp_inputs_bytes = kept.nbytes(), kept.inputs_bytes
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
            kept = _mlp_pass(state, run, hidden, factors, run.recompute_inputs, False)[1]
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
        if lean_step_batched_lora_enabled():
            # The factors a batched GEMM takes together: the down factors of the projections reading one tensor, and
            # the up factors of the two wide MLP projections.
            _restack([adapted.down.weight for adapted in (state.q, state.k, state.v)])
            _restack([adapted.down.weight for adapted in (state.gate, state.up)])
            _restack([adapted.up.weight for adapted in (state.gate, state.up)])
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
