"""The tail of a grouped MoE expert call over a frozen down projection, as one autograd node: the softcapped SwiGLU
of the fused ``[gate | up]`` projection, the grouped down projection and the weighted combine back to token order.

The three run the kernels the separate nodes run (:mod:`halo.kernels.fused_glu`, ``F.grouped_mm``,
:mod:`halo.kernels.moe_permute`), so the forward is theirs bit for bit. What differs is what the call holds for its
backward: the ``[gate | up]`` projection alone. The separate nodes also keep the expert outputs, a hidden-state row per
routed token, for the routing weights' gradient ``<grad_out[token], expert_out[j]>``; here that gradient is taken one
projection earlier, as ``<grad_out[token] @ down[e].T, activated[j]>`` with the activation rebuilt in the kernel that
takes the SwiGLU's own gradient, so the transposed projection the backward runs anyway serves both. The routed
gradient is weighted after that projection, in fp32, where the separate nodes round the weighted rows first.

A checkpointed call's recompute hands the forward's combined output back (:mod:`halo.models.recompute_stash`) and
then runs none of the three."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.kernels.fused_glu import _SOFTCAPPED_SILU, GluCombine, _glu_forward, fused_glu_enabled
from halo.kernels.moe_permute import gather_reduce_rows
from halo.models.recompute_stash import recording_stash, replaying_stash

_BLOCK = 128
_ROWS = 8


# ``n_rows`` (the routed rows) is not specialized, as in ``fused_glu``.
@triton.jit(do_not_specialize=["n_rows"])
def _tail_bwd_kernel(
    gate_up_ptr,
    grad_ptr,
    weight_ptr,
    d_gate_up_ptr,
    d_weight_ptr,
    n_rows,
    alpha,
    limit,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    """Per routed row ``j`` with ``g = grad_ptr[j]`` (the gradient of its unweighted activation): the gradient of
    ``[gate | up]`` from ``weight[j] * g``, and ``d_weight[j] = <g, activated[j]>`` over the activation as the
    forward rounded it."""
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    row_mask = rows < n_rows
    weight = tl.load(weight_ptr + rows, mask=row_mask, other=0.0).to(tl.float32)
    dot = tl.zeros((ROWS,), dtype=tl.float32)
    for start in range(0, WIDTH, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = row_mask[:, None] & (cols < WIDTH)[None, :]
        gate_offs = rows[:, None] * (2 * WIDTH) + cols[None, :]
        gate = tl.load(gate_up_ptr + gate_offs, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(gate_up_ptr + gate_offs + WIDTH, mask=mask, other=0.0).to(tl.float32)
        grad = tl.load(grad_ptr + rows[:, None] * WIDTH + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        tanh_gate = tanh(gate / alpha)
        tanh_up = tanh(up / limit)
        sigmoid = tl.sigmoid(gate)
        capped_gate = tanh_gate * alpha
        capped_up = tanh_up * limit
        gated = capped_gate * sigmoid
        activated = (gated * capped_up).to(gate_up_ptr.dtype.element_ty).to(tl.float32)
        dot += tl.sum(grad * activated, axis=1)
        d_out = grad * weight[:, None]
        gate_grad = (1.0 - tanh_gate * tanh_gate) * sigmoid + gated * (1.0 - sigmoid)
        tl.store(d_gate_up_ptr + gate_offs, d_out * capped_up * gate_grad, mask=mask)
        tl.store(d_gate_up_ptr + gate_offs + WIDTH, d_out * gated * (1.0 - tanh_up * tanh_up), mask=mask)
    tl.store(d_weight_ptr + rows, dot, mask=row_mask)


def can_fuse_frozen_glu_tail(gate_up: torch.Tensor, down: object, combine: object) -> bool:
    """Whether :func:`frozen_glu_tail` takes a ``[rows, 2 * M]`` projection over a frozen ``[experts, M, hidden]``
    down projection of its dtype."""
    return (
        isinstance(combine, GluCombine)
        and combine.activation == _SOFTCAPPED_SILU
        and fused_glu_enabled()
        and isinstance(down, torch.Tensor)
        and not down.requires_grad
        and gate_up.is_cuda
        and gate_up.dim() == 2
        and down.dim() == 3
        and gate_up.dtype == down.dtype
        and gate_up.dtype in (torch.bfloat16, torch.float16)
        and gate_up.shape[1] == 2 * down.shape[1]
        and gate_up.is_contiguous()
    )


class _FrozenGluTail(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up, down, offs, weights, sorted_token_idx, inv_map, combine, stashed):
        offs = offs.to(torch.int32)
        weights = weights.contiguous()
        if stashed is None:
            width = gate_up.shape[1] // 2
            activated = _glu_forward(gate_up[:, :width], gate_up[:, width:], combine)
            out = gather_reduce_rows(F.grouped_mm(activated, down, offs=offs), inv_map, weights)
        else:
            (out,) = stashed
        ctx.save_for_backward(gate_up, down, offs, weights, sorted_token_idx.contiguous())
        ctx.combine = combine
        return out

    @staticmethod
    def backward(ctx, grad_out):
        gate_up, down, offs, weights, sorted_token_idx = ctx.saved_tensors
        n_rows, width = gate_up.shape[0], gate_up.shape[1] // 2
        d_gate_up = torch.empty_like(gate_up)
        d_weights = torch.empty(n_rows, device=gate_up.device, dtype=torch.float32)
        if n_rows:
            gathered = grad_out.index_select(0, sorted_token_idx)
            if gathered.dtype != down.dtype:
                gathered = gathered.to(down.dtype)
            grad_activated = F.grouped_mm(gathered, down.transpose(-2, -1), offs=offs)
            del gathered
            _tail_bwd_kernel[(triton.cdiv(n_rows, _ROWS),)](
                gate_up,
                grad_activated,
                weights,
                d_gate_up,
                d_weights,
                n_rows,
                ctx.combine.alpha,
                ctx.combine.limit,
                WIDTH=width,
                BLOCK=_BLOCK,
                ROWS=_ROWS,
                num_warps=4,
            )
        return d_gate_up, None, None, d_weights.to(weights.dtype), None, None, None, None


def frozen_glu_tail(
    gate_up: torch.Tensor,
    down: torch.Tensor,
    offs: torch.Tensor,
    weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    combine: GluCombine,
) -> torch.Tensor:
    """``out[token] = sum_k weights[j] * (glu(gate_up[j]) @ down[expert(j)])`` over the token's routed rows ``j``
    (rows sorted by expert, ``offs`` their group ends). The operands must pass :func:`can_fuse_frozen_glu_tail`."""
    signature = (inv_map.shape[0], gate_up.shape[0], gate_up.shape[1], down.shape[2])
    replaying = replaying_stash()
    stashed = None if replaying is None else replaying.take("frozen_glu_tail", signature)
    out = _FrozenGluTail.apply(gate_up, down, offs, weights, sorted_token_idx, inv_map, combine, stashed)
    recording = recording_stash()
    if recording is not None:
        recording.put("frozen_glu_tail", signature, out)
    return out
