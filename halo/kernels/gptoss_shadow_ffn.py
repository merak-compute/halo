"""The fused gpt-oss expert FFN node (:mod:`halo.kernels.gptoss_expert_ffn`) over a rank's own experts and its shadow
slot (:mod:`halo.distributed.expert_parallel.shadow_experts`) at once."""
# Two nodes (one per weight set) would each write every received token's full-width output row, zeros included, and
# each hand back a full-width gradient for every received token, which autograd then adds: on gpt-oss-20b at ep8 and
# 16,384 tokens a rank, about 0.8 ms a layer of extra passes over ~50k rows of 3,072. Here the expert-sorted rows run
# through one chain: the per-expert GEMMs take the own experts' weights for the first groups and the shadow's for the
# last; the bias kernels read the biases stacked by expert (``[E + 1, width]``, a few KB); the weighted unpermute and
# the input-gradient gather-reduce run once over all slots. Each row's math and roundings are the single node's. The
# own experts' weight and bias gradients go to the expert-gradient queue as in the single node; the shadow's are
# computed in the node (its rank is the lightly loaded one) and land on the shadow's leaves, which the planner returns
# to the owner.

from __future__ import annotations

import torch
import triton

from halo.kernels.gptoss_expert_ffn import (
    _BLOCK_H,
    _MS_PER_ROW_ELEMENT,
    _ROW_BUCKET,
    _SEGMENT_BIAS_GRADS,
    ExpertFFNPlan,
    _bias_grads,
    _bucketed_slices,
    _gather_reduce_pair_kernel,
    _glu_bias_bwd_kernel,
    _glu_bias_fwd_kernel,
    _glu_launch,
    _unpermute_bias_bwd_kernel,
    _unpermute_bias_fwd_kernel,
    _weight_grad,
    _WeightGradJob,
    accumulate_grad,
    held_bytes,
    used_on_current_stream,
)


# Shadow rows from which the shadow's bias gradients are fp32 column sums rather than a one-row GEMM.
_SEGMENT_MIN_ROWS = 4096


def _gemm(x, weights, counts, transpose: bool):
    """Per expert ``x[rows_e] @ weights[e]`` (``.T`` under ``transpose``) over the rounded-up row slices, in expert
    order, as the single node's per-expert path."""
    width = weights[0].shape[0] if transpose else weights[0].shape[1]
    out = torch.empty((x.shape[0], width), device=x.device, dtype=x.dtype)
    for expert, start, stop in _bucketed_slices(counts):
        weight = weights[expert]
        torch.mm(x[start:stop], weight.t() if transpose else weight, out=out[start:stop])
    return out


class _GptOssShadowExpertFFN(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        tokens,
        weights,
        w_gate,
        w_up,
        w_down,
        b_gate,
        b_up,
        b_down,
        s_gate,
        s_up,
        s_down,
        sb_gate,
        sb_up,
        sb_down,
        token_idx,
        expert_ids,
        offs,
        inv_map,
        plan,
    ):
        counts = plan.counts
        n_out, top_k = inv_map.shape
        n_rows = token_idx.shape[0]
        hidden, width = w_gate.shape[1], w_gate.shape[2]
        num_own = w_gate.shape[0]
        gates = [*w_gate.unbind(0), s_gate[0]]
        ups = [*w_up.unbind(0), s_up[0]]
        downs = [*w_down.unbind(0), s_down[0]]
        bias_gate = torch.cat([b_gate, sb_gate])
        bias_up = torch.cat([b_up, sb_up])
        bias_down = torch.cat([b_down, sb_down])
        x = torch.empty((n_rows + _ROW_BUCKET, hidden), device=tokens.device, dtype=tokens.dtype)
        torch.index_select(tokens, 0, token_idx, out=x[:n_rows])
        gate = _gemm(x, gates, counts, False)
        up = _gemm(x, ups, counts, False)
        act = torch.empty_like(gate)
        grid, tile = _glu_launch(n_rows, width)
        _glu_bias_fwd_kernel[grid](
            gate, up, bias_gate, bias_up, expert_ids, act, n_rows, width, plan.alpha, plan.limit, **tile
        )
        down = _gemm(act, downs, counts, False)
        out = torch.empty((n_out, plan.out_stride), device=x.device, dtype=x.dtype)
        _unpermute_bias_fwd_kernel[(n_out, triton.cdiv(plan.out_stride, _BLOCK_H))](
            down, bias_down, expert_ids, weights, inv_map, out, n_rows, hidden, plan.out_stride, TOP_K=top_k,
            BLOCK_H=_BLOCK_H,
        )
        ctx.save_for_backward(
            x, gate, up, act, down, weights, w_gate, w_up, w_down, b_gate, b_up, b_down, s_gate, s_up, s_down,
            sb_gate, sb_up, sb_down, bias_gate, bias_up, bias_down, token_idx, expert_ids, offs, inv_map,
        )
        ctx.plan = plan
        ctx.num_own = num_own
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (x, gate, up, act, down, weights, w_gate, w_up, w_down, b_gate, b_up, b_down, s_gate, s_up, s_down, sb_gate,
         sb_up, sb_down, bias_gate, bias_up, bias_down, token_idx, expert_ids, offs, inv_map) = ctx.saved_tensors
        plan = ctx.plan
        counts = plan.counts
        num_own = ctx.num_own
        n_out, top_k = inv_map.shape
        n_rows, hidden, width = token_idx.shape[0], w_gate.shape[1], w_gate.shape[2]
        n_own = sum(counts[:num_own])
        gates = [*w_gate.unbind(0), s_gate[0]]
        ups = [*w_up.unbind(0), s_up[0]]
        downs = [*w_down.unbind(0), s_down[0]]
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        d_down = torch.empty_like(down)
        d_weights = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        _unpermute_bias_bwd_kernel[(n_rows,)](
            grad_out, down, bias_down, expert_ids, weights, token_idx, d_down, d_weights, hidden, grad_out.stride(0),
            BLOCK_H=_BLOCK_H,
        )
        d_act = _gemm(d_down, downs, counts, True)
        d_gate, d_up = torch.empty_like(gate), torch.empty_like(up)
        grid, tile = _glu_launch(n_rows, width)
        _glu_bias_bwd_kernel[grid](
            gate, up, bias_gate, bias_up, expert_ids, d_act, d_gate, d_up, n_rows, width, plan.alpha, plan.limit,
            **tile,
        )
        del d_act
        grad_tokens = None
        if ctx.needs_input_grad[0]:
            dx_gate = _gemm(d_gate, gates, counts, True)
            dx_up = _gemm(d_up, ups, counts, True)
            padded = torch.empty((n_out, plan.grad_stride), device=x.device, dtype=x.dtype)
            _gather_reduce_pair_kernel[(n_out, triton.cdiv(plan.grad_stride, _BLOCK_H))](
                dx_gate, dx_up, inv_map, padded, n_rows, hidden, plan.grad_stride, TOP_K=top_k, BLOCK_H=_BLOCK_H
            )
            grad_tokens = padded if plan.grad_stride == hidden else padded[:, :hidden]

        # The shadow's gradients, from its rows (the last group). The planner evens the ranks' rows, so the shadow's rank
        # has no more time to spare at this layer than any other: computed here, its three GEMMs sit on the path every
        # rank waits on. Under ``plan.defer_shadow`` they go to the expert-gradient queue like the rank's own and are
        # returned to the owner after the backward (from the fleet's j000125, agent-0).
        shadow_rows = slice(n_own, n_rows)
        s_grads = [None] * 6
        queue = plan.queue
        shadow_needs = ctx.needs_input_grad[8:14]
        shadow_leaves = (s_gate, s_up, s_down, sb_gate, sb_up, sb_down)

        def shadow_gate_grad():
            return (x[shadow_rows].t() @ d_gate[shadow_rows]).unsqueeze(0)

        def shadow_up_grad():
            return (x[shadow_rows].t() @ d_up[shadow_rows]).unsqueeze(0)

        def shadow_down_grad():
            return (act[shadow_rows].t() @ d_down[shadow_rows]).unsqueeze(0)

        def shadow_bias_grads():
            # As MoEExpertBiasGather's one-hot GEMM sums a group's rows: every row of the last group. Many rows are
            # summed in fp32 column by column instead, which a one-row GEMM runs on a slow legacy kernel.
            if _SEGMENT_BIAS_GRADS and n_rows - n_own >= _SEGMENT_MIN_ROWS:
                return tuple(
                    grad[shadow_rows].sum(dim=0, dtype=torch.float32).to(grad.dtype).unsqueeze(0)
                    for grad in (d_gate, d_up, d_down)
                )
            ones = torch.ones((1, n_rows - n_own), device=x.device, dtype=x.dtype)
            return ones @ d_gate[shadow_rows], ones @ d_up[shadow_rows], ones @ d_down[shadow_rows]

        if queue is not None and plan.defer_shadow and all(shadow_needs) and queue.admits_leaves(shadow_leaves):
            shadow_cost = 0.05 + _MS_PER_ROW_ELEMENT * (n_rows - n_own) * hidden * width

            def run_shadow_gate():
                used_on_current_stream(x, d_gate)
                accumulate_grad(s_gate, shadow_gate_grad())

            def run_shadow_up():
                used_on_current_stream(x, d_up)
                accumulate_grad(s_up, shadow_up_grad())

            def run_shadow_down():
                used_on_current_stream(act, d_down)
                accumulate_grad(s_down, shadow_down_grad())

            def run_shadow_biases():
                used_on_current_stream(d_gate, d_up, d_down)
                for leaf, grad in zip((sb_gate, sb_up, sb_down), shadow_bias_grads(), strict=True):
                    accumulate_grad(leaf, grad)

            # The operands are the ones the rank's own tasks below are charged for.
            queue.defer(shadow_cost, 0, run_shadow_gate, shadow=True)
            queue.defer(shadow_cost, 0, run_shadow_up, shadow=True)
            queue.defer(shadow_cost, 0, run_shadow_down, shadow=True)
            queue.defer(0.2, 0, run_shadow_biases, shadow=True)
        elif any(shadow_needs):
            s_grads[0] = shadow_gate_grad()
            s_grads[1] = shadow_up_grad()
            s_grads[2] = shadow_down_grad()
            s_grads[3], s_grads[4], s_grads[5] = shadow_bias_grads()

        params = (w_gate, w_up, w_down, b_gate, b_up, b_down)
        needs = ctx.needs_input_grad[2:8]
        own_offs = offs[:num_own]
        own_ids = expert_ids[:n_own]
        grads: list[torch.Tensor | None] = [None] * 6
        own_counts = tuple(counts[:num_own])
        if queue is not None and all(needs) and queue.admits(params):
            held = held_bytes(plan, n_rows, hidden, width, x.element_size())

            def run_biases():
                used_on_current_stream(own_ids, d_gate, d_up, d_down)
                for bias, grad in zip(
                    (b_gate, b_up, b_down),
                    _bias_grads(own_ids, num_own, (d_gate, d_up, d_down), n_own, own_counts),
                    strict=True,
                ):
                    accumulate_grad(bias, grad)

            queue.defer_weight_grad(_WeightGradJob(w_gate, x, d_gate, own_offs, own_counts, n_own), held)
            queue.defer_weight_grad(_WeightGradJob(w_up, x, d_up, own_offs, own_counts, n_own), 0)
            queue.defer_weight_grad(_WeightGradJob(w_down, act, d_down, own_offs, own_counts, n_own), 0)
            queue.defer(0.3, 0, run_biases)
        else:
            if needs[0]:
                grads[0] = _weight_grad(x, d_gate, own_offs, n_own, own_counts)
            if needs[1]:
                grads[1] = _weight_grad(x, d_up, own_offs, n_own, own_counts)
            if needs[2]:
                grads[2] = _weight_grad(act, d_down, own_offs, n_own, own_counts)
            if any(needs[3:]):
                bias = _bias_grads(own_ids, num_own, (d_gate, d_up, d_down), n_own, own_counts)
                grads[3:] = [value if need else None for value, need in zip(bias, needs[3:], strict=True)]
        grad_weights = d_weights.to(weights.dtype) if ctx.needs_input_grad[1] else None
        return (grad_tokens, grad_weights, *grads, *s_grads, None, None, None, None, None)


def gptoss_shadow_expert_ffn(
    tokens, weights, own: tuple, shadow: tuple, token_idx, expert_ids, offs, inv_map, plan: ExpertFFNPlan
) -> torch.Tensor:
    """The weighted, unpermuted FFN output ``[R, plan.out_stride]`` over the sorted rows of ``len(own[0])`` own experts
    and one shadow expert (the last group); ``plan.counts`` gives every group's rows."""
    return _GptOssShadowExpertFFN.apply(
        tokens,
        weights.contiguous(),
        *own,
        *shadow,
        token_idx.contiguous(),
        expert_ids.contiguous(),
        offs,
        inv_map.contiguous(),
        plan,
    )
