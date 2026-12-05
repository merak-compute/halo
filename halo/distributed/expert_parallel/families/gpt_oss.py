"""EP layer for GptOss MoE (interleaved fused experts with bias)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.distributed.expert_parallel.shadow_experts import (
    SHADOW_SLOTS,
    shadow_experts,
    shadow_experts_enabled,
    shadow_min_tokens,
)
from halo.env import env_flag, env_int, ep_defer_weight_grads, ep_shadow_defer_grads, gptoss_fused_expert_ffn
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.gptoss_expert_ffn import (
    EXPERT_GRAD_QUEUE,
    ExpertFFNPlan,
    gptoss_expert_ffn,
    gptoss_expert_ffn_supported,
)
from halo.kernels.gptoss_shadow_ffn import gptoss_shadow_expert_ffn
from halo.kernels.moe_permute import MoEExpertBiasGather, MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert, warm_route_sort_kernels
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.moe.expert_layout import split_interleaved_gate_up
from halo.models.moe.family_specs import GPT_OSS


# Routed rows from which the fused FFN runs its forward and input-gradient GEMMs per expert on cuBLAS; below it torch's
# grouped GEMM takes each projection in one launch. 1,024 tokens a rank route ~4,096 rows to a rank on average.
_PER_EXPERT_MIN_ROWS = env_int("HALO_GPTOSS_FFN_PER_EXPERT_MIN_ROWS", 16384)
# Two-chunk pipelined MoE layer (:meth:`EPGptOssMoELayer._chunked_dispatch_compute_combine`), from this many tokens a
# rank (every rank's micro-batch has the same count, so every rank takes the same path).
_CHUNKED_MOE = env_flag("HALO_EP_CHUNKED_MOE", False)
_CHUNKED_MOE_MIN_TOKENS = env_int("HALO_EP_CHUNKED_MOE_MIN_TOKENS", 8192)
_side_streams: dict[int, torch.cuda.Stream] = {}


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    index = device.index if device.index is not None else torch.cuda.current_device()
    stream = _side_streams.get(index)
    if stream is None:
        stream = _side_streams[index] = torch.cuda.Stream(device=index)
    return stream


class EPGptOssMoELayer(EPMoELayerBase):
    HF_MODULE_NAMES = ("GptOssMLP",)
    FAMILY = GPT_OSS

    SUPPORTS_BIAS_BALANCING = True

    _ROUTER_ATTR = "router"

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """GptOss latches its own interleaved clamped-SwiGLU combine instead of an activation. ``alpha`` and ``limit``
        are attributes, since a substituted default corrupts every expert's clamp."""
        self._gptoss_glu = GluCombine.gptoss(experts.alpha, experts.limit)

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False):
        """``gate_up_proj`` is interleaved ``[g0,u0,g1,u1,...]``. Grouped GEMM and ETP store it de-interleaved, because
        stride-2 slicing on grouped_mm outputs gives NaN backward gradients. Expert biases are optional."""
        self._require_fused_experts(experts)
        start, end = self._local_expert_range(weights_already_sharded)

        if self.expert_tp_size > 1:
            self._adopt_expert_params_tp(experts, start, end)
            return

        local_gate_up = experts.gate_up_proj.data[start:end]
        if self._use_grouped_mm:
            gate, up = split_interleaved_gate_up(local_gate_up)
            self.gate_proj_gmm = nn.Parameter(gate.contiguous())
            self.up_proj_gmm = nn.Parameter(up.contiguous())
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
                self.gate_proj_gmm_bias = nn.Parameter(gate_bias.contiguous())
                self.up_proj_gmm_bias = nn.Parameter(up_bias.contiguous())
        else:
            self.gate_up_proj = nn.Parameter(local_gate_up.clone())
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                self.gate_up_proj_bias = nn.Parameter(experts.gate_up_proj_bias.data[start:end].clone())

        self.down_proj = nn.Parameter(experts.down_proj.data[start:end].clone())
        if getattr(experts, "down_proj_bias", None) is not None:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _adopt_expert_params_tp(self, experts: nn.Module, start: int, end: int):
        """ETP-sharded params: de-interleave gate_up, shard the intermediate dim; ``down_proj`` shards on dim 1."""
        tp_rank = self.expert_tp_rank

        # [E, H, 2M] → two [E, H, M]; the biases likewise [E, 2M] → two [E, M].
        gate, up = split_interleaved_gate_up(experts.gate_up_proj.data[start:end])
        self.gate_proj = nn.Parameter(self._etp_narrow(gate.contiguous(), 2).clone())
        self.up_proj = nn.Parameter(self._etp_narrow(up.contiguous(), 2).clone())

        if getattr(experts, "gate_up_proj_bias", None) is not None:
            gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
            self.gate_proj_bias = nn.Parameter(self._etp_narrow(gate_bias.contiguous(), 1).clone())
            self.up_proj_bias = nn.Parameter(self._etp_narrow(up_bias.contiguous(), 1).clone())

        full_down = experts.down_proj.data[start:end]
        self.down_proj = nn.Parameter(self._etp_narrow(full_down, 1).clone())

        if getattr(experts, "down_proj_bias", None) is not None and tp_rank == 0:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _glu_combine_name(self) -> str:
        """Never reaches the base GLU seam; every path calls its latched combine, eager under ``HALO_FUSED_GLU=0``."""
        return self._gptoss_glu.name if fused_glu_enabled() else "eager"

    def _gate_weights_at(self, router_logits: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """``GptOssTopKRouter`` weights at ``indices``: the softmax over the selected logits."""
        return F.softmax(router_logits.float().gather(-1, indices), dim=-1)

    def _route_with_bias(self, router_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Balanced routing through the adopted native ``router.bias``, entering via ``F.linear`` as at serving, so
        selection is the native top-k over bias-inclusive logits."""
        # The adopted bias integrates sign-steps in fp32 but F.linear rejects a mixed-dtype bias, and under
        # ep1+fsdp_shard_ep1_experts the router computes in bf16, so cast at the read. ``None``-safe for a
        # transient-fallback route on a bias-less router.
        bias = self.router.bias
        logits = F.linear(router_input, self.router.weight, bias if bias is None else bias.to(router_input.dtype))
        experts, weights = self._biased_route(logits)
        return logits, weights, experts.long()

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, H = hidden_states.shape
        input_dtype = hidden_states.dtype
        flat = hidden_states.view(-1, H)

        bias = getattr(self, BALANCING_BIASES_ATTR, None)
        with torch.amp.autocast("cuda", enabled=False):
            router_input = self._router_input(flat)
            if bias is not None:
                logits, weights, experts = self._route_with_bias(router_input)
            else:
                router_out = self.router(router_input)
                if not (isinstance(router_out, tuple) and len(router_out) == 3):
                    raise RuntimeError(
                        f"GptOss router returned {type(router_out)} (expected a 3-tuple of "
                        f"logits/scores/indices) — transformers changed the router contract; "
                        f"update EPGptOssMoELayer."
                    )
                logits, weights, experts = router_out
                experts, weights = self._replay_router_choice(logits, experts.long(), weights.float())

        self._routed_slot_count = flat.shape[0] * experts.shape[-1]
        if self._shadow_serves(flat):
            result = self._shadow_dispatch_compute_combine(flat, experts, weights, input_dtype)
        else:
            result = self._dispatch_compute_combine(flat, experts, weights, input_dtype)
        return result.view(B, S, H), logits.to(input_dtype)

    # ---- shadow experts (halo/distributed/expert_parallel/shadow_experts.py) -------------------------------------

    _SHADOW_PARAMS = ("gate_proj_gmm", "up_proj_gmm", "down_proj", "gate_proj_gmm_bias", "up_proj_gmm_bias", "down_proj_bias")

    def _shadow_serves(self, flat: torch.Tensor) -> bool:
        """Every condition is the same on every rank of the EP group: the configuration, and the tokens per rank, which
        every rank's micro-batch shares."""
        if not (
            shadow_experts_enabled()
            and self.training
            and torch.is_grad_enabled()
            and flat.is_cuda
            and self.ep_size > 1
            and self.expert_tp_size == 1
            and self._use_grouped_mm
            and self._lowp is None
            and not self._expert_lora_attrs
            and not self._capture_routing
            and self._forced_topk_indices is None
            and flat.shape[0] >= shadow_min_tokens()
            and active_recompute_scope() is None
        ):
            return False
        params = [getattr(self, name, None) for name in self._SHADOW_PARAMS]
        return all(p is not None and p.dtype == flat.dtype and p.requires_grad for p in params)

    def _shadow_dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        """:meth:`_dispatch_compute_combine` over virtual experts: each rank's own experts and its shadow slot."""
        planner = shadow_experts()
        index = planner.register(self)
        self._warm_expert_kernels(flat.device, input_dtype, flat.shape[-1], experts.shape[1])
        if not getattr(self, "_shadow_sort_warmed", False):
            self._shadow_sort_warmed = True
            warm_route_sort_kernels(experts.shape[1], self.experts_per_rank + SHADOW_SLOTS, flat.device)
        self._record_expert_load(experts)
        planner.record(index, experts)
        virtual = planner.route(index, experts)
        flat = self._rank_uniform_dispatch_input(flat, weights)
        dispatcher = self.dispatcher
        # Its dispatch backward starts this layer's group's shadow gradients back (ShadowExperts.return_layer), unless
        # they are queued with the rank's own: then the trainer starts every return once the backward is done. Either
        # way on every rank alike: both switches are rank-uniform.
        dispatcher.shadow_index = None if self._shadow_grads_deferred() else index
        dispatcher.shadow_dispatches = 1
        # Sized (and its SM count resolved) at the real expert count, which DeepEP's SM heuristic is built for; the
        # dispatch's own sizing call then finds the buffer ready.
        dispatcher._ensure_buffer(flat.shape[0], experts.shape[1])
        if flat.is_cuda and flat.shape[0] >= _CHUNKED_MOE_MIN_TOKENS and _CHUNKED_MOE:
            return self._chunked_dispatch_compute_combine(flat, virtual, weights, input_dtype, planner, index)
        saved = dispatcher.num_experts
        dispatcher.num_experts = planner.virtual_experts
        try:
            with self._perf("ep.dispatch"):
                recv_x, recv_topk_idx, recv_topk_weights, handle, recv_counts = dispatcher.dispatch(
                    flat, virtual, weights, owner=self
                )
        finally:
            dispatcher.num_experts = saved
        with self._perf("ep.expert_compute"):
            output = self._shadow_compute(
                recv_x, recv_topk_idx, recv_topk_weights, input_dtype, recv_counts, planner.shadow_of(index)
            )
        with self._perf("ep.combine"):
            return dispatcher.combine(output, recv_topk_weights, handle, owner=self)

    @staticmethod
    def _shadow_grads_deferred() -> bool:
        return ep_defer_weight_grads() and ep_shadow_defer_grads()

    def _chunked_dispatch_compute_combine(self, flat, virtual, weights, input_dtype, planner, index) -> torch.Tensor:
        """The layer's tokens in two halves, pipelined: the first half's expert compute and combine run on a side
        stream, so the second half's dispatch (DeepEP, on its own stream after the main stream's work) runs beside the
        first half's GEMMs and the first half's combine beside the second half's. DeepEP's kernels take a few SMs and
        leave the rest idle otherwise. Autograd runs each node's backward on the stream its forward ran on, so the
        backward pipelines the same way. Every token's routing and math are the unchunked layer's."""
        dispatcher = self.dispatcher
        dispatcher.shadow_dispatches = 2
        main = torch.cuda.current_stream(flat.device)
        side = _side_stream(flat.device)
        half = flat.shape[0] // 2
        bounds = ((0, half), (half, flat.shape[0]))
        shadow = planner.shadow_of(index)
        saved = dispatcher.num_experts
        dispatcher.num_experts = planner.virtual_experts
        try:
            with self._perf("ep.dispatch"):
                first = dispatcher.dispatch(flat[: bounds[0][1]], virtual[: bounds[0][1]], weights[: bounds[0][1]], owner=self)
            side.wait_stream(main)
            with torch.cuda.stream(side):
                for tensor in first[:3]:
                    if tensor is not None:
                        tensor.record_stream(side)
                with self._perf("ep.expert_compute"):
                    first_out = self._shadow_compute(first[0], first[1], first[2], input_dtype, first[4], shadow)
            with self._perf("ep.dispatch"):
                second = dispatcher.dispatch(flat[bounds[1][0] :], virtual[bounds[1][0] :], weights[bounds[1][0] :], owner=self)
        finally:
            dispatcher.num_experts = saved
        with torch.cuda.stream(side), self._perf("ep.combine"):
            first_combined = dispatcher.combine(first_out, first[2], first[3], owner=self)
        with self._perf("ep.expert_compute"):
            second_out = self._shadow_compute(second[0], second[1], second[2], input_dtype, second[4], shadow)
        with self._perf("ep.combine"):
            second_combined = dispatcher.combine(second_out, second[2], second[3], owner=self)
        main.wait_stream(side)
        first_combined.record_stream(main)
        return torch.cat([first_combined, second_combined])

    def _shadow_compute(self, tokens, experts, weights, output_dtype, recv_counts, shadow) -> torch.Tensor:
        """The grouped expert FFN over this rank's own experts' slots, and plain matmuls over its shadow slot's, which
        the sort places last."""
        epr = self.experts_per_rank
        counts = tuple(recv_counts)
        if len(counts) != epr + SHADOW_SLOTS:
            raise RuntimeError(f"shadow experts: {len(counts)} receive counts for {epr + SHADOW_SLOTS} local slots")
        if tokens.shape[0] == 0:
            return torch.zeros((0, tokens.shape[-1]), device=tokens.device, dtype=output_dtype)
        sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
            experts, weights, epr + SHADOW_SLOTS, counts
        )
        n_home = sum(counts[:epr])
        n_shadow = sum(counts[epr:])
        if n_shadow and shadow is None:
            raise RuntimeError("shadow experts: tokens reached a shadow slot this rank holds no weights for")
        if (
            self._fused_ffn_serves(tokens, output_dtype)
            and n_shadow
            and n_home
            and env_flag("HALO_EP_SHADOW_ONE_NODE", True)
        ):
            # One fused node over every sorted row: this rank's experts' groups first, the shadow's last.
            plan = self._fused_ffn_plan(counts, queued=True)
            plan.counts = counts
            plan.defer_shadow = self._shadow_grads_deferred()
            return gptoss_shadow_expert_ffn(
                tokens,
                sorted_weights.to(output_dtype),
                self._fused_ffn_params(),
                tuple(shadow[2]),
                sorted_token_idx,
                sorted_expert_ids,
                offs,
                inv_map,
                plan,
            )
        if self._fused_ffn_serves(tokens, output_dtype):
            # Two fused nodes over the sorted rows: this rank's experts (rows [0, n_home), weight gradients queued) and
            # its shadow slot (rows [n_home, n_valid), gradients to the shadow's leaves); each writes every received
            # token's weighted sum of its own slots, and the two add up to the token's.
            sorted_weights = sorted_weights.to(output_dtype)
            outs = []
            if n_home:
                inv_home = inv_map.masked_fill(inv_map >= n_home, n_home)
                outs.append(
                    gptoss_expert_ffn(
                        tokens,
                        sorted_weights[:n_home],
                        *self._fused_ffn_params(),
                        sorted_token_idx[:n_home],
                        sorted_expert_ids[:n_home],
                        offs[:epr],
                        inv_home,
                        self._fused_ffn_plan(counts[:epr], queued=True),
                    )
                )
            if n_shadow:
                inv_shadow = torch.where(inv_map >= n_home, inv_map - n_home, torch.full_like(inv_map, n_shadow))
                outs.append(
                    gptoss_expert_ffn(
                        tokens,
                        sorted_weights[n_home:],
                        *shadow[2],
                        sorted_token_idx[n_home:],
                        sorted_expert_ids[n_home:] - epr,
                        offs[epr:] - n_home,
                        inv_shadow,
                        self._fused_ffn_plan(counts[epr:], queued=False),
                    )
                )
            return outs[0] if len(outs) == 1 else outs[0] + outs[1]
        sorted_tokens = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
        parts = []
        with torch.amp.autocast("cuda", dtype=output_dtype):
            if n_home:
                parts.append(
                    self._grouped_expert_ffn(
                        sorted_tokens[:n_home], offs[:epr], sorted_expert_ids[:n_home], output_dtype
                    ).to(output_dtype)
                )
            if n_shadow:
                gate_w, up_w, down_w, gate_b, up_b, down_b = (t[0] for t in shadow[2])
                x = sorted_tokens[n_home:]
                gate = torch.mm(x, gate_w) + gate_b
                up = torch.mm(x, up_w) + up_b
                gated = self._gptoss_glu(gate, up)
                parts.append((torch.mm(gated.to(output_dtype), down_w) + down_b).to(output_dtype))
        expert_out = parts[0] if len(parts) == 1 else torch.cat(parts)
        return MoEWeightedUnpermute.apply(
            expert_out.contiguous(), sorted_weights.to(output_dtype), sorted_token_idx, inv_map
        )

    def _expert_forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """One local expert from this rank's layout: ETP keeps gate/up de-interleaved, every other mode interleaved."""
        if self.expert_tp_size > 1:
            gated = self._gptoss_glu(
                self._proj_with_bias(idx, x, "gate_proj"), self._proj_with_bias(idx, x, "up_proj")
            )
        else:
            gated = self._gptoss_glu(*split_interleaved_gate_up(self._proj_with_bias(idx, x, "gate_up_proj")))
        return self._proj_with_bias(idx, gated, "down_proj")

    def _proj_with_bias(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        out = self._expert_proj_single(idx, x, weight_attr)
        bias = getattr(self, f"{weight_attr}_bias", None)
        return out if bias is None else out + bias[idx]

    # ---- fused expert FFN node (halo/kernels/gptoss_expert_ffn.py; from the fleet's j000051, agent-0) ------------

    def _fused_ffn_params(self) -> tuple[torch.Tensor | None, ...]:
        return tuple(
            getattr(self, name, None)
            for name in (
                "gate_proj_gmm",
                "up_proj_gmm",
                "down_proj",
                "gate_proj_gmm_bias",
                "up_proj_gmm_bias",
                "down_proj_bias",
            )
        )

    def _fused_ffn_serves(self, tokens: torch.Tensor, output_dtype: torch.dtype) -> bool:
        """Whether the grouped path's experts run as one fused node: the plain bf16 layout with every expert bias, no
        expert TP, adapters, low-precision format or fp32 masters."""
        return (
            gptoss_fused_expert_ffn()
            and fused_glu_enabled()
            and self.expert_tp_size == 1
            and not self.fp32_experts
            and not self._expert_lora_attrs
            and (self._lowp is None or not self._lowp.enabled)
            and output_dtype == torch.bfloat16
            and gptoss_expert_ffn_supported(tokens, *self._fused_ffn_params())
        )

    def _fused_ffn_plan(self, counts, *, queued: bool) -> ExpertFFNPlan:
        # Per-expert cuBLAS GEMMs where the rows are many (the device-bound steps); below, one grouped GEMM a projection
        # (the same bits) spares the host three launches in four on a step it is bound by.
        per_expert = (
            counts is not None
            and env_flag("HALO_GPTOSS_FFN_PER_EXPERT", True)
            and sum(counts) >= _PER_EXPERT_MIN_ROWS
        )
        wire = self.dispatcher.wire_hidden if env_flag("HALO_GPTOSS_FFN_WIRE", True) else self.hidden_dim
        # The queue pays where ranks wait on the busiest one's device. Under HALO_EP_DEFER_MIN_SLOTS routed slots a
        # rank (a count every rank shares) the host bounds the backward: no lead is filled, every queued gradient runs
        # after it, on a device that sat partly idle under the host's launches (8x H200, 1,024 tokens a rank: 169 ms
        # a step queued, 163 inside the node). (From the fleet's j000166, agent-2.)
        slots = self._routed_slots()
        deferred = (
            queued
            and ep_defer_weight_grads()
            and (slots is None or slots >= env_int("HALO_EP_DEFER_MIN_SLOTS", 8192))
        )
        return ExpertFFNPlan(
            alpha=self._gptoss_glu.alpha,
            limit=self._gptoss_glu.limit,
            counts=counts if per_expert else None,
            out_stride=wire,
            grad_stride=wire,
            queue=EXPERT_GRAD_QUEUE if deferred else None,
            # ``HALO_EP_DEFER_UNIFORM_HELD=0`` counts each node's held bytes on the rows this rank received.
            held_rows=slots if env_flag("HALO_EP_DEFER_UNIFORM_HELD", True) else None,
        )

    def _routed_slots(self) -> int | None:
        """The slots this rank routed in the forward under way, a count every rank of the EP group shares (its
        micro-batch's tokens times the top-k), where the rows a rank receives are its own. (From the fleet's j000166,
        agent-2.)"""
        return getattr(self, "_routed_slot_count", None) if self.ep_size > 1 else None

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """The base's sort, then (where :meth:`_fused_ffn_serves`) the permute, FFN and weighted unpermute as one node
        that writes the combine's wire-width rows and leaves its weight gradients to the expert-gradient queue."""
        if not self._fused_ffn_serves(tokens, output_dtype):
            return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        token_idx, sorted_weights, expert_ids, offs, inv_map = sort_routing_by_expert(
            experts, weights, self.experts_per_rank, counts
        )
        return gptoss_expert_ffn(
            tokens,
            sorted_weights.to(output_dtype),
            *self._fused_ffn_params(),
            token_idx,
            expert_ids,
            offs,
            inv_map,
            self._fused_ffn_plan(counts, queued=True),
        )

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        """The base's warm-up, then the fused FFN's own kernels, forward and backward, on both GEMM layouts: a first
        launch compiles them, and inside the dispatch/combine span that stalls every peer in DeepEP's barrier."""
        first = not self._expert_kernels_warmed
        super()._warm_expert_kernels(device, dtype, hidden, top_k)
        if not (first and self._expert_kernels_warmed and self._use_grouped_mm and device.type == "cuda"):
            return
        tokens = torch.zeros((16, hidden), device=device, dtype=dtype)
        if not self._fused_ffn_serves(tokens, dtype):
            return
        params = self._fused_ffn_params()
        num_experts = self.experts_per_rank
        slots = torch.arange(16 * top_k) % num_experts
        counts = tuple(torch.bincount(slots, minlength=num_experts).tolist())
        experts = slots.reshape(16, top_k).to(device)
        wire = self.dispatcher.wire_hidden
        # Identity saved-tensor hooks, as the base's warm-up installs them around its own backward.
        hooks = torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t)
        with torch.inference_mode(False), torch.enable_grad(), hooks:
            for per_expert in (False, True):
                tokens = torch.zeros((16, hidden), device=device, dtype=dtype, requires_grad=True)
                weights = torch.zeros((16, top_k), device=device, dtype=torch.float32, requires_grad=True)
                token_idx, sorted_weights, expert_ids, offs, inv_map = sort_routing_by_expert(
                    experts, weights, num_experts, counts
                )
                plan = ExpertFFNPlan(
                    alpha=self._gptoss_glu.alpha,
                    limit=self._gptoss_glu.limit,
                    counts=counts if per_expert else None,
                    out_stride=wire,
                    grad_stride=wire,
                    queue=None,
                )
                out = gptoss_expert_ffn(
                    tokens, sorted_weights.to(dtype), *params, token_idx, expert_ids, offs, inv_map, plan
                )
                torch.autograd.grad(out.float().sum(), [tokens, weights, *params], allow_unused=True)

    def _deinterleaved_gate_up_attrs(self) -> tuple[str, str]:
        return ("gate_proj_gmm", "up_proj_gmm") if hasattr(self, "gate_proj_gmm") else ("gate_proj", "up_proj")

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Three grouped GEMM calls (gate, up, down) with de-interleaved weights, each plus its expert bias."""
        gate_attr, up_attr = self._deinterleaved_gate_up_attrs()
        gate = self._grouped_proj_with_bias(sorted_tokens, gate_attr, offs, output_dtype, sorted_expert_ids)
        up = self._grouped_proj_with_bias(sorted_tokens, up_attr, offs, output_dtype, sorted_expert_ids)
        gated = self._gptoss_glu(gate, up)
        return self._grouped_proj_with_bias(gated.to(output_dtype), "down_proj", offs, output_dtype, sorted_expert_ids)

    def _grouped_proj_with_bias(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype, eids: torch.Tensor
    ) -> torch.Tensor:
        out = self._expert_proj(x, weight_attr, offs, out_dtype)
        bias = getattr(self, f"{weight_attr}_bias", None)
        # MoEExpertBiasGather's backward is an atomic-free GEMM: index_add's value, no bf16 atomic.
        return out if bias is None else out + MoEExpertBiasGather.apply(bias, eids)

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Every path runs the same Triton kernel and differs only in how the halves reach it: grouped-GEMM and ETP
        store them contiguous, the per-expert loop splits one interleaved output."""
        if self._use_grouped_mm or self.expert_tp_size > 1:
            gate, up = (half.contiguous() for half in gate_up.chunk(2, dim=-1))
        else:
            gate, up = split_interleaved_gate_up(gate_up)
        return self._gptoss_glu(gate, up)
