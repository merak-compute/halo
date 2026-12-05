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
from halo.env import env_flag, env_int, ep_defer_weight_grads, gptoss_fused_expert_ffn
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.gptoss_expert_ffn import (
    EXPERT_GRAD_QUEUE,
    ExpertFFNPlan,
    gptoss_expert_ffn,
    gptoss_expert_ffn_supported,
    gptoss_expert_ffn_with_shadow,
)
from halo.kernels.grouped_mm import GROUPED_MM_SMALL_TILE_DIM
from halo.kernels.moe_permute import MoEExpertBiasGather, MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert, warm_route_sort_kernels
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.moe.expert_layout import split_interleaved_gate_up
from halo.models.moe.family_specs import GPT_OSS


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

    _SHADOW_PARAMS = (
        "gate_proj_gmm",
        "up_proj_gmm",
        "down_proj",
        "gate_proj_gmm_bias",
        "up_proj_gmm_bias",
        "down_proj_bias",
    )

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
        # Sized (and its SM count resolved) at the real expert count, which DeepEP's SM heuristic is built for; the
        # dispatch's own sizing call then finds the buffer ready.
        dispatcher._ensure_buffer(flat.shape[0], experts.shape[1])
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
        if self._fused_ffn_serves(tokens, output_dtype):
            # Two fused nodes over the sorted rows: this rank's experts (rows [0, n_home), weight gradients queued) and
            # its shadow slot (rows [n_home, n_valid), gradients to the shadow's leaves); each writes every received
            # token's weighted sum of its own slots, and the two add up to the token's.
            sorted_weights = sorted_weights.to(output_dtype)
            if n_shadow and self._shadow_one_node(n_home + n_shadow):
                # One node over the rank's own rows and its shadow's (gptoss_expert_ffn._GptOssExpertFFNWithShadow).
                queue_shadow = env_flag("HALO_EP_DEFER_SHADOW_GRADS", True)
                if queue_shadow:
                    EXPERT_GRAD_QUEUE.admit_leaves(shadow[2])
                plan = self._fused_ffn_plan(counts, queued=True, held_rows=self._routed_slots())
                plan.counts, plan.queue_shadow = counts, queue_shadow
                return gptoss_expert_ffn_with_shadow(
                    tokens,
                    sorted_weights,
                    self._fused_ffn_params(),
                    shadow[2],
                    sorted_token_idx,
                    sorted_expert_ids,
                    offs,
                    inv_map,
                    plan,
                )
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
                        self._fused_ffn_plan(counts[:epr], queued=True, held_rows=self._routed_slots()),
                    )
                )
            if n_shadow:
                # The shadow's weight gradients are queued like this rank's own (their leaves live until the step's
                # end, which reads them after the queue's flush): computed in the node, they made the helper late at
                # the layer's backward combine by GEMMs no other rank was running.
                queue_shadow = env_flag("HALO_EP_DEFER_SHADOW_GRADS", True)
                if queue_shadow:
                    EXPERT_GRAD_QUEUE.admit_leaves(shadow[2])
                inv_shadow = torch.where(inv_map >= n_home, inv_map - n_home, torch.full_like(inv_map, n_shadow))
                shadow_plan = self._fused_ffn_plan(counts[epr:], queued=queue_shadow, held_rows=0)
                shadow_plan.shadow_node = True
                outs.append(
                    gptoss_expert_ffn(
                        tokens,
                        sorted_weights[n_home:],
                        *shadow[2],
                        sorted_token_idx[n_home:],
                        sorted_expert_ids[n_home:] - epr,
                        offs[epr:] - n_home,
                        inv_shadow,
                        shadow_plan,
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

    def _fused_ffn_plan(self, counts, *, queued: bool, held_rows: int | None = None) -> ExpertFFNPlan:
        # A GEMM per expert is the faster kernel on a loaded rank (0.24 ms a GEMM at 65k rows) and four launches where
        # the grouped GEMM is one (18 more launches a layer, ~0.56 ms of host): from
        # HALO_GPTOSS_FFN_PER_EXPERT_MIN_ROWS routed rows only, below which a step is bound by the host (8x H200 at
        # 1,024 tokens a rank: 185 ms a step per expert, 171.5 grouped; at 4,096, ~16k rows a rank, 289 against 302;
        # at 2,048, where only the busiest ranks pass 12,000, no difference). Either way the same bits.
        # A lone expert (a shadow slot run as a node of its own) is one launch on either kernel, so it always takes the
        # per-expert one.
        per_expert = (
            counts is not None
            and env_flag("HALO_GPTOSS_FFN_PER_EXPERT", True)
            and (len(counts) == 1 or sum(counts) >= env_int("HALO_GPTOSS_FFN_PER_EXPERT_MIN_ROWS", 12000))
        )
        wire = self.dispatcher.wire_hidden if env_flag("HALO_GPTOSS_FFN_WIRE", True) else self.hidden_dim
        # The queue pays where ranks wait on the busiest one's device. Under HALO_EP_DEFER_MIN_SLOTS routed slots a
        # rank (a count every rank shares) the host bounds the backward: no lead is filled, every queued gradient runs
        # after it, and the device that sat partly idle under the host's launches then bounds the step's tail
        # (8x H200: 169 ms a step queued, 163 inside the node at 1,024 tokens a rank; at 2,048 the busiest rank's
        # device already bounds its layers and the node's gradients cost 12 ms, at 4,096 4 ms).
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
            held_rows=held_rows,
        )

    def _shadow_one_node(self, rows: int) -> bool:
        """Whether a rank's own rows and its shadow's run as one fused node (8x H200 at 16,384 tokens a rank: 1030 to
        992 ms a step; ``HALO_GPTOSS_SHADOW_ONE_NODE=0`` runs two): it launches a GEMM per expert, so only from the
        row count the per-expert GEMMs serve."""
        return (
            env_flag("HALO_GPTOSS_SHADOW_ONE_NODE", True)
            and env_flag("HALO_GPTOSS_FFN_PER_EXPERT", True)
            and rows >= env_int("HALO_GPTOSS_FFN_PER_EXPERT_MIN_ROWS", 12000)
        )

    def _routed_slots(self) -> int | None:
        """The slots this rank routed in the forward under way, a count every rank of the EP group shares (its
        micro-batch's tokens times the top-k), where the rows a rank receives are its own."""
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
            self._fused_ffn_plan(counts, queued=True, held_rows=self._routed_slots()),
        )

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        """The base's warm-up, then the fused FFN's own kernels, forward and backward, on both GEMM layouts: a first
        launch compiles them, and inside the dispatch/combine span that stalls every peer in DeepEP's barrier."""
        first = not self._expert_kernels_warmed
        # Where the fused node serves a dispatched, grouped layer it replaces the eager chain's permute, GLU and
        # bias-gather kernels, so the base's warm-up would compile kernels no step launches (seconds of every rank's
        # first step); the node's own warm-up below then covers the base's row counts instead.
        # ``HALO_GPTOSS_LEAN_WARMUP=0`` warms both.
        lean = (
            first
            and self._use_grouped_mm
            and self.ep_size > 1
            and device.type == "cuda"
            and env_flag("HALO_GPTOSS_LEAN_WARMUP", True)
            and self._fused_ffn_serves(torch.zeros((16, hidden), device=device, dtype=dtype), dtype)
        )
        if lean:
            self._expert_kernels_warmed = True
        else:
            super()._warm_expert_kernels(device, dtype, hidden, top_k)
        if not (first and self._expert_kernels_warmed and self._use_grouped_mm and device.type == "cuda"):
            return
        if not self._fused_ffn_serves(torch.zeros((16, hidden), device=device, dtype=dtype), dtype):
            return
        # The base warms its grouped GEMM at one row per expert and one past the small tile, whose kernels differ.
        sizes = (1, GROUPED_MM_SMALL_TILE_DIM + 1) if lean else (16,)
        for num_tokens in sizes:
            self._warm_fused_ffn(device, dtype, hidden, top_k, num_tokens)

    def _warm_fused_ffn(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int, num_tokens: int):
        """The fused FFN node forward and backward over ``num_tokens`` zero tokens, every slot local, on both GEMM
        layouts (with the sort that feeds it, whose backward the gate weights' gradient runs)."""
        params = self._fused_ffn_params()
        num_experts = self.experts_per_rank
        slots = torch.arange(num_tokens * top_k) % num_experts
        counts = tuple(torch.bincount(slots, minlength=num_experts).tolist())
        experts = slots.reshape(num_tokens, top_k).to(device)
        wire = self.dispatcher.wire_hidden
        # Identity saved-tensor hooks, as the base's warm-up installs them around its own backward.
        hooks = torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t)
        with torch.inference_mode(False), torch.enable_grad(), hooks:
            for per_expert in (False, True):
                tokens = torch.zeros((num_tokens, hidden), device=device, dtype=dtype, requires_grad=True)
                weights = torch.zeros((num_tokens, top_k), device=device, dtype=torch.float32, requires_grad=True)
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
