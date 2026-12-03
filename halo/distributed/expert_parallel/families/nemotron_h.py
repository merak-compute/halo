"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.distributed.grad_reduce import early_grad_reducer
from halo.env import (
    ep_early_combine_backward_enabled,
    ep_wire_output_enabled,
    fused_relu_squared_enabled,
    nemotron_fused_routing_enabled,
    nemotron_lean_ffn_enabled,
    nemotron_tc_router_enabled,
)
from halo.kernels import sigmoid_topk
from halo.kernels.grouped_mm import GROUPED_MM_SMALL_TILE_DIM
from halo.kernels.lean_expert_ffn import lean_dense_ffn, lean_routed_ffn, warm_lean_routed_ffn
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.relu_squared import is_relu_squared_activation, relu_squared
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.family_specs import NEMOTRON_H

_LEAN_DTYPES = (torch.bfloat16, torch.float16)


class EPNemotronHMoELayer(EPGroupLimitedMoELayerBase):
    """EP layer for ``NemotronHMoE``. Routing reads the hidden state, while ``fc1_latent_proj`` and
    ``fc2_latent_proj`` stay replicated around the dispatch, so the wire and the experts run at the latent's width. The
    expert-TP sums sit inside that span: the FFN stays linear over its intermediate axis, whose relu2 is elementwise.

    With ``HALO_NEMOTRON_LEAN_FFN`` (the default) the routed experts and the shared expert each run as one autograd
    node (``halo/kernels/lean_expert_ffn.py``). Without a latent nothing after the routed output saves a value
    computed from it (the block adds the shared expert's output and the residual), so a checkpoint recompute of the
    block stops each node at its up projection and is handed no combined output."""

    HF_MODULE_NAMES = ("NemotronHMoE",)
    FAMILY = NEMOTRON_H

    # The router's module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True

    # The shared expert reads only the layer input, so it runs beside the latency-bound dispatch on a side stream.
    _SHARED_OVERLAP_DEFAULT = True

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent; the router's input width is the hidden state's, which never reaches the wire."""
        return experts.up_proj.shape[2]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.fc1_latent_proj = original_layer.fc1_latent_proj
        self.fc2_latent_proj = original_layer.fc2_latent_proj
        # Latched: the kernel is the activation only while the activation is relu².
        self._fused_relu2 = fused_relu_squared_enabled() and is_relu_squared_activation(self.act_fn)
        self._lean_ffn_enabled = nemotron_lean_ffn_enabled() and is_relu_squared_activation(self.act_fn)
        # With a latent, ``fc2_latent_proj`` saves the combined output as its input.
        self._recompute_values_unused = self._lean_ffn_enabled and isinstance(self.fc2_latent_proj, nn.Identity)
        # The block adds this layer's output to its residual, and the output is the combined rows plus the shared
        # expert's: without a latent or expert TP the combine's gradient is the block output's, viewed as rows.
        self._early_combine_backward = (
            ep_early_combine_backward_enabled()
            and isinstance(self.fc2_latent_proj, nn.Identity)
            and self.expert_tp_size == 1
        )

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        start, end = self._local_expert_range(weights_already_sharded)
        up = experts.up_proj.data[start:end]  # [E, M, L]
        down = experts.down_proj.data[start:end]  # [E, L, M]
        if self.expert_tp_size > 1:
            up, down = self._etp_narrow(up, 1), self._etp_narrow(down, 2)
        self.up_proj = nn.Parameter(up.transpose(1, 2).contiguous())
        self.down_proj = nn.Parameter(down.transpose(1, 2).contiguous())

    def _init_summary_extras(self, original_layer: nn.Module) -> tuple[str, ...]:
        return (
            *super()._init_summary_extras(original_layer),
            f"lean_ffn={self._lean_ffn_enabled}",
            f"recompute_stops_at_up_proj={self._recompute_values_unused}",
        )

    def _expert_activation(self, tokens: torch.Tensor) -> torch.Tensor:
        """Autocast off: its relu2 squares, which autocast returns in fp32, and ``grouped_mm`` casts nothing back."""
        with torch.amp.autocast("cuda", enabled=False):
            if self._fused_relu2 and tokens.is_cuda:
                return relu_squared(tokens)
            return self.act_fn(tokens)

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        return proj(self._expert_activation(proj(x, "up_proj")), "down_proj")

    def _glu_combine_name(self) -> str:
        return "none (gateless)"

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._expert_activation(gate_up)

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 from the router's bf16 weight, as ``NemotronHTopkRouter`` computes them."""
        with torch.amp.autocast("cuda", enabled=False):
            weight = self.gate.weight
            if (
                nemotron_tc_router_enabled()
                and flat.is_cuda
                and flat.dim() == 2
                and flat.dtype == torch.bfloat16
                and weight.dtype == torch.bfloat16
            ):
                return sigmoid_topk.router_logits(flat, weight)
            return F.linear(flat.float(), weight.float())

    def route_tokens_to_experts(self, router_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The eager routing's values through :func:`halo.kernels.sigmoid_topk.sigmoid_topk` where it applies: plain
        top-k (one group), no routing replay armed, and the selection biases :meth:`_selection_scores` would add."""
        if (
            nemotron_fused_routing_enabled()
            and self.n_group <= 1
            and self._forced_topk_indices is None
            and sigmoid_topk.supports(router_logits, self.top_k)
        ):
            target = self._native_balancing_target()
            if target is not None or not self._native_balancing_attr or self._native_slot_absence_is_legal():
                native = getattr(*target) if target is not None else None
                if native is not None and native.dtype != torch.float32:
                    native = native.float()
                transient = self._transient_balancing_bias(router_logits)
                return sigmoid_topk.sigmoid_topk(
                    router_logits,
                    None if native is None else native.contiguous(),
                    None if transient is None else transient.float().contiguous(),
                    self.top_k,
                    bool(self.norm_topk_prob),
                    self.routed_scaling_factor,
                    self._TOPK_WEIGHT_NORM_EPS,
                )
        return super().route_tokens_to_experts(router_logits)

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        """In a checkpoint recompute, first start the combine's backward beside the recompute (see
        :meth:`DeepEPDispatcher.prelaunch_combine_backward`): it reads only the block output's gradient."""
        if self._early_combine_backward and self.training:
            scope = active_recompute_scope()
            grads = scope.output_grads if scope is not None and scope.is_recompute else None
            grad = grads[0] if grads else None
            if (
                isinstance(grad, torch.Tensor)
                and grad.shape == hidden_states.shape
                and grad.dtype == hidden_states.dtype
                and grad.is_contiguous()
            ):
                self.dispatcher.prelaunch_combine_backward(self, grad.view(-1, grad.shape[-1]))
        if early_grad_reducer.armed and self.training and torch.is_grad_enabled() and hidden_states.requires_grad:
            # The input's gradient is complete once the router's, the shared expert's and the dispatch's backward have
            # run, each parameter's gradient accumulated before it: this layer's router and replicated gradients are
            # then final for the step, and their all-reduce may start.
            hidden_states.register_hook(self._hand_over_dp_averaged_grads)
        return super().forward(hidden_states, **kwargs)

    def _hand_over_dp_averaged_grads(self, _grad: torch.Tensor) -> None:
        early_grad_reducer.add_layer([param for _name, param in self._dp_averaged_named_params() if param.requires_grad])

    def _skips_recompute_output(self) -> bool:
        """Inside a checkpoint recompute whose values past the up projections nothing reads."""
        if not self._recompute_values_unused:
            return False
        scope = active_recompute_scope()
        return scope is not None and scope.is_recompute

    def _replays_combined_value(self) -> bool:
        return not self._recompute_values_unused

    def _runs_lean_routed_ffn(self, on_cuda: bool, dtype: torch.dtype) -> bool:
        """Bf16 experts through the plain grouped GEMM: no expert TP, adapters or low-precision format."""
        return (
            self._lean_ffn_enabled
            and on_cuda
            and self._use_grouped_mm
            and self.expert_tp_size == 1
            and not self._expert_lora_attrs
            and (self._lowp is None or not self._lowp.enabled)
            and dtype in _LEAN_DTYPES
            and self.up_proj.dtype == dtype
            and self.down_proj.dtype == dtype
        )

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        if not (tokens.dtype == output_dtype and self._runs_lean_routed_ffn(tokens.is_cuda, output_dtype)):
            return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(
            experts, weights, self.experts_per_rank, counts
        )
        divisor = self.__dict__.get("_expert_grad_divisor")
        if divisor is None:
            divisor = self.__dict__["_expert_grad_divisor"] = self._resolve_expert_grad_divisor()
        return lean_routed_ffn(
            tokens,
            sorted_weights.to(output_dtype),
            self.up_proj,
            self.down_proj,
            sorted_token_idx,
            inv_map,
            offs,
            skip_output=self._skips_recompute_output(),
            weight_grad_scale=1.0 / divisor,
            wire_width=self._wire_width(),
        )

    def _wire_width(self) -> int:
        """The DeepEP transport's padded row width where it pads (``HALO_EP_WIRE_OUTPUT``): the routed node then
        writes its output and its rows' gradient at that width and the transport skips its padding copy; else 0."""
        if self.ep_size <= 1 or not ep_wire_output_enabled():
            return 0
        return int(getattr(getattr(self.dispatcher, "backend", None), "wire_width", 0) or 0)

    def _resolve_expert_grad_divisor(self) -> int:
        """The data-parallel divide the post-backward sweep owes this rank's expert gradients, where it is that
        divide alone (one EP group, no replicas to sum) and a power of two, which the lean node's backward then applies
        inside its kernel; else 1, and the sweep divides. The gradients are the same bits either way."""
        config = self.ep_config
        if not config.runs_post_backward_sweep or config.sweep_reduces_across_replicas:
            return 1
        divisor = config.stage_world_size // config.expert_tp_size
        return divisor if divisor >= 1 and divisor & (divisor - 1) == 0 else 1

    def prescaled_expert_params(self, divisor: int) -> list[nn.Parameter]:
        latched = self.__dict__.get("_expert_grad_divisor")
        if latched is None or latched == 1:
            return []
        if latched != divisor:
            raise RuntimeError(
                f"{type(self).__name__} divides its expert gradients by {latched} in the backward, and the "
                f"post-backward sweep asks for {divisor}: the two read different EP topologies."
            )
        return [self.up_proj, self.down_proj]

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        super()._warm_expert_gemm(device, dtype, hidden)
        if not self._runs_lean_routed_ffn(device.type == "cuda", dtype):
            return
        # The two tiles torch's grouped GEMM picks between, as the eager warm-up above runs them.
        for rows_per_expert in (1, GROUPED_MM_SMALL_TILE_DIM + 1):
            warm_lean_routed_ffn(
                self.up_proj, self.down_proj, rows_per_expert, self.top_k, dtype, wire_width=self._wire_width()
            )

    def _shared_expert_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shared = getattr(self, self._shared_expert_attr)
        if not self._runs_lean_shared_ffn(shared, hidden_states):
            return shared(hidden_states)
        return lean_dense_ffn(
            hidden_states, shared.up_proj.weight, shared.down_proj.weight, skip_output=self._skips_recompute_output()
        )

    def _runs_lean_shared_ffn(self, shared: nn.Module, hidden_states: torch.Tensor) -> bool:
        """A bias-free ``relu²`` MLP of two plain ``nn.Linear`` in the hidden state's bf16."""
        if not (self._lean_ffn_enabled and hidden_states.is_cuda and hidden_states.dtype in _LEAN_DTYPES):
            return False
        static = self.__dict__.get("_lean_shared_ffn")
        if static is None:
            up, down = getattr(shared, "up_proj", None), getattr(shared, "down_proj", None)
            static = (
                type(up) is nn.Linear
                and type(down) is nn.Linear
                and up.bias is None
                and down.bias is None
                and is_relu_squared_activation(getattr(shared, "act_fn", None))
            )
            self.__dict__["_lean_shared_ffn"] = static
        return static and shared.up_proj.weight.dtype == hidden_states.dtype == shared.down_proj.weight.dtype
