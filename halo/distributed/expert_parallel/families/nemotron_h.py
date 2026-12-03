"""EP layer for Nemotron-H MoE: gateless experts on a latent, which is what travels between the ranks."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import fused_relu_squared_enabled, nemotron_lean_ffn_enabled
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
            return F.linear(flat.float(), self.gate.weight.float())

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        routed = super()._dispatch_compute_combine(self.fc1_latent_proj(flat), experts, weights, input_dtype)
        return self.fc2_latent_proj(routed)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [("fc1_latent_proj", self.fc1_latent_proj), ("fc2_latent_proj", self.fc2_latent_proj)]
        )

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
        )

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
            warm_lean_routed_ffn(self.up_proj, self.down_proj, rows_per_expert, self.top_k, dtype)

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
