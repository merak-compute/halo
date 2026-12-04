"""EP layer for Gemma-4 routed experts (the router is in the parent decoder layer)."""

from __future__ import annotations

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.env import env_flag
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.grouped_mm import GROUPED_MM_SMALL_TILE_DIM
from halo.kernels.lean_glu_ffn import lean_gelu_ffn, lean_gelu_ffn_serves, warm_lean_gelu_ffn
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.models.moe.family_specs import GEMMA4


def gemma4_lean_ffn_enabled() -> bool:
    """``HALO_GEMMA4_LEAN_FFN=1`` runs the routed experts as one autograd node instead of the eager chain of gather,
    GEMMs, GLU and unpermute. Off by default: bit-equal and ~2 GiB lighter at 8,192 tokens a rank, but no faster."""
    return env_flag("HALO_GEMMA4_LEAN_FFN", False)


class EPGemma4MoELayer(EPMoELayerBase):
    """EP layer for ``Gemma4TextExperts``. Gemma4 inlines MoE compute in its decoder layer, so only the experts are
    replaced; the sibling router stays FSDP-managed and bf16 (fp32 would reach DeepEP's bf16-only combine).

    With ``HALO_GEMMA4_LEAN_FFN=1`` bf16 routed experts on the plain grouped GEMM run as one autograd node
    (``halo/kernels/lean_glu_ffn.py``), whose backward also applies the data-parallel divide the post-backward sweep
    owes the expert gradients where that divide is a power of two."""

    HF_MODULE_NAMES = ("Gemma4TextExperts",)
    FAMILY = GEMMA4

    # The router is a sibling module in the decoder layer, so only expert grad-sync hooks register.
    _ROUTER_ATTR = None

    @classmethod
    def _find_experts_container(cls, layer: nn.Module) -> nn.Module:
        """The wrapped module is itself the expert container."""
        return layer

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        """No-op: the sibling ``Gemma4TextRouter`` passes the routing decision in already made."""

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Match ``Gemma4TextExperts.forward``: tokens are already flat ``[B*S, H]``."""
        return self._dispatch_compute_combine(
            hidden_states, top_k_index.long(), top_k_weights.float(), hidden_states.dtype
        )

    def _runs_lean_ffn(self, tokens: torch.Tensor, output_dtype: torch.dtype) -> bool:
        """The fused tanh-GeGLU experts in bf16 through the plain grouped GEMM: no expert TP, adapters or
        low-precision format."""
        combine = self._fused_glu_mul
        return (
            gemma4_lean_ffn_enabled()
            and self._use_grouped_mm
            and self._stores_fused_glu
            and self.expert_tp_size == 1
            and not self._expert_lora_attrs
            and (self._lowp is None or not self._lowp.enabled)
            and isinstance(combine, GluCombine)
            and combine.name == "gelu_tanh"
            and fused_glu_enabled()
            and tokens.dtype == output_dtype
            and lean_gelu_ffn_serves(tokens, self.gate_up_proj, self.down_proj)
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
        lean = self._runs_lean_ffn(tokens, output_dtype)
        # Which path made this step's expert gradients, for the sweep's divide (prescaled_expert_params).
        self.__dict__["_lean_ffn_ran"] = lean
        if not lean:
            return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(
            experts, weights, self.experts_per_rank, counts
        )
        return lean_gelu_ffn(
            tokens,
            sorted_weights.to(output_dtype),
            self.gate_up_proj,
            self.down_proj,
            sorted_token_idx,
            inv_map,
            offs,
            weight_grad_scale=1.0 / self._expert_grad_divisor(),
            wire_width=self._wire_width(),
        )

    def _wire_width(self) -> int:
        """The DeepEP transport's padded row width where it pads (``HALO_EP_WIRE_OUTPUT``): the lean node then writes
        its output and its rows' gradient at that width and the transport skips its padding copy; else 0."""
        if self.ep_size <= 1 or not env_flag("HALO_EP_WIRE_OUTPUT", True):
            return 0
        return int(getattr(getattr(self.dispatcher, "backend", None), "wire_width", 0) or 0)

    def _expert_grad_divisor(self) -> int:
        """The data-parallel divide the post-backward sweep owes this rank's expert gradients, where it is that divide
        alone (one EP group, no replicas to sum) and a power of two, which the lean node's backward then applies
        inside its kernel; else 1, and the sweep divides. The gradients are the same bits either way. Latched."""
        divisor = self.__dict__.get("_latched_expert_grad_divisor")
        if divisor is None:
            config = self.ep_config
            divisor = 1
            if config.runs_post_backward_sweep and not config.sweep_reduces_across_replicas:
                candidate = config.stage_world_size // config.expert_tp_size
                if candidate >= 1 and candidate & (candidate - 1) == 0:
                    divisor = candidate
            self.__dict__["_latched_expert_grad_divisor"] = divisor
        return divisor

    def prescaled_expert_params(self, divisor: int) -> list[nn.Parameter]:
        latched = self.__dict__.get("_latched_expert_grad_divisor")
        if latched is None or latched == 1 or not self.__dict__.get("_lean_ffn_ran", False):
            return []
        if latched != divisor:
            raise RuntimeError(
                f"{type(self).__name__} divides its expert gradients by {latched} in the backward, and the "
                f"post-backward sweep asks for {divisor}: the two read different EP topologies."
            )
        return [self.gate_up_proj, self.down_proj]

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        # The routing width the lean node's reduce is compiled for, which the GEMM warm-up below is not handed.
        self.__dict__["_warm_top_k"] = top_k
        super()._warm_expert_kernels(device, dtype, hidden, top_k)

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        super()._warm_expert_gemm(device, dtype, hidden)
        probe = torch.zeros((1, hidden), device=device, dtype=dtype)
        top_k = self.__dict__.get("_warm_top_k")
        if top_k is None or not self._runs_lean_ffn(probe, dtype):
            return
        # The two tiles torch's grouped GEMM picks between, as the eager warm-up above runs them.
        for rows_per_expert in (1, GROUPED_MM_SMALL_TILE_DIM + 1):
            warm_lean_gelu_ffn(self.gate_up_proj, self.down_proj, rows_per_expert, top_k, self._wire_width())
