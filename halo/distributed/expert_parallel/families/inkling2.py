"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import inkling2_fused_kernels_enabled
from halo.kernels.fused_glu import GluCombine
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP

# Both saturating tails of either softcap, both signs, zero and near-zero.
_COMBINE_PROBE = (-200.0, -30.0, -8.0, -1.0, -0.5, -1e-3, 0.0, 1e-3, 0.5, 1.0, 8.0, 30.0, 200.0)


def _resolve_softcapped_combine(act_fn: nn.Module):
    """The fused kernel pair for ``Inkling2SoftcappedSwiGLU`` (``softcap(gate) * sigmoid(gate) * softcap(up)`` in fp32,
    rounded once to the operands' dtype), latched only where its eager form reproduces ``act_fn`` bit for bit on a
    probe; else the module's own ``forward``, a dozen eager fp32 ops per expert call."""
    gate_cap = getattr(getattr(act_fn, "gate_softcap", None), "softcap", None)
    up_cap = getattr(getattr(act_fn, "up_softcap", None), "softcap", None)
    if not inkling2_fused_kernels_enabled() or gate_cap is None or up_cap is None:
        return act_fn.forward
    try:
        combine = GluCombine.softcapped_silu(float(gate_cap), float(up_cap))
        probe = torch.tensor(_COMBINE_PROBE, dtype=torch.float32)
        gate, up = probe.repeat_interleave(probe.numel()), probe.repeat(probe.numel())
        with torch.no_grad():
            matches = torch.equal(act_fn(gate, up), combine._eager(gate, up))
            matches = matches and torch.equal(
                act_fn(gate.to(torch.bfloat16), up.to(torch.bfloat16)),
                combine._eager(gate.to(torch.bfloat16), up.to(torch.bfloat16)),
            )
    except Exception:  # noqa: BLE001 — an activation the probe cannot run keeps its own forward
        return act_fn.forward
    return combine if matches else act_fn.forward


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine. The latch takes the bound ``forward``: assigning
        the module would register it as a submodule and leave the class-level ``None`` latch in place."""
        self.act_fn = experts.act_fn
        self._fused_glu_mul = _resolve_softcapped_combine(experts.act_fn)


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
