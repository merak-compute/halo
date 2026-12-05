"""Shadow experts: under expert parallelism, a lightly loaded rank computes part of a hot expert's tokens with a copy of
that expert's weights for the step, and hands the weight gradient of what it computed back to the expert's owner.
(From the fleet's j000063, j000080 and j000120, agent-1.)

Routing loads the ranks of an EP group very unevenly layer by layer (gpt-oss-20b at ep8 on UltraChat: the busiest rank
of a layer holds 1.87x the mean token-expert pairs on average, up to 2.7x, as single experts draw up to 7x the mean
expert's tokens), and every rank waits for the busiest one at each MoE layer's combine, forward and backward. Ownership
does not move: every expert's parameters stay on, and are stepped by, the rank that owns them. Per step and MoE layer:

- Each rank counts, per expert, the tokens it routes (its *source* counts). At the next step's start the counts are
  all-gathered and every rank computes the same plan (:func:`plan_layer`): greedily, the busiest rank's heaviest expert
  hands the tokens of some source ranks (the helper's own first) to the least loaded rank with a free slot, as long as
  that lowers the busier of the two. With one slot per rank this took the busiest rank from 1.87x to 1.18x the mean on
  the next step's routing.
- The owner sends the expert's current weights and biases to the helper (one all-to-all per group of layers on a group
  of its own, issued at the step's start and waited on by the layer's stream before its dispatch).
- A source rank maps each of its routed (token, expert) slots to a *virtual* expert: the owner's slot, or the helper's
  shadow slot for a moved source. DeepEP dispatches over ``ep_size x (experts_per_rank + 1)`` virtual experts, so each
  rank receives its own experts' tokens and its shadow slot's.
- The helper computes its shadow slot's tokens with the same per-token math (matmul in bf16, bias added after, the
  family's activation); the combine sums every slot's weighted output into its token as before.
- After the backward, the helper sends the shadow weights' and biases' gradients to the owner, which adds them to its
  experts' gradients before the clip reads them.

The step's parameters, the tokens each expert sees and every per-token result are the same as without shadows; the
sums differ only in rounding order (an expert's weight gradient is two partial GEMMs added in bf16, the combine sums a
token's slots from other ranks). ``HALO_EP_SHADOW_EXPERTS=0`` turns it off; it runs from
``HALO_EP_SHADOW_MIN_TOKENS`` tokens per rank, below which a step is bound by the host rather than the busiest rank."""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist

from halo.env import env_flag, env_int
from halo.kernels.histogram import sync_free_bincount

logger = logging.getLogger(__name__)

# Shadow slots per rank. One reached 1.18x against two's 1.17x on recorded routing, and a single slot's weights are a
# plain matrix, so its tokens take cuBLAS matmuls rather than a second grouped GEMM.
SHADOW_SLOTS = 1


def shadow_experts_enabled() -> bool:
    return env_flag("HALO_EP_SHADOW_EXPERTS", True)


def shadow_min_tokens() -> int:
    return env_int("HALO_EP_SHADOW_MIN_TOKENS", 4096)


def shadow_group_layers() -> int:
    """Consecutive layers whose shadow weights move in one all-to-all, and whose gradients return in one. Per layer,
    the 48 collectives of a 24-layer step each spun on their peers (63 ms of SendRecv kernels a step at 16,384 tokens
    a rank, against the ~20 ms the bytes take). (From the fleet's j000120, agent-1.)"""
    return env_int("HALO_EP_SHADOW_GROUP_LAYERS", 6)


def shadow_min_gain_rows() -> int:
    """Rows a move must take off the busier of its two ranks to be planned (``HALO_EP_SHADOW_MIN_GAIN_ROWS``): a
    shadow costs its expert's weights one way and their gradient back whatever it saves, which the fleet's j000122
    (agent-2) put at ~850 rows' worth on 8x H200. Measured here: 4096x1 313 -> 309 ms at 3,000, 8192x1 532 -> 535 at
    5,000."""
    return max(0, env_int("HALO_EP_SHADOW_MIN_GAIN_ROWS", 1000))


def plan_layer(src: list[list[int]], experts_per_rank: int) -> list[tuple[int, int, tuple[int, ...]]]:
    """``src[j][e]``: tokens source rank ``j`` routed to expert ``e``. Returns ``(expert, helper, sources)`` moves, at
    most one per helper (one slot each) and per expert: the busiest rank's heaviest unmoved expert hands the tokens of
    ``sources`` (the helper's own first, then the other ranks in order) to the least loaded rank with a free slot,
    taking the source count that minimizes the busier of the two; it stops when no move lowers it. Deterministic, so
    every rank computes the same plan."""
    ranks = len(src)
    num_experts = len(src[0])
    min_gain = shadow_min_gain_rows()
    totals = [sum(src[j][e] for j in range(ranks)) for e in range(num_experts)]
    load = [sum(totals[r * experts_per_rank : (r + 1) * experts_per_rank]) for r in range(ranks)]
    free = [SHADOW_SLOTS] * ranks
    moved: set[int] = set()
    plan: list[tuple[int, int, tuple[int, ...]]] = []
    for _ in range(ranks * SHADOW_SLOTS):
        home = max(range(ranks), key=lambda r: (load[r], -r))
        candidates = [e for e in range(home * experts_per_rank, (home + 1) * experts_per_rank) if e not in moved]
        helpers = [r for r in range(ranks) if r != home and free[r] > 0]
        if not candidates or not helpers:
            break
        expert = max(candidates, key=lambda e: (totals[e], -e))
        helper = min(helpers, key=lambda r: (load[r], r))
        order = [helper] + [j for j in range(ranks) if j != helper]
        best, best_k, acc = max(load[home], load[helper]), 0, 0
        # At most every source but one, so the owner keeps some of its expert's tokens.
        for k in range(1, ranks):
            acc += src[order[k - 1]][expert]
            worst = max(load[home] - acc, load[helper] + acc)
            if worst < best:
                best, best_k = worst, k
        if best_k == 0 or max(load[home], load[helper]) - best <= min_gain:
            break
        sources = tuple(sorted(order[:best_k]))
        moving = sum(src[j][expert] for j in sources)
        load[home] -= moving
        load[helper] += moving
        free[helper] -= 1
        moved.add(expert)
        plan.append((expert, helper, sources))
    return plan


class _LayerState:
    """One MoE layer's plan for the step and the tensors it moves."""

    def __init__(self) -> None:
        self.stats: torch.Tensor | None = None
        self.plan: list[tuple[int, int, tuple[int, ...]]] = []
        self.table: torch.Tensor | None = None
        # This rank's shadow expert, as leaves whose gradients go back to the owner: (expert, owner, tensors).
        self.shadow: tuple[int, int, list[torch.Tensor]] | None = None
        self.work = None
        self.keep: list[torch.Tensor] = []


class ShadowExperts:
    """The process's shadow-expert state across its EP layers, in the order their first forward ran."""

    def __init__(self) -> None:
        self.layers: list = []
        self.states: list[_LayerState] = []
        self.group = None
        self.rank = 0
        self.size = 1
        self.experts_per_rank = 0
        self.num_experts = 0
        self.active_step = False
        # Gradient returns under way, by group position: (work, receive, send, numels, packed, arriving).
        self.returns: dict = {}

    # ---- set-up -------------------------------------------------------------------------------------------------

    def register(self, layer) -> int:
        index = getattr(layer, "_shadow_index", None)
        if index is None:
            index = len(self.layers)
            layer._shadow_index = index
            self.layers.append(layer)
            self.states.append(_LayerState())
            self.experts_per_rank = layer.experts_per_rank
            self.num_experts = layer.num_experts
            self.rank = layer.ep_rank
            self.size = layer.ep_size
            if layer.expert_start != self.rank * self.experts_per_rank or self.num_experts != self.size * self.experts_per_rank:
                raise RuntimeError(
                    f"shadow experts: EP rank {self.rank} of {self.size} owns experts from {layer.expert_start} of "
                    f"{self.num_experts}, not a contiguous {self.experts_per_rank} per rank; set "
                    f"HALO_EP_SHADOW_EXPERTS=0"
                )
        return index

    def _ensure_group(self, layer) -> None:
        if self.group is not None:
            return
        base = layer.ep_config.dispatch_ep_group
        ranks = dist.get_process_group_ranks(base)
        # The EP group's own communicator by default: every rank issues its collectives and these in one order, and a
        # group made here would set up a second communicator on the step the shadows start (seconds on every rank,
        # outside any step that repeats). ``HALO_EP_SHADOW_OWN_GROUP=1`` makes one. (From the fleet's j000122, agent-2.)
        self.group = dist.new_group(ranks=ranks) if env_flag("HALO_EP_SHADOW_OWN_GROUP", False) else base
        if dist.get_rank(group=self.group) != self.rank or len(ranks) != self.size:
            raise RuntimeError(
                f"shadow experts: group rank {dist.get_rank(group=self.group)} of {len(ranks)} is not EP rank "
                f"{self.rank} of {self.size}; set HALO_EP_SHADOW_EXPERTS=0"
            )

    @property
    def virtual_per_rank(self) -> int:
        return self.experts_per_rank + SHADOW_SLOTS

    @property
    def virtual_experts(self) -> int:
        return self.size * self.virtual_per_rank

    # ---- per step -----------------------------------------------------------------------------------------------

    def begin_step(self) -> None:
        """COLLECTIVE over the shadow group, on every rank at the same point (the step's start): plan every layer that
        counted its routing last step, and start moving the planned experts' weights."""
        self.active_step = False
        counted = [state for state in self.states if state.stats is not None]
        if not counted or len(counted) != len(self.states):
            for state in self.states:
                state.stats, state.plan, state.table, state.shadow, state.work, state.keep = None, [], None, None, None, []
            self.returns = {}
            return
        self._ensure_group(self.layers[0])
        device = counted[0].stats.device
        local = torch.stack([state.stats for state in self.states])
        gathered = torch.empty((self.size, *local.shape), dtype=local.dtype, device=device)
        dist.all_gather_into_tensor(gathered, local.contiguous(), group=self.group)
        counts = gathered.cpu().tolist()
        for index, state in enumerate(self.states):
            src = [counts[j][index] for j in range(self.size)]
            state.stats = None
            state.plan = plan_layer(src, self.experts_per_rank)
            state.table = self._table(state.plan, device)
            state.shadow, state.work, state.keep = None, None, []
        self.returns = {}
        for group in self._groups():
            self._send_weights(group)
        self.active_step = True

    def _groups(self) -> list[list[int]]:
        """Layers whose weights move in one collective, and whose gradients return in one: few large messages, which
        every rank reaches at about the same time, instead of one small one per layer that each spins on its peers."""
        size = max(1, shadow_group_layers())
        return [list(range(start, min(start + size, len(self.states)))) for start in range(0, len(self.states), size)]

    def _table(self, plan, device) -> torch.Tensor:
        """This source rank's map from an expert to its virtual expert."""
        epr, vpr = self.experts_per_rank, self.virtual_per_rank
        table = [(e // epr) * vpr + e % epr for e in range(self.num_experts)]
        for expert, helper, sources in plan:
            if self.rank in sources:
                table[expert] = helper * vpr + epr
        return torch.tensor(table, dtype=torch.long, device=device)

    @staticmethod
    def _expert_tensors(layer) -> list[torch.Tensor]:
        """The layer's per-expert weights and biases in the shadow layout's order."""
        names = ("gate_proj_gmm", "up_proj_gmm", "down_proj", "gate_proj_gmm_bias", "up_proj_gmm_bias", "down_proj_bias")
        return [getattr(layer, name) for name in names]

    def _send_weights(self, group: list[int]) -> None:
        """COLLECTIVE: one all-to-all moving the planned experts' weights of the ``group``'s layers. Sends are ordered by
        helper rank, then layer; receives by owner rank, then layer, which is the order each owner sends them in."""
        if not any(self.states[index].plan for index in group):
            return
        epr = self.experts_per_rank
        params0 = self._expert_tensors(self.layers[group[0]])
        shapes = [tuple(p.shape[1:]) for p in params0]
        numels = [int(torch.Size(s).numel()) for s in shapes]
        packed = sum(numels)
        dtype, device = params0[0].dtype, params0[0].device
        to_helper: list[list[tuple[int, int]]] = [[] for _ in range(self.size)]
        from_owner: list[list[tuple[int, int]]] = [[] for _ in range(self.size)]
        for index in group:
            for expert, helper, _sources in self.states[index].plan:
                owner = expert // epr
                if owner == self.rank:
                    to_helper[helper].append((index, expert - self.rank * epr))
                if helper == self.rank:
                    from_owner[owner].append((index, expert))
        with torch.no_grad():
            parts = [
                p[local].reshape(-1)
                for helper in range(self.size)
                for index, local in to_helper[helper]
                for p in self._expert_tensors(self.layers[index])
            ]
            send = torch.cat(parts) if parts else torch.empty(0, dtype=dtype, device=device)
        in_splits = [len(entries) * packed for entries in to_helper]
        out_splits = [len(entries) * packed for entries in from_owner]
        receive = torch.empty(sum(out_splits), dtype=dtype, device=device)
        work = dist.all_to_all_single(
            receive, send, output_split_sizes=out_splits, input_split_sizes=in_splits, group=self.group, async_op=True
        )
        for index in group:
            self.states[index].work = work
            self.states[index].keep = [send, receive]
        offset = 0
        for owner in range(self.size):
            for index, expert in from_owner[owner]:
                # One-expert banks, ``[1, ...]`` as the layer's own ``[E, ...]`` parameters.
                views = []
                for shape, numel in zip(shapes, numels, strict=True):
                    views.append(receive[offset : offset + numel].view((1, *shape)).detach().requires_grad_(True))
                    offset += numel
                self.states[index].shadow = (expert, owner, views)

    def record(self, index: int, experts: torch.Tensor) -> None:
        """Count this rank's routed slots per expert for the next step's plan."""
        with torch.no_grad():
            counts = sync_free_bincount(experts.reshape(-1), self.num_experts, dtype=torch.long)
            state = self.states[index]
            state.stats = counts if state.stats is None else state.stats + counts

    def route(self, index: int, experts: torch.Tensor) -> torch.Tensor:
        """The virtual experts of this rank's routed slots, after the layer's weights arrived on its stream."""
        state = self.states[index]
        if state.work is not None:
            state.work.wait()
            state.work = None
        epr, vpr = self.experts_per_rank, self.virtual_per_rank
        if state.table is None:
            return experts // epr * vpr + experts % epr
        return state.table[experts]

    def shadow_of(self, index: int):
        return self.states[index].shadow

    def return_layer(self, index: int) -> None:
        """At layer ``index``'s dispatch backward: if it is its group's first layer (the group's last in the backward),
        start returning the group's shadow gradients (:meth:`_return_group`). Every rank reaches this point for every
        layer in the same order; :meth:`start_returns` and :meth:`end_step` return any group the backward did not.
        Only for shadow gradients computed inside their nodes; queued ones are returned once the backward is done."""
        if not self.active_step or index >= len(self.states):
            return
        for position, group in enumerate(self._groups()):
            if group[0] == index:
                self._return_group(position, group)
                return

    def _return_group(self, position: int, group: list[int]) -> None:
        """COLLECTIVE: one all-to-all returning the ``group``'s shadow weight and bias gradients to their owners. Sends
        are ordered by owner rank, then layer; receives by helper rank, then layer."""
        if position in self.returns or not any(self.states[index].plan for index in group):
            return
        epr = self.experts_per_rank
        params0 = self._expert_tensors(self.layers[group[0]])
        numels = [int(torch.Size(p.shape[1:]).numel()) for p in params0]
        packed = sum(numels)
        dtype, device = params0[0].dtype, params0[0].device
        to_owner: list[list[list[torch.Tensor]]] = [[] for _ in range(self.size)]
        from_helper: list[list[tuple[int, int]]] = [[] for _ in range(self.size)]
        for index in group:
            state = self.states[index]
            if state.shadow is not None:
                _expert, owner, leaves = state.shadow
                to_owner[owner].append(leaves)
            for expert, helper, _sources in state.plan:
                if expert // epr == self.rank:
                    from_helper[helper].append((index, expert - self.rank * epr))
        with torch.no_grad():
            parts = [
                (leaf.grad if leaf.grad is not None else torch.zeros_like(leaf)).reshape(-1).to(dtype)
                for owner in range(self.size)
                for leaves in to_owner[owner]
                for leaf in leaves
            ]
            send = torch.cat(parts) if parts else torch.empty(0, dtype=dtype, device=device)
        in_splits = [len(entries) * packed for entries in to_owner]
        out_splits = [len(entries) * packed for entries in from_helper]
        receive = torch.empty(sum(out_splits), dtype=dtype, device=device)
        work = dist.all_to_all_single(
            receive, send, output_split_sizes=out_splits, input_split_sizes=in_splits, group=self.group, async_op=True
        )
        arriving = [entry for helper in range(self.size) for entry in from_helper[helper]]
        self.returns[position] = (work, receive, send, numels, packed, arriving)
        for index in group:
            state = self.states[index]
            state.shadow, state.keep, state.table = None, [], None

    def start_returns(self) -> None:
        """COLLECTIVE over the shadow group: start every return the backward has not (in group order, as every rank
        does), once this rank's shadow gradients are complete; :meth:`end_step` waits for them."""
        if not self.active_step:
            return
        for position, group in enumerate(self._groups()):
            self._return_group(position, group)

    def end_step(self) -> None:
        """COLLECTIVE over the shadow group: return what has not been (in group order, as every rank does), wait for
        every return, and add the shadows' gradients to their experts' gradients."""
        if not self.active_step:
            return
        for position, group in enumerate(self._groups()):
            self._return_group(position, group)
        self.active_step = False
        pending, self.returns = list(self.returns.values()), {}
        with torch.no_grad():
            for work, receive, _send, numels, packed, arriving in pending:
                work.wait()
                for slot, (index, local) in enumerate(arriving):
                    offset = slot * packed
                    for param, numel in zip(self._expert_tensors(self.layers[index]), numels, strict=True):
                        part = receive[offset : offset + numel].view(param.shape[1:])
                        offset += numel
                        if param.grad is None:
                            param.grad = torch.zeros_like(param)
                        param.grad[local].add_(part.to(param.grad.dtype))


_SHADOW = ShadowExperts()


def shadow_experts() -> ShadowExperts:
    return _SHADOW
