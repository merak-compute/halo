"""Shadow experts: under expert parallelism, a lightly loaded rank computes part of a hot expert's tokens with a copy of
that expert's weights for the step, and hands the weight gradient of what it computed back to the expert's owner.
(From the fleet's j000063, agent-1.)

Routing loads the ranks of an EP group very unevenly layer by layer (gpt-oss-20b at ep8 on UltraChat: the busiest rank
of a layer holds 1.87x the mean token-expert pairs on average, up to 2.7x, as single experts draw up to 7x the mean
expert's tokens), and every rank waits for the busiest one at each MoE layer's combine, forward and backward. Ownership
does not move: every expert's parameters stay on, and are stepped by, the rank that owns them. Per step and MoE layer:

- Each rank counts, per expert, the tokens it routes (its *source* counts). At the next step's start the counts are
  all-gathered and every rank computes the same plan (:func:`plan_layer`): greedily, the busiest rank's heaviest expert
  hands the tokens of some source ranks (the helper's own first) to the least loaded rank with a free slot, as long as
  that lowers the busier of the two. With one slot per rank this took the busiest rank from 1.87x to 1.18x the mean on
  the next step's routing.
- The owner sends the expert's current weights and biases to the helper (one all-to-all per layer on a group of its
  own, issued at the step's start and waited on by the layer's stream before its dispatch).
- A source rank maps each of its routed (token, expert) slots to a *virtual* expert: the owner's slot, or the helper's
  shadow slot for a moved source. DeepEP dispatches over ``ep_size x (experts_per_rank + 1)`` virtual experts, so each
  rank receives its own experts' tokens and its shadow slot's.
- The helper computes its shadow slot's tokens with the same per-token math (matmul in bf16, bias added after, the
  family's activation); the combine sums every slot's weighted output into its token as before.
- After the backward (and the deferred expert weight gradients), the helper sends the shadow weights' and biases'
  gradients to the owner, which adds them to its experts' gradients before the clip reads them.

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


def shadow_batched_moves() -> bool:
    """Whether a step's planned weights, and their gradients back, move in one all-to-all over every layer rather
    than one a layer (48 collectives a step on gpt-oss-20b, each with its own buffers and launches on a host the
    device waits for at the step's start); ``HALO_EP_SHADOW_BATCHED_MOVES=0`` moves them a layer at a time."""
    return env_flag("HALO_EP_SHADOW_BATCHED_MOVES", True)


def shadow_group_layers() -> int:
    """Consecutive layers whose shadow weights move in one all-to-all under batched moves
    (``HALO_EP_SHADOW_GROUP_LAYERS``; 0, the default: every layer's in one). Groups of 6 measured the same as one
    (8x H200, 16,384 tokens a rank: 950 against 949 ms a step)."""
    return env_int("HALO_EP_SHADOW_GROUP_LAYERS", 0)


def shadow_min_gain_rows() -> int:
    """Rows a move must take off the busiest rank to be planned (``HALO_EP_SHADOW_MIN_GAIN_ROWS``). A move costs its
    expert's weights one way and their gradient back, ~0.2 ms a layer on 8x H200 (30 ms a step over 151 moves), and a
    row less on the busiest rank saves ~236 ns of every rank's wait (94 forward, 142 backward): 850 rows break even.
    At 16,384 tokens a rank that drops the last one or two of ~6.3 moves a layer, at 4,096 the last two or three."""
    return max(0, env_int("HALO_EP_SHADOW_MIN_GAIN_ROWS", 1000))


def plan_layer(
    src: list[list[int]], experts_per_rank: int, min_gain: int = 0
) -> list[tuple[int, int, tuple[int, ...]]]:
    """``src[j][e]``: tokens source rank ``j`` routed to expert ``e``. Returns ``(expert, helper, sources)`` moves, at
    most one per helper (one slot each) and per expert: the busiest rank's heaviest unmoved expert hands the tokens of
    ``sources`` (the helper's own first, then the other ranks in order) to the least loaded rank with a free slot,
    taking the source count that minimizes the busier of the two; it stops when no move lowers it by more than
    ``min_gain`` rows. Deterministic, so every rank computes the same plan."""
    ranks = len(src)
    num_experts = len(src[0])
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
        # The batched gradient return under way: (work, receive, send, arriving).
        self._returning = None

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
            if (
                layer.expert_start != self.rank * self.experts_per_rank
                or self.num_experts != self.size * self.experts_per_rank
            ):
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
        # outside any step that repeats). ``HALO_EP_SHADOW_OWN_GROUP=1`` makes one.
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
            self._returning = None
            return
        self._ensure_group(self.layers[0])
        device = counted[0].stats.device
        local = torch.stack([state.stats for state in self.states])
        gathered = torch.empty((self.size, *local.shape), dtype=local.dtype, device=device)
        dist.all_gather_into_tensor(gathered, local.contiguous(), group=self.group)
        # The last step's counts, as they are: on recorded routing (8x H200, 16,384 tokens a rank, sequential
        # batches) a plan from them leaves the busiest rank at 1.12x the mean on the next step, one kept a second,
        # third and fourth step 1.14 / 1.16 / 1.18, one from an exponential average of the counts 1.18 to 1.25.
        # (Moves sized to the row, a share of a source's slots, were replayed and run too: 1.14 against 1.12, since a
        # helper filled only to the mean wastes its one slot.)
        counts = gathered.cpu().tolist()
        min_gain = shadow_min_gain_rows()
        for index, state in enumerate(self.states):
            src = [counts[j][index] for j in range(self.size)]
            state.stats = None
            state.plan = plan_layer(src, self.experts_per_rank, min_gain)
            state.table = self._table(state.plan, device)
            state.shadow, state.work, state.keep = None, None, []
        self._returning = None
        self._send_planned_weights()
        self.active_step = True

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

    def _send_weights(self, layer, state: _LayerState) -> None:
        if not state.plan:
            return
        params = self._expert_tensors(layer)
        epr = self.experts_per_rank
        shapes = [tuple(p.shape[1:]) for p in params]
        numels = [int(torch.Size(s).numel()) for s in shapes]
        packed = sum(numels)
        dtype, device = params[0].dtype, params[0].device
        send_parts, in_splits, out_splits = [], [0] * self.size, [0] * self.size
        receive_from = None
        for expert, helper, _sources in sorted(state.plan, key=lambda move: move[1]):
            owner = expert // epr
            if owner == self.rank:
                local = expert - self.rank * epr
                send_parts.extend(p[local].reshape(-1) for p in params)
                in_splits[helper] += packed
            if helper == self.rank:
                out_splits[owner] += packed
                receive_from = (expert, owner)
        with torch.no_grad():
            send = torch.cat(send_parts) if send_parts else torch.empty(0, dtype=dtype, device=device)
        receive = torch.empty(sum(out_splits), dtype=dtype, device=device)
        state.work = dist.all_to_all_single(
            receive, send, output_split_sizes=out_splits, input_split_sizes=in_splits, group=self.group, async_op=True
        )
        state.keep = [send, receive]
        if receive_from is not None:
            # One-expert banks, ``[1, ...]`` as the layer's own ``[E, ...]`` parameters.
            views, offset = [], 0
            for shape, numel in zip(shapes, numels, strict=True):
                views.append(receive[offset : offset + numel].view((1, *shape)).detach().requires_grad_(True))
                offset += numel
            state.shadow = (receive_from[0], receive_from[1], views)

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

    def end_step(self) -> None:
        """COLLECTIVE over the shadow group: return every shadow's weight and bias gradients to their owners, which add
        them to their experts' gradients."""
        if not self.active_step:
            return
        if shadow_batched_moves():
            self.start_returns()
            self.active_step = False
            self._finish_returns()
            return
        self.active_step = False
        epr = self.experts_per_rank
        pending = []
        for index, state in enumerate(self.states):
            if not state.plan:
                continue
            layer = self.layers[index]
            params = self._expert_tensors(layer)
            numels = [int(torch.Size(p.shape[1:]).numel()) for p in params]
            packed = sum(numels)
            dtype, device = params[0].dtype, params[0].device
            in_splits, out_splits = [0] * self.size, [0] * self.size
            send = torch.empty(0, dtype=dtype, device=device)
            if state.shadow is not None:
                expert, owner, leaves = state.shadow
                with torch.no_grad():
                    send = torch.cat(
                        [
                            (leaf.grad if leaf.grad is not None else torch.zeros_like(leaf)).reshape(-1).to(dtype)
                            for leaf in leaves
                        ]
                    )
                in_splits[owner] = packed
            arriving = []
            for expert, helper, _sources in sorted(state.plan, key=lambda move: move[1]):
                if expert // epr == self.rank:
                    out_splits[helper] += packed
                    arriving.append(expert - self.rank * epr)
            receive = torch.empty(sum(out_splits), dtype=dtype, device=device)
            work = dist.all_to_all_single(
                receive,
                send,
                output_split_sizes=out_splits,
                input_split_sizes=in_splits,
                group=self.group,
                async_op=True,
            )
            pending.append((work, receive, send, params, numels, packed, arriving))
            state.shadow, state.keep, state.table = None, [], None
        with torch.no_grad():
            for work, receive, _send, params, numels, packed, arriving in pending:
                work.wait()
                for slot, local in enumerate(arriving):
                    offset = slot * packed
                    for param, numel in zip(params, numels, strict=True):
                        part = receive[offset : offset + numel].view(param.shape[1:])
                        offset += numel
                        if param.grad is None:
                            param.grad = torch.zeros_like(param)
                        param.grad[local].add_(part.to(param.grad.dtype))

    # ---- batched moves: one all-to-all a step each way instead of one a layer -------------------------------------
    #
    # A buffer holds, per peer rank in rank order, that peer's experts in layer order. A pair of ranks shares at most
    # one move a layer (a helper has one slot), so both ends walk the layers in order and need no index beside it.

    def _send_planned_weights(self) -> None:
        """Start moving every planned expert's weights to its helper."""
        if not shadow_batched_moves():
            for index, state in enumerate(self.states):
                self._send_weights(self.layers[index], state)
            return
        # One all-to-all for the whole step, or one per group of consecutive layers (the fleet's j000120 / j000148 move
        # theirs in groups of 6): a layer's dispatch then waits for its own group's weights only.
        size = shadow_group_layers()
        size = len(self.states) if size <= 0 else size
        for start in range(0, len(self.states), size):
            self._send_group(range(start, min(start + size, len(self.states))))

    def _send_group(self, indices) -> None:
        """COLLECTIVE: one all-to-all moving the planned experts' weights of layers ``indices`` to their helpers."""
        epr = self.experts_per_rank
        outgoing: list[list[torch.Tensor]] = [[] for _ in range(self.size)]
        in_splits, out_splits = [0] * self.size, [0] * self.size
        incoming, planned = [], []
        dtype = device = None
        for index in indices:
            state = self.states[index]
            if not state.plan:
                continue
            planned.append(state)
            params = self._expert_tensors(self.layers[index])
            shapes = [tuple(p.shape[1:]) for p in params]
            numels = [int(torch.Size(s).numel()) for s in shapes]
            packed = sum(numels)
            dtype, device = params[0].dtype, params[0].device
            for expert, helper, _sources in state.plan:
                owner = expert // epr
                if owner == self.rank:
                    local = expert - self.rank * epr
                    outgoing[helper].extend(p[local].reshape(-1) for p in params)
                    in_splits[helper] += packed
                if helper == self.rank:
                    out_splits[owner] += packed
                    incoming.append((state, expert, owner, shapes, numels, packed))
        if not planned:
            return
        with torch.no_grad():
            parts = [part for peer in outgoing for part in peer]
            send = torch.cat(parts) if parts else torch.empty(0, dtype=dtype, device=device)
        receive = torch.empty(sum(out_splits), dtype=dtype, device=device)
        work = dist.all_to_all_single(
            receive, send, output_split_sizes=out_splits, input_split_sizes=in_splits, group=self.group, async_op=True
        )
        for state in planned:
            state.work, state.keep = work, [send, receive]
        cursor = [sum(out_splits[:peer]) for peer in range(self.size)]
        for state, expert, owner, shapes, numels, packed in incoming:
            offset = cursor[owner]
            cursor[owner] += packed
            views = []
            for shape, numel in zip(shapes, numels, strict=True):
                views.append(receive[offset : offset + numel].view((1, *shape)).detach().requires_grad_(True))
                offset += numel
            state.shadow = (expert, owner, views)

    def start_returns(self) -> None:
        """COLLECTIVE over the shadow group, on every rank at the same point (the backward done, this rank's shadow
        gradients complete: ``ExpertGradQueue.run_shadow``): start every shadow's gradients back to their owners in
        one all-to-all, so they travel while the rank's own queued gradients run. :meth:`end_step` waits for them and
        adds them. (The order is the fleet's j000148, agent-0.) Only with batched moves."""
        if not self.active_step or self._returning is not None or not shadow_batched_moves():
            return
        epr = self.experts_per_rank
        outgoing: list[list[torch.Tensor]] = [[] for _ in range(self.size)]
        in_splits, out_splits = [0] * self.size, [0] * self.size
        arriving = []
        dtype = device = None
        with torch.no_grad():
            for index, state in enumerate(self.states):
                if not state.plan:
                    continue
                params = self._expert_tensors(self.layers[index])
                numels = [int(torch.Size(p.shape[1:]).numel()) for p in params]
                packed = sum(numels)
                dtype, device = params[0].dtype, params[0].device
                if state.shadow is not None:
                    _expert, owner, leaves = state.shadow
                    outgoing[owner].extend(
                        (leaf.grad if leaf.grad is not None else torch.zeros_like(leaf)).reshape(-1).to(dtype)
                        for leaf in leaves
                    )
                    in_splits[owner] += packed
                for expert, helper, _sources in state.plan:
                    if expert // epr == self.rank:
                        out_splits[helper] += packed
                        arriving.append((params, numels, packed, helper, expert - self.rank * epr))
                state.shadow, state.keep, state.table = None, [], None
            if dtype is None:
                # No layer planned a move, on any rank: nothing to exchange.
                self._returning = (None, None, None, [], out_splits)
                return
            parts = [part for peer in outgoing for part in peer]
            send = torch.cat(parts) if parts else torch.empty(0, dtype=dtype, device=device)
            receive = torch.empty(sum(out_splits), dtype=dtype, device=device)
            work = dist.all_to_all_single(
                receive, send, output_split_sizes=out_splits, input_split_sizes=in_splits, group=self.group, async_op=True
            )
            self._returning = (work, receive, send, arriving, out_splits)

    def _finish_returns(self) -> None:
        """Wait for the return :meth:`start_returns` issued and add what arrived to this rank's experts' gradients."""
        returning, self._returning = self._returning, None
        if returning is None or returning[0] is None:
            return
        work, receive, _send, arriving, out_splits = returning
        work.wait()
        with torch.no_grad():
            cursor = [sum(out_splits[:peer]) for peer in range(self.size)]
            for params, numels, packed, helper, local in arriving:
                offset = cursor[helper]
                cursor[helper] += packed
                for param, numel in zip(params, numels, strict=True):
                    part = receive[offset : offset + numel].view(param.shape[1:])
                    offset += numel
                    if param.grad is None:
                        param.grad = torch.zeros_like(param)
                    param.grad[local].add_(part.to(param.grad.dtype))


_SHADOW = ShadowExperts()


def shadow_experts() -> ShadowExperts:
    return _SHADOW
