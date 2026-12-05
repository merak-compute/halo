"""GptOss's routed-expert FFN over expert-sorted tokens as one autograd node, and the queue that moves its expert
weight gradients off the path every rank waits on.

The eager path (``EPGptOssMoELayer._grouped_expert_ffn`` between ``MoEGatherPermute`` and ``MoEWeightedUnpermute``) runs
three grouped GEMMs with an expert-bias gather and add after each, the clamped SwiGLU, and on the way back six grouped
GEMMs, three one-hot bias GEMMs and the two gradient paths' add. Here the same values are computed with the bias adds
inside the neighbouring kernels (each sum rounded to the half dtype as the eager add rounds it), the weighted unpermute
writing the combine's wire-width rows directly, and the backward's two input-gradient paths summed inside the
gather-reduce: the same roundings in fewer passes over the routed rows. Outputs and every gradient match the eager
chain bit for bit (8x H200, in training and on synthetic rows).

Under expert parallelism every rank's backward meets the others at each MoE layer's DeepEP calls, and gpt-oss routes
unevenly: at ep8 the busiest rank of a layer holds 1.9x the mean token-expert pairs (up to 2.6x) while every rank's
total over the 24 layers is within 9% of the mean (8x H200, 16,384 tokens a rank). What a rank must bring to the
combine is its tokens' gradient; its experts' weight gradients (half the backward's GEMM work) can wait. They are
queued in :class:`ExpertGradQueue`, which runs them where the rank would otherwise idle: before a layer's backward
combine, for as long as that layer's forward combine waited on the busiest rank (measured by the dispatcher), and
after the backward for what is left.

The GEMMs on the path the ranks wait on (forward, and the backward's input gradients) run per expert on cuBLAS where
the host knows each expert's row count: the same bits as torch's grouped GEMM and 10-19% faster on a loaded rank (H200,
bf16, 2,880-wide experts), with no read of the offsets back to the host. Two things make that hold. cuBLAS plans a
row count it has not seen for ~0.2 ms on the host unless it is a multiple of 16, and for a group of a few rows it
picks a kernel that rounds otherwise (an expert's 16 rows came back 3e-3 off, and its weight gradient with them: on
gpt-oss-20b that moved the step-2 loss by 1%). So each expert's GEMM takes its rows rounded up to :data:`_ROW_BUCKET`:
the extra rows are the next expert's (overwritten by its own GEMM, which follows) or the slack every row tensor is
allocated with. The weight gradients stay on torch's grouped GEMM, whose sums over a few rows are the eager path's."""

from __future__ import annotations

import contextlib
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.env import env_flag, env_float, ep_beside_transfer

_BLOCK_H = 1024
# Rows an expert's GEMM is rounded up to, and the slack rows each row tensor carries for the last expert's.
_ROW_BUCKET = 256
# A weight-gradient GEMM's time per routed row and weight element, for the queue's budget (H200: 1.8 ms for 65,536
# rows of a 2,880 x 2,880 expert).
_MS_PER_ROW_ELEMENT = 2.8e-5 / (2880 * 2880)
# A weight gradient runs per expert on cuBLAS when its largest group holds more than this many times the mean group's
# rows (the grouped GEMM's time grows with its largest group, cuBLAS's with the rows alone; they cross near 1.4), from
# this many rows in all. ``HALO_GPTOSS_FFN_DW_SKEW=0`` keeps every one on the grouped GEMM.
_DW_SKEW = env_float("HALO_GPTOSS_FFN_DW_SKEW", 1.4)
_DW_MIN_ROWS = 16384
# Prints the queue's side-stream counters at its fourth and sixth flush (``HALO_EP_BESIDE_DEBUG=1``).
_BESIDE_DEBUG = env_flag("HALO_EP_BESIDE_DEBUG", False)


@triton.jit
def _rnd(x):
    """``x`` rounded to bf16 (nearest, ties to even) and back, by the hardware conversion behind inline assembly: a
    ``to(bf16).to(fp32)`` pair may be folded away by the compiler."""
    half = tl.inline_asm_elementwise("cvt.rn.bf16.f32 $0, $1;", "=h,f", [x], dtype=tl.bfloat16, is_pure=True, pack=1)
    return half.to(tl.float32)


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bias_fwd_kernel(
    gate_ptr,
    up_ptr,
    gate_bias_ptr,
    up_bias_ptr,
    expert_ptr,
    out_ptr,
    n_rows,
    width,
    alpha,
    limit,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    """``(clamp(up + bu) + 1) * clamp(gate + bg) * sigmoid(alpha * clamp(gate + bg))`` per row, each row's biases read
    by its expert id and each sum rounded to bf16 first, as the eager bias add leaves it."""
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        in_rows = row < n_rows
        mask = col_mask & in_rows
        expert = tl.load(expert_ptr + row, mask=in_rows, other=0).to(tl.int64)
        gate = tl.load(gate_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        gate = _rnd(gate + tl.load(gate_bias_ptr + expert * width + cols, mask=mask, other=0.0).to(tl.float32))
        up = _rnd(up + tl.load(up_bias_ptr + expert * width + cols, mask=mask, other=0.0).to(tl.float32))
        up_g = tl.minimum(tl.maximum(up, -limit), limit) + 1.0
        gate_a = tl.minimum(gate, limit)
        glu = gate_a * tl.sigmoid(gate_a * alpha)
        tl.store(out_ptr + row * width + cols, glu * up_g, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _glu_bias_bwd_kernel(
    gate_ptr,
    up_ptr,
    gate_bias_ptr,
    up_bias_ptr,
    expert_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    alpha,
    limit,
    BLOCK_M: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.program_id(1) * BLOCK_M + tl.arange(0, BLOCK_M)
    col_mask = cols < width
    for r in tl.static_range(ROWS):
        row = row0 + r
        in_rows = row < n_rows
        mask = col_mask & in_rows
        expert = tl.load(expert_ptr + row, mask=in_rows, other=0).to(tl.int64)
        gate = tl.load(gate_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        gate = _rnd(gate + tl.load(gate_bias_ptr + expert * width + cols, mask=mask, other=0.0).to(tl.float32))
        up = _rnd(up + tl.load(up_bias_ptr + expert * width + cols, mask=mask, other=0.0).to(tl.float32))
        dout = tl.load(dout_ptr + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        up_g = tl.minimum(tl.maximum(up, -limit), limit) + 1.0
        gate_a = tl.minimum(gate, limit)
        s = tl.sigmoid(gate_a * alpha)
        glu = gate_a * s
        dglu = s + gate_a * alpha * s * (1.0 - s)
        # As in torch, the bound itself is inside the clamp's pass-through interval.
        up_in = tl.where((up >= -limit) & (up <= limit), 1.0, 0.0)
        gate_in = tl.where(gate <= limit, 1.0, 0.0)
        tl.store(dgate_ptr + row * width + cols, dout * up_g * dglu * gate_in, mask=mask)
        tl.store(dup_ptr + row * width + cols, dout * glu * up_in, mask=mask)


@triton.jit(do_not_specialize=["n_src"])
def _unpermute_bias_fwd_kernel(
    src_ptr,
    bias_ptr,
    expert_ptr,
    weight_ptr,
    inv_map_ptr,
    out_ptr,
    n_src,
    hidden,
    out_stride,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """``out[r] = sum_k w[j] * round(src[j] + bias[expert[j]])`` over ``j = inv_map[r, k] < n_src``, written at row
    stride ``out_stride`` with zeros past ``hidden``."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        valid = src_row < n_src
        mask = col_mask & valid
        expert = tl.load(expert_ptr + src_row, mask=valid, other=0).to(tl.int64)
        vals = tl.load(src_ptr + src_row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        vals = _rnd(vals + tl.load(bias_ptr + expert * hidden + cols, mask=mask, other=0.0).to(tl.float32))
        acc += vals * tl.load(weight_ptr + src_row, mask=valid, other=0.0).to(tl.float32)
    tl.store(out_ptr + row * out_stride + cols, acc, mask=cols < out_stride)


@triton.jit(do_not_specialize=["grad_out_stride"])
def _unpermute_bias_bwd_kernel(
    grad_out_ptr,
    src_ptr,
    bias_ptr,
    expert_ptr,
    weight_ptr,
    token_idx_ptr,
    grad_expert_ptr,
    grad_weight_ptr,
    hidden,
    grad_out_stride,
    BLOCK_H: tl.constexpr,
):
    """One program per sorted row j: ``grad_expert[j] = w[j] * grad_out[tok[j]]`` and
    ``grad_w[j] = <grad_out[tok[j]], round(src[j] + bias[expert[j]])>``."""
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(token_idx_ptr + row).to(tl.int64)
    weight = tl.load(weight_ptr + row).to(tl.float32)
    expert = tl.load(expert_ptr + row).to(tl.int64)
    dot = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * grad_out_stride + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(grad_expert_ptr + row * hidden + cols, grad * weight, mask=mask)
        y = tl.load(src_ptr + row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        y = _rnd(y + tl.load(bias_ptr + expert * hidden + cols, mask=mask, other=0.0).to(tl.float32))
        dot += grad * y
    tl.store(grad_weight_ptr + row, tl.sum(dot, axis=0))


@triton.jit(do_not_specialize=["n_src"])
def _gather_reduce_pair_kernel(
    a_ptr, b_ptr, inv_map_ptr, out_ptr, n_src, hidden, out_stride, TOP_K: tl.constexpr, BLOCK_H: tl.constexpr
):
    """``out[r] = sum_k round(a[j] + b[j])`` over ``j = inv_map[r, k] < n_src``, written at row stride ``out_stride``
    with zeros past ``hidden``."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    col_mask = cols < hidden
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        src_row = tl.load(inv_map_ptr + row * TOP_K + k)
        mask = col_mask & (src_row < n_src)
        a = tl.load(a_ptr + src_row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + src_row * hidden + cols, mask=mask, other=0.0).to(tl.float32)
        acc += _rnd(a + b)
    tl.store(out_ptr + row * out_stride + cols, acc, mask=cols < out_stride)


def _glu_launch(n_rows: int, width: int) -> tuple[tuple[int, int], dict]:
    """As ``fused_glu._glu_launch``."""
    block_m, rows = (1024, 4) if width <= 1024 else (512, 8)
    return (triton.cdiv(n_rows, rows), triton.cdiv(width, block_m)), {"BLOCK_M": block_m, "ROWS": rows}


@dataclass
class ExpertFFNPlan:
    """What one call of :func:`gptoss_expert_ffn` needs beside its tensors. ``counts`` are the host-side rows per local
    expert, with which the GEMMs the ranks wait on run per expert (None: torch's grouped GEMM serves them);
    ``out_stride`` is the row stride the output is written at (the hidden width, or the wire width DeepEP pads rows
    to), ``grad_stride`` likewise for the tokens' gradient; ``queue`` takes the weight gradients (None: computed in
    the node)."""

    alpha: float
    limit: float
    counts: tuple[int, ...] | None
    out_stride: int
    grad_stride: int
    queue: ExpertGradQueue | None = None
    # Whether a shadow slot's weight gradients may go to the queue too (their return to the owner then follows the
    # backward; ``halo/kernels/gptoss_shadow_ffn.py``).
    defer_shadow: bool = False


class _Task:
    """A queued gradient: ``run`` computes it whole, or (``job`` set) it is one expert's piece of a weight gradient."""

    __slots__ = ("cost_ms", "nbytes", "run", "shadow", "job", "expert")

    def __init__(self, cost_ms: float, nbytes: int, run: Callable[[], None] | None, shadow: bool = False, job=None, expert: int = -1):
        self.cost_ms, self.nbytes, self.run, self.shadow, self.job, self.expert = cost_ms, nbytes, run, shadow, job, expert


class _WeightGradJob:
    """One weight's gradient ``x[e]^T @ grad[e]`` per expert, set as ``target.grad`` once complete. ``counts`` are the
    rows per expert from row ``first`` on; with them the job can be queued expert by expert, each piece a cuBLAS GEMM
    that fits a short wait or the span of a DeepEP transfer (on a side stream), and writes its slice of one output. A
    job no piece of which has run is computed whole (:func:`_weight_grad`: the grouped GEMM, or cuBLAS on uneven
    groups); the bits are the same either way. ``offs`` is None for a group that is no parameter's (a shadow slot's)."""

    __slots__ = ("target", "x", "grad", "offs", "first", "counts", "n_rows", "out", "pending")

    def __init__(self, target, x, grad, offs, first: int, counts: tuple[int, ...] | None, n_rows: int):
        self.target, self.x, self.grad, self.offs, self.first = target, x, grad, offs, first
        self.counts, self.n_rows = counts, n_rows
        self.out = None
        self.pending = set() if counts is None else {expert for expert, count in enumerate(counts) if count}

    def pieces(self) -> list[tuple[int, int]]:
        """``(expert, rows)`` of the pieces this job can be queued as; none when it only runs whole."""
        if self.counts is None or not self.pending:
            return []
        if self.offs is not None and sum(self.counts) < _DW_MIN_ROWS:
            return []
        return [(expert, self.counts[expert]) for expert in sorted(self.pending)]

    def _finish(self, value: torch.Tensor) -> None:
        self.target.grad = value
        self.x = self.grad = self.offs = self.out = None

    def run_rest(self) -> None:
        """What is left of the job, on the current stream."""
        if self.x is None:
            return
        if self.out is None and self.offs is not None:
            self._finish(_weight_grad(self.x, self.grad, self.offs, self.n_rows, self.counts))
            return
        for expert in sorted(self.pending):
            self.run_piece(expert)

    def run_piece(self, expert: int, side=None, main=None) -> None:
        """One expert's GEMM into its slice of the output, on the current stream; ``side`` names it when it is not the
        stream the operands were made on (``main``), so the allocator keeps each tensor until both are done with it."""
        if self.x is None or expert not in self.pending:
            return
        counts = self.counts
        if self.out is None:
            out = torch.empty((len(counts), self.x.shape[1], self.grad.shape[1]), device=self.x.device, dtype=self.x.dtype)
            for other, count in enumerate(counts):
                if not count:
                    out[other].zero_()
            if side is not None:
                out.record_stream(main)
            self.out = out
        if side is not None:
            self.x.record_stream(side)
            self.grad.record_stream(side)
            self.out.record_stream(side)
        start = self.first + sum(counts[:expert])
        stop = start + counts[expert]
        torch.mm(self.x[start:stop].t(), self.grad[start:stop], out=self.out[expert])
        self.pending.discard(expert)
        if not self.pending:
            self._finish(self.out)


class ExpertGradQueue:
    """Expert weight and bias gradients a backward left for later: each task computes one parameter's gradient and
    sets its ``.grad``. Within :func:`expert_grad_scope` only; outside it nothing is admitted and the node computes
    its gradients in place."""

    def __init__(self) -> None:
        self.byte_budget = 0
        self.fill = 0.0
        self.beside = 0.0
        self.held = 0
        self.tasks: deque[_Task] = deque()
        self.eligible: frozenset[int] | set[int] = frozenset()
        self._side_streams: dict[int, torch.cuda.Stream] = {}
        # The end of the last batch launched on the side stream, and whether the main stream has yet to wait for it.
        self._side_event = None
        self._side_dirty = False
        # Pieces launched beside a transfer; transfers found over on return; transfers skipped on a busy side stream.
        self.beside_stats = [0, 0, 0]
        self._flushes = 0

    def admits(self, params) -> bool:
        """Every one of ``params`` is one of the scope's leaf parameters with no gradient yet and no hook, under a
        first-order backward: its gradient can then be written straight to ``.grad`` with what ``AccumulateGrad`` would
        have left there."""
        if not self.byte_budget or torch.is_grad_enabled():
            return False
        for param in params:
            if id(param) not in self.eligible or not (param.is_leaf and param.requires_grad) or param.grad is not None:
                return False
            if param._backward_hooks or getattr(param, "_post_accumulate_grad_hooks", None):
                return False
        return True

    def admits_leaves(self, leaves) -> bool:
        """As :meth:`admits` for a shadow slot's weights, which are leaves of the step and no parameters of the scope:
        each takes its gradient straight in ``.grad`` when it has none yet and no hook."""
        if not self.byte_budget or torch.is_grad_enabled():
            return False
        return all(
            leaf.is_leaf and leaf.requires_grad and leaf.grad is None and not leaf._backward_hooks for leaf in leaves
        )

    def defer(self, cost_ms: float, nbytes: int, run: Callable[[], None], shadow: bool = False) -> None:
        self.tasks.append(_Task(cost_ms, nbytes, run, shadow))
        self.held += nbytes
        self._hold_to_budget()

    def defer_weight_grad(self, job: _WeightGradJob, nbytes: int, shadow: bool = False) -> None:
        """Queue ``job`` expert by expert where it can run so, else whole; ``nbytes`` is charged to its first task."""
        elements = job.x.shape[1] * job.grad.shape[1]
        pieces = job.pieces()
        if pieces:
            for position, (expert, rows) in enumerate(pieces):
                cost = 0.03 + _MS_PER_ROW_ELEMENT * rows * elements
                self.tasks.append(_Task(cost, nbytes if position == 0 else 0, None, shadow, job, expert))
        else:
            cost = 0.05 + _MS_PER_ROW_ELEMENT * job.n_rows * elements
            self.tasks.append(_Task(cost, nbytes, job.run_rest, shadow))
        self.held += nbytes
        self._hold_to_budget()

    def _hold_to_budget(self) -> None:
        while self.held > self.byte_budget and self.tasks:
            self._run(self.tasks.popleft())

    def _run(self, task: _Task, whole: bool = False, side=None, main=None) -> None:
        """Run ``task`` on the current stream: a piece as its job's remainder under ``whole``, else alone."""
        self.held -= task.nbytes
        if task.job is None:
            task.run()
        elif whole:
            task.job.run_rest()
        else:
            task.job.run_piece(task.expert, side, main)

    def run_shadow(self) -> None:
        """Run the queued gradients of shadow slots, oldest first, and keep the rest: the shadows' gradients travel to
        their owners while what is left runs."""
        if not any(task.shadow for task in self.tasks):
            self.sync_side()
            return
        tasks, self.tasks = self.tasks, deque()
        with torch.no_grad():
            for task in tasks:
                if task.shadow:
                    self._run(task, whole=True)
                else:
                    self.tasks.append(task)
        self.sync_side()

    def run_for(self, slack_ms: float) -> None:
        """Run the queued tasks, oldest first, that fit in ``slack_ms`` scaled by the scope's fill factor."""
        budget = slack_ms * self.fill
        if budget <= 0.0 or not self.tasks:
            return
        kept: deque[_Task] = deque()
        while self.tasks:
            task = self.tasks.popleft()
            if task.cost_ms <= budget:
                budget -= task.cost_ms
                self._run(task)
            else:
                kept.append(task)
                if budget < 0.05:
                    break
        kept.extend(self.tasks)
        self.tasks = kept

    def mark_beside(self):
        """Before a DeepEP transfer goes out in the backward: the point of the current stream at which the queued
        pieces' operands are complete, for :meth:`run_beside` once the transfer is under way; None when there is
        nothing to launch."""
        if self.beside <= 0.0 or not self.tasks:
            return None
        mark = torch.cuda.Event()
        mark.record()
        return mark

    def run_beside(self, span_ms: float, mark) -> None:
        """Right after a DeepEP transfer of about ``span_ms`` went out in the backward: launch queued weight-gradient
        pieces worth the scope's ``beside`` share of it on a side stream. The transfer's kernel holds a tenth of the
        device's SMs (14 of an H200's 132 at ep8) and the rest idle for its span, so the pieces run beside it instead
        of after the backward. Launched after the transfer's kernel, they take the SMs it leaves; launched before it,
        a GEMM's grid is dealt out first and the transfer waits behind it (measured: no gain). Nothing goes out when
        the call that launched the transfer waited for it, nor while the last batch is still running: what overruns a
        transfer shares the device with the rank's own next kernels."""
        budget = span_ms * self.beside
        if mark is None or budget <= 0.0 or not self.tasks:
            return
        main = torch.cuda.current_stream()
        under_way = torch.cuda.Event()
        under_way.record(main)
        if under_way.query():
            self.beside_stats[1] += 1
            return
        if self._side_event is not None:
            if not self._side_event.query():
                self.beside_stats[2] += 1
                return
            self._side_event = None
        device = torch.cuda.current_device()
        side = self._side_streams.get(device)
        if side is None:
            side = self._side_streams[device] = torch.cuda.Stream(device=device)
        kept: deque[_Task] = deque()
        launched = False
        while self.tasks:
            task = self.tasks.popleft()
            if task.job is not None and task.cost_ms <= budget:
                if not launched:
                    # The pieces' operands are what the main stream had made before the transfer.
                    side.wait_event(mark)
                    launched = True
                budget -= task.cost_ms
                self.beside_stats[0] += 1
                with torch.cuda.stream(side):
                    self._run(task, side=side, main=main)
            else:
                kept.append(task)
                if budget < 0.1:
                    break
        kept.extend(self.tasks)
        self.tasks = kept
        if launched:
            event = torch.cuda.Event()
            event.record(side)
            self._side_event = event
            self._side_dirty = True

    def sync_side(self) -> None:
        """Make the current stream wait for what the side stream was given, before anything reads those gradients."""
        if not self._side_dirty:
            return
        self._side_dirty = False
        self._side_event = None
        side = self._side_streams.get(torch.cuda.current_device())
        if side is not None:
            torch.cuda.current_stream().wait_stream(side)

    def flush(self) -> None:
        pending = len(self.tasks)
        with torch.no_grad():
            while self.tasks:
                self._run(self.tasks.popleft(), whole=True)
        self.sync_side()
        if _BESIDE_DEBUG and self.byte_budget:
            self._flushes += 1
            if self._flushes in (4, 6):
                print(f"beside-debug flush={self._flushes} stats={self.beside_stats} pending={pending}", flush=True)

    def discard(self) -> None:
        """Drop what is pending. A task sets its parameter's gradient only when it runs, so none is left half made."""
        self.tasks.clear()
        self.held = 0
        self.sync_side()


EXPERT_GRAD_QUEUE = ExpertGradQueue()


@contextlib.contextmanager
def expert_grad_scope(byte_budget: int, fill: float, parameter_ids):
    """Within the scope, a backward through :func:`gptoss_expert_ffn` leaves the weight and bias gradients of the leaf
    parameters with ``parameter_ids`` to :data:`EXPERT_GRAD_QUEUE` and returns only its tokens' and gate weights'
    gradients; the scope's exit runs what is still queued. For parameters whose ``.grad`` nothing reads before the exit
    (an EP layer's experts, synced after the backward; not an FSDP2 group's, reduced inside it). ``byte_budget`` bounds
    the operands kept alive (0: nothing is queued), ``fill`` scales the wait a rank fills before a backward combine. An
    exception discards what is pending."""
    queue = EXPERT_GRAD_QUEUE
    previous = queue.byte_budget, queue.fill, queue.eligible, queue.beside
    queue.byte_budget, queue.fill, queue.eligible = max(0, int(byte_budget)), float(fill), parameter_ids
    queue.beside = ep_beside_transfer() if queue.byte_budget else 0.0
    try:
        yield
    except BaseException:
        queue.discard()
        raise
    else:
        queue.flush()
    finally:
        queue.byte_budget, queue.fill, queue.eligible, queue.beside = previous


def _bucketed_slices(counts: tuple[int, ...]):
    """``(expert, start, stop)`` per expert with rows, ``stop`` past its last row by what rounds its rows up to
    :data:`_ROW_BUCKET`."""
    start = 0
    for expert, count in enumerate(counts):
        if count:
            yield expert, start, start + -(-count // _ROW_BUCKET) * _ROW_BUCKET
        start += count


def _gemm(x: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor, counts: tuple[int, ...] | None) -> torch.Tensor:
    """``x [P(+slack), K]`` (rows stacked by expert) times ``weight [E, K, N]``, over as many rows as ``x`` has."""
    if counts is None:
        return F.grouped_mm(x, weight, offs=offs)
    out = torch.empty((x.shape[0], weight.shape[2]), device=x.device, dtype=x.dtype)
    # In expert order: an expert's rounded-up rows reach into the next one's, whose own GEMM then overwrites them.
    for expert, start, stop in _bucketed_slices(counts):
        torch.mm(x[start:stop], weight[expert], out=out[start:stop])
    return out


def _gemm_input_grad(
    grad: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor, counts: tuple[int, ...] | None
) -> torch.Tensor:
    """``grad [P(+slack), N]`` times each expert's ``weight[e].T``."""
    if counts is None:
        return F.grouped_mm(grad, weight.transpose(-2, -1), offs=offs)
    out = torch.empty((grad.shape[0], weight.shape[1]), device=grad.device, dtype=grad.dtype)
    for expert, start, stop in _bucketed_slices(counts):
        torch.mm(grad[start:stop], weight[expert].t(), out=out[start:stop])
    return out


def _skewed(counts: tuple[int, ...]) -> bool:
    """Whether the largest group is past :data:`_DW_SKEW` times the mean one, from :data:`_DW_MIN_ROWS` rows in all."""
    total = sum(counts)
    return _DW_SKEW > 0.0 and total >= _DW_MIN_ROWS and max(counts) * len(counts) > _DW_SKEW * total


def _weight_grad(
    x: torch.Tensor, grad: torch.Tensor, offs: torch.Tensor, n_rows: int, counts: tuple[int, ...] | None = None
) -> torch.Tensor:
    """``x[e]^T @ grad[e]`` per expert over the ``n_rows`` routed rows, on torch's grouped GEMM as the eager path, or
    with the rows per expert known and uneven, per expert on cuBLAS: the same bits at every group size in this form (1
    to 3,000 rows and the training sizes, H200), and where the grouped GEMM takes 1.84 ms for groups of 30,000, 20,000,
    10,000 and 5,536 rows against 1.53 for four of 16,384, cuBLAS takes 1.69 and 1.67."""
    if counts is None or not _skewed(counts):
        return F.grouped_mm(x[:n_rows].transpose(-2, -1), grad[:n_rows], offs=offs)
    out = torch.empty((len(counts), x.shape[1], grad.shape[1]), device=x.device, dtype=x.dtype)
    start = 0
    for expert, count in enumerate(counts):
        if count:
            torch.mm(x[start : start + count].t(), grad[start : start + count], out=out[expert])
        else:
            out[expert].zero_()
        start += count
    return out


def _bias_grads(
    expert_ids: torch.Tensor, num_experts: int, grads: tuple[torch.Tensor, ...], n_rows: int
) -> tuple[torch.Tensor, ...]:
    """``onehot(expert_ids) @ grad`` per gradient, as ``MoEExpertBiasGather``'s backward sums them."""
    onehot = (torch.arange(num_experts, device=expert_ids.device).unsqueeze(1) == expert_ids).to(grads[0].dtype)
    return tuple(onehot @ grad[:n_rows] for grad in grads)


class _GptOssExpertFFN(torch.autograd.Function):
    """``tokens [R, H]`` (any row stride), the gate weights of the expert-sorted slots ``weights [P]``, the experts'
    ``[E, H, M]`` gate and up and ``[E, M, H]`` down weights with their ``[E, M]`` / ``[E, H]`` biases, and the sort's
    ``token_idx [P]``, ``expert_ids [P]``, ``offs [E]`` and ``inv_map [R, top_k]``; returns ``[R, plan.out_stride]``."""

    @staticmethod
    def forward(ctx, tokens, weights, w_gate, w_up, w_down, b_gate, b_up, b_down, token_idx, expert_ids, offs, inv_map, plan):
        counts = plan.counts
        n_out, top_k = inv_map.shape
        n_rows = token_idx.shape[0]
        hidden, width = w_gate.shape[1], w_gate.shape[2]
        if counts is None:
            x = tokens.index_select(0, token_idx)
        else:
            # Slack rows for the last expert's rounded-up GEMM; what they hold is never read back.
            x = torch.empty((n_rows + _ROW_BUCKET, hidden), device=tokens.device, dtype=tokens.dtype)
            torch.index_select(tokens, 0, token_idx, out=x[:n_rows])
        gate = _gemm(x, w_gate, offs, counts)
        up = _gemm(x, w_up, offs, counts)
        act = torch.empty_like(gate)
        grid, tile = _glu_launch(n_rows, width)
        _glu_bias_fwd_kernel[grid](
            gate, up, b_gate, b_up, expert_ids, act, n_rows, width, plan.alpha, plan.limit, **tile
        )
        down = _gemm(act, w_down, offs, counts)
        out = torch.empty((n_out, plan.out_stride), device=x.device, dtype=x.dtype)
        _unpermute_bias_fwd_kernel[(n_out, triton.cdiv(plan.out_stride, _BLOCK_H))](
            down, b_down, expert_ids, weights, inv_map, out, n_rows, hidden, plan.out_stride, TOP_K=top_k,
            BLOCK_H=_BLOCK_H,
        )
        ctx.save_for_backward(
            x, gate, up, act, down, weights, w_gate, w_up, w_down, b_gate, b_up, b_down, token_idx, expert_ids, offs,
            inv_map,
        )
        ctx.plan = plan
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (x, gate, up, act, down, weights, w_gate, w_up, w_down, b_gate, b_up, b_down, token_idx, expert_ids, offs,
         inv_map) = ctx.saved_tensors
        plan = ctx.plan
        counts = plan.counts
        n_out, top_k = inv_map.shape
        n_rows, hidden, width = token_idx.shape[0], w_gate.shape[1], w_gate.shape[2]
        if grad_out.stride(-1) != 1:
            grad_out = grad_out.contiguous()
        d_down = torch.empty_like(down)
        d_weights = torch.empty(n_rows, device=x.device, dtype=torch.float32)
        _unpermute_bias_bwd_kernel[(n_rows,)](
            grad_out, down, b_down, expert_ids, weights, token_idx, d_down, d_weights, hidden, grad_out.stride(0),
            BLOCK_H=_BLOCK_H,
        )
        d_act = _gemm_input_grad(d_down, w_down, offs, counts)
        d_gate, d_up = torch.empty_like(gate), torch.empty_like(up)
        grid, tile = _glu_launch(n_rows, width)
        _glu_bias_bwd_kernel[grid](
            gate, up, b_gate, b_up, expert_ids, d_act, d_gate, d_up, n_rows, width, plan.alpha, plan.limit, **tile
        )
        del d_act
        grad_tokens = None
        if ctx.needs_input_grad[0]:
            dx_gate = _gemm_input_grad(d_gate, w_gate, offs, counts)
            dx_up = _gemm_input_grad(d_up, w_up, offs, counts)
            padded = torch.empty((n_out, plan.grad_stride), device=x.device, dtype=x.dtype)
            _gather_reduce_pair_kernel[(n_out, triton.cdiv(plan.grad_stride, _BLOCK_H))](
                dx_gate, dx_up, inv_map, padded, n_rows, hidden, plan.grad_stride, TOP_K=top_k, BLOCK_H=_BLOCK_H
            )
            grad_tokens = padded if plan.grad_stride == hidden else padded[:, :hidden]

        params = (w_gate, w_up, w_down, b_gate, b_up, b_down)
        needs = ctx.needs_input_grad[2:8]
        queue = plan.queue
        grads: list[torch.Tensor | None] = [None] * 6
        if queue is not None and all(needs) and queue.admits(params):
            # Each task sets its parameter's gradient when it runs; the first is charged the operands the three keep
            # alive past this node (x, act and the three gradients).
            held = (x.numel() + act.numel() + d_gate.numel() + d_up.numel() + d_down.numel()) * x.element_size()

            def run_biases():
                b_gate.grad, b_up.grad, b_down.grad = _bias_grads(
                    expert_ids, w_gate.shape[0], (d_gate, d_up, d_down), n_rows
                )

            queue.defer_weight_grad(_WeightGradJob(w_gate, x, d_gate, offs, 0, counts, n_rows), held)
            queue.defer_weight_grad(_WeightGradJob(w_up, x, d_up, offs, 0, counts, n_rows), 0)
            queue.defer_weight_grad(_WeightGradJob(w_down, act, d_down, offs, 0, counts, n_rows), 0)
            queue.defer(0.3, 0, run_biases)
        else:
            if needs[0]:
                grads[0] = _weight_grad(x, d_gate, offs, n_rows, counts)
            if needs[1]:
                grads[1] = _weight_grad(x, d_up, offs, n_rows, counts)
            if needs[2]:
                grads[2] = _weight_grad(act, d_down, offs, n_rows, counts)
            if any(needs[3:]):
                bias = _bias_grads(expert_ids, w_gate.shape[0], (d_gate, d_up, d_down), n_rows)
                grads[3:] = [value if need else None for value, need in zip(bias, needs[3:], strict=True)]
        grad_weights = d_weights.to(weights.dtype) if ctx.needs_input_grad[1] else None
        return (grad_tokens, grad_weights, *grads, None, None, None, None, None)


def gptoss_expert_ffn_supported(tokens: torch.Tensor, *params: torch.Tensor | None) -> bool:
    """bf16 CUDA rows and contiguous bf16 parameters, biases included."""
    return (
        tokens.is_cuda
        and tokens.dtype == torch.bfloat16
        and tokens.dim() == 2
        and tokens.stride(-1) == 1
        and all(p is not None and p.dtype == torch.bfloat16 and p.is_contiguous() for p in params)
    )


def gptoss_expert_ffn(
    tokens: torch.Tensor,
    weights: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    b_gate: torch.Tensor,
    b_up: torch.Tensor,
    b_down: torch.Tensor,
    token_idx: torch.Tensor,
    expert_ids: torch.Tensor,
    offs: torch.Tensor,
    inv_map: torch.Tensor,
    plan: ExpertFFNPlan,
) -> torch.Tensor:
    """The weighted, unpermuted expert FFN output ``[R, plan.out_stride]`` (columns past the hidden width zero)."""
    return _GptOssExpertFFN.apply(
        tokens,
        weights.contiguous(),
        w_gate,
        w_up,
        w_down,
        b_gate,
        b_up,
        b_down,
        token_idx.contiguous(),
        expert_ids.contiguous(),
        offs,
        inv_map.contiguous(),
        plan,
    )
