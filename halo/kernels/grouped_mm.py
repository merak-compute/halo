"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires."""

import contextlib

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_flag

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _DeferredWeightGrads:
    """Weight gradients a backward left for after it: ``(mat_a, weight, grad_output, offs)`` per grouped GEMM, within
    a byte budget for the two operands each keeps alive past its node. (From the fleet's j000153, agent-0.)"""

    def __init__(self) -> None:
        self.budget = 0
        self.held = 0
        self.eligible: frozenset[int] | set[int] = frozenset()
        self.pending: list[tuple] = []
        # Weight gradients already computed on the side stream: (weight, grad), added to ``.grad`` at the flush.
        self.computed: list[tuple] = []
        self._streams: dict[int, torch.cuda.Stream] = {}

    def side_stream(self, device: torch.device) -> torch.cuda.Stream:
        index = device.index if device.index is not None else torch.cuda.current_device()
        stream = self._streams.get(index)
        if stream is None:
            stream = self._streams[index] = torch.cuda.Stream(device=index)
        return stream

    def launch_beside(self, mat_a: torch.Tensor, weight: torch.Tensor, grad_output: torch.Tensor, offs) -> None:
        """The weight's gradient now, on a side stream: it runs beside the backward's next DeepEP calls, which leave
        most SMs idle, instead of after the backward. The same GEMM on the same operands, so the same bits."""
        main = torch.cuda.current_stream(mat_a.device)
        side = self.side_stream(mat_a.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            _, grad = grouped_mm_grads(mat_a, weight, grad_output, offs, False, True)
        # The operands' blocks stay out of the main stream's reuse until the side stream has read them.
        for tensor in (mat_a, grad_output, offs):
            if isinstance(tensor, torch.Tensor):
                tensor.record_stream(side)
        self.computed.append((weight, grad))

    def admits(self, mat_a: torch.Tensor, weight: torch.Tensor, grad_output: torch.Tensor) -> bool:
        """One of the scope's parameters, a plain leaf nothing hooks, under a first-order backward, while the budget
        lasts: its gradient can then be written straight to ``.grad`` later with what ``AccumulateGrad`` would have
        left there."""
        if not self.budget or id(weight) not in self.eligible or torch.is_grad_enabled():
            return False
        if not (weight.is_leaf and weight.requires_grad and type(weight.grad) in (torch.Tensor, type(None))):
            return False
        if weight._backward_hooks or getattr(weight, "_post_accumulate_grad_hooks", None):
            return False
        if mat_a.is_cuda and defer_overlap_enabled():
            # Computed at once beside the backward: no operand outlives the side stream's read of it.
            return True
        size = mat_a.numel() * mat_a.element_size() + grad_output.numel() * grad_output.element_size()
        if self.held + size > self.budget:
            return False
        self.held += size
        return True

    def flush(self) -> None:
        pending, self.pending, self.held = self.pending, [], 0
        computed, self.computed = self.computed, []
        with torch.no_grad():
            if computed:
                main = torch.cuda.current_stream(computed[0][1].device)
                main.wait_stream(self.side_stream(computed[0][1].device))
                for weight, grad in computed:
                    # Made on the side stream, used on the main one from here.
                    grad.record_stream(main)
                    if weight.grad is None:
                        weight.grad = grad
                    else:
                        weight.grad.add_(grad)
            for mat_a, weight, grad_output, offs in pending:
                _, grad = grouped_mm_grads(mat_a, weight, grad_output, offs, False, True)
                if weight.grad is None:
                    weight.grad = grad
                else:
                    weight.grad.add_(grad)

    def discard(self) -> None:
        if self.computed:
            main = torch.cuda.current_stream(self.computed[0][1].device)
            main.wait_stream(self.side_stream(self.computed[0][1].device))
        self.pending, self.held, self.computed = [], 0, []


_deferred = _DeferredWeightGrads()


def defer_overlap_enabled() -> bool:
    """``HALO_EP_DEFER_OVERLAP=1`` computes each deferred weight gradient on a side stream as its backward node runs,
    instead of at the scope's exit. Off by default: on Gemma 4 26B-A4B ep8 it was slower (8192x1 0.794 vs 0.776 s,
    1024x8 0.722 vs 0.702; the GEMMs take the SMs DeepEP's kernels wait for) and the run's step-5 loss jumped
    (1.371 vs 1.176 at 8192x1, j000222)."""
    return env_flag("HALO_EP_DEFER_OVERLAP", False)


@contextlib.contextmanager
def deferring_weight_grads(budget_bytes: int, parameter_ids):
    """Within the scope, a backward through :func:`grouped_mm` whose second operand is one of the leaf parameters
    with ``parameter_ids`` returns only the first operand's gradient and leaves the parameter's (the same GEMM on the
    same operands) to the scope's exit, where each is computed and added to ``.grad``. For parameters whose ``.grad``
    nothing reads before the exit (an EP layer's experts, synced after the backward; not an FSDP2 group's, reduced
    inside it).

    Under expert parallelism every rank's backward meets the others at each MoE layer's DeepEP calls, and what a rank
    must bring there is its tokens' gradient, not its experts'. Routing loads the ranks unevenly layer by layer (on
    Gemma 4 26B-A4B at ep8 the busiest rank of a layer holds 1.5x the mean token-expert pairs, up to 2.1x, while every
    rank's total over the 30 layers is within a few percent of the mean), so with the weight GEMMs inside the
    backward each layer waits for the busiest rank's; after it, each rank runs its own total, which is balanced.
    ``budget_bytes`` bounds the operands kept alive for it (1 GiB a layer at 65,536 pairs of width 2,816); past it a
    node computes its weight gradient in place as outside the scope. An exception discards what is pending."""
    previous = _deferred.budget, _deferred.eligible
    _deferred.budget, _deferred.eligible = max(0, int(budget_bytes)), parameter_ids
    try:
        yield
    except BaseException:
        _deferred.discard()
        raise
    else:
        _deferred.flush()
    finally:
        _deferred.budget, _deferred.eligible = previous


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        return F.grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        needs_a, needs_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        if needs_b and _deferred.admits(mat_a, mat_b, grad_output):
            # The weight's gradient waits for the scope's exit (:func:`deferring_weight_grads`), or with
            # HALO_EP_DEFER_OVERLAP runs now on a side stream and is added to ``.grad`` there.
            grad_mat_a, _ = grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a, False)
            if mat_a.is_cuda and defer_overlap_enabled():
                _deferred.launch_beside(mat_a, mat_b, grad_output, offs)
            else:
                _deferred.pending.append((mat_a, mat_b, grad_output, offs))
            return grad_mat_a, None, None
        grad_mat_a, grad_mat_b = grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a, needs_b)
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
