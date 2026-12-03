"""Toolkit patches for upstream Nemotron-H and its Radio vision tower: the Mamba scan rewritten per group and per
document, and the two values no serving engine reads the way upstream's trainer does. Idempotent; a moved upstream
signature fails loud. The composite's head accessors, which change no forward, are set at import."""

import functools
import logging
import threading
from types import ModuleType
from typing import NamedTuple

import peft.tuners.tuners_utils as peft_tuners_utils
import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import transformers.models.nemotron_h_omni.modeling_nemotron_h_omni as omni_modeling
import transformers.models.radio.modeling_radio as radio_modeling
from torch import nn

from halo.env import fused_relu_squared_enabled, nemotron_fused_scan_enabled
from halo.kernels.gated_group_norm import gated_group_norm, gated_group_norm_supported
from halo.kernels.mamba_chunk_scan import fused_chunk_scan, fused_chunk_scan_supported, recompute_keeps_planes
from halo.kernels.relu_squared import is_relu_squared_activation, relu_squared
from halo.models.attention.tensor_memo import TensorMemo
from halo.models.gradient_checkpointing import in_backward_pass, patch_layer_forward
from halo.models.row_documents import row_documents
from halo.models.upstream.conversion_overrides import NEMOTRON_H_COMPOSITE_CLASS
from halo.models.upstream.upstream_guard import verify_upstream_parameters
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# Documents share a scan while the padded batch they make costs at most this over their tokens. A short document's cost
# is mostly the scan's own, so a row of them gains from sharing, and a skewed row pays the longest for every member.
_MAX_PADDED_AREA = 1.25


class _RowLayout(NamedTuple):
    """Every document in row-major order: each row's lengths, and the documents sharing a padded batch, longest
    first."""

    lengths_per_row: tuple[tuple[int, ...], ...]
    batches: tuple[tuple[int, ...], ...]


def _padded_batches(lengths: list[int]) -> tuple[tuple[int, ...], ...]:
    batches: list[list[int]] = []
    tokens = 0
    for index in sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True):
        if batches and lengths[batches[-1][0]] * (len(batches[-1]) + 1) <= _MAX_PADDED_AREA * (
            tokens + lengths[index]
        ):
            batches[-1].append(index)
            tokens += lengths[index]
        else:
            batches.append([index])
            tokens = lengths[index]
    return tuple(tuple(batch) for batch in batches)


def _resolve_row_layout(seq_idx: torch.Tensor) -> _RowLayout:
    batch, length = seq_idx.shape
    per_row: list[list[int]] = [[] for _ in range(batch)]
    for document in row_documents(seq_idx, None, batch, length, seq_idx.device):
        per_row[document.row].append(document.stop - document.start)
    return _RowLayout(
        tuple(tuple(lengths) for lengths in per_row),
        _padded_batches([length for lengths in per_row for length in lengths]),
    )


# Every Mamba layer of a forward and its recompute read one host copy of the row's boundaries.
_row_layout = TensorMemo(_resolve_row_layout)


def _grouped_chunk_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit):
    """Upstream's chunk scan, with the state contractions per group, as a group's heads share B and C and upstream
    copies them per head. Letters as upstream's: batch, chunk, l and s positions in a chunk, head, p head_dim, n state;
    g a group and q a head within it. Returns the output and the state past the last chunk."""
    batch, length, heads, head_dim = hidden_states.shape
    groups, state_size = B.shape[2:]
    heads_per_group = heads // groups

    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()

    hidden_states = hidden_states.float()
    pad_size = (chunk_size - length % chunk_size) % chunk_size
    residual = D[..., None] * nemotron_modeling.pad_tensor_by_size(hidden_states, pad_size)

    x, A, B, C = (
        nemotron_modeling.reshape_into_chunks(tensor, pad_size, chunk_size)
        for tensor in (hidden_states * dt[..., None], A.to(hidden_states.dtype) * dt, B.float(), C.float())
    )
    chunks = x.shape[1]
    A = A.permute(0, 3, 1, 2)
    A_cumsum = torch.cumsum(A, dim=-1)

    L = torch.exp(nemotron_modeling.segment_sum(A))
    G = torch.einsum("bclgn,bcsgn->bclsg", C, B)
    M = G.repeat_interleave(heads_per_group, dim=-1) * L.permute(0, 2, 3, 4, 1)
    del G, L
    y_diag = torch.einsum("bclsh,bcshp->bclhp", M, x)
    del M

    decay = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum).permute(0, 2, 3, 1)[..., None]
    x_decay = (x * decay).reshape(batch, chunks, chunk_size, groups, heads_per_group, head_dim)
    states = torch.einsum("bclgn,bclgqp->bcgqpn", B, x_decay).reshape(batch, chunks, heads, head_dim, state_size)
    del x_decay

    previous = (
        torch.zeros_like(states[:, :1])
        if initial_states is None
        else initial_states[:, None].to(dtype=states.dtype, device=states.device)
    )
    decay_chunk = nemotron_modeling.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))
    joined = torch.cat([previous, states], dim=1)
    new_states = torch.einsum("bzch,bzhpn->bchpn", torch.exp(decay_chunk).transpose(1, 3), joined)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    grouped_states = states.reshape(batch, chunks, groups, heads_per_group, head_dim, state_size)
    y_off = (
        torch.einsum("bclgn,bcgqpn->bclgqp", C, grouped_states).reshape(batch, chunks, chunk_size, heads, head_dim)
        * torch.exp(A_cumsum).permute(0, 2, 3, 1)[..., None]
    )

    output = (y_diag + y_off).reshape(batch, -1, heads, head_dim) + residual
    return (output[:, :length] if pad_size > 0 else output), final_state


# The load-time compile of the fused kernels, on a side thread, joined before the first launch.
_kernel_warm_up: list[threading.Thread] = []


def _warm_fused_kernels(device_index: int, heads: int, head_dim: int, groups: int, state: int, chunk: int) -> None:
    """Run the fused scan and gated norm once, forward and backward, on two chunks of zeros laid out as the mixer lays
    its operands out (the conv's output transposed and split, the gate a slice of the projection): a kernel compiles on
    its first launch, a few tenths of a second each, which the first training step would otherwise spend. A failure
    here leaves that compile to the first step."""
    try:
        device = torch.device("cuda", device_index)
        tokens, width, bc = 2 * chunk, heads * head_dim, groups * state
        with torch.cuda.device(device_index), torch.enable_grad(), torch.autocast("cuda", enabled=False):
            conv = torch.zeros((1, width + 2 * bc, tokens), dtype=torch.bfloat16, device=device, requires_grad=True)
            x, B, C = torch.split(conv.transpose(1, 2), [width, bc, bc], dim=-1)
            dt = torch.zeros((1, tokens, heads), dtype=torch.float32, device=device, requires_grad=True)
            proj = torch.zeros((1, tokens, 2 * width + 2 * bc + heads), dtype=torch.bfloat16, device=device)
            proj.requires_grad_()
            per_head = torch.ones(heads, dtype=torch.float32, device=device)
            operands = (x.view(1, tokens, heads, head_dim), dt, -per_head)
            operands += (B.view(1, tokens, groups, state), C.view(1, tokens, groups, state), per_head, chunk)
            if not fused_chunk_scan_supported(operands[0], operands[3], chunk):
                return
            scanned = fused_chunk_scan(*operands).reshape(1, tokens, width)
            gate = proj.split([width, proj.shape[-1] - width], dim=-1)[0]
            weight = torch.ones(width, dtype=torch.bfloat16, device=device)
            if gated_group_norm_supported(scanned, gate, width // groups):
                scanned = gated_group_norm(scanned, gate, weight, 1e-5, width // groups)
            torch.autograd.grad(scanned.sum(), (conv, dt, proj), allow_unused=True)
            if fused_relu_squared_enabled():
                activated = torch.zeros((8, width), dtype=torch.bfloat16, device=device, requires_grad=True)
                torch.autograd.grad(relu_squared(activated).sum(), activated)
    except Exception as error:  # noqa: BLE001 — the first step compiles what this did not
        logger.info(f"Nemotron-H kernel warm-up raised {type(error).__name__}: {str(error)[:200]}")


def start_nemotron_h_kernel_warm_up(model_config) -> None:
    """Start compiling the fused Mamba kernels for ``model_config``'s widths on a daemon thread, once per process, so
    the compile runs beside the weight load."""
    if _kernel_warm_up or not nemotron_fused_scan_enabled() or not torch.cuda.is_available():
        return
    text_config = model_config.get_text_config() if hasattr(model_config, "get_text_config") else model_config
    try:
        dims = tuple(
            int(getattr(text_config, name))
            for name in ("mamba_num_heads", "mamba_head_dim", "n_groups", "ssm_state_size", "chunk_size")
        )
    except (AttributeError, TypeError, ValueError):
        return
    args = (torch.cuda.current_device(), *dims)
    thread = threading.Thread(target=_warm_fused_kernels, args=args, daemon=True, name="nemotron-h-kernel-warm-up")
    _kernel_warm_up.append(thread)
    thread.start()


def _join_kernel_warm_up() -> None:
    """Wait for a started warm-up, so the first launch compiles nothing the side thread is half way through."""
    if _kernel_warm_up and _kernel_warm_up[0].is_alive() and _kernel_warm_up[0] is not threading.current_thread():
        _kernel_warm_up[0].join()


def _fused_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus, dt_limit) -> torch.Tensor:
    """:func:`_grouped_chunk_scan`'s output for whole chunks from a zero state, through the fused scan. The time steps
    are computed here as the eager body computes them, in their own dtype, so the two read the same ``dt``."""
    _join_kernel_warm_up()
    dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1]).float()
    # A checkpoint recompute runs its backward at once, so the planes it built are kept for it; a layer whose graph
    # waits through the rest of the forward rebuilds them instead of holding them.
    keep_planes = in_backward_pass() and recompute_keeps_planes()
    return fused_chunk_scan(hidden_states, dt, A, B, C, D, chunk_size, keep_planes)


def _split_documents(tensor: torch.Tensor, lengths_per_row: tuple[tuple[int, ...], ...]) -> list[torch.Tensor]:
    """One split per row, as one slice per document would zero-fill the whole row per document in the backward."""
    return [
        piece for row, lengths in zip(tensor.unbind(0), lengths_per_row, strict=True) for piece in row.split(lengths)
    ]


def _padded_stack(pieces: list[torch.Tensor]) -> torch.Tensor:
    longest = pieces[0].shape[0]
    return torch.stack(
        [
            piece
            if piece.shape[0] == longest
            else F.pad(piece, (0, 0) * (piece.dim() - 1) + (0, longest - piece.shape[0]))
            for piece in pieces
        ]
    )


def _scan_documents(layout: _RowLayout, hidden_states, dt, A, B, C, **scan_arguments) -> torch.Tensor:
    """Each document alone from a zero state, chunks counted from its first token, whichever row and batch it takes."""
    pieces = [_split_documents(tensor, layout.lengths_per_row) for tensor in (hidden_states, dt, B, C)]
    lengths = [length for row in layout.lengths_per_row for length in row]
    outputs: list[torch.Tensor | None] = [None] * len(lengths)
    for batch in layout.batches:
        hidden_batch, dt_batch, b_batch, c_batch = (_padded_stack([part[i] for i in batch]) for part in pieces)
        scanned, _ = _grouped_chunk_scan(hidden_batch, dt_batch, A, b_batch, c_batch, **scan_arguments)
        for index, row in zip(batch, scanned.unbind(0), strict=True):
            outputs[index] = row[: lengths[index]]
    return torch.cat(outputs).reshape(hidden_states.shape)


@functools.wraps(nemotron_modeling.mamba2_chunk_scan)
def _document_chunk_scan(
    hidden_states,
    dt,
    A,
    B,
    C,
    chunk_size,
    D,
    dt_bias,
    initial_states,
    dt_softplus,
    dt_limit,
    return_final_states,
    seq_idx=None,
    **_kwargs,
):
    """Autocast off, as it would run the state contractions of this fp32 body in bf16."""
    scan_arguments = {
        "chunk_size": chunk_size,
        "D": D,
        "dt_bias": dt_bias,
        "dt_softplus": dt_softplus,
        "dt_limit": dt_limit,
    }
    with torch.autocast(hidden_states.device.type, enabled=False):
        layout = None if seq_idx is None else _row_layout(seq_idx)
        if layout is not None and sum(map(len, layout.lengths_per_row)) > hidden_states.shape[0]:
            if initial_states is not None or return_final_states:
                raise ValueError(
                    "A row holding several documents has no one state to carry through a cache; seq_idx marks "
                    "training rows, which take none."
                )
            return _scan_documents(layout, hidden_states, dt, A, B, C, initial_states=None, **scan_arguments)
        if (
            initial_states is None
            and not return_final_states
            and nemotron_fused_scan_enabled()
            and fused_chunk_scan_supported(hidden_states, B, chunk_size)
        ):
            return _fused_scan(hidden_states, dt, A, B, C, chunk_size, D, dt_bias, dt_softplus, dt_limit)
        output, final_state = _grouped_chunk_scan(
            hidden_states, dt, A, B, C, initial_states=initial_states, **scan_arguments
        )
    return (output, final_state) if return_final_states else output


def _no_fused_scan(*_args, **_kwargs) -> None:
    """The mixer's own path, so the fused kernel a later ``mamba-ssm`` install would select cannot read ``in_proj`` and
    ``out_proj`` past their adapters, or refuse ``seq_idx``."""
    return None


def _patch_mamba_mixer() -> None:
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    original_init, original_forward = mixer_cls.__init__, mixer_cls.forward

    @functools.wraps(original_init)
    def __init__(self, config, *args, **kwargs):
        original_init(self, config, *args, **kwargs)
        # Upstream clamps at ``time_step_min``; both engines apply (0, inf) whether a release declares it or not.
        self.time_step_limit = tuple(config.time_step_limit)

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if not isinstance(self.conv1d, nn.Conv1d):
            raise TypeError(
                f"Nemotron-H's Mamba mixer reads conv1d.weight directly, so the {type(self.conv1d).__name__} on it "
                f"would be bypassed. Leave conv1d out of lora_target_modules; in_proj and out_proj take adapters."
            )
        return original_forward(self, *args, **kwargs)

    mixer_cls.__init__ = __init__
    patch_layer_forward(mixer_cls, forward)


def _patch_gated_norm() -> None:
    """The mixer's gated group norm through one kernel a pass where it applies (an fp32 scan output with its gate);
    any other call takes upstream's body."""
    norm_cls = nemotron_modeling.NemotronHRMSNormGated
    original_forward = norm_cls.forward

    @functools.wraps(original_forward)
    def forward(self, hidden_states, gate=None):
        if nemotron_fused_scan_enabled() and gated_group_norm_supported(hidden_states, gate, self.group_size):
            _join_kernel_warm_up()
            return gated_group_norm(hidden_states, gate, self.weight, self.variance_epsilon, self.group_size)
        return original_forward(self, hidden_states, gate)

    norm_cls.forward = forward


def _patch_mlp() -> None:
    """The shared expert's ``relu²`` through one kernel a pass. Under autocast the eager square returns an fp32 plane
    the down projection casts back, so the bf16 kernel's output is the value that projection reads either way."""
    mlp_cls = nemotron_modeling.NemotronHMLP
    original_forward = mlp_cls.forward

    @functools.wraps(original_forward)
    def forward(self, x):
        fused = self.__dict__.get("_fused_relu2")
        if fused is None:
            fused = fused_relu_squared_enabled() and is_relu_squared_activation(self.act_fn)
            self.__dict__["_fused_relu2"] = fused
        if fused and x.is_cuda:
            return self.down_proj(relu_squared(self.up_proj(x)))
        return original_forward(self, x)

    mlp_cls.forward = forward


def _require_peft_mamba_target_check():
    check = getattr(peft_tuners_utils, "_check_lora_target_modules_mamba", None)
    if check is None:
        raise RuntimeError(
            "peft.tuners.tuners_utils defines no _check_lora_target_modules_mamba in this peft release, but the "
            "toolkit's replacement (apply_nemotron_h_patches) wraps it to let LoRA on Nemotron-H's out_proj past "
            "PEFT's Mamba target check: re-derive it on this release's target check."
        )
    return check


def _patch_peft_mamba_target_check(stock_check) -> None:
    """PEFT refuses LoRA on ``out_proj`` of every Mamba model type, as a fused scan reads its weight past the adapter;
    with that scan pinned off (:func:`_no_fused_scan`) the mixer calls it as a module. ``conv1d`` stays refused."""

    @functools.wraps(stock_check)
    def check(peft_config, model, target_name):
        if target_name == "out_proj" and getattr(getattr(model, "config", None), "model_type", None) == "nemotron_h":
            return
        stock_check(peft_config, model, target_name)

    peft_tuners_utils._check_lora_target_modules_mamba = check


def _patch_radio_layer_scale() -> None:
    """The release stores no ``lambda1`` and neither engine reads one, so a trained value would serve as 1.0. A buffer,
    since an eager load of a checkpoint carrying it would turn a frozen parameter trainable again."""
    scale_cls = radio_modeling.RadioLayerScale
    original_init = scale_cls.__init__

    @functools.wraps(original_init)
    def __init__(self, config):
        original_init(self, config)
        self.register_buffer("lambda1", self._parameters.pop("lambda1").data)

    scale_cls.__init__ = __init__


def _composite_output_embeddings(self) -> nn.Module:
    return self.language_model.get_output_embeddings()


def _set_composite_output_embeddings(self, new_embeddings: nn.Module) -> None:
    self.language_model.set_output_embeddings(new_embeddings)


def set_composite_head_accessors(module: ModuleType) -> None:
    """On the composite ``module`` defines, transformers' or the release's own file an export carries. Upstream's
    accessors look for ``lm_head`` on the composite, which holds it under ``language_model``: a reader would find no
    head, and a resize would grow the embedding alone."""
    composite = getattr(module, NEMOTRON_H_COMPOSITE_CLASS, None)
    if isinstance(composite, type):
        composite.get_output_embeddings = _composite_output_embeddings
        composite.set_output_embeddings = _set_composite_output_embeddings


# At import, as a tool resizing a checkpoint takes no family patch.
set_composite_head_accessors(omni_modeling)


def apply_nemotron_h_patches() -> None:
    if nemotron_modeling.mamba2_chunk_scan is _document_chunk_scan:
        return
    patch = "apply_nemotron_h_patches"
    verify_upstream_parameters(
        nemotron_modeling.mamba2_chunk_scan,
        (
            "hidden_states",
            "dt",
            "A",
            "B",
            "C",
            "chunk_size",
            "D",
            "dt_bias",
            "initial_states",
            "dt_softplus",
            "dt_limit",
            "return_final_states",
            "kwargs",
        ),
        patch,
    )
    mixer_cls = nemotron_modeling.NemotronHMamba2Mixer
    verify_upstream_parameters(mixer_cls.__init__, ("self", "config", "layer_idx", "initialize_mixer_weights"), patch)
    verify_upstream_parameters(
        mixer_cls.forward, ("self", "hidden_states", "cache", "attention_mask", "kwargs"), patch
    )
    verify_upstream_parameters(radio_modeling.RadioLayerScale.__init__, ("self", "config"), patch)
    peft_mamba_check = _require_peft_mamba_target_check()
    verify_upstream_parameters(peft_mamba_check, ("peft_config", "model", "target_name"), patch)
    nemotron_modeling.mamba2_chunk_scan = _document_chunk_scan
    nemotron_modeling.mamba2_split_conv1d_scan_combined = _no_fused_scan
    _patch_mamba_mixer()
    _patch_gated_norm()
    _patch_mlp()
    _patch_radio_layer_scale()
    _patch_peft_mamba_target_check(peft_mamba_check)
    if is_global_main_process():
        logger.info(
            "Patched Nemotron-H's Mamba scan per group and document, its time-step limit, Radio's lambda1, and PEFT's "
            "Mamba target check to admit out_proj"
        )
