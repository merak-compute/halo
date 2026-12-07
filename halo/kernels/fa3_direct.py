"""FA3's varlen entry point (``flash_attn_interface.flash_attn_varlen_func``) as one autograd node that calls the
``flash_attn_3`` operators directly, without the ``torch.library`` custom-op dispatch the interface wraps each of them
in."""
# The interface's ``FlashAttnVarlenFunc`` runs its forward and backward through ``_flash_attn_forward`` and
# ``_flash_attn_backward``, ``torch.library.custom_op`` definitions whose eager dispatch (the autograd and
# alias-checking layers around the backend) costs the host ~150 us a call (cProfile, 8x H200, gpt-oss-20b at 1,024
# tokens a rank: 48 calls and ~7 ms of a host-bound step). Here the same operators are called with the same arguments
# in the same order, so the same kernels run on the same inputs and every output and gradient is the interface's bit
# for bit. Calls the node does not cover (a ``qv`` operand, descales, attention chunks, attention probabilities, a
# non-CUDA tensor) go to the interface's own function. ``HALO_FA3_DIRECT=0`` leaves the interface as it is.

from __future__ import annotations

import functools
import logging

import torch

from halo.env import env_flag

logger = logging.getLogger(__name__)

_PATCHED_ATTR = "_halo_fa3_direct"


def fa3_direct_enabled() -> bool:
    return env_flag("HALO_FA3_DIRECT", True)


def _maybe_contiguous(x):
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


class _FA3Varlen(torch.autograd.Function):
    """``FlashAttnVarlenFunc`` without ``qv``, descales or attention chunks; the forward and backward operator calls
    are ``_flash_attn_forward``'s and ``_flash_attn_backward``'s."""

    @staticmethod
    def forward(
        ctx,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        softmax_scale,
        causal,
        window_left,
        window_right,
        softcap,
        num_splits,
        pack_gqa,
        deterministic,
        sm_margin,
        ops,
    ):
        qc, kc = _maybe_contiguous(q), _maybe_contiguous(k)
        vc = v.contiguous() if v.stride(-1) != 1 and v.stride(-3) != 1 else v
        cu_q, cu_k = _maybe_contiguous(cu_seqlens_q), _maybe_contiguous(cu_seqlens_k)
        used_q, used_k = _maybe_contiguous(seqused_q), _maybe_contiguous(seqused_k)
        out, softmax_lse, _, _ = ops.fwd(
            qc,
            kc,
            vc,
            None,
            None,
            None,
            None,
            cu_q,
            cu_k,
            None,
            used_q,
            used_k,
            max_seqlen_q,
            max_seqlen_k,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            softmax_scale,
            causal,
            window_left,
            window_right,
            0,
            softcap,
            True,
            None,
            num_splits,
            pack_gqa,
            sm_margin,
        )
        # As the interface's node saves them: the operands as handed in, made contiguous again in the backward.
        ctx.save_for_backward(q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k)
        ctx.args = (max_seqlen_q, max_seqlen_k, softmax_scale, causal, window_left, window_right, softcap)
        ctx.deterministic, ctx.sm_margin, ctx.ops = deterministic, sm_margin, ops
        return out

    @staticmethod
    def backward(ctx, dout):
        q, k, v, out, softmax_lse, cu_seqlens_q, cu_seqlens_k, seqused_q, seqused_k = ctx.saved_tensors
        max_seqlen_q, max_seqlen_k, softmax_scale, causal, window_left, window_right, softcap = ctx.args
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        dout, qc, kc, vc, out = (_maybe_contiguous(x) for x in (dout, q, k, v, out))
        ctx.ops.bwd(
            dout,
            qc,
            kc,
            vc,
            out,
            softmax_lse,
            dq,
            dk,
            dv,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
            causal,
            window_left,
            window_right,
            softcap,
            ctx.deterministic,
            ctx.sm_margin,
        )
        dq = dq[..., : q.shape[-1]]
        dk = dk[..., : k.shape[-1]]
        dv = dv[..., : v.shape[-1]]
        return (dq, dk, dv, *([None] * 16))


def _direct_varlen(original, ops):
    @functools.wraps(original)
    def flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q=None,
        max_seqlen_k=None,
        seqused_q=None,
        seqused_k=None,
        softmax_scale=None,
        causal=False,
        qv=None,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        window_size=(-1, -1),
        attention_chunk=0,
        softcap=0.0,
        num_splits=1,
        pack_gqa=None,
        deterministic=False,
        sm_margin=0,
        return_attn_probs=False,
    ):
        if (
            qv is not None
            or q_descale is not None
            or k_descale is not None
            or v_descale is not None
            or attention_chunk
            or return_attn_probs
            or not q.is_cuda
        ):
            return original(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                seqused_q=seqused_q,
                seqused_k=seqused_k,
                softmax_scale=softmax_scale,
                causal=causal,
                qv=qv,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                window_size=window_size,
                attention_chunk=attention_chunk,
                softcap=softcap,
                num_splits=num_splits,
                pack_gqa=pack_gqa,
                deterministic=deterministic,
                sm_margin=sm_margin,
                return_attn_probs=return_attn_probs,
            )
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** (-0.5)
        return _FA3Varlen.apply(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            max_seqlen_q,
            max_seqlen_k,
            softmax_scale,
            causal,
            window_size[0],
            window_size[1],
            softcap,
            num_splits,
            pack_gqa,
            deterministic,
            sm_margin,
            ops,
        )

    setattr(flash_attn_varlen_func, _PATCHED_ATTR, True)
    return flash_attn_varlen_func


# The interface's own parameter list this node was written against; a release that renames or reorders any keeps it.
_EXPECTED_VARLEN_PARAMETERS = (
    "q",
    "k",
    "v",
    "cu_seqlens_q",
    "cu_seqlens_k",
    "max_seqlen_q",
    "max_seqlen_k",
    "seqused_q",
    "seqused_k",
    "softmax_scale",
    "causal",
    "qv",
    "q_descale",
    "k_descale",
    "v_descale",
    "window_size",
    "attention_chunk",
    "softcap",
    "num_splits",
    "pack_gqa",
    "deterministic",
    "sm_margin",
    "return_attn_probs",
)


def install_fa3_direct_varlen() -> bool:
    """Replace ``flash_attn_interface.flash_attn_varlen_func`` (and transformers' cached reference to it) with the
    direct node, where the interface's parameter list and operators are the ones it was written against. Idempotent;
    returns whether the node is installed."""
    if not fa3_direct_enabled():
        return False
    try:
        import inspect  # noqa: PLC0415

        import flash_attn_interface as fai  # noqa: PLC0415
    except ImportError:
        return False
    original = getattr(fai, "flash_attn_varlen_func", None)
    if original is None:
        return False
    if getattr(original, _PATCHED_ATTR, False):
        return True
    ops = getattr(fai, "flash_attn_3_gpu", None)
    if ops is None:
        ops = getattr(torch.ops, "flash_attn_3", None)
    if ops is None or not hasattr(ops, "fwd") or not hasattr(ops, "bwd"):
        return False
    try:
        parameters = tuple(inspect.signature(original).parameters)
    except (TypeError, ValueError):
        return False
    if parameters != _EXPECTED_VARLEN_PARAMETERS:
        logger.info("FA3 direct varlen node not installed: the interface's parameters differ (%s)", parameters)
        return False
    direct = _direct_varlen(original, ops)
    fai.flash_attn_varlen_func = direct
    # transformers may already hold the interface's function from its lazy import.
    try:
        from transformers import modeling_flash_attention_utils as flash_utils  # noqa: PLC0415
    except ImportError:
        return True
    for name, value in list(vars(flash_utils).items()):
        if value is original:
            setattr(flash_utils, name, direct)
    return True
