"""Unit tests for the Gemma 4 <1024 short-row stock-path gate."""

from __future__ import annotations

import types
from unittest import mock

import pytest
import torch
import torch.nn as nn

from halo.env import GEMMA4_SHORT_ROW_MIN_SEQ, gemma4_short_row_min_seq
from halo.models import gemma4_head, gemma4_overlap, gemma4_rope
from halo.models.attention import sdpa_flex_sliding as sfs
from halo.models.attention.layout import AttentionCall


class _FakeCudaTensor:
    """Minimal tensor stub that reports CUDA placement without needing a GPU."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype = torch.bfloat16):
        self.shape = torch.Size(shape)
        self.dtype = dtype
        self.is_cuda = True
        self.requires_grad = False

    def dim(self) -> int:
        return len(self.shape)

    def is_contiguous(self) -> bool:
        return True


def test_short_row_min_seq_default_and_override(monkeypatch):
    monkeypatch.delenv("HALO_GEMMA4_SHORT_ROW_MIN_SEQ", raising=False)
    monkeypatch.delenv("HALO_FLASH_WINDOW_MIN_SEQ", raising=False)
    assert GEMMA4_SHORT_ROW_MIN_SEQ == 1024
    assert gemma4_short_row_min_seq() == 1024
    assert sfs.flash_window_min_seq() == 1024

    monkeypatch.setenv("HALO_GEMMA4_SHORT_ROW_MIN_SEQ", "2048")
    assert gemma4_short_row_min_seq() == 2048
    assert sfs.flash_window_min_seq() == 2048

    monkeypatch.setenv("HALO_FLASH_WINDOW_MIN_SEQ", "0")
    assert sfs.flash_window_min_seq() == 0


@pytest.mark.parametrize(("seq", "expected"), [(64, False), (128, False), (512, False), (1000, False), (1024, True), (2980, True)])
def test_flash_window_serves_respects_short_row_gate(monkeypatch, seq, expected):
    monkeypatch.delenv("HALO_GEMMA4_SHORT_ROW_MIN_SEQ", raising=False)
    monkeypatch.delenv("HALO_FLASH_WINDOW_MIN_SEQ", raising=False)
    q = _FakeCudaTensor((2, 16, seq, 256))
    k = _FakeCudaTensor((2, 8, seq, 256))
    v = _FakeCudaTensor((2, 8, seq, 256))
    module = types.SimpleNamespace(is_causal=True)
    with (
        mock.patch.object(sfs, "flash_window_available", return_value=True),
        mock.patch.object(sfs, "flash_window_supported", return_value=True),
        mock.patch.object(sfs, "to_autocast_dtype", side_effect=lambda *xs: xs),
    ):
        assert sfs._flash_window_serves(q, k, v, None, 1024, True, module) is expected


def test_flash_window_takes_every_call_checks_min_seq_against_window(monkeypatch):
    monkeypatch.delenv("HALO_GEMMA4_SHORT_ROW_MIN_SEQ", raising=False)
    monkeypatch.delenv("HALO_FLASH_WINDOW_MIN_SEQ", raising=False)
    call = AttentionCall(heads=16, kv_heads=8, head_dim=256, v_head_dim=256, window=1024, softcap=None, scaling=1.0)
    with mock.patch.object(sfs, "flash_window_available", return_value=True):
        assert sfs._flash_window_takes_every_call({call}) is True
        monkeypatch.setenv("HALO_FLASH_WINDOW_MIN_SEQ", "2048")
        assert sfs._flash_window_takes_every_call({call}) is False


@pytest.mark.parametrize(("seq", "expected"), [(64, False), (512, False), (1000, False), (1024, True), (4096, True)])
def test_gemma4_head_respects_short_row_gate(monkeypatch, seq, expected):
    monkeypatch.delenv("HALO_GEMMA4_SHORT_ROW_MIN_SEQ", raising=False)
    model = nn.Module()
    model.lm_head = nn.Linear(16, 32, bias=False)
    model.config = types.SimpleNamespace(final_logit_softcapping=30.0)
    model.train()
    labels = _FakeCudaTensor((4, seq), dtype=torch.long)
    assert gemma4_head._head_serves(model, labels, {}) is expected


@pytest.mark.parametrize(("seq", "expected"), [(64, False), (1000, False), (1024, True), (2048, True)])
def test_gemma4_rope_respects_short_row_gate(monkeypatch, seq, expected):
    monkeypatch.delenv("HALO_GEMMA4_SHORT_ROW_MIN_SEQ", raising=False)
    x = _FakeCudaTensor((1, seq, 16, 256))
    cos = _FakeCudaTensor((1, seq, 256))
    sin = _FakeCudaTensor((1, seq, 256))
    called = []
    wrapped = gemma4_rope._wrap(lambda *_a, **_kw: called.append("orig") or "orig")
    with (
        mock.patch.object(gemma4_rope, "exact_rope_supported", return_value=True),
        mock.patch.object(gemma4_rope, "exact_rope", side_effect=lambda *_a: called.append("exact") or "exact"),
    ):
        result = wrapped(x, cos, sin, unsqueeze_dim=2)
    assert result == ("exact" if expected else "orig")


def test_gemma4_mlp_overlap_respects_short_row_gate(monkeypatch):
    monkeypatch.delenv("HALO_GEMMA4_SHORT_ROW_MIN_SEQ", raising=False)
    # 512x8 has T=4096 (>= min_tokens) but row length S=512 (< 1024), so it must take the original forward.
    hidden = _FakeCudaTensor((8, 512, 64))
    layer = types.SimpleNamespace(enable_moe_block=True, hidden_size_per_layer_input=0)
    wrapped = gemma4_overlap._overlapped_forward(lambda self, h, *a, **kw: "orig")
    with mock.patch.object(torch.cuda, "is_current_stream_capturing", return_value=False):
        assert wrapped(layer, hidden) == "orig"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
