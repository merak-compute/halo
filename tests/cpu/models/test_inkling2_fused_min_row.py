"""Inkling-2-Mini's fused paths stand aside for rows shorter than HALO_INKLING2_FUSED_MIN_ROW tokens."""

import threading

import pytest
import torch

fused = pytest.importorskip("halo.models.families.inkling2_loop_fused")


def test_default_threshold_is_1024(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_FUSED_MIN_ROW", raising=False)
    monkeypatch.delenv("HALO_INKLING2_FUSED", raising=False)
    with fused._row_scope(1023):
        assert not fused._fused_on()
    with fused._row_scope(1024):
        assert fused._fused_on()
    assert fused._fused_on()


def test_zero_fuses_every_length(monkeypatch):
    monkeypatch.setenv("HALO_INKLING2_FUSED_MIN_ROW", "0")
    with fused._row_scope(64):
        assert fused._fused_on()


def test_kernels_off_stays_off(monkeypatch):
    monkeypatch.setenv("HALO_INKLING2_FUSED", "0")
    with fused._row_scope(4096):
        assert not fused._fused_on()


def test_unknown_length_keeps_the_enclosing_scope(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_FUSED_MIN_ROW", raising=False)
    with fused._row_scope(64):
        with fused._row_scope(None):
            assert not fused._fused_on()
        with fused._row_scope(2048):
            assert fused._fused_on()
        assert not fused._fused_on()
    assert fused._fused_on()


def test_scope_is_per_thread(monkeypatch):
    # A checkpoint's recompute runs on the backward's thread and sets its own scope there.
    monkeypatch.delenv("HALO_INKLING2_FUSED_MIN_ROW", raising=False)
    seen = []
    with fused._row_scope(64):
        thread = threading.Thread(target=lambda: seen.append(fused._fused_on()))
        thread.start()
        thread.join()
        assert not fused._fused_on()
    assert seen == [True]


def test_row_length_reads_the_second_dimension():
    assert fused._row_length(torch.zeros(4, 512, 8)) == 512
    assert fused._row_length(torch.zeros(2, 128, dtype=torch.long)) == 128
    assert fused._row_length(torch.zeros(7)) is None
    assert fused._row_length(None) is None


def test_zero_length_does_not_inherit_a_short_scope(monkeypatch):
    # An empty batch decides for itself (fused, as before the gate) rather than reading the enclosing row's choice.
    monkeypatch.delenv("HALO_INKLING2_FUSED_MIN_ROW", raising=False)
    with fused._row_scope(64):
        with fused._row_scope(0):
            assert fused._fused_on()
        assert not fused._fused_on()


def test_scope_is_restored_when_the_call_raises(monkeypatch):
    monkeypatch.delenv("HALO_INKLING2_FUSED_MIN_ROW", raising=False)
    with pytest.raises(RuntimeError):
        with fused._row_scope(64):
            raise RuntimeError("layer failed")
    assert fused._fused_on()
    with fused._row_scope(None):
        assert fused._fused_on()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
