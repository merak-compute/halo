"""The FA3 far-part backward of the Inkling-2-Mini band attention passes the run's deterministic switch."""

import sys
import types

import pytest
import torch

from halo.kernels import inkling2_band_attention as band
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV


@pytest.mark.parametrize(("env", "expected"), [(None, False), ("0", False), ("1", True)])
def test_far_backward_follows_switch(monkeypatch, env, expected):
    seen = {}

    def fake_backward(*args, **kwargs):
        seen.update(kwargs)

    monkeypatch.setitem(sys.modules, "flash_attn_interface", types.SimpleNamespace(_flash_attn_backward=fake_backward))
    if env is None:
        monkeypatch.delenv(FLASH_ATTENTION_DETERMINISTIC_ENV, raising=False)
    else:
        monkeypatch.setenv(FLASH_ATTENTION_DETERMINISTIC_ENV, env)
    B, S, H, D, extent = 1, 8, 2, 4, 3
    q = torch.zeros(B, S, H, D)
    lse = torch.zeros(B, H, S)
    band._far_backward(q, q, q, q, q, lse, 0.5, extent)
    assert seen["deterministic"] is expected
    assert seen["is_causal"] is True
