"""The gpt-oss attention graphs stand aside where the graphed FA3 call would not match the eager one: under
``FLASH_ATTENTION_DETERMINISTIC=1``, which transformers hands FA3 as ``deterministic=True`` and the graph does not, and
over live sinks, which the graph never passes. Neutralized sinks (``reset_sinks``) keep the graph."""

import types

import pytest
import torch

from halo.models import gpt_oss_attention_graph as graphs
from halo.models.attention.gpt_oss_sinks import neutralized_sink_value
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV

_HEADS = 4


class _Attention(torch.nn.Module):
    def __init__(self, sinks: torch.Tensor | None):
        super().__init__()
        self.config = types.SimpleNamespace(_attn_implementation="flash_attention_3")
        if sinks is not None:
            self.sinks = torch.nn.Parameter(sinks, requires_grad=False)


def _neutralized() -> torch.Tensor:
    return torch.full((_HEADS,), neutralized_sink_value(torch.bfloat16), dtype=torch.bfloat16)


def _reason(attn: torch.nn.Module) -> str | None:
    hidden = torch.zeros(1, 8, 16, dtype=torch.bfloat16)
    cos = sin = torch.zeros(1, 8, 4, dtype=torch.bfloat16)
    return graphs._ineligible(attn, hidden, (cos, sin), None, None, {})


@pytest.fixture(autouse=True)
def _graphs_on(monkeypatch):
    monkeypatch.setattr(graphs, "_ENABLED", True)
    monkeypatch.delenv(FLASH_ATTENTION_DETERMINISTIC_ENV, raising=False)


def test_deterministic_flash_attention_refuses_the_graph(monkeypatch):
    attn = _Attention(_neutralized())
    assert "deterministic" not in (_reason(attn) or "")
    monkeypatch.setenv(FLASH_ATTENTION_DETERMINISTIC_ENV, "1")
    assert _reason(attn) == f"deterministic flash attention ({FLASH_ATTENTION_DETERMINISTIC_ENV}=1)"


def test_live_frozen_sinks_refuse_the_graph():
    assert _reason(_Attention(torch.zeros(_HEADS, dtype=torch.bfloat16))) == "live sinks"
    one_live = _neutralized()
    one_live[2] = 0.5
    assert _reason(_Attention(one_live)) == "live sinks"


def test_neutralized_sinks_pass_the_sink_checks():
    # On a CPU host the call then stops at the CUDA check, past both new refusals.
    for attn in (_Attention(_neutralized()), _Attention(None)):
        assert _reason(attn).startswith("hidden ")


def test_trainable_sinks_still_refuse_first():
    attn = _Attention(torch.zeros(_HEADS, dtype=torch.bfloat16))
    attn.sinks.requires_grad_(True)
    assert _reason(attn) == "trainable sinks"


def test_sink_verdict_is_read_once_per_module():
    attn = _Attention(torch.zeros(_HEADS, dtype=torch.bfloat16))
    assert _reason(attn) == "live sinks"
    with torch.no_grad():
        attn.sinks.fill_(neutralized_sink_value(torch.bfloat16))
    assert _reason(attn) == "live sinks"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
