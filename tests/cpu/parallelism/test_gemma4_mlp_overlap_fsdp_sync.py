"""Unit tests for synchronizing the Gemma 4 MLP overlap side stream before FSDP2 post-backward."""

from __future__ import annotations

import types
from unittest import mock

import pytest
import torch
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule

from halo.distributed.fsdp import _wait_mlp_overlap_before_reducing
from halo.models import gemma4_overlap


def test_wait_mlp_overlap_stream_noop_without_side_streams():
    with mock.patch.dict(gemma4_overlap._side_streams, {}, clear=True):
        with mock.patch.object(torch.cuda, "current_stream") as current_stream:
            gemma4_overlap.wait_mlp_overlap_stream(torch.device("cuda", 0))
            gemma4_overlap.wait_mlp_overlap_stream(torch.device("cpu"))
            gemma4_overlap.wait_mlp_overlap_stream(None)
            current_stream.assert_not_called()


def test_wait_mlp_overlap_stream_waits_on_device_side_stream():
    fake_side = object()
    fake_main = mock.MagicMock()
    with mock.patch.dict(gemma4_overlap._side_streams, {0: fake_side}, clear=True):
        with mock.patch.object(torch.cuda, "current_stream", return_value=fake_main) as get_stream:
            # Non-CUDA device is ignored.
            gemma4_overlap.wait_mlp_overlap_stream(torch.device("cpu"))
            get_stream.assert_not_called()

            # Other CUDA device without a side stream is ignored.
            gemma4_overlap.wait_mlp_overlap_stream(torch.device("cuda", 1))
            get_stream.assert_not_called()

            # Matching CUDA device waits on its side stream.
            gemma4_overlap.wait_mlp_overlap_stream(torch.device("cuda", 0))
            get_stream.assert_called_once_with(0)
            fake_main.wait_stream.assert_called_once_with(fake_side)


def test_wait_mlp_overlap_before_reducing_orders_wait_before_post_backward():
    events: list[str] = []

    class FakeFSDPModule(FSDPModule, nn.Module):
        def __new__(cls, *_args, **_kwargs):
            return object.__new__(cls)

        def __init__(self, group):
            super().__init__()
            self._state = types.SimpleNamespace(_fsdp_param_group=group)

        def _get_fsdp_state(self):
            return self._state

    group = types.SimpleNamespace(
        device=torch.device("cuda", 0),
        post_backward=lambda *args: events.append(f"post_backward:{args}"),
    )
    module = FakeFSDPModule(group)
    _wait_mlp_overlap_before_reducing(module)

    with mock.patch(
        "halo.distributed.fsdp.wait_mlp_overlap_stream",
        side_effect=lambda dev: events.append(f"wait:{dev}"),
    ):
        group.post_backward("arg1")

    assert events == ["wait:cuda:0", "post_backward:('arg1',)"]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
