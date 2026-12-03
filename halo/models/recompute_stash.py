"""What a gradient-checkpointed layer call hands from its forward to its recompute: the few outputs that are narrow
next to the work that makes them (an attention's per-head output, an MoE block's combined output). The recompute then
takes them instead of running the kernels again, and still rebuilds everything the backward reads.

A :class:`CallStash` belongs to one layer call. The caller that checkpoints the call wraps the checkpointed function
with :meth:`CallStash.wrap`: its first run (the forward, under ``no_grad``) records, its second (the recompute)
replays in the same order and empties the stash. An op that finds no stash, or not the entry it expects, computes as
usual."""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch

_active: list[CallStash] = []


class CallStash:
    __slots__ = ("_entries", "_cursor", "_runs", "recording", "replaying")

    def __init__(self) -> None:
        self._entries: list[tuple[str, tuple[int, ...], tuple[torch.Tensor, ...]]] = []
        self._cursor = 0
        self._runs = 0
        self.recording = False
        self.replaying = False

    def wrap(self, function: Callable) -> Callable:
        """``function`` run under this stash: recording on its first run, replaying on its second."""

        @functools.wraps(function)
        def stashed(*args, **kwargs):
            run = self._runs
            self._runs = run + 1
            # A first run that tracks gradients is no checkpointed forward: nothing of it is recomputed.
            self.recording = run == 0 and not torch.is_grad_enabled()
            self.replaying = run == 1 and bool(self._entries)
            self._cursor = 0
            _active.append(self)
            try:
                return function(*args, **kwargs)
            finally:
                _active.pop()
                self.recording = False
                self.replaying = False
                if run > 0:
                    self._entries.clear()

        return stashed

    def put(self, kind: str, signature: tuple[int, ...], *tensors: torch.Tensor) -> None:
        self._entries.append((kind, signature, tensors))

    def take(self, kind: str, signature: tuple[int, ...]) -> tuple[torch.Tensor, ...] | None:
        """The next recorded entry if it is of ``kind`` with ``signature`` (the shape facts the op keys on); else
        ``None``, and the rest of this replay computes as usual."""
        cursor = self._cursor
        if cursor < len(self._entries):
            recorded_kind, recorded_signature, tensors = self._entries[cursor]
            if recorded_kind == kind and recorded_signature == signature:
                self._cursor = cursor + 1
                return tensors
        self.replaying = False
        self._entries.clear()
        return None


def recording_stash() -> CallStash | None:
    """The stash of the layer call being run for the first time, if it is checkpointed with one."""
    if _active and _active[-1].recording:
        return _active[-1]
    return None


def replaying_stash() -> CallStash | None:
    """The stash of the layer call being recomputed, while it still holds what the forward recorded."""
    if _active and _active[-1].replaying:
        return _active[-1]
    return None
