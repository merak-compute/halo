"""``nn.Module.train`` without the walk when nothing changed since this module's last one.

transformers' ``Trainer.training_step`` calls ``model.train()`` before every step. On a model of a few thousand modules
that walk is several milliseconds of host time between one step's last kernel and the next step's first, with the
device idle (about 2,700 modules and 6 to 8 ms on Inkling-2-Mini, 4% of a 1,024-token step).

A top-level ``train(mode)`` call stamps its module with the mode and a process-wide epoch that every top-level call
advances. The next call on the same module with the same mode returns at once while the epoch is unchanged: no
``train()`` or ``eval()`` ran on any module in between, so every module under it still holds that mode. A copy of a
stamped module holds the same flags as its source, so the stamp it inherits is as good as its source's. Code that
writes ``module.training`` directly is not seen; ``HALO_FAST_TRAIN_MODE=0`` restores the walk."""

from __future__ import annotations

import threading

import torch.nn as nn

from halo.env import fast_train_mode_enabled

_STAMP = "_halo_train_mode_stamp"
_EPOCH = [0]
_local = threading.local()
_stock_train = nn.Module.train


def _train(self, mode: bool = True):
    if getattr(_local, "walking", False):
        # A child reached by a walk in progress.
        return _stock_train(self, mode)
    if not isinstance(mode, bool) or not fast_train_mode_enabled():
        _EPOCH[0] += 1
        return _stock_train(self, mode)
    if self.__dict__.get(_STAMP) == (mode, _EPOCH[0]) and self.training is mode:
        return self
    _local.walking = True
    try:
        result = _stock_train(self, mode)
    finally:
        _local.walking = False
    # Another module's stamp may cover modules this walk just changed.
    _EPOCH[0] += 1
    self.__dict__[_STAMP] = (mode, _EPOCH[0])
    return result


_train.__doc__ = _stock_train.__doc__
_train.__name__ = "train"
_train.__qualname__ = "Module.train"


def install_fast_train_mode() -> None:
    """Idempotent; a subclass's own ``train`` reaches this through ``super().train``."""
    if nn.Module.train is not _train:
        nn.Module.train = _train
