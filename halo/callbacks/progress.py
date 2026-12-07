"""transformers' progress bar with its per-step work moved off the gap between optimizer steps."""
# ``ProgressCallback`` updates the bar at every step end and writes every log line as it is logged: 0.15 ms and 0.2 ms
# of host time (formatting, a terminal write, a redraw) at the one point of a step where the device has nothing queued,
# since the step's end has just drained it. Here both are queued and run once the next step's backward is launched (or
# at the next event that is not part of a step: evaluation, a save, an epoch's or the run's end, interpreter exit), so
# the same lines appear in the same order, a fraction of a step later.

from __future__ import annotations

import atexit
import functools
import weakref

from transformers.trainer_callback import ProgressCallback


class DeferredProgressCallback(ProgressCallback):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._deferred: list = []
        # A run that dies between a log and the next step's launch still prints what it logged.
        atexit.register(_flush_at_exit, weakref.ref(self))

    def flush_deferred(self) -> None:
        pending, self._deferred = self._deferred, []
        for call in pending:
            call()

    def on_step_end(self, args, state, control, **kwargs):
        # The bar advances by ``state.global_step`` less its own count, which no later event of the step changes.
        self._deferred.append(functools.partial(super().on_step_end, args, state, control, **kwargs))

    def on_log(self, args, state, control, logs=None, **kwargs):
        # The line as logged: later callbacks and the trainer keep writing to ``logs``.
        snapshot = dict(logs) if logs is not None else None
        self._deferred.append(functools.partial(super().on_log, args, state, control, logs=snapshot, **kwargs))

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        self.flush_deferred()
        return super().on_pre_optimizer_step(args, state, control, **kwargs)

    def on_substep_end(self, args, state, control, **kwargs):
        self.flush_deferred()
        return super().on_substep_end(args, state, control, **kwargs)

    def on_epoch_end(self, args, state, control, **kwargs):
        self.flush_deferred()
        return super().on_epoch_end(args, state, control, **kwargs)

    def on_prediction_step(self, args, state, control, eval_dataloader=None, **kwargs):
        self.flush_deferred()
        return super().on_prediction_step(args, state, control, eval_dataloader=eval_dataloader, **kwargs)

    def on_evaluate(self, args, state, control, **kwargs):
        self.flush_deferred()
        return super().on_evaluate(args, state, control, **kwargs)

    def on_predict(self, args, state, control, **kwargs):
        self.flush_deferred()
        return super().on_predict(args, state, control, **kwargs)

    def on_save(self, args, state, control, **kwargs):
        self.flush_deferred()
        return super().on_save(args, state, control, **kwargs)

    def on_train_end(self, args, state, control, **kwargs):
        self.flush_deferred()
        return super().on_train_end(args, state, control, **kwargs)


def _flush_at_exit(reference) -> None:
    callback = reference()
    if callback is not None:
        try:
            callback.flush_deferred()
        except Exception:  # noqa: BLE001, S110 - the bar may be closed already; nothing to report at exit
            pass


def defer_progress(trainer) -> None:
    """Replace ``trainer``'s plain ``ProgressCallback`` (not a subclass: a notebook's bar stays) by the deferred one,
    at the same place among its callbacks."""
    callbacks = trainer.callback_handler.callbacks
    for index, callback in enumerate(callbacks):
        if type(callback) is ProgressCallback:
            options = {"max_str_len": callback.max_str_len} if hasattr(callback, "max_str_len") else {}
            callbacks[index] = DeferredProgressCallback(**options)
