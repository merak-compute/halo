"""Issue the next step's first FSDP2 all-gathers as an optimizer step ends.

Under ZeRO-2 every FSDP2 group is sharded again once its backward is done, and the next forward's first groups (the
root's with the tied embedding, 1.16 GB on gpt-oss-20b, and the first decoder unit's) are gathered at its head: ~7 ms
of device time on 8x H200 during which the first layer cannot run, while between two steps the host logs and fetches
the next batch with the device idle. The callback issues those all-gathers (``FSDPModule.unshard(async_op=True)``)
after the step's last host read (the log, or the step's end when it does not log), so they run beside that host work;
the groups' own pre-forwards then find them issued. ``HALO_FSDP_STEP_END_PREFETCH`` turns it on."""

from __future__ import annotations

from transformers import TrainerCallback

from halo.distributed.fsdp import prefetch_step_head_unshard, step_head_holder
from halo.env import env_flag


def fsdp_step_end_prefetch_enabled() -> bool:
    return env_flag("HALO_FSDP_STEP_END_PREFETCH", True)


class StepHeadPrefetchCallback(TrainerCallback):
    """Registered last, so its events follow every other callback's: nothing after them in a step reads the device
    back, which would wait for the gathers."""

    def __init__(self, trainer) -> None:
        self._trainer = trainer
        self._holder: tuple[object, object] = (None, None)
        self._issued_at: int | None = None

    def on_step_end(self, args, state, control, **kwargs):
        # A step that logs issues them after the log instead (on_log), whose world sums are a host read.
        if not control.should_log:
            self._prefetch(state, control)

    def on_log(self, args, state, control, **kwargs):
        self._prefetch(state, control)

    def _prefetch(self, state, control) -> None:
        trainer = self._trainer
        model = trainer.model
        if not model.training or getattr(trainer, "_pp_runner", None) is not None:
            return
        # A step that goes on to evaluate, save or stop reads the groups sharded: leave them so.
        if control.should_evaluate or control.should_save or control.should_training_stop or control.should_epoch_stop:
            return
        # Once per optimizer step, and not after the last: nothing would consume the gathered weights.
        if state.global_step < 1 or self._issued_at == state.global_step:
            return
        if state.max_steps > 0 and state.global_step >= state.max_steps:
            return
        self._issued_at = state.global_step
        if self._holder[0] is not model:
            self._holder = (model, step_head_holder(model))
        if self._holder[1] is not None:
            prefetch_step_head_unshard(self._holder[1])
