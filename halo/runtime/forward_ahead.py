"""Unused; safe to delete.

A step's forward launched ahead of the step (a captured replay started as soon as the next batch is known) was
tried and dropped: whatever reads the device between the previous step's end and the model call (the trainer's
log, a recorder's host copy of the batch) waits for the launched forward, so almost none of the host's hand-over
work ends up overlapping it."""
