"""Intentionally empty.

A fused RMSNorm kernel for half-precision rows under an fp32 weight was drafted here and measured (8x H200 round,
one-GPU microbench at 16,384 x 2,880 rows: forward + backward 0.39 ms against 0.83 ms for the cast path). It was never
wired in: every row measured loads its norm weights in the run dtype, where torch's native ``F.rms_norm`` already runs
as one kernel each way (0.22 ms) with the cast path's bits. Nothing imports this module."""
