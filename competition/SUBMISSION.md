# Submission

## Track

- Track: opt-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gpt-oss-20b-sft-ep8
- Best-use tracks: none
- Team lead: @drouyang (Jiannan Ouyang, Merak Compute; X: https://x.com/drouyang)
- Branch of the public fork that holds the final code: opt-gpt-oss-20b

## What changed and why

Most of the gain is in the MoE layers. Expert weight-gradient GEMMs are queued and run while a rank waits on DeepEP communication instead of on the critical path. Lightly loaded ranks take over part of the busiest rank's hottest expert (shadow experts): weights go out and gradients come back once per step, so the slowest rank no longer sets the step time. The expert FFN is fused, the output head and cross-entropy are fused, the expert-gradient division is folded into AdamW, FlashAttention 3 is called directly with a CUDA graph for small-batch attention, and ranks are bound to their NUMA nodes. Each change has its own HALO_* switch in halo/env.py.

Full writeup, including every difference from the base commit: https://merak-compute-halo-competition.static.hf.space/opt-gpt-oss-20b.html

## Result

Headline point 4096x1 (seq 4k, batch 1), 8x H200: 9954.0 tokens/s/GPU on the base commit
db5cca3f2, 14291.1 tokens/s/GPU with this change (1.436x). Geometric mean over the 8 measured
points: 1.50x. Both sides on the same machine, 3 launches per side, medians of the kit rate, interleaved b,f,f,b,b,f. Points not in the list: the base runs out of memory at 32k x 1 (so no 32k point); at 4k the base's largest batch (5) ran out of memory in 2 of 3 base launches in our judge's run, so it was dropped; at 16k the base's largest batch is 1, the same point as 16k x 1.

- seq 1k, batch 1: 4855.2 -> 7267.6 tokens/s/GPU (1.497x)
- seq 2k, batch 1: 8270.1 -> 10425.0 tokens/s/GPU (1.261x)
- seq 4k, batch 1: 9954.0 -> 14291.1 tokens/s/GPU (1.436x)
- seq 8k, batch 1: 10867.0 -> 16286.8 tokens/s/GPU (1.499x)
- seq 16k, batch 1: 10610.4 -> 16017.1 tokens/s/GPU (1.510x)
- seq 1k, batch 16: 11932.1 -> 19382.8 tokens/s/GPU (1.624x)
- seq 2k, batch 8: 11808.6 -> 19064.1 tokens/s/GPU (1.614x)
- seq 8k, batch 2: 11255.0 -> 17606.2 tokens/s/GPU (1.564x)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-ep8 --point 4096x1
```

8x H200, inside the Halo 1.3.0 image, from the root of a checkout of this branch (and of the base commit for
the comparison). The full row: `python scripts/benchmarks/reference/compare.py run gpt-oss-20b-sft-ep8 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

## What it builds on

Nothing beyond Halo itself and the libraries its image ships.

## Limits

Single node at EP8; multi-node and pipeline parallelism not tested. Training is not bit-identical to stock (shadow experts, fused head and batched router aux loss change summation order); our per-layer gradient test against stock passes. The weight-gradient queue holds up to 48 GiB of GEMM operands, sized from step 1. Shadow experts assume rank-uniform token counts (true for the kit's fixed-length rows). The FA3 direct path and attention graph are Hopper paths; Blackwell runs the base FlashAttention 4 path.

## Acknowledgment

- Rules read and accepted by: @drouyang, 2026-12-13
