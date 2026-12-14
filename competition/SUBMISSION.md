# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): muse-glimmer-30b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @drouyang (Jiannan Ouyang, Merak Compute; X: https://x.com/drouyang)
- Branch of the public fork that holds the final code: opt-meta-muse-glimmer

## What changed and why

A single-GPU lean training step replaces the stock step for this row (HALO_LEAN_STEP, default on). The LM head and loss run only at positions that carry a label. Each decoder layer runs as one hand-written autograd function built on Triton kernels (fused LoRA adds with seeded dropout, norms, gated attention output) with a direct FlashAttention 3 call on Hopper, so frozen base weights get no gradient work. A memory plan keeps activations instead of recomputing them when they fit, and the step is replayed as a CUDA graph when it fits. The gradient clip is folded into the bf16 AdamW, whose multi-tensor launch now also runs on Hopper. Every change has its own switch in halo/env.py; uncovered configurations run the stock step.

Full writeup, including every difference from the base commit: https://merak-compute-halo-competition.static.hf.space/opt-meta-muse-glimmer.html

## Result

Headline point 4096x1 (seq 4k, batch 1), 1x H200: 2417.0 tokens/s/GPU on the base commit
db5cca3f2, 5030.0 tokens/s/GPU with this change (2.081x). Geometric mean over the 9 measured
points: 2.12x. Both sides on the same machine, 3 launches per side, medians of the kit rate. Points not in the list: the base does not fit 32k x 1 or the largest batch at 32k on this GPU (row's base memory profile), and at 16k the base's largest batch is 1, the same point as 16k x 1. Our code runs 32k x 1 at 131.7 GiB peak (one launch outside the kit, not counted).

- seq 1k, batch 1: 1654.0 -> 4789.0 tokens/s/GPU (2.895x)
- seq 2k, batch 1: 2194.0 -> 4922.0 tokens/s/GPU (2.243x)
- seq 4k, batch 1: 2417.0 -> 5030.0 tokens/s/GPU (2.081x)
- seq 8k, batch 1: 2486.0 -> 5002.0 tokens/s/GPU (2.012x)
- seq 16k, batch 1: 2487.0 -> 4868.0 tokens/s/GPU (1.957x)
- seq 1k, batch 16: 2604.0 -> 5272.0 tokens/s/GPU (2.025x)
- seq 2k, batch 8: 2586.0 -> 5203.0 tokens/s/GPU (2.012x)
- seq 4k, batch 5: 2561.0 -> 5095.0 tokens/s/GPU (1.989x)
- seq 8k, batch 2: 2529.0 -> 5010.0 tokens/s/GPU (1.981x)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1
```

1x H200, inside the Halo 1.3.0 image, from the root of a checkout of this branch (and of the base commit for
the comparison). The full row: `python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

## What it builds on

Nothing beyond Halo itself and the libraries its image ships.

## Limits

Single GPU, gradient accumulation 1, no fp16, torch_compile or Liger; needs plain PEFT LoRA on all seven projections with a power-of-two rank from 16 to 128. Not bit-identical to stock from 1024 tokens up (rounding order; LoRA dropout from a seeded stream with the same distribution). Rows under 1024 tokens gain little. The direct FA3 call is Hopper-only; on B200 the model's own attention runs and we claim no speedup there. The first step at a new shape takes three decoder passes. Adds about 4k lines.

## Acknowledgment

- Rules read and accepted by: @drouyang, 2026-12-13
