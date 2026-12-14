# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @drouyang (Jiannan Ouyang, Merak Compute; X: https://x.com/drouyang)
- Branch of the public fork that holds the final code: opt-inkling-inkling2-mini

## What changed and why

Behind one master switch (HALO_INKLING2_FUSED, default on; model side halo/models/families/inkling2_loop_fused.py, kernels halo/kernels/inkling2_*.py). Fused Triton kernels replace the long eager chains of per-token work in each decoder call (attention residuals, short convolutions, head norms, gates), so each activation crosses HBM once. A banded relative-position attention kernel replaces FlexAttention, with FlashAttention 3 for the far part past 1024 tokens. Because the experts and router are frozen, the MoE backward computes input gradients only, with Triton grouped GEMMs, a fused SwiGLU/down/combine node and a router backward over the 8 selected experts. The LM head projects only rows that predict trained tokens, in chunks with a padded weight. A memory-sized checkpoint plan keeps as many decoder calls as fit instead of recomputing them, and CUDA graphs remove launch overhead up to 4096 tokens. Rows under 1024 tokens run the stock path.

Full writeup, including every difference from the base commit: https://merak-compute-halo-competition.static.hf.space/opt-inkling-inkling2-mini.html

## Result

Headline point 4096x1 (seq 4k, batch 1), 1x H200: 2677.1 tokens/s/GPU on the base commit
db5cca3f2, 13057.1 tokens/s/GPU with this change (4.877x). Geometric mean over the 9 measured
points: 5.45x. Both sides on the same machine, 3 launches per side, medians of the kit rate. Points not in the list: the base does not fit 32k x 1 or the largest batch at 32k on this GPU (row's base memory profile), and at 16k the base's largest batch is 1, the same point as 16k x 1. Our code runs 32k x 1 at 133.8 GiB peak (one launch outside the kit, not counted).

- seq 1k, batch 1: 1119.4 -> 8264.7 tokens/s/GPU (7.383x)
- seq 2k, batch 1: 2220.8 -> 11327.4 tokens/s/GPU (5.101x)
- seq 4k, batch 1: 2677.1 -> 13057.1 tokens/s/GPU (4.877x)
- seq 8k, batch 1: 2740.1 -> 14082.9 tokens/s/GPU (5.140x)
- seq 16k, batch 1: 2612.0 -> 14093.8 tokens/s/GPU (5.396x)
- seq 1k, batch 16: 2700.3 -> 15968.8 tokens/s/GPU (5.914x)
- seq 2k, batch 8: 2863.3 -> 15343.7 tokens/s/GPU (5.359x)
- seq 4k, batch 5: 2896.3 -> 14596.3 tokens/s/GPU (5.040x)
- seq 8k, batch 2: 2810.5 -> 14575.2 tokens/s/GPU (5.186x)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

1x H200, inside the Halo 1.3.0 image, from the root of a checkout of this branch (and of the base commit for
the comparison). The full row: `python scripts/benchmarks/reference/compare.py run inkling2-mini-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

## What it builds on

Nothing beyond Halo itself and the libraries its image ships.

## Limits

LoRA on Inkling 2 Mini, one GPU. From 1024 tokens per row up the numerics are not bit-identical to base (our per-layer gradient test against stock passes at every point); the FlashAttention 3 far-part backward makes runs at 2048 tokens and above not bitwise reproducible run to run; which calls are kept depends on free GPU memory; the CUDA residual kernels need nvcc and sm_90 (Triton kernels serve otherwise). Rows under 1024 tokens get no speedup (stock path). Large diff (about 8k lines).

## Acknowledgment

- Rules read and accepted by: @drouyang, 2026-12-13
