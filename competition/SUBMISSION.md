# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): nemotron-3.5-lightning-sft-ep8
- Best-use tracks: none
- Team lead: @drouyang (Jiannan Ouyang, Merak Compute; X: https://x.com/drouyang)
- Branch of the public fork that holds the final code: opt-nemotron-lightning

## What changed and why

The Mamba-2 mixer runs a chunked SSD scan written in Triton with a fused gated group RMSNorm, in place of the base PyTorch scan. The router and the routed-expert FFN are leaner: fewer kernels, and no GEMMs for outputs nothing reads. A keep plan sized from device memory replaces most activation recompute. Expert communication overlaps compute and the data-parallel gradient reduce starts early. Only trained rows reach the head, which computes the loss in wide fused chunks. The bf16 AdamW multi-tensor launch now also runs on Hopper. The head, trained-rows, router sweep, AdamW and FSDP changes are generic, not Nemotron-gated. Numeric changes have HALO_* switches.

Full writeup, including every difference from the base commit: https://merak-compute-halo-competition.static.hf.space/opt-nemotron-lightning.html

## Result

Headline point 4096x1 (seq 4k, batch 1), 8x H100: 5753.8 tokens/s/GPU on the base commit
db5cca3f2, 12757.5 tokens/s/GPU with this change (2.217x). Geometric mean over the 9 measured
points: 2.14x. Both sides on the same machine, 3 launches per side, medians of the kit rate, alternated b,f,f,b,b,f. Points not in the list: the base does not fit 32k x 1 or the largest batch at 32k on this GPU (row's base memory profile), and at 16k the base's largest batch is 1, the same point as 16k x 1.

- seq 1k, batch 1: 2459.4 -> 5175.3 tokens/s/GPU (2.104x)
- seq 2k, batch 1: 4403.0 -> 8817.1 tokens/s/GPU (2.003x)
- seq 4k, batch 1: 5753.8 -> 12757.5 tokens/s/GPU (2.217x)
- seq 8k, batch 1: 6557.7 -> 14948.5 tokens/s/GPU (2.280x)
- seq 16k, batch 1: 6812.4 -> 14756.8 tokens/s/GPU (2.166x)
- seq 1k, batch 16: 7135.9 -> 15901.0 tokens/s/GPU (2.228x)
- seq 2k, batch 12: 7291.2 -> 15287.8 tokens/s/GPU (2.097x)
- seq 4k, batch 7: 7302.0 -> 15037.3 tokens/s/GPU (2.059x)
- seq 8k, batch 3: 7112.6 -> 14885.9 tokens/s/GPU (2.093x)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-sft-ep8 --point 4096x1
```

8x H100, inside the Halo 1.3.0 image, from the root of a checkout of this branch (and of the base commit for
the comparison). The full row: `python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-sft-ep8 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

## What it builds on

Nothing beyond Halo itself and the libraries its image ships.

## Limits

Mamba-2 is still about 58% of a step, so the scan remains the largest target. Not bit-identical to base (TF32 scan backward, router and head rounding); our per-layer gradient test against stock passes. The keep plan uses up to 75.5% of device memory. Unsupported shapes fall back to the base scan. Blackwell: only a compile fix, no speed claim. Headline numbers are one launch per point from our judge (base three).

## Acknowledgment

- Rules read and accepted by: @drouyang, 2026-12-13
