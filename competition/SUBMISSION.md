# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): qwen3-4b-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @drouyang (Jiannan Ouyang, Merak Compute; X: https://x.com/drouyang)
- Branch of the public fork that holds the final code: opt-hf-qwen3-4b

## What changed and why

A lean training step for single-GPU LoRA SFT (halo/trainers/lean_sft_step.py, halo/models/lean_decoder_blocks.py, Triton kernels under halo/kernels/). The decoder forward and backward are captured once and replayed as CUDA graphs, which removes the per-step launch and host overhead that dominates short rows. The LoRA blocks have a hand-written backward with fused dropout, residual, SwiGLU, q/k-norm and RoPE kernels and batched adapter GEMMs, so frozen base weights get no gradient work and fewer activations are kept. The output head and loss run only at trained positions, in chunks, with a fused row cross-entropy. Long multi-row batches run in row groups so more activations stay resident instead of being recomputed. Every part sits behind a HALO_LEAN_STEP_* switch read through halo/env.py; any uncovered configuration falls back to the stock step.

Full writeup, including every difference from the base commit: https://merak-compute-halo-competition.static.hf.space/opt-hf-qwen3-4b.html

## Result

Headline point 4096x1 (seq 4k, batch 1), 1x H100: 10299.4 tokens/s/GPU on the base commit
db5cca3f2, 23597.9 tokens/s/GPU with this change (2.291x). Geometric mean over the 12 measured
points: 2.12x. Both sides on the same machine, 3 launches per side, medians of the kit rate, alternating.

- seq 1k, batch 1: 2608.9 -> 23696.2 tokens/s/GPU (9.083x)
- seq 2k, batch 1: 5380.3 -> 24866.2 tokens/s/GPU (4.622x)
- seq 4k, batch 1: 10299.4 -> 23597.9 tokens/s/GPU (2.291x)
- seq 8k, batch 1: 11411.6 -> 20586.0 tokens/s/GPU (1.804x)
- seq 16k, batch 1: 9931.5 -> 16175.5 tokens/s/GPU (1.629x)
- seq 32k, batch 1: 7593.3 -> 10823.1 tokens/s/GPU (1.425x)
- seq 1k, batch 32: 14850.9 -> 27114.1 tokens/s/GPU (1.826x)
- seq 2k, batch 32: 14705.6 -> 25900.6 tokens/s/GPU (1.761x)
- seq 4k, batch 16: 13851.5 -> 23804.8 tokens/s/GPU (1.719x)
- seq 8k, batch 8: 12436.5 -> 20493.3 tokens/s/GPU (1.648x)
- seq 16k, batch 4: 10326.8 -> 16226.0 tokens/s/GPU (1.571x)
- seq 32k, batch 2: 7706.1 -> 10826.3 tokens/s/GPU (1.405x)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 4096x1
```

1x H100, inside the Halo 1.3.0 image, from the root of a checkout of this branch (and of the base commit for
the comparison). The full row: `python scripts/benchmarks/reference/compare.py run qwen3-4b-sft-lora-1gpu --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

## What it builds on

Nothing beyond Halo itself and the libraries its image ships.

## Limits

Single GPU only (no FSDP/TP/CP/PP/EP), gradient_accumulation_steps 1, bf16, plain frozen head; anything else runs the stock step. LoRA dropout masks are drawn by a seeded hash, not torch's Philox, so masks differ from stock with the same distribution. Gains shrink with sequence length (1.4x at 32k) as GEMM time dominates. Adds about 4k lines and a Triton warm-up at load.

## Acknowledgment

- Rules read and accepted by: @drouyang, 2026-12-13
