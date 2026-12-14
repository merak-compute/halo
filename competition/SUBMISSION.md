# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gemma4-26b-a4b-sft-ep8
- Best-use tracks: none
- Team lead: @drouyang (Jiannan Ouyang, Merak Compute; X: https://x.com/drouyang)
- Branch of the public fork that holds the final code: opt-gemma-gemma4-26b

## What changed and why

Sliding-window layers call FlashAttention 2 with its native window instead of Flex or SDPA, and the Flex compile is skipped when FA2 serves every call; a Triton kernel handles causal attention at head dim 512. The softcapped head and cross-entropy are fused and run only on supervised rows. Small ops are fused (tiled RMSNorm backward, one-kernel RoPE, router scale gather). In each MoE layer the dense MLP runs on a side stream next to the routed experts, and expert weight-gradient GEMMs are deferred into communication gaps. FSDP2 units of 10 layers cut collective count 5x, the bf16 AdamW multi-tensor launch now runs on Hopper, and host work is cached. Several pieces (FA2 window, wide-head kernel, tiled norm, FSDP, AdamW) are model-agnostic.

Full writeup, including every difference from the base commit: https://merak-compute-halo-competition.static.hf.space/opt-gemma-gemma4-26b.html

## Result

Headline point 4096x1 (seq 4k, batch 1), 8x H200: 6649.4 tokens/s/GPU on the base commit
db5cca3f2, 9729.2 tokens/s/GPU with this change (1.463x). Geometric mean over the 7 measured
points: 1.52x. Both sides on the same machine, 3 launches per side, medians of the kit rate, interleaved (medians from per-point median step times). Points not in the list: the base fits nothing at 16k or 32k on this GPU (row's base memory profile), and at 8k its largest batch is 1, the same point as 8k x 1.

- seq 1k, batch 1: 2994.2 -> 4718.9 tokens/s/GPU (1.576x)
- seq 2k, batch 1: 5145.7 -> 7699.2 tokens/s/GPU (1.496x)
- seq 4k, batch 1: 6649.4 -> 9729.2 tokens/s/GPU (1.463x)
- seq 8k, batch 1: 6063.7 -> 10625.2 tokens/s/GPU (1.752x)
- seq 1k, batch 8: 7907.3 -> 11753.2 tokens/s/GPU (1.486x)
- seq 2k, batch 5: 8540.5 -> 11689.5 tokens/s/GPU (1.369x)
- seq 4k, batch 2: 7086.5 -> 11040.4 tokens/s/GPU (1.558x)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-sft-ep8 --point 4096x1
```

8x H200, inside the Halo 1.3.0 image, from the root of a checkout of this branch (and of the base commit for
the comparison). The full row: `python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-sft-ep8 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32`.

## What it builds on

Nothing beyond Halo itself and the libraries its image ships.

## Limits

No gain below 1,024 tokens by design (those rows take stock paths). Not bit-identical to base, and FA2's atomic dQ makes runs at 1,024 tokens and above not bitwise reproducible run to run. Deferred weight gradients hold up to 32 GiB of operands. The FSDP change applies under ZeRO-2 only. On 8x B300 at 1024x1 every check passed except the step-2 band, which stock eager also misses there. About 3.2k diff lines in 29 files before the final cleanup.

## Acknowledgment

- Rules read and accepted by: @drouyang, 2026-12-13
