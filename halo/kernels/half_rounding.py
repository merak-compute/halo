"""Rounding an fp32 value to bf16 inside a Triton kernel by bit arithmetic.

A kernel that reproduces an eager chain of bf16 operations has to round each intermediate where the chain stores it.
Written as a cast pair, ``x.to(tl.bfloat16).to(tl.float32)``, the compiler may drop the rounding of a value it never
stores (measured: a fused rotary kernel came out with single-rounded sums, one ulp off the eager chain on a quarter of
the elements, while the same expression beside a store of the intermediate kept its bits). The integer form below is
what ``c10::BFloat16`` does (round to nearest, ties to even) and is opaque to floating-point folding."""

import triton
import triton.language as tl


@triton.jit
def round_to_bf16(x):
    """``x`` (fp32) rounded to the nearest bf16 value, ties to even, returned as fp32. A NaN is not canonicalized."""
    bits = x.to(tl.int32, bitcast=True)
    bias = ((bits >> 16) & 1) + 0x7FFF
    return ((bits + bias) & -65536).to(tl.float32, bitcast=True)
