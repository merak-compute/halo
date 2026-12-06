"""The block / message attention residual (:func:`halo.kernels.inkling2_loop_fused.block_residual`), forward and
backward, as CUDA kernels that read each token's rows once.

The Triton kernels make two passes over a token's rows (the norms and dots, then the outputs); at 16,384 tokens the
second pass comes from DRAM, not L2 (their rate over both passes, ~3.8 TB/s, is the device's). Here one block of 288
threads takes one token, stages its rows (and in the backward its output gradients) in shared memory as they are,
reduces the norms and dots, and writes the outputs from shared memory, 16 bytes a thread at a time. Another reduction
order than the Triton kernels', so only for the steps that need not keep the exact one (``relaxed``, above 1,024
tokens).

Plain CUDA (no torch headers), one source per direction and query count, built by six ``nvcc`` processes at once and
linked into a shared library called through ``ctypes``: the build starts in the background when the model's config is
seen (:func:`start_build`), so it runs while the weights load (~10 s, done before they are), and
:func:`finish_build` (at the first fused call) waits for it. The library is kept under /tmp by source hash for
later processes. Where nvcc, the build or the load fails, the Triton kernels serve."""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import subprocess
import threading
import time

import torch

logger = logging.getLogger(__name__)

_COMMON = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <math.h>

typedef __nv_bfloat16 bf16;
constexpr int kThreads = 288;

// Eight consecutive elements per access: one 16-byte load of bf16, two of fp32.
__device__ __forceinline__ void load8(const bf16* p, float v[8]) {
  uint4 u = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) { float2 f = __bfloat1622float2(b[i]); v[2 * i] = f.x; v[2 * i + 1] = f.y; }
}
__device__ __forceinline__ void load8(const float* p, float v[8]) {
  float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
__device__ __forceinline__ void store8(bf16* p, const float v[8]) {
  uint4 u;
  __nv_bfloat162* b = reinterpret_cast<__nv_bfloat162*>(&u);
#pragma unroll
  for (int i = 0; i < 4; ++i) b[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
  *reinterpret_cast<uint4*>(p) = u;
}
__device__ __forceinline__ void store8(float* p, const float v[8]) {
  *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
  *reinterpret_cast<float4*>(p + 4) = make_float4(v[4], v[5], v[6], v[7]);
}
// Rounded to the type ``p`` points to (as the Triton kernel rounds a gradient before adding another to it).
__device__ __forceinline__ void round8(const bf16*, float v[8]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(__float2bfloat16_rn(v[i]));
}
__device__ __forceinline__ void round8(const float*, float*) {}

template <int R, int V, int NW>
__device__ __forceinline__ void block_reduce(float (&acc)[R][V], float (&red)[R * V][NW]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int j = 0; j < R; ++j)
#pragma unroll
    for (int v = 0; v < V; ++v) {
      float s = acc[j][v];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      if (lane == 0) red[j * V + v][warp] = s;
    }
  __syncthreads();
}

// Rows of a token: NB bf16 blocks, then the extra row (ET, if HAS_EXT), then the partial row (PT).
template <int NB, int K, bool HAS_EXT, typename ET, typename PT>
__global__ void __launch_bounds__(kThreads) br_fwd_kernel(
    const bf16* __restrict__ blk, long sbt, long sbn, const ET* __restrict__ ext, long set_,
    const PT* __restrict__ par, long spt, const float* __restrict__ q, float* __restrict__ out, long ost, long osk,
    int H, float eps, float scale) {
  constexpr int R = NB + (HAS_EXT ? 1 : 0) + 1;
  constexpr int NW = kThreads / 32;
  constexpr int V = K + 1;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16* sb = reinterpret_cast<bf16*>(smem_raw);
  ET* se = reinterpret_cast<ET*>(smem_raw + sizeof(bf16) * NB * H);
  PT* sp = reinterpret_cast<PT*>(smem_raw + sizeof(bf16) * NB * H + (HAS_EXT ? sizeof(ET) * H : 0));
  __shared__ float red[R * V][NW];
  __shared__ float coef[R][K];
  const long t = blockIdx.x;
  const bf16* b = blk + t * sbt;
  const ET* e = ext + t * set_;
  const PT* p = par + t * spt;
  float acc[R][V];
#pragma unroll
  for (int j = 0; j < R; ++j)
#pragma unroll
    for (int v = 0; v < V; ++v) acc[j][v] = 0.f;
  for (int h = threadIdx.x * 8; h < H; h += kThreads * 8) {
    float x[R][8];
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      *reinterpret_cast<uint4*>(sb + j * H + h) = *reinterpret_cast<const uint4*>(b + j * sbn + h);
      load8(sb + j * H + h, x[j]);
    }
    if constexpr (HAS_EXT) { load8(e + h, x[NB]); store8(se + h, x[NB]); }
    load8(p + h, x[R - 1]);
    store8(sp + h, x[R - 1]);
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[j][0] += x[j][i] * x[j][i];
#pragma unroll
    for (int k = 0; k < K; ++k) {
      float qq[8];
      load8(q + (long)k * H + h, qq);
#pragma unroll
      for (int j = 0; j < R; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[j][1 + k] += x[j][i] * qq[i];
    }
  }
  block_reduce<R, V, NW>(acc, red);
  if (threadIdx.x < K) {
    const int k = threadIdx.x;
    float r[R], lg[R], mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < R; ++j) {
      float ss = 0.f, dq = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) { ss += red[j * V][w]; dq += red[j * V + 1 + k][w]; }
      r[j] = rsqrtf(ss / H + eps);
      lg[j] = dq * (r[j] * scale);
      mx = fmaxf(mx, lg[j]);
    }
    float den = 0.f;
#pragma unroll
    for (int j = 0; j < R; ++j) { lg[j] = expf(lg[j] - mx); den += lg[j]; }
#pragma unroll
    for (int j = 0; j < R; ++j) coef[j][k] = lg[j] / den * r[j];
  }
  __syncthreads();
  float* o = out + t * ost;
  for (int h = threadIdx.x * 8; h < H; h += kThreads * 8) {
    float x[R][8];
#pragma unroll
    for (int j = 0; j < NB; ++j) load8(sb + j * H + h, x[j]);
    if constexpr (HAS_EXT) load8(se + h, x[NB]);
    load8(sp + h, x[R - 1]);
#pragma unroll
    for (int k = 0; k < K; ++k) {
      float v[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] = 0.f;
#pragma unroll
      for (int j = 0; j < R; ++j) {
        const float c = coef[j][k];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] += c * x[j][i];
      }
      store8(o + k * osk + h, v);
    }
  }
}

// The backward (the math of the Triton _br_bwd_kernel). ``split``: output gradient k at dk + t * H (else
// d0 + t * K * H + k * H). ``padd``: the partial state's other gradient (bf16 or fp32), added after rounding this
// one. ``bacc``: dblk holds the block states' gradient so far; this one is rounded and added to it.
template <int NB, int K, bool HAS_EXT, typename ET, typename PT>
__global__ void __launch_bounds__(kThreads) br_bwd_kernel(
    const bf16* __restrict__ blk, long sbt, long sbn, const ET* __restrict__ ext, long set_,
    const PT* __restrict__ par, long spt, const float* __restrict__ q, const float* d0, const float* d1,
    const float* d2, const float* d3, int split, const void* padd, int padd_f32, int has_padd, bf16* dblk, int bacc,
    ET* __restrict__ dext, PT* dpar, int H, float eps, float scale) {
  constexpr int R = NB + (HAS_EXT ? 1 : 0) + 1;
  constexpr int NW = kThreads / 32;
  constexpr int V = 1 + 2 * K;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float* sd = reinterpret_cast<float*>(smem_raw);
  bf16* sb = reinterpret_cast<bf16*>(smem_raw + sizeof(float) * K * H);
  ET* se = reinterpret_cast<ET*>(smem_raw + sizeof(float) * K * H + sizeof(bf16) * NB * H);
  PT* sp = reinterpret_cast<PT*>(smem_raw + sizeof(float) * K * H + sizeof(bf16) * NB * H +
                                 (HAS_EXT ? sizeof(ET) * H : 0));
  __shared__ float red[R * V][NW];
  __shared__ float cw[R][K], cs[R][K], cr[R], cg[R];
  const long t = blockIdx.x;
  const bf16* b = blk + t * sbt;
  const ET* e = ext + t * set_;
  const PT* p = par + t * spt;
  const float* dk_ptr[4] = {d0, d1, d2, d3};
  float acc[R][V];
#pragma unroll
  for (int j = 0; j < R; ++j)
#pragma unroll
    for (int v = 0; v < V; ++v) acc[j][v] = 0.f;
  for (int h = threadIdx.x * 8; h < H; h += kThreads * 8) {
    float x[R][8];
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      *reinterpret_cast<uint4*>(sb + j * H + h) = *reinterpret_cast<const uint4*>(b + j * sbn + h);
      load8(sb + j * H + h, x[j]);
    }
    if constexpr (HAS_EXT) { load8(e + h, x[NB]); store8(se + h, x[NB]); }
    load8(p + h, x[R - 1]);
    store8(sp + h, x[R - 1]);
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc[j][0] += x[j][i] * x[j][i];
#pragma unroll
    for (int k = 0; k < K; ++k) {
      float qq[8], dd[8];
      load8(q + (long)k * H + h, qq);
      load8(split ? dk_ptr[k] + t * H + h : d0 + t * (long)K * H + (long)k * H + h, dd);
      store8(sd + k * H + h, dd);
#pragma unroll
      for (int j = 0; j < R; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) { acc[j][1 + k] += x[j][i] * qq[i]; acc[j][1 + K + k] += x[j][i] * dd[i]; }
    }
  }
  block_reduce<R, V, NW>(acc, red);
  if (threadIdx.x == 0) {
    float r[R], lg[R][K], w[R][K], dW[R][K], m[R];
#pragma unroll
    for (int j = 0; j < R; ++j) {
      float tot[V];
#pragma unroll
      for (int v = 0; v < V; ++v) {
        tot[v] = 0.f;
#pragma unroll
        for (int ww = 0; ww < NW; ++ww) tot[v] += red[j * V + v][ww];
      }
      r[j] = rsqrtf(tot[0] / H + eps);
#pragma unroll
      for (int k = 0; k < K; ++k) { lg[j][k] = tot[1 + k] * (r[j] * scale); dW[j][k] = tot[1 + K + k] * r[j]; }
      m[j] = 0.f;
    }
#pragma unroll
    for (int k = 0; k < K; ++k) {
      float mx = -INFINITY, den = 0.f, tk = 0.f;
#pragma unroll
      for (int j = 0; j < R; ++j) mx = fmaxf(mx, lg[j][k]);
#pragma unroll
      for (int j = 0; j < R; ++j) { w[j][k] = expf(lg[j][k] - mx); den += w[j][k]; }
#pragma unroll
      for (int j = 0; j < R; ++j) { w[j][k] /= den; tk += w[j][k] * dW[j][k]; }
#pragma unroll
      for (int j = 0; j < R; ++j) {
        const float ds = w[j][k] * (dW[j][k] - tk);
        m[j] += w[j][k] * dW[j][k] + ds * lg[j][k];
        cw[j][k] = w[j][k];
        cs[j][k] = scale * ds;
      }
    }
#pragma unroll
    for (int j = 0; j < R; ++j) { cr[j] = r[j]; cg[j] = r[j] * r[j] * (m[j] / H); }
  }
  __syncthreads();
  for (int h = threadIdx.x * 8; h < H; h += kThreads * 8) {
    float dy[R][8];
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i) dy[j][i] = 0.f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      float qq[8], dd[8];
      load8(q + (long)k * H + h, qq);
      load8(sd + k * H + h, dd);
#pragma unroll
      for (int j = 0; j < R; ++j) {
        const float a = cw[j][k], s = cs[j][k];
#pragma unroll
        for (int i = 0; i < 8; ++i) dy[j][i] += a * dd[i] + s * qq[i];
      }
    }
#pragma unroll
    for (int j = 0; j < R; ++j) {
      float x[8];
      if (j < NB) load8(sb + j * H + h, x);
      else if (HAS_EXT && j == NB) load8(se + h, x);
      else load8(sp + h, x);
      const float rj = cr[j], gj = cg[j];
#pragma unroll
      for (int i = 0; i < 8; ++i) dy[j][i] = rj * dy[j][i] - x[i] * gj;
    }
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      bf16* outp = dblk + t * (long)NB * H + j * H + h;
      if (bacc) {
        float prev[8];
        round8(outp, dy[j]);
        load8(outp, prev);
#pragma unroll
        for (int i = 0; i < 8; ++i) dy[j][i] += prev[i];
      }
      store8(outp, dy[j]);
    }
    if constexpr (HAS_EXT) store8(dext + t * H + h, dy[NB]);
    if (has_padd) {
      float other[8];
      round8(dpar, dy[R - 1]);
      if (padd_f32) load8(reinterpret_cast<const float*>(padd) + t * H + h, other);
      else load8(reinterpret_cast<const bf16*>(padd) + t * H + h, other);
#pragma unroll
      for (int i = 0; i < 8; ++i) dy[R - 1][i] += other[i];
    }
    store8(dpar + t * H + h, dy[R - 1]);
  }
}
"""

# The one-query residual read followed by the weighted RMS norm and the cast (``rms_norm_cast`` of the read's row), as
# one kernel each way: the read's fp32 row and its gradient never leave shared memory (the two nodes write the row,
# read it back, and in the backward write its gradient and read that back: four passes over 9.2 kB a token).
_NORM_KERNELS = r"""
template <int NB, bool HAS_EXT, typename ET, typename PT>
__global__ void __launch_bounds__(kThreads) brn_fwd_kernel(
    const bf16* __restrict__ blk, long sbt, long sbn, const ET* __restrict__ ext, long set_,
    const PT* __restrict__ par, long spt, const float* __restrict__ q, const float* __restrict__ w,
    bf16* __restrict__ out, int H, float eps, float scale, float norm_eps) {
  constexpr int R = NB + (HAS_EXT ? 1 : 0) + 1;
  constexpr int NW = kThreads / 32;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  bf16* sb = reinterpret_cast<bf16*>(smem_raw);
  ET* se = reinterpret_cast<ET*>(smem_raw + sizeof(bf16) * NB * H);
  PT* sp = reinterpret_cast<PT*>(smem_raw + sizeof(bf16) * NB * H + (HAS_EXT ? sizeof(ET) * H : 0));
  __shared__ float red[R * 2][NW];
  __shared__ float red1[1][NW];
  __shared__ float coef[R];
  __shared__ float rn;
  const long t = blockIdx.x;
  const bf16* b = blk + t * sbt;
  const ET* e = ext + t * set_;
  const PT* p = par + t * spt;
  float acc[R][2];
#pragma unroll
  for (int j = 0; j < R; ++j) { acc[j][0] = 0.f; acc[j][1] = 0.f; }
  for (int h = threadIdx.x * 8; h < H; h += kThreads * 8) {
    float x[R][8], qq[8];
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      *reinterpret_cast<uint4*>(sb + j * H + h) = *reinterpret_cast<const uint4*>(b + j * sbn + h);
      load8(sb + j * H + h, x[j]);
    }
    if constexpr (HAS_EXT) { load8(e + h, x[NB]); store8(se + h, x[NB]); }
    load8(p + h, x[R - 1]);
    store8(sp + h, x[R - 1]);
    load8(q + h, qq);
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i) { acc[j][0] += x[j][i] * x[j][i]; acc[j][1] += x[j][i] * qq[i]; }
  }
  block_reduce<R, 2, NW>(acc, red);
  if (threadIdx.x == 0) {
    float r[R], lg[R], mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < R; ++j) {
      float ss = 0.f, dq = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) { ss += red[j * 2][ww]; dq += red[j * 2 + 1][ww]; }
      r[j] = rsqrtf(ss / H + eps);
      lg[j] = dq * (r[j] * scale);
      mx = fmaxf(mx, lg[j]);
    }
    float den = 0.f;
#pragma unroll
    for (int j = 0; j < R; ++j) { lg[j] = expf(lg[j] - mx); den += lg[j]; }
#pragma unroll
    for (int j = 0; j < R; ++j) coef[j] = lg[j] / den * r[j];
  }
  __syncthreads();
  float acc1[1][1];
  acc1[0][0] = 0.f;
  for (int h = threadIdx.x * 8; h < H; h += kThreads * 8) {
    float x[8], v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = 0.f;
#pragma unroll
    for (int j = 0; j < R; ++j) {
      if (j < NB) load8(sb + j * H + h, x);
      else if (HAS_EXT && j == NB) load8(se + h, x);
      else load8(sp + h, x);
      const float c = coef[j];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] += c * x[i];
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) acc1[0][0] += v[i] * v[i];
  }
  block_reduce<1, 1, NW>(acc1, red1);
  if (threadIdx.x == 0) {
    float ss = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ++ww) ss += red1[0][ww];
    rn = rsqrtf(ss / H + norm_eps);
  }
  __syncthreads();
  // The row formed again from the staged rows (the same sums), not held: a block's shared memory is its rows alone,
  // so as many blocks run on a multiprocessor as for the read by itself.
  const float r = rn;
  bf16* o = out + t * H;
  for (int h = threadIdx.x * 8; h < H; h += kThreads * 8) {
    float x[8], v[8], ww[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = 0.f;
#pragma unroll
    for (int j = 0; j < R; ++j) {
      if (j < NB) load8(sb + j * H + h, x);
      else if (HAS_EXT && j == NB) load8(se + h, x);
      else load8(sp + h, x);
      const float c = coef[j];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] += c * x[i];
    }
    load8(w + h, ww);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = ww[i] * (v[i] * r);
    store8(o + h, v);
  }
}

// Its backward: ``dy`` is the gradient of the normed bf16 output; the row's own gradient is formed in shared memory
// (the norm's backward from the row itself, not from the rounded output) and feeds the residual's backward.
template <int NB, bool HAS_EXT, typename ET, typename PT>
__global__ void __launch_bounds__(kThreads) brn_bwd_kernel(
    const bf16* __restrict__ blk, long sbt, long sbn, const ET* __restrict__ ext, long set_,
    const PT* __restrict__ par, long spt, const float* __restrict__ q, const float* __restrict__ w,
    const bf16* __restrict__ dy, const void* padd, int padd_f32, int has_padd, bf16* dblk, int bacc,
    ET* __restrict__ dext, PT* dpar, int H, float eps, float scale, float norm_eps) {
  constexpr int R = NB + (HAS_EXT ? 1 : 0) + 1;
  constexpr int NW = kThreads / 32;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  float* sd = reinterpret_cast<float*>(smem_raw);
  bf16* sb = reinterpret_cast<bf16*>(smem_raw + sizeof(float) * H);
  ET* se = reinterpret_cast<ET*>(smem_raw + sizeof(float) * H + sizeof(bf16) * NB * H);
  PT* sp = reinterpret_cast<PT*>(smem_raw + sizeof(float) * H + sizeof(bf16) * NB * H +
                                 (HAS_EXT ? sizeof(ET) * H : 0));
  __shared__ float red[R * 2][NW];
  __shared__ float red2[2][NW];
  __shared__ float red3[R][NW];
  __shared__ float cw[R], cr[R], clg[R], cs[R], cg[R];
  __shared__ float rn, gn;
  const long t = blockIdx.x;
  const bf16* b = blk + t * sbt;
  const ET* e = ext + t * set_;
  const PT* p = par + t * spt;
  float acc[R][2];
#pragma unroll
  for (int j = 0; j < R; ++j) { acc[j][0] = 0.f; acc[j][1] = 0.f; }
  for (int h = threadIdx.x * 8; h < H; h += kThreads * 8) {
    float x[R][8], qq[8];
#pragma unroll
    for (int j = 0; j < NB; ++j) {
      *reinterpret_cast<uint4*>(sb + j * H + h) = *reinterpret_cast<const uint4*>(b + j * sbn + h);
      load8(sb + j * H + h, x[j]);
    }
    if constexpr (HAS_EXT) { load8(e + h, x[NB]); store8(se + h, x[NB]); }
    load8(p + h, x[R - 1]);
    store8(sp + h, x[R - 1]);
    load8(q + h, qq);
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i) { acc[j][0] += x[j][i] * x[j][i]; acc[j][1] += x[j][i] * qq[i]; }
  }
  block_reduce<R, 2, NW>(acc, red);
  if (threadIdx.x == 0) {
    float lg[R], mx = -INFINITY, den = 0.f;
#pragma unroll
    for (int j = 0; j < R; ++j) {
      float ss = 0.f, dq = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) { ss += red[j * 2][ww]; dq += red[j * 2 + 1][ww]; }
      cr[j] = rsqrtf(ss / H + eps);
      clg[j] = dq * (cr[j] * scale);
      mx = fmaxf(mx, clg[j]);
    }
#pragma unroll
    for (int j = 0; j < R; ++j) { lg[j] = expf(clg[j] - mx); den += lg[j]; }
#pragma unroll
    for (int j = 0; j < R; ++j) cw[j] = lg[j] / den;
  }
  __syncthreads();
  // The read's row (as the forward forms it) and the output gradient times the norm's weight.
  float acc2[1][2];
  acc2[0][0] = 0.f;
  acc2[0][1] = 0.f;
  for (int h = threadIdx.x * 8; h < H; h += kThreads * 8) {
    float x[8], v[8], dd[8], ww[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = 0.f;
#pragma unroll
    for (int j = 0; j < R; ++j) {
      if (j < NB) load8(sb + j * H + h, x);
      else if (HAS_EXT && j == NB) load8(se + h, x);
      else load8(sp + h, x);
      const float c = cw[j] * cr[j];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] += c * x[i];
    }
    load8(dy + t * H + h, dd);
    load8(w + h, ww);
#pragma unroll
    for (int i = 0; i < 8; ++i) { dd[i] *= ww[i]; acc2[0][0] += v[i] * v[i]; acc2[0][1] += dd[i] * v[i]; }
    store8(sd + h, dd);
  }
  block_reduce<1, 2, NW>(acc2, red2);
  if (threadIdx.x == 0) {
    float ss = 0.f, dot = 0.f;
#pragma unroll
    for (int ww = 0; ww < NW; ++ww) { ss += red2[0][ww]; dot += red2[1][ww]; }
    const float r = rsqrtf(ss / H + norm_eps);
    rn = r;
    gn = r * r * r * dot / H;
  }
  __syncthreads();
  // The row's gradient, and its dots with the rows.
  const float r_norm = rn, g_norm = gn;
  float acc3[R][1];
#pragma unroll
  for (int j = 0; j < R; ++j) acc3[j][0] = 0.f;
  for (int h = threadIdx.x * 8; h < H; h += kThreads * 8) {
    // The read's row formed again from the staged rows (not held: a block's shared memory is its rows and one
    // gradient row, as for the read's own backward).
    float x[R][8], v[8], d[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = 0.f;
#pragma unroll
    for (int j = 0; j < R; ++j) {
      if (j < NB) load8(sb + j * H + h, x[j]);
      else if (HAS_EXT && j == NB) load8(se + h, x[j]);
      else load8(sp + h, x[j]);
      const float c = cw[j] * cr[j];
#pragma unroll
      for (int i = 0; i < 8; ++i) v[i] += c * x[j][i];
    }
    load8(sd + h, d);
#pragma unroll
    for (int i = 0; i < 8; ++i) d[i] = r_norm * d[i] - v[i] * g_norm;
    store8(sd + h, d);
#pragma unroll
    for (int j = 0; j < R; ++j)
#pragma unroll
      for (int i = 0; i < 8; ++i) acc3[j][0] += x[j][i] * d[i];
  }
  block_reduce<R, 1, NW>(acc3, red3);
  if (threadIdx.x == 0) {
    float dW[R], tk = 0.f;
#pragma unroll
    for (int j = 0; j < R; ++j) {
      float dw = 0.f;
#pragma unroll
      for (int ww = 0; ww < NW; ++ww) dw += red3[j][ww];
      dW[j] = dw * cr[j];
      tk += cw[j] * dW[j];
    }
#pragma unroll
    for (int j = 0; j < R; ++j) {
      const float ds = cw[j] * (dW[j] - tk);
      const float m = cw[j] * dW[j] + ds * clg[j];
      cs[j] = scale * ds;
      cg[j] = cr[j] * cr[j] * (m / H);
    }
  }
  __syncthreads();
  for (int h = threadIdx.x * 8; h < H; h += kThreads * 8) {
    float d[8], qq[8];
    load8(sd + h, d);
    load8(q + h, qq);
#pragma unroll
    for (int j = 0; j < R; ++j) {
      float x[8], g[8];
      if (j < NB) load8(sb + j * H + h, x);
      else if (HAS_EXT && j == NB) load8(se + h, x);
      else load8(sp + h, x);
      const float a = cw[j], s = cs[j], rj = cr[j], gj = cg[j];
#pragma unroll
      for (int i = 0; i < 8; ++i) g[i] = rj * (a * d[i] + s * qq[i]) - x[i] * gj;
      if (j < NB) {
        bf16* outp = dblk + t * (long)NB * H + j * H + h;
        if (bacc) {
          float prev[8];
          round8(outp, g);
          load8(outp, prev);
#pragma unroll
          for (int i = 0; i < 8; ++i) g[i] += prev[i];
        }
        store8(outp, g);
      } else if (HAS_EXT && j == NB) {
        store8(dext + t * H + h, g);
      } else {
        if (has_padd) {
          float other[8];
          round8(dpar, g);
          if (padd_f32) load8(reinterpret_cast<const float*>(padd) + t * H + h, other);
          else load8(reinterpret_cast<const bf16*>(padd) + t * H + h, other);
#pragma unroll
          for (int i = 0; i < 8; ++i) g[i] += other[i];
        }
        store8(dpar + t * H + h, g);
      }
    }
  }
}
"""

_NORM_FWD_PART = r"""
template <int NB, bool HE, typename ET, typename PT>
static int run(const void* blk, long sbt, long sbn, const void* ext, long set_, const void* par, long spt,
               const float* q, const float* w, void* out, long tokens, int H, float eps, float norm_eps,
               cudaStream_t stream) {
  size_t smem = sizeof(bf16) * NB * H + (HE ? sizeof(ET) * H : 0) + sizeof(PT) * H;
  auto kern = brn_fwd_kernel<NB, HE, ET, PT>;
  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return 0;
  kern<<<tokens, kThreads, smem, stream>>>((const bf16*)blk, sbt, sbn, (const ET*)ext, set_, (const PT*)par, spt, q,
                                           w, (bf16*)out, H, eps, 1.0f / sqrtf((float)H), norm_eps);
  return cudaPeekAtLastError() == cudaSuccess;
}

#define FWD_ARGS blk, sbt, sbn, ext, set_, par, spt, q, w, out, tokens, H, eps, norm_eps, s

template <int NB, bool HE>
static int types(int ef, int pf, const void* blk, long sbt, long sbn, const void* ext, long set_, const void* par,
                 long spt, const float* q, const float* w, void* out, long tokens, int H, float eps, float norm_eps,
                 cudaStream_t s) {
  if (ef && pf) return run<NB, HE, float, float>(FWD_ARGS);
  if (ef) return run<NB, HE, float, bf16>(FWD_ARGS);
  if (pf) return run<NB, HE, bf16, float>(FWD_ARGS);
  return run<NB, HE, bf16, bf16>(FWD_ARGS);
}

extern "C" int halo_brn_fwd_nNN(const void* blk, long sbt, long sbn, const void* ext, long set_, int he, int ef,
                                const void* par, long spt, int pf, const float* q, const float* w, void* out,
                                long tokens, int H, float eps, float norm_eps, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  return he ? types<NN, true>(ef, pf, FWD_ARGS) : types<NN, false>(ef, pf, FWD_ARGS);
}
"""

_NORM_BWD_PART = r"""
template <int NB, bool HE, typename ET, typename PT>
static int run(const void* blk, long sbt, long sbn, const void* ext, long set_, const void* par, long spt,
               const float* q, const float* w, const void* dy, const void* padd, int padd_f32, int has_padd,
               void* dblk, int bacc, void* dext, void* dpar, long tokens, int H, float eps, float norm_eps,
               cudaStream_t stream) {
  size_t smem = sizeof(float) * H + sizeof(bf16) * NB * H + (HE ? sizeof(ET) * H : 0) + sizeof(PT) * H;
  auto kern = brn_bwd_kernel<NB, HE, ET, PT>;
  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return 0;
  kern<<<tokens, kThreads, smem, stream>>>((const bf16*)blk, sbt, sbn, (const ET*)ext, set_, (const PT*)par, spt, q,
                                           w, (const bf16*)dy, padd, padd_f32, has_padd, (bf16*)dblk, bacc,
                                           (ET*)dext, (PT*)dpar, H, eps, 1.0f / sqrtf((float)H), norm_eps);
  return cudaPeekAtLastError() == cudaSuccess;
}

#define BWD_ARGS blk, sbt, sbn, ext, set_, par, spt, q, w, dy, padd, padd_f32, has_padd, dblk, bacc, dext, dpar, \
                 tokens, H, eps, norm_eps, s

template <int NB, bool HE>
static int types(int ef, int pf, const void* blk, long sbt, long sbn, const void* ext, long set_, const void* par,
                 long spt, const float* q, const float* w, const void* dy, const void* padd, int padd_f32,
                 int has_padd, void* dblk, int bacc, void* dext, void* dpar, long tokens, int H, float eps,
                 float norm_eps, cudaStream_t s) {
  if (ef && pf) return run<NB, HE, float, float>(BWD_ARGS);
  if (ef) return run<NB, HE, float, bf16>(BWD_ARGS);
  if (pf) return run<NB, HE, bf16, float>(BWD_ARGS);
  return run<NB, HE, bf16, bf16>(BWD_ARGS);
}

extern "C" int halo_brn_bwd_nNN(const void* blk, long sbt, long sbn, const void* ext, long set_, int he, int ef,
                                const void* par, long spt, int pf, const float* q, const float* w, const void* dy,
                                const void* padd, int padd_f32, int has_padd, void* dblk, int bacc, void* dext,
                                void* dpar, long tokens, int H, float eps, float norm_eps, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  return he ? types<NN, true>(ef, pf, BWD_ARGS) : types<NN, false>(ef, pf, BWD_ARGS);
}
"""

# One source per (direction, query count): an ``extern "C"`` entry point over the block count, the extra row and the
# two row dtypes.
_FWD_PART = r"""
template <int NB, bool HE, typename ET, typename PT>
static int run(const void* blk, long sbt, long sbn, const void* ext, long set_, const void* par, long spt,
               const float* q, float* out, long ost, long osk, long tokens, int H, float eps, cudaStream_t stream) {
  size_t smem = sizeof(bf16) * NB * H + (HE ? sizeof(ET) * H : 0) + sizeof(PT) * H;
  auto kern = br_fwd_kernel<NB, KK, HE, ET, PT>;
  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return 0;
  kern<<<tokens, kThreads, smem, stream>>>((const bf16*)blk, sbt, sbn, (const ET*)ext, set_, (const PT*)par, spt, q,
                                           out, ost, osk, H, eps, 1.0f / sqrtf((float)H));
  return cudaPeekAtLastError() == cudaSuccess;
}

template <int NB, bool HE>
static int types(int ef, int pf, const void* blk, long sbt, long sbn, const void* ext, long set_, const void* par,
                 long spt, const float* q, float* out, long ost, long osk, long tokens, int H, float eps,
                 cudaStream_t s) {
  if (ef && pf) return run<NB, HE, float, float>(blk, sbt, sbn, ext, set_, par, spt, q, out, ost, osk, tokens, H, eps, s);
  if (ef) return run<NB, HE, float, bf16>(blk, sbt, sbn, ext, set_, par, spt, q, out, ost, osk, tokens, H, eps, s);
  if (pf) return run<NB, HE, bf16, float>(blk, sbt, sbn, ext, set_, par, spt, q, out, ost, osk, tokens, H, eps, s);
  return run<NB, HE, bf16, bf16>(blk, sbt, sbn, ext, set_, par, spt, q, out, ost, osk, tokens, H, eps, s);
}

extern "C" int halo_br_fwd_kKK_nNN(const void* blk, long sbt, long sbn, const void* ext, long set_, int he, int ef,
                                   const void* par, long spt, int pf, const float* q, float* out, long ost, long osk,
                                   long tokens, int H, float eps, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  return he ? types<NN, true>(ef, pf, blk, sbt, sbn, ext, set_, par, spt, q, out, ost, osk, tokens, H, eps, s)
            : types<NN, false>(ef, pf, blk, sbt, sbn, ext, set_, par, spt, q, out, ost, osk, tokens, H, eps, s);
}
"""

_BWD_PART = r"""
template <int NB, bool HE, typename ET, typename PT>
static int run(const void* blk, long sbt, long sbn, const void* ext, long set_, const void* par, long spt,
               const float* q, const float* d0, const float* d1, const float* d2, const float* d3, int split,
               const void* padd, int padd_f32, int has_padd, void* dblk, int bacc, void* dext, void* dpar,
               long tokens, int H, float eps, cudaStream_t stream) {
  size_t smem = sizeof(float) * KK * H + sizeof(bf16) * NB * H + (HE ? sizeof(ET) * H : 0) + sizeof(PT) * H;
  auto kern = br_bwd_kernel<NB, KK, HE, ET, PT>;
  if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) return 0;
  kern<<<tokens, kThreads, smem, stream>>>((const bf16*)blk, sbt, sbn, (const ET*)ext, set_, (const PT*)par, spt, q,
                                           d0, d1, d2, d3, split, padd, padd_f32, has_padd, (bf16*)dblk, bacc,
                                           (ET*)dext, (PT*)dpar, H, eps, 1.0f / sqrtf((float)H));
  return cudaPeekAtLastError() == cudaSuccess;
}

#define BWD_ARGS blk, sbt, sbn, ext, set_, par, spt, q, d0, d1, d2, d3, split, padd, padd_f32, has_padd, dblk, bacc, \
                 dext, dpar, tokens, H, eps, s

template <int NB, bool HE>
static int types(int ef, int pf, const void* blk, long sbt, long sbn, const void* ext, long set_, const void* par,
                 long spt, const float* q, const float* d0, const float* d1, const float* d2, const float* d3,
                 int split, const void* padd, int padd_f32, int has_padd, void* dblk, int bacc, void* dext,
                 void* dpar, long tokens, int H, float eps, cudaStream_t s) {
  if (ef && pf) return run<NB, HE, float, float>(BWD_ARGS);
  if (ef) return run<NB, HE, float, bf16>(BWD_ARGS);
  if (pf) return run<NB, HE, bf16, float>(BWD_ARGS);
  return run<NB, HE, bf16, bf16>(BWD_ARGS);
}

extern "C" int halo_br_bwd_kKK_nNN(const void* blk, long sbt, long sbn, const void* ext, long set_, int he, int ef,
                                   const void* par, long spt, int pf, const float* q, const float* d0,
                                   const float* d1, const float* d2, const float* d3, int split, const void* padd,
                                   int padd_f32, int has_padd, void* dblk, int bacc, void* dext, void* dpar,
                                   long tokens, int H, float eps, void* stream) {
  cudaStream_t s = (cudaStream_t)stream;
  return he ? types<NN, true>(ef, pf, BWD_ARGS) : types<NN, false>(ef, pf, BWD_ARGS);
}
"""

_QUERIES = (1, 3, 4)
_BLOCKS = (0, 1, 2, 3, 4)
# Tokens per step above which the residuals run here: the steps whose block residuals already run relaxed (1024x1
# keeps the Triton kernels' exact reduction order).
MIN_TOKENS = 1024
# Row length from which they do.
MIN_LENGTH = 1024
# Longest finish_build waits for the build: past it the Triton kernels serve (a build never holds the run).
BUILD_TIMEOUT_S = 300
_STATE: dict = {"proc": None, "path": None, "lib": None, "done": False}
_LOCK = threading.Lock()


def _sources() -> dict[str, str]:
    parts = {}
    for k in _QUERIES:
        for n in _BLOCKS:
            head = _COMMON + f"#define KK {k}\n#define NN {n}\n"
            parts[f"fwd{k}_{n}"] = head + _FWD_PART.replace("kKK_nNN", f"k{k}_n{n}")
            parts[f"bwd{k}_{n}"] = head + _BWD_PART.replace("kKK_nNN", f"k{k}_n{n}")
    for n in _BLOCKS:
        head = _COMMON + _NORM_KERNELS + f"#define NN {n}\n"
        parts[f"nfwd_{n}"] = head + _NORM_FWD_PART.replace("_nNN", f"_n{n}")
        parts[f"nbwd_{n}"] = head + _NORM_BWD_PART.replace("_nNN", f"_n{n}")
    return parts


def _paths() -> tuple[str, str]:
    digest = hashlib.sha1("".join(sorted(_sources().values())).encode()).hexdigest()[:12]
    directory = os.path.join("/tmp", f"halo_br_cuda_{os.getuid()}")
    return directory, os.path.join(directory, f"br_{digest}.so")


def start_build() -> None:
    """Start the nvcc builds in the background (once per process), unless the library is already there."""
    from halo.env import inkling2_br_cuda_enabled  # noqa: PLC0415

    with _LOCK:
        if _STATE["done"] or _STATE["proc"] is not None or not inkling2_br_cuda_enabled():
            return
        try:
            directory, path = _paths()
            _STATE["path"] = path
            if os.path.exists(path):
                return
            from torch.utils.cpp_extension import CUDA_HOME  # noqa: PLC0415

            nvcc = os.path.join(CUDA_HOME or "/usr/local/cuda", "bin", "nvcc")
            if not os.path.exists(nvcc):
                _STATE["done"] = True
                return
            work = os.path.join(directory, f"build_{os.getpid()}")
            os.makedirs(work, exist_ok=True)
            objects = []
            commands = []
            for name, source in _sources().items():
                with open(os.path.join(work, f"{name}.cu"), "w") as handle:
                    handle.write(source)
                objects.append(os.path.join(work, f"{name}.o"))
                commands.append(
                    f"{nvcc} -O3 -arch=sm_90 -std=c++17 -Xcompiler -fPIC -c {work}/{name}.cu -o {objects[-1]} &"
                )
            staging = f"{path}.{os.getpid()}.tmp"
            # Compiled at once, linked to a file of this process's own and renamed into place: no lock another
            # process could hold.
            script = "\n".join(
                ["set -e", *commands, "wait", f"{nvcc} --shared -o {staging} {' '.join(objects)}", f"mv -f {staging} {path}"]
            )
            _STATE["proc"] = subprocess.Popen(
                ["/bin/sh", "-c", script.replace("&\n", "& \n")], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
            )
        except Exception as error:  # noqa: BLE001 - any build problem keeps the Triton kernels
            _STATE["done"] = True
            logger.info(f"Inkling-2-Mini CUDA block residual unavailable: {type(error).__name__}: {error}")


def finish_build() -> None:
    """Wait for the build (at most BUILD_TIMEOUT_S) and load the library."""
    with _LOCK:
        if _STATE["done"]:
            return
        _STATE["done"] = True
        proc, path = _STATE["proc"], _STATE["path"]
        try:
            if proc is not None:
                started = time.perf_counter()
                try:
                    _, err = proc.communicate(timeout=BUILD_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    raise RuntimeError("the build took too long") from None
                if proc.returncode != 0:
                    raise RuntimeError(f"nvcc exited {proc.returncode}: {err.decode(errors='replace')[-300:]}")
                logger.info(f"Inkling-2-Mini CUDA block residual built (waited {time.perf_counter() - started:.1f} s)")
            if path is None or not os.path.exists(path):
                return
            lib = ctypes.CDLL(path)
            vp, i64, i32, f32 = ctypes.c_void_p, ctypes.c_long, ctypes.c_int, ctypes.c_float
            fwd = [vp, i64, i64, vp, i64, i32, i32, vp, i64, i32, vp, vp, i64, i64, i64, i32, f32, vp]
            bwd = [vp, i64, i64, vp, i64, i32, i32, vp, i64, i32, vp, vp, vp, vp, vp, i32, vp, i32, i32, vp, i32,
                   vp, vp, i64, i32, f32, vp]
            entries = {}
            for k in _QUERIES:
                for n in _BLOCKS:
                    for kind, argtypes in (("fwd", fwd), ("bwd", bwd)):
                        function = getattr(lib, f"halo_br_{kind}_k{k}_n{n}")
                        function.restype = i32
                        function.argtypes = argtypes
                        entries[(kind, k, n)] = function
            nfwd = [vp, i64, i64, vp, i64, i32, i32, vp, i64, i32, vp, vp, vp, i64, i32, f32, f32, vp]
            nbwd = [vp, i64, i64, vp, i64, i32, i32, vp, i64, i32, vp, vp, vp, vp, i32, i32, vp, i32, vp, vp, i64,
                    i32, f32, f32, vp]
            for n in _BLOCKS:
                for kind, argtypes in (("nfwd", nfwd), ("nbwd", nbwd)):
                    function = getattr(lib, f"halo_br{kind[:1]}_{kind[1:]}_n{n}")
                    function.restype = i32
                    function.argtypes = argtypes
                    entries[(kind, 1, n)] = function
            _STATE["lib"] = entries
            logger.info(f"Inkling-2-Mini CUDA block residual loaded ({len(entries)} kernels)")
        except Exception as error:  # noqa: BLE001 - any build problem keeps the Triton kernels
            logger.info(f"Inkling-2-Mini CUDA block residual unavailable: {type(error).__name__}: {str(error)[:300]}")


def _entry(kind: str, k: int, n: int):
    from halo.env import inkling2_br_cuda_enabled  # noqa: PLC0415

    entries = _STATE["lib"]
    return entries.get((kind, k, n)) if entries is not None and inkling2_br_cuda_enabled() else None


def _vectorizable(H: int, pairs) -> bool:
    """16-byte accesses: every row start 16-byte aligned (pointers and strides, in elements, multiples of 8)."""
    if H % 8:
        return False
    for tensor, strides in pairs:
        if tensor is None:
            continue
        if tensor.data_ptr() % 16 or any(s % 8 for s in strides):
            return False
    return True


def _stream() -> int:
    return torch.cuda.current_stream().cuda_stream


def backward(blk, stride_bt, stride_bn, n, ext, stride_e, has_ext, par, stride_p, q, douts, split, padd, dblk, bacc,
             dext, dpar, tokens, H, eps) -> bool:
    """The backward into ``dblk`` / ``dext`` / ``dpar`` (as the Triton _br_bwd_kernel writes them) where the library
    covers the case; False otherwise. ``douts``: four fp32 gradients (one ``[tokens, K, H]``, or with ``split`` one
    ``[tokens, H]`` per row, padded with the first)."""
    entry = _entry("bwd", q.shape[0], n)
    if entry is None or (n and blk.dtype != torch.bfloat16):
        return False
    if par.dtype not in (torch.bfloat16, torch.float32) or dpar.dtype != par.dtype or not dpar.is_contiguous():
        return False
    if has_ext and (ext.dtype not in (torch.bfloat16, torch.float32) or dext is None or dext.dtype != ext.dtype
                    or not dext.is_contiguous()):
        return False
    if any(d.dtype != torch.float32 or not d.is_contiguous() for d in douts):
        return False
    if n and (dblk is None or dblk.dtype != torch.bfloat16 or not dblk.is_contiguous()):
        return False
    if padd is not None and (padd.dtype not in (torch.bfloat16, torch.float32) or not padd.is_contiguous()):
        return False
    pairs = [(blk if n else None, (stride_bt, stride_bn)), (ext if has_ext else None, (stride_e,)), (par, (stride_p,)),
             (dblk if n else None, ()), (dext if has_ext else None, ()), (dpar, ()), (padd, ())]
    pairs += [(d, ()) for d in douts]
    if not _vectorizable(H, pairs):
        return False
    q = q.float().contiguous()
    return bool(
        entry(
            blk.data_ptr(), stride_bt, stride_bn, ext.data_ptr(), stride_e, int(has_ext),
            int(ext.dtype == torch.float32), par.data_ptr(), stride_p, int(par.dtype == torch.float32), q.data_ptr(),
            *(d.data_ptr() for d in douts), int(bool(split)), (padd if padd is not None else dpar).data_ptr(),
            int(padd is not None and padd.dtype == torch.float32), int(padd is not None),
            (dblk if dblk is not None else dpar).data_ptr(), int(bool(bacc)),
            (dext if dext is not None else dpar).data_ptr(), dpar.data_ptr(), tokens, H, float(eps), _stream(),
        )
    )


def norm_ready(n: int) -> bool:
    """Whether the library holds the fused read + norm kernels for ``n`` blocks."""
    return _entry("nfwd", 1, n) is not None and _entry("nbwd", 1, n) is not None


def _rows_ok(n, blk, ext, has_ext, par) -> bool:
    if n and blk.dtype != torch.bfloat16:
        return False
    if par.dtype not in (torch.bfloat16, torch.float32):
        return False
    return not has_ext or ext.dtype in (torch.bfloat16, torch.float32)


def norm_forward(blk, stride_bt, stride_bn, n, ext, stride_e, has_ext, par, stride_p, q, weight, out, tokens, H, eps,
                 norm_eps) -> bool:
    """The one-query read followed by ``weight * (row * rsqrt(mean(row^2) + norm_eps))`` into ``out`` (bf16
    ``[tokens, H]``), as one kernel; ``weight`` fp32 ``[H]``. False where the library does not cover the case."""
    entry = _entry("nfwd", 1, n)
    if entry is None or q.shape[0] != 1 or not _rows_ok(n, blk, ext, has_ext, par):
        return False
    if out.dtype != torch.bfloat16 or not out.is_contiguous() or weight.dtype != torch.float32:
        return False
    pairs = [(blk if n else None, (stride_bt, stride_bn)), (ext if has_ext else None, (stride_e,)), (par, (stride_p,)),
             (out, ()), (weight, ())]
    if not weight.is_contiguous() or not _vectorizable(H, pairs):
        return False
    q = q.float().contiguous()
    return bool(
        entry(
            blk.data_ptr(), stride_bt, stride_bn, ext.data_ptr(), stride_e, int(has_ext),
            int(ext.dtype == torch.float32), par.data_ptr(), stride_p, int(par.dtype == torch.float32), q.data_ptr(),
            weight.data_ptr(), out.data_ptr(), tokens, H, float(eps), float(norm_eps), _stream(),
        )
    )


def norm_backward(blk, stride_bt, stride_bn, n, ext, stride_e, has_ext, par, stride_p, q, weight, dy, padd, dblk, bacc,
                  dext, dpar, tokens, H, eps, norm_eps) -> bool:
    """:func:`norm_forward`'s backward from ``dy`` (the bf16 gradient of its output) into ``dblk`` / ``dext`` /
    ``dpar``, with the read's ``padd`` and ``bacc`` (see :func:`backward`). False where the library does not cover
    the case."""
    entry = _entry("nbwd", 1, n)
    if entry is None or q.shape[0] != 1 or not _rows_ok(n, blk, ext, has_ext, par):
        return False
    if dpar.dtype != par.dtype or not dpar.is_contiguous() or weight.dtype != torch.float32:
        return False
    if has_ext and (dext is None or dext.dtype != ext.dtype or not dext.is_contiguous()):
        return False
    if dy.dtype != torch.bfloat16 or not dy.is_contiguous() or not weight.is_contiguous():
        return False
    if n and (dblk is None or dblk.dtype != torch.bfloat16 or not dblk.is_contiguous()):
        return False
    if padd is not None and (padd.dtype not in (torch.bfloat16, torch.float32) or not padd.is_contiguous()):
        return False
    pairs = [(blk if n else None, (stride_bt, stride_bn)), (ext if has_ext else None, (stride_e,)), (par, (stride_p,)),
             (dblk if n else None, ()), (dext if has_ext else None, ()), (dpar, ()), (padd, ()), (dy, ()), (weight, ())]
    if not _vectorizable(H, pairs):
        return False
    q = q.float().contiguous()
    return bool(
        entry(
            blk.data_ptr(), stride_bt, stride_bn, ext.data_ptr(), stride_e, int(has_ext),
            int(ext.dtype == torch.float32), par.data_ptr(), stride_p, int(par.dtype == torch.float32), q.data_ptr(),
            weight.data_ptr(), dy.data_ptr(), (padd if padd is not None else dpar).data_ptr(),
            int(padd is not None and padd.dtype == torch.float32), int(padd is not None),
            (dblk if dblk is not None else dpar).data_ptr(), int(bool(bacc)),
            (dext if dext is not None else dpar).data_ptr(), dpar.data_ptr(), tokens, H, float(eps), float(norm_eps),
            _stream(),
        )
    )


def forward(blk, stride_bt, stride_bn, n, ext, stride_e, has_ext, par, stride_p, q, out, out_st, out_sk, tokens, H,
            eps) -> bool:
    """The forward into ``out`` where the library is built and covers the case (bf16 blocks, 1, 3 or 4 queries, at
    most 4 blocks, 16-byte aligned rows); False otherwise (the caller runs the Triton kernel)."""
    entry = _entry("fwd", q.shape[0], n)
    if entry is None or (n and blk.dtype != torch.bfloat16):
        return False
    if par.dtype not in (torch.bfloat16, torch.float32) or (has_ext and ext.dtype not in (torch.bfloat16, torch.float32)):
        return False
    pairs = [(blk if n else None, (stride_bt, stride_bn)), (ext if has_ext else None, (stride_e,)), (par, (stride_p,)),
             (out, (out_st, out_sk))]
    if not _vectorizable(H, pairs):
        return False
    q = q.float().contiguous()
    return bool(
        entry(
            blk.data_ptr(), stride_bt, stride_bn, ext.data_ptr(), stride_e, int(has_ext),
            int(ext.dtype == torch.float32), par.data_ptr(), stride_p, int(par.dtype == torch.float32), q.data_ptr(),
            out.data_ptr(), out_st, out_sk, tokens, H, float(eps), _stream(),
        )
    )
