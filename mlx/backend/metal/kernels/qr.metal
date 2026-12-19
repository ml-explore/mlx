// Copyright © 2026 Apple Inc.

#include <metal_stdlib>

#include "mlx/backend/metal/kernels/defines.h"

using namespace metal;

// Adapted from PyTorch's MPS QR kernels.
// https://github.com/pytorch/pytorch/blob/97f50bf40ea741a9fdbeaf47965e63ed6beaada6/aten/src/ATen/native/mps/kernels/QR.metal

template <bool Max = false>
inline float
group_reduce(float value, threadgroup float* scratch, uint tid, uint threads) {
  uint lane = tid % 32;
  value = Max ? simd_max(value) : simd_sum(value);
  if (threads == 32) {
    return value;
  }
  if (lane == 0) {
    scratch[tid / 32] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  value = lane < threads / 32 ? scratch[lane] : 0;
  return Max ? simd_max(value) : simd_sum(value);
}

// Apply a Householder reflector with an implicit leading one to column x.
inline void apply_reflector(
    device const float* v,
    device float* x,
    float tau,
    int pivot,
    int rows,
    threadgroup float* scratch,
    uint tid,
    uint threads) {
  float dot = 0;
  for (int i = pivot + tid; i < rows; i += threads) {
    dot = fma(i == pivot ? 1 : v[i], x[i], dot);
  }
  float factor = tau * group_reduce(dot, scratch, tid, threads);
  for (int i = pivot + tid; i < rows; i += threads) {
    x[i] = fma(-factor, i == pivot ? 1 : v[i], x[i]);
  }
}

// Factor one panel per threadgroup, storing the reflectors below the diagonal.
kernel void qr_panel(
    device float* a,
    device float* tau,
    constant int4& dims,
    uint batch [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  int m = dims.x, n = dims.y, start = dims.z, width = dims.w;
  int rows = m - start;
  a += (size_t(batch) * n + start) * m + start;
  tau += size_t(batch) * min(m, n) + start;
  threadgroup float scratch[32];
  threadgroup float t, inv;
  constexpr auto flags = mem_flags::mem_device | mem_flags::mem_threadgroup;
  for (int p = 0; p < min(width, rows); ++p) {
    auto v = a + size_t(p) * m;
    // Scale the column before computing its norm.
    float scale = 0;
    for (int i = p + tid; i < rows; i += threads) {
      scale = max(scale, abs(v[i]));
    }
    scale = group_reduce<true>(scale, scratch, tid, threads);
    scale = scale == 0 ? 1 : scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0;
    for (int i = p + tid; i < rows; i += threads) {
      float value = v[i] / scale;
      sum = fma(value, value, sum);
    }
    sum = group_reduce(sum, scratch, tid, threads);
    if (tid == 0) {
      float norm = precise::sqrt(sum);
      t = 0;
      if (norm != 0 && p != rows - 1) {
        float alpha = v[p] / scale;
        float beta = copysign(norm, alpha);
        t = 1 + abs(alpha) / norm;
        inv = 1 / (alpha + beta);
        v[p] = -beta * scale;
      }
      tau[p] = t;
    }
    threadgroup_barrier(flags);
    if (t == 0) {
      continue;
    }
    for (int i = p + 1 + tid; i < rows; i += threads) {
      v[i] = (v[i] / scale) * inv;
    }
    threadgroup_barrier(mem_flags::mem_device);

    // Divide the SIMD groups among the remaining columns.
    uint lanes = 32;
    while (lanes * 2 * max(width - p - 1, 1) <= threads) {
      lanes *= 2;
    }
    uint group = tid / lanes;
    for (int base = p + 1; base < width; base += threads / lanes) {
      int col = base + group;
      // All SIMD groups must reach the reduction barrier.
      apply_reflector(
          v,
          a + size_t(col < width ? col : 0) * m,
          t,
          p,
          col < width ? rows : 0,
          scratch + group * (lanes / 32),
          tid % lanes,
          lanes);
    }
    threadgroup_barrier(flags);
  }
}

// Build the compact WY representation H_0 ... H_{width-1} = I - W V^T.
kernel void qr_block(
    device const float* a,
    device const float* tau,
    device float* v,
    device float* w,
    constant int4& dims,
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  int m = dims.x, n = dims.y, start = dims.z, width = dims.w;
  int rows = m - start;
  int col = group % width;
  size_t batch = group / width;
  a += (batch * n + start) * m + start;
  tau += batch * min(m, n) + start;
  v += size_t(group) * rows;
  w += size_t(group) * rows;
  threadgroup float scratch[32];
  for (int row = tid; row < rows; row += threads) {
    float value = row > col ? a[size_t(col) * m + row] : float(row == col);
    v[row] = value;
    w[row] = tau[col] * value;
  }
  threadgroup_barrier(mem_flags::mem_device);
  for (int i = col - 1; i >= 0; --i) {
    apply_reflector(
        a + size_t(i) * m, w, tau[i], i, rows, scratch, tid, threads);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }
}

kernel void qr_unpack(
    device const float* a,
    device float* q,
    device float* r,
    device const float* tau,
    constant int2& dims,
    uint3 pos [[thread_position_in_grid]]) {
  int m = dims.x, n = dims.y, k = min(m, n);
  int x = pos.x, y = pos.y;
  size_t batch = pos.z;
  if (x < n) {
    r[(batch * k + y) * n + x] = y <= x ? a[(batch * n + x) * m + y] : 0;
  }
  float value = float(x == y);
  if (max(m, n) <= 32) {
    // One SIMD group can form a column of Q directly.
    for (int i = y; i >= 0; --i) {
      float vi = x > i && x < m ? a[(batch * n + i) * m + x] : float(x == i);
      value -= tau[batch * k + i] * simd_sum(value * vi) * vi;
    }
  }
  if (x < m) {
    q[(batch * k + y) * m + x] = value;
  }
}
