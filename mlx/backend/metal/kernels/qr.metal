// Copyright © 2026 Apple Inc.

#include <metal_stdlib>

#include "mlx/backend/metal/kernels/complex.h"
#include "mlx/backend/metal/kernels/qr.h"
#include "mlx/backend/metal/kernels/steel/gemm/mma.h"

using namespace metal;
using namespace mlx::qr;

using Frag = mlx::steel::BaseMMAFrag<float, frag_size, frag_size>;

// Adapted from PyTorch's MPS QR kernels.
// https://github.com/pytorch/pytorch/blob/97f50bf40ea741a9fdbeaf47965e63ed6beaada6/aten/src/ATen/native/mps/kernels/QR.metal

template <bool Max = false>
inline float
group_reduce(float value, threadgroup float* scratch, uint tid, uint threads) {
  uint lane = tid % simd_width;
  value = Max ? simd_max(value) : simd_sum(value);
  if (threads == simd_width) {
    return value;
  }
  if (lane == 0) {
    scratch[tid / simd_width] = value;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  value = lane < threads / simd_width ? scratch[lane] : 0;
  return Max ? simd_max(value) : simd_sum(value);
}

// Power-of-two column scaling leaves headroom for reflector products.
// Undo it on R only, since positive column scaling preserves Q.
inline void scale_column(
    device float* a,
    device float* scale_out,
    uint rows,
    threadgroup float* scratch,
    uint tid,
    uint threads) {
  float peak = 0;
  for (uint i = tid; i < rows; i += threads) {
    peak = max(peak, abs(a[i]));
  }
  peak = group_reduce<true>(peak, scratch, tid, threads);
  float scale =
      peak > large_limit ? scale_down : (peak < 1 / scale_up ? scale_up : 1);
  if (tid == 0) {
    *scale_out = 1 / scale;
  }
  if (scale != 1) {
    for (uint i = tid; i < rows; i += threads) {
      float x = a[i];
      // Metal flushes subnormal operands. Their mantissa is in units of 2^-149.
      if (scale > 1 && abs(x) < FLT_MIN) {
        a[i] = copysign(float(as_type<uint>(abs(x))) * scaled_ulp, x);
      } else {
        a[i] = x * scale;
      }
    }
  }
}

kernel void qr_scale(
    device float* a,
    device float* scales,
    constant uint2& dims,
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 size [[threads_per_threadgroup]]) {
  size_t col = size_t(group.x) * dims.y + group.y;
  threadgroup float scratch[panel_threads / simd_width];
  scale_column(a + col * dims.x, scales + col, dims.x, scratch, tid, size.x);
}

inline float restore_scale(float x, float scale) {
  if (scale == 1) {
    return x;
  }
  if (scale < 1 && abs(x) < FLT_MIN * scale_up) {
    uint mantissa = uint(rint(abs(x) / scaled_ulp));
    return copysign(as_type<float>(mantissa), x);
  }
  return x * scale;
}

// Kahan summation keeps small terms that would round away.
template <typename T>
inline void compensated_add(thread T& sum, thread T& error, T value) {
  T term = value - error;
  T next = sum + term;
  error = (next - sum) - term;
  sum = next;
}

// Apply a Householder reflector with an implicit leading one to column x.
inline void apply_reflector(
    device const float* v,
    device float* x,
    float tau,
    uint pivot,
    uint rows,
    threadgroup float* scratch,
    uint tid,
    uint threads) {
  float dot = 0, error = 0;
  for (uint i = pivot + tid; i < rows; i += threads) {
    compensated_add(dot, error, (i == pivot ? 1 : v[i]) * x[i]);
  }
  float factor = tau * group_reduce(dot, scratch, tid, threads);
  for (uint i = pivot + tid; i < rows; i += threads) {
    x[i] = fma(-factor, i == pivot ? 1 : v[i], x[i]);
  }
}

// Factor one panel per threadgroup, storing the reflectors below the diagonal.
kernel void qr_panel(
    device float* a,
    device float* tau,
    device float* scales,
    constant int4& dims,
    uint batch [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]]) {
  int m = dims.x, n = dims.y, start = dims.z, width = dims.w;
  uint rows = m - start;
  a += (size_t(batch) * n + start) * m + start;
  tau += size_t(batch) * min(m, n) + start;
  threadgroup float scratch[panel_threads / simd_width];
  threadgroup float t, inv;
  constexpr auto flags = mem_flags::mem_device | mem_flags::mem_threadgroup;
  uint first = 0;
  if (max(m, n) <= panel_width) {
    // Leave leading triangular columns unchanged, even for subnormal diagonals.
    scales += size_t(batch) * n;
    while (first < uint(n)) {
      auto col = a + size_t(first) * m;
      if (simd_any(
              tid > first && tid < rows && as_type<uint>(abs(col[tid])) != 0)) {
        break;
      }
      ++first;
    }
    if (tid < min(first, rows)) {
      tau[tid] = 0;
    }
    if (tid < first) {
      scales[tid] = 1;
    }
    for (int j = first; j < n; ++j) {
      scale_column(a + size_t(j) * m, scales + j, m, scratch, tid, threads);
    }
    simdgroup_barrier(mem_flags::mem_device);
  }
  for (uint p = first; p < min(uint(width), rows); ++p) {
    auto v = a + size_t(p) * m;
    // A zero tail needs no reflector. Otherwise scale before squaring.
    float tail = 0;
    for (uint i = p + 1 + tid; i < rows; i += threads) {
      tail = max(tail, abs(v[i]));
    }
    tail = group_reduce<true>(tail, scratch, tid, threads);
    float scale = max(tail, abs(v[p]));
    threadgroup_barrier(flags);
    if (tail == 0) {
      if (tid == 0) {
        tau[p] = 0;
      }
      continue;
    }
    float sum = 0, error = 0;
    for (uint i = p + tid; i < rows; i += threads) {
      float value = v[i] / scale;
      compensated_add(sum, error, value * value);
    }
    sum = group_reduce(sum, scratch, tid, threads);
    if (tid == 0) {
      float norm = precise::sqrt(sum);
      float alpha = v[p] / scale;
      float beta = copysign(norm, alpha);
      t = 1 + abs(alpha) / norm;
      inv = 1 / (alpha + beta);
      v[p] = -beta * scale;
      tau[p] = t;
    }
    threadgroup_barrier(flags);
    for (uint i = p + 1 + tid; i < rows; i += threads) {
      v[i] = (v[i] / scale) * inv;
    }
    threadgroup_barrier(mem_flags::mem_device);

    // Divide the SIMD groups among the remaining columns.
    uint lanes = simd_width;
    while (lanes * 2 * max(width - p - 1, 1u) <= threads) {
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
          scratch + group * (lanes / simd_width),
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
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 size [[threads_per_threadgroup]]) {
  uint threads = size.x;
  int m = dims.x, n = dims.y, start = dims.z, width = dims.w;
  uint rows = m - start;
  uint col = group.x;
  size_t batch = group.y;
  a += (batch * n + start) * m + start;
  tau += batch * min(m, n) + start;
  v += (batch * width + col) * rows;
  w += (batch * width + col) * rows;
  threadgroup float scratch[panel_threads / simd_width];
  for (uint row = tid; row < rows; row += threads) {
    float value = row > col ? a[size_t(col) * m + row] : float(row == col);
    v[row] = value;
    w[row] = tau[col] * value;
  }
  threadgroup_barrier(mem_flags::mem_device);
  for (int i = int(col) - 1; i >= 0; --i) {
    apply_reflector(
        a + size_t(i) * m, w, tau[i], i, rows, scratch, tid, threads);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }
}

// Each SIMD group forms short partial products before compensated summation.
kernel void qr_project(
    device const float* x,
    device const float* basis,
    device float* proj,
    constant UpdateParams& dims,
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort groups [[simdgroups_per_threadgroup]]) {
  constexpr int fragments = panel_width / frag_size;
  auto coord = Frag::get_coord(lane);
  size_t batch = group.z;
  int col = frag_size * group.y + coord.y;
  int width = dims.width;
  uint rows = dims.rows;
  x += (batch * dims.total + min(col, dims.cols - 1)) * dims.m;
  basis += batch * width * rows;

  float2 sum[fragments] = {}, error[fragments] = {};
  for (uint k = partial_rows * sg; k < rows; k += partial_rows * groups) {
    float2 part[fragments] = {};
    for (uint r = k; r + frag_size <= min(k + partial_rows, rows);
         r += frag_size) {
      float2 a(x[r + coord.x], x[r + coord.x + 1]);
      for (int j = 0; j < fragments; ++j) {
        int ref = frag_size * j + coord.x;
        auto p = basis + size_t(min(ref, width - 1)) * rows + r + coord.y;
        float2 b(p[0], p[ref + 1 < width ? rows : 0]);
        Frag::mma(part[j], a, b, part[j]);
      }
    }
    for (int j = 0; j < fragments; ++j) {
      compensated_add(sum[j], error[j], part[j]);
    }
  }

  // Reduce the SIMD groups and include the remaining rows.
  threadgroup float2 scratch[fragments][project_groups][simd_width];
  for (int j = 0; j < fragments; ++j) {
    scratch[j][sg][lane] = sum[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int j = sg; j < fragments; j += groups) {
    int ref = frag_size * j + coord.x;
    if (col >= dims.cols || ref >= width) {
      continue;
    }
    float2 value = 0;
    for (int i = 0; i < groups; ++i) {
      value += scratch[j][i][lane];
    }
    auto b = basis + size_t(ref) * rows;
    for (uint i = rows - rows % frag_size; i < rows; ++i) {
      value += x[i] * float2(b[i], b[size_t(i) + (ref + 1 < width ? rows : 0)]);
    }
    auto out = proj + (batch * dims.cols + col) * width + ref;
    out[0] = value.x;
    if (ref + 1 < width) {
      out[1] = value.y;
    }
  }
}

// One SIMD group owns each tile. Read and write X through a single binding.
kernel void qr_update(
    device const float* proj,
    device const float* basis,
    device float* x,
    constant UpdateParams& dims,
    uint3 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
  constexpr int fragments = update_tile / frag_size;
  auto coord = Frag::get_coord(lane);
  size_t batch = group.z;
  int row = group.x * update_tile + coord.x;
  int col = group.y * update_tile + coord.y;
  proj += batch * dims.cols * dims.width;
  basis += batch * dims.width * dims.rows;
  x += batch * dims.total * dims.m;

  float2 delta[fragments][fragments] = {};
  for (int k = 0; k < dims.width; k += frag_size) {
    float2 b[fragments];
    for (int j = 0; j < fragments; ++j) {
      Frag::load_safe(
          b[j],
          basis,
          size_t(dims.rows),
          1,
          dims.width,
          dims.rows,
          k + coord.y,
          row + j * frag_size);
    }
    for (int i = 0; i < fragments; ++i) {
      float2 a;
      Frag::load_safe(
          a,
          proj,
          size_t(dims.width),
          1,
          dims.cols,
          dims.width,
          col + i * frag_size,
          k + coord.x);
      for (int j = 0; j < fragments; ++j) {
        Frag::mma(delta[i][j], a, b[j], delta[i][j]);
      }
    }
  }
  for (int i = 0; i < fragments; ++i) {
    for (int j = 0; j < fragments; ++j) {
      int c = col + i * frag_size;
      int r = row + j * frag_size;
      float2 value;
      Frag::load_safe(value, x, size_t(dims.m), 1, dims.cols, dims.rows, c, r);
      value -= delta[i][j];
      Frag::store_safe(value, x, size_t(dims.m), 1, dims.cols, dims.rows, c, r);
    }
  }
}

kernel void qr_unpack(
    device const float* a,
    device float* q,
    device float* r,
    device const float* tau,
    device const float* scales,
    constant int2& dims,
    uint3 pos [[thread_position_in_grid]]) {
  int m = dims.x, n = dims.y, k = min(m, n);
  int x = pos.x, y = pos.y;
  size_t batch = pos.z;
  if (x < n) {
    size_t col = batch * n + x;
    r[(batch * k + y) * n + x] =
        y <= x ? restore_scale(a[col * m + y], scales[col]) : 0;
  }
  float value = float(x == y);
  if (max(m, n) <= panel_width) {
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
