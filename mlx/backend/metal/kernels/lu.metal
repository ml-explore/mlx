// Blocked LU with partial pivoting, adapted from PyTorch's MPS implementation.
// https://github.com/pytorch/pytorch/blob/97f50bf40ea741a9fdbeaf47965e63ed6beaada6/aten/src/ATen/native/mps/kernels/LU.metal

#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/mma.h"

using namespace metal;

constant constexpr uint block = 16;
// Partial pivoting allows at most one doubling per elimination step.
constant constexpr float panel_growth = 1u << block;
constant constexpr float scale_up = 0x1p32f;
using Frag = mlx::steel::BaseMMAFrag<float, 8, 8>;

struct Panel {
  float peaks[32];
  uint best[32];
  float upper[block], diagonal[block];
  float lower[block][block];
  uint swaps[block];
};

// Reserve space for the trailing update and one panel of growth.
inline float scale_limit(float peak, uint k) {
  float limit = (FLT_MAX / panel_growth) / k;
  int shift;
  frexp(max(peak, 1.0f) / limit, shift);
  return ldexp(1.0f, -shift);
}

// Positive column scaling leaves L and the pivots unchanged. Lift subnormal
// inputs by their mantissas before Metal flushes them to zero.
template <typename Index>
inline float
prepare_column(device const float* input, device float* a, uint m, uint n) {
  float peak = 0, smallest = FLT_MAX;
#pragma clang loop unroll_count(8)
  for (uint i = 0; i < m; ++i) {
    float v = input[Index(i) * n];
    peak = max(peak, abs(v));
    if (as_type<uint>(abs(v)) != 0) {
      smallest = min(smallest, abs(v));
    }
    a[Index(i) * n] = v;
  }
  // Keep a one-ulp difference in the normal range after scaling down.
  float scale = 1;
  if (peak <= 1 || smallest < FLT_MIN / FLT_EPSILON) {
    scale = clamp(scale_limit(peak, min(m, n)), 1.0f, scale_up);
  } else if (peak >= FLT_MAX / scale_up &&
             smallest >= FLT_MIN * scale_up / FLT_EPSILON) {
    scale = 1 / scale_up;
  }
  if (scale != 1) {
    for (uint i = 0; i < m; ++i) {
      float v = input[Index(i) * n];
      a[Index(i) * n] = scale > 1 && abs(v) < FLT_MIN
          ? copysign(
                float(as_type<uint>(abs(v))) * FLT_EPSILON * (FLT_MIN * scale), v)
          : v * scale;
    }
  }
  return 1 / scale;
}

template <typename Index>
inline void restore_column(device float* a, uint rows, uint n, float scale) {
  if (scale == 1) {
    return;
  }
  for (uint i = 0; i < rows; ++i) {
    float v = a[Index(i) * n];
    if (scale < 1 && abs(v) < FLT_MIN / scale) {
      float mantissa = abs(v) < FLT_MIN ? float(as_type<uint>(abs(v)))
                                        : (abs(v) / FLT_MIN) / FLT_EPSILON;
      v = copysign(as_type<float>(uint(rint(mantissa * scale))), v);
    } else {
      v *= scale;
    }
    a[Index(i) * n] = v;
  }
}

inline uint swap_index(uint r, uint j, uint p) {
  return r == j ? p : r == p ? j : r;
}

// Each thread keeps one panel row in registers. For tall matrices, it also
// handles the rows a threadgroup stride apart in device memory.
template <bool tall>
inline void factor(
    device float* a,
    device uint* pivots,
    uint m,
    uint n,
    uint start,
    uint width,
    uint tid,
    uint threads,
    threadgroup Panel& panel,
    thread uint& row) {
  using Index = conditional_t<tall, size_t, uint>;
  uint lane = tid % 32, simd = tid / 32;
  uint r = tid;
  float x[block];
  MLX_MTL_PRAGMA_UNROLL
  for (uint c = 0; c < block; ++c) {
    x[c] = tid < m && c < width ? a[Index(tid) * n + c] : 0;
  }
  threadgroup_barrier(mem_flags::mem_device);
  for (uint j = 0; j < width; ++j) {
    float v = r >= j && r < m && !isnan(x[0]) ? abs(x[0]) : -1;
    uint index = r;
    if (tall) {
      for (uint i = tid + threads; i < m; i += threads) {
        float t = abs(a[Index(i) * n + j]);
        if (t > v) {
          v = t;
          index = i;
        }
      }
    }
    // Take the first logical row with maximum magnitude.
    float peak = simd_max(v);
    uint p = simd_min(v == peak && v >= 0 ? index : UINT_MAX);
    if (lane == 0) {
      panel.peaks[simd] = peak;
      panel.best[simd] = p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool active = lane < threads / 32;
    v = active ? panel.peaks[lane] : -1;
    peak = simd_max(v);
    p = simd_min(active && v == peak ? panel.best[lane] : UINT_MAX);
    if (p == UINT_MAX) {
      p = j; // All candidates are NaN.
    }
    if (tid == j) {
      pivots[j] = start + p;
      if (!tall) {
        panel.swaps[j] = p;
      }
    }
    // Swap row labels inside the tile. Exchange the row values through
    // threadgroup memory only when the pivot lies below the tile.
    if (tall && p >= threads && r == j) {
      MLX_MTL_PRAGMA_UNROLL
      for (uint c = 0; c < block; ++c) {
        panel.diagonal[(c + j) % block] = x[c];
      }
    }
    if (r == p) {
      MLX_MTL_PRAGMA_UNROLL
      for (uint c = 0; c < block; ++c) {
        panel.upper[c] = x[c];
      }
    } else if (tall && index == p) {
      for (uint c = 0; c < block; ++c) {
        uint col = (c + j) % block;
        panel.upper[c] = col < width ? a[Index(p) * n + col] : 0;
      }
    }
    if (!tall) {
      row = swap_index(row, start + j, start + p);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tall && p >= threads) {
      if (r == j) {
        MLX_MTL_PRAGMA_UNROLL
        for (uint c = 0; c < block; ++c) {
          x[c] = panel.upper[c];
        }
      }
    } else {
      r = swap_index(r, j, p);
    }
    // Keep zeros and NaNs below a zero pivot.
    float divisor = panel.upper[0] == 0 ? 1 : panel.upper[0];
    float f = r > j ? x[0] / divisor : x[0];
    // Rotate so the next pivot column is always x[0].
    MLX_MTL_PRAGMA_UNROLL
    for (uint c = 1; c < block; ++c) {
      x[c - 1] = r > j && c + j < block ? fma(-f, panel.upper[c], x[c]) : x[c];
    }
    x[block - 1] = f;
    if (tall) {
      for (uint i = tid + threads; i < m; i += threads) {
        auto y = a + Index(i) * n;
        if (i == p) {
          for (uint c = 0; c < width; ++c) {
            y[c] = panel.diagonal[c];
          }
        }
        float f = y[j] / divisor;
        y[j] = f;
        for (uint c = j + 1; c < width; ++c) {
          y[c] = fma(-f, panel.upper[c - j], y[c]);
        }
      }
    }
  }
  // Finish the rotation for a partial panel.
  for (uint j = width; j < block; ++j) {
    float v = x[0];
    MLX_MTL_PRAGMA_UNROLL
    for (uint c = 1; c < block; ++c) {
      x[c - 1] = x[c];
    }
    x[block - 1] = v;
  }
  MLX_MTL_PRAGMA_UNROLL
  for (uint c = 0; c < block; ++c) {
    if (r < m && c < width) {
      a[Index(r) * n + c] = x[c];
    }
    if (!tall && r < block) {
      panel.lower[r][c] = x[c];
    }
  }
}

// Replay the swaps on one column. Solve L11 U12 = A12 on the right.
template <typename Index, typename ScalePtr>
inline void solve(
    device float* a,
    uint4 dims,
    bool right,
    threadgroup const Panel& panel,
    ScalePtr inv_scale) {
  uint m = dims.x, n = dims.y, s = dims.z, width = dims.w;
  float y[block];
  MLX_MTL_PRAGMA_UNROLL
  for (uint j = 0; j < block; ++j) {
    if (j < width) {
      Index p = Index(panel.swaps[j]) * n;
      y[j] = a[p];
      a[p] = a[Index(j) * n];
    } else {
      y[j] = 0;
    }
  }
  if (right) {
    MLX_MTL_PRAGMA_UNROLL
    for (uint j = 0; j < block; ++j) {
      MLX_MTL_PRAGMA_UNROLL
      for (uint k = 0; k < block; ++k) {
        if (k > j) {
          y[k] = fma(-y[j], panel.lower[k][j], y[k]);
        }
      }
    }
  }
  float peak = 0;
  MLX_MTL_PRAGMA_UNROLL
  for (uint j = 0; j < block; ++j) {
    if (j < width) {
      a[Index(j) * n] = y[j];
      peak = max(peak, abs(y[j]));
    }
  }
  // Reduce the scale only as much as necessary to protect tiny pivots.
  if (right && peak >= (FLT_MAX / panel_growth) / min(m, n) &&
      *inv_scale < 1) {
    float scale = max(*inv_scale, scale_limit(peak, min(m, n)));
    restore_column<Index>(a - Index(s) * n, m, n, scale);
    *inv_scale /= scale;
  }
}

// Update a 16 x 16 tile of A22 with A22 -= L21 U12.
template <bool bounds, typename Index>
inline void
update(device float* a, uint m, uint n, uint s, uint i, uint j, short2 xy) {
  // A separate L21 U12 product can overflow before the subtraction.
  float2 left[2][2] = {}, right[2][2];
  for (uint kk = 0; kk < 2; kk++) {
    uint k = s + kk * 8;
    for (uint t = 0; t < 2; t++) {
      uint r = i + t * 8 + xy.y, c = j + t * 8 + xy.x;
      if (!bounds || r < m) {
        Frag::load(left[t][kk], a + Index(r) * n + k + xy.x, n, 1);
      }
      left[t][kk] = -left[t][kk];
      if (bounds) {
        Frag::load_safe(right[kk][t], a, Index(n), 1, m, n, k + xy.y, c);
      } else {
        Frag::load(right[kk][t], a + Index(k + xy.y) * n + c, n, 1);
      }
    }
  }
  for (uint ii = 0; ii < 2; ii++) {
    for (uint jj = 0; jj < 2; jj++) {
      uint r = i + ii * 8 + xy.y, c = j + jj * 8 + xy.x;
      float2 acc;
      if (bounds) {
        Frag::load_safe(acc, a, Index(n), 1, m, n, r, c);
      } else {
        Frag::load(acc, a + Index(r) * n + c, n, 1);
      }
      for (uint kk = 0; kk < 2; kk++) {
        Frag::mma(acc, left[ii][kk], right[kk][jj], acc);
      }
      if (bounds) {
        Frag::store_safe(acc, a, Index(n), 1, m, n, r, c);
      } else {
        Frag::store(acc, a + Index(r) * n + c, n, 1);
      }
    }
  }
}

// One threadgroup owns the matrix. Independent matrices can run concurrently.
template <uint Threads>
[[max_total_threads_per_threadgroup(Threads)]]
kernel void lu_small(
    device float* a,
    device uint* pivots,
    device uint* indices,
    device const float* input,
    constant uint2& dims,
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 size [[threads_per_threadgroup]]) {
  uint m = dims.x, n = dims.y, k = min(m, n);
  a += size_t(group.z) * m * n;
  input += size_t(group.z) * m * n;
  pivots += size_t(group.z) * k;
  indices += size_t(group.z) * m;
  threadgroup Panel panel;
  uint row = tid;
  float scale = tid < n ? prepare_column<uint>(input + tid, a + tid, m, n) : 1;
  threadgroup_barrier(mem_flags::mem_device);
  auto xy = Frag::get_coord(tid % 32);
  for (uint s = 0; s < k; s += block) {
    uint width = min(block, k - s), end = s + width;
    auto base = a + s * n;
    factor<false>(
        base + s, pivots + s, m - s, n, s, width, tid, size.x, panel, row);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < s || (tid >= end && tid < n)) {
      solve<uint>(base + tid, {m, n, s, width}, tid >= end, panel, &scale);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    uint cols = (n - end + block - 1) / block;
    uint rows = (m - end + block - 1) / block;
    for (uint t = tid / 32; t < cols * rows; t += size.x / 32) {
      uint i = end + t / cols * block, j = end + t % cols * block;
      if (i + block <= m && j + block <= n) {
        update<false, uint>(a, m, n, s, i, j, xy);
      } else {
        update<true, uint>(a, m, n, s, i, j, xy);
      }
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }
  if (tid < m) {
    indices[tid] = row;
  }
  if (tid < n) {
    restore_column<uint>(a + tid, min(tid + 1, m), n, scale);
  }
}

instantiate_kernel("lu_small", lu_small, 512)
instantiate_kernel("lu_small_1024", lu_small, 1024)

kernel void lu_identity(
    device uint* indices,
    uint3 gid [[thread_position_in_grid]],
    uint3 grid [[threads_per_grid]]) {
  indices[size_t(gid.z) * grid.x + gid.x] = gid.x;
}

kernel void lu_prepare(
    device const float* input,
    device float* a,
    device float* scales,
    constant uint2& dims,
    uint3 gid [[thread_position_in_grid]]) {
  uint m = dims.x, n = dims.y;
  if (gid.x >= n) {
    return;
  }
  size_t off = size_t(gid.z) * m * n + gid.x;
  scales[size_t(gid.z) * n + gid.x] =
      prepare_column<size_t>(input + off, a + off, m, n);
}

[[max_total_threads_per_threadgroup(1024)]]
kernel void lu_panel(
    device float* a,
    device uint* pivots,
    constant uint4& dims,
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 size [[threads_per_threadgroup]]) {
  uint m = dims.x, n = dims.y, s = dims.z, width = dims.w;
  a += (size_t(group.z) * m + s) * n + s;
  pivots += size_t(group.z) * min(m, n) + s;
  threadgroup Panel panel;
  uint row = tid;
  factor<true>(a, pivots, m - s, n, s, width, tid, size.x, panel, row);
}

kernel void lu_solve(
    device float* a,
    device const uint* pivots,
    constant uint4& dims,
    device float* scales,
    uint3 gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  uint m = dims.x, n = dims.y, s = dims.z, width = dims.w;
  a += (size_t(gid.z) * m + s) * n;
  pivots += size_t(gid.z) * min(m, n) + s;
  threadgroup Panel panel;
  if (tid < width) {
    panel.swaps[tid] = pivots[tid] - s;
  }
  uint i = tid / block, j = tid % block;
  panel.lower[i][j] = i < width && j < i ? a[size_t(i) * n + s + j] : 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint col = gid.x < s ? gid.x : gid.x + width;
  if (col < n) {
    auto inv_scale = scales + size_t(gid.z) * n + col;
    solve<size_t>(a + col, dims, col >= s, panel, inv_scale);
  }
}

kernel void lu_update(
    device float* a [[buffer(0)]],
    constant uint4& dims [[buffer(2)]],
    uint3 tile [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
  uint m = dims.x, n = dims.y, s = dims.z;
  a += size_t(tile.z) * m * n;
  uint i = s + block + tile.y * block, j = s + block + tile.x * block;
  auto xy = Frag::get_coord(lane);
  if (i + block <= m && j + block <= n) {
    update<false, size_t>(a, m, n, s, i, j, xy);
  } else {
    update<true, size_t>(a, m, n, s, i, j, xy);
  }
}

kernel void lu_finish(
    device float* a,
    device const uint* pivots,
    device uint* indices,
    device const float* scales,
    constant uint2& dims,
    uint3 gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint m = dims.x, n = dims.y, k = min(m, n);
  size_t b = gid.z;
  if (gid.x < n) {
    restore_column<size_t>(
        a + b * m * n + gid.x, min(gid.x + 1, m), n, scales[b * n + gid.x]);
  }
  // Follow the pivot swaps to find the final position of each input row.
  uint r = gid.x;
  for (uint j = 0; j < k; j += 32) {
    uint p = j + lane < k ? pivots[b * k + j + lane] : j + lane;
    MLX_MTL_PRAGMA_UNROLL
    for (uint t = 0; t < 32; ++t) {
      r = swap_index(r, j + t, simd_broadcast(p, t));
    }
  }
  if (gid.x < m) {
    indices[b * m + gid.x] = r;
  }
}
