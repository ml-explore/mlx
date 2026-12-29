// Copyright © 2026 Apple Inc.

#include "mlx/backend/metal/kernels/utils.h"

#include "mlx/backend/metal/kernels/steel/gemm/mma.h"
#include "mlx/backend/metal/kernels/tri_inv.h"

using namespace metal;
using namespace mlx::steel;
using namespace mlx::tri_inv;

// Lift small pivots without scaling a row past the column threshold.
inline float row_scale(float diagonal) {
  constexpr float target = 0.5f / limit;
  float pivot = clamp(abs(diagonal), target / shift, target);
  return ldexp(1.0f, ilogb(target) - ilogb(pivot));
}

// Metal flushes subnormals. Convert their mantissas in units of 2^-149.
inline float scaled(float x, int scale) {
  if (scale > 0) {
    return abs(x) < FLT_MIN
        ? copysign(float(as_type<uint>(abs(x))) * scaled_ulp, x)
        : x * shift;
  }
  if (scale < 0) {
    return abs(x) < FLT_MIN * shift
        ? copysign(as_type<float>(uint(rint(abs(x) / scaled_ulp))), x)
        : x / shift;
  }
  return x;
}

// Traverse upper triangles from the bottom right.
inline size_t origin(uint batch, int n, bool upper) {
  return size_t(batch) * n * n + (upper ? size_t(n) * n - 1 : 0);
}

template <bool Finish>
[[kernel]] void tri_inv_blocks(
    device const float* a [[buffer(0)]],
    device float* x [[buffer(1)]],
    constant int& n [[buffer(2)]],
    constant bool& upper [[buffer(3)]],
    uint3 tile [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const int row = tile.y * block, col = tile.x * block;
  if (row < col) {
    return;
  }
  const int64_t cs = upper ? -1 : 1, rs = cs * n;
  const size_t offset = origin(tile.z, n, upper);
  a += offset;
  x += offset;
  const int rows = min(block, n - row);
  const int c = (Finish ? row : col) + lane, r = (Finish ? col : row) + lane;
  float d = c < n ? abs(a[c * (rs + cs)]) : 1.0f;
  int scale = d < 1.0f / limit ? 1 : (d > limit ? -1 : 0);
  float pivot = r < n ? a[r * (rs + cs)] : 1.0f;
  bool rescale = simd_any(scale != 0 || abs(pivot) < 0.5f / limit);
  float gain = rescale ? row_scale(pivot) : 1.0f;

  // Invert R A D to keep small products normal. Recover D (R A D)^-1 R.
  // Store off-diagonal blocks negated for the first product.
  if (Finish || row != col) {
    for (ushort i = 0; i < rows; ++i) {
      const int64_t p = (row + i) * rs + (col + lane) * cs;
      if (Finish) {
        int s = simd_broadcast(scale, i);
        if (rescale && row + i >= col + lane) {
          x[p] = scaled(x[p] * gain, s);
        }
        if (row != col) {
          x[(col + lane) * rs + (row + i) * cs] = 0;
        }
      } else {
        float g = simd_broadcast(gain, i);
        x[p] = -(rescale ? scaled(a[p], scale) * g : a[p]);
      }
    }
    return;
  }

  // Invert each diagonal block independently. Each lane solves one column.
  a += row * (rs + cs);
  x += row * (rs + cs);
  float v[block];
#pragma clang loop unroll(full)
  for (ushort i = 0; i < block; ++i) {
    if (i >= rows) {
      return;
    }
    float coeff = lane <= i ? a[i * rs + lane * cs] : 0;
    if (rescale) {
      coeff = scaled(coeff, scale) * simd_broadcast(gain, i);
    }
    float y = float(lane == i);
#pragma clang loop unroll(full)
    for (ushort j = 0; j < block; ++j) {
      if (j < i) {
        y = fma(-simd_broadcast(coeff, j), v[j], y);
      }
    }
    v[i] = y / simd_broadcast(coeff, i);
    int s = simd_broadcast(scale, i);
    if (lane < rows) {
      float out = n <= block && rescale ? scaled(v[i] * gain, s) : v[i];
      x[i * rs + lane * cs] = lane <= i ? out : 0;
    }
  }
}

// For diagonal blocks L and R and lower block B, compute -R^-1 B L^-1.
// Store (-B L^-1) transposed in the unused triangle between the two passes.
template <bool Left, int width>
[[kernel]] void tri_inv_merge(
    device float* x [[buffer(1)]],
    constant int& n [[buffer(2)]],
    constant bool& upper [[buffer(3)]],
    constant int& k [[buffer(4)]],
    uint3 tile [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const int row = (tile.y * width) & (k - 1), col = tile.x * width;
  const int base = 2 * (tile.y * width - row);
  const int rows = min(width, n - base - k - row);
  if (rows <= 0) {
    return;
  }
  const int cs = upper ? -1 : 1, rs = cs * n;
  x += origin(tile.z, n, upper);
  x += int64_t(base) * (rs + cs);
  const int dr = Left ? rs : cs, dc = Left ? cs : rs;
  auto low = x + int64_t(k) * rs, tmp = x + int64_t(k) * cs;
  auto lhs = low + int64_t(row) * rs + (Left ? k * cs : 0);
  auto rhs = (Left ? tmp : x) + int64_t(col) * dr;
  auto dst = (Left ? low : tmp) + int64_t(row) * dr + int64_t(col) * dc;

  using Frag = BaseMMAFrag<float, 8, 8>;
  constexpr int frag = Frag::kFragRows, count = width / frag;
  auto xy = Frag::get_coord(lane);
  MMATile<float, count, count> acc;
  const int start = Left ? 0 : col, end = Left ? row + rows : k;
  for (int t = start; t < end; t += frag) {
    MMATile<float, count, 1> l;
    MMATile<float, 1, count> r;
#pragma clang loop unroll(full)
    for (short i = 0; i < count; ++i) {
      int off = i * frag;
      Frag::load_safe(
          l.frag_at(i, 0), lhs + t * cs, rs, cs, rows, end - t, off + xy.y, xy.x);
      Frag::load_safe(
          r.frag_at(0, i), rhs + int64_t(t) * dc, dc, dr, end - t, width, xy.y, off + xy.x);
    }
    tile_matmad(acc, l, r, acc);
  }
#pragma clang loop unroll(full)
  for (short i = 0; i < count; ++i) {
#pragma clang loop unroll(full)
    for (short j = 0; j < count; ++j) {
      const int y = i * frag + xy.y, z = j * frag + xy.x;
      float2 v = acc.frag_at(i, j);
      if (y < rows && !all(isfinite(v))) {
        // Retry overflowing dot products with headroom for cancellation.
        float2 sum = 0;
        for (int t = start; t < end; ++t) {
          auto p = rhs + int64_t(t) * dc + z * dr;
          sum = fma(lhs[y * rs + t * cs] / shift, float2(p[0], p[dr]), sum);
        }
        v = select(sum * shift, v, isfinite(v));
      }
      Frag::store_safe(v, dst, dr, dc, rows, width, y, z);
    }
  }
}

instantiate_kernel("tri_inv_solve", tri_inv_blocks, false)
instantiate_kernel("tri_inv_left", tri_inv_merge, true, block)
instantiate_kernel("tri_inv_right", tri_inv_merge, false, block)
instantiate_kernel("tri_inv_left_small", tri_inv_merge, true, small_tile)
instantiate_kernel("tri_inv_right_small", tri_inv_merge, false, small_tile)
instantiate_kernel("tri_inv_finish", tri_inv_blocks, true)

// LAPACK GETRI solves X L = U^-1 from right to left, with a unit diagonal in L.
kernel void getri(
    device const float* lu,
    device float* x,
    constant int& n,
    uint3 tile [[threadgroup_position_in_grid]],
    ushort simd [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  using Frag = BaseMMAFrag<float, 8, 8>;
  constexpr int frag = Frag::kFragRows, count = block / frag;
  const size_t offset = size_t(tile.z) * n * n;
  lu += offset;
  x += offset;
  auto xy = Frag::get_coord(lane);
  const int row = tile.x * frag;
  threadgroup float partial[frag][frag][block];

  for (int j = (n - 1) / block * block; j >= 0; j -= block) {
    // Split the update from the solved columns across the simdgroups.
    MMATile<float, 1, count> acc;
    for (int k = j + block + frag * simd; k < n; k += frag * frag) {
      MMATile<float, 1, 1> lhs;
      MMATile<float, 1, count> rhs;
      Frag::load_safe(
          lhs.frag_at(0, 0), x, size_t(n), 1, n, n, row + xy.y, k + xy.x);
      for (short t = 0; t < count; ++t) {
        int col = j + frag * t + xy.x;
        Frag::load_safe(
            rhs.frag_at(0, t), lu, size_t(n), 1, n, n, k + xy.y, col);
      }
      tile_matmad(acc, lhs, rhs, acc);
    }
    for (short t = 0; t < count; ++t) {
      Frag::store(
          acc.frag_at(0, t), &partial[simd][xy.y][frag * t + xy.x], block, 1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Solve one row per simdgroup, with one column per lane.
    int col = j + lane, r = row + simd;
    // Accumulate small corrections before adding them to the right-hand side.
    float rhs = r < n && col < n ? x[size_t(r) * n + col] : 0;
    float v = 0;
    for (int t = 0; t < frag; ++t) {
      v -= partial[t][simd][lane];
    }
#pragma clang loop unroll(full)
    for (int k = block - 1; k > 0; --k) {
      float y = simd_broadcast(rhs + v, k);
      if (lane < k && j + k < n) {
        v = fma(-lu[size_t(j + k) * n + col], y, v);
      }
    }
    if (r < n && col < n) {
      x[size_t(r) * n + col] = rhs + v;
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  }
}
