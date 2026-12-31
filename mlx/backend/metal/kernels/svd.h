// Copyright © 2026 Apple Inc.

#pragma once

#ifdef __METAL__
#include <metal_stdlib>
#include "mlx/backend/metal/kernels/utils.h"
#endif

#include "mlx/backend/metal/kernels/defines.h"

namespace mlx::svd {

static MTL_CONST constexpr int simd_width = 32;
// Each lane reduces one SIMD group's partial result.
static MTL_CONST constexpr int max_threads = simd_width * simd_width;
static MTL_CONST constexpr int threadgroup_alignment = 16;
static MTL_CONST constexpr unsigned max_sweeps = 64;
// A square FP32 matrix that fits in 32 KiB has at most 90 columns.
static MTL_CONST constexpr int max_columns = 90;
// Above max_columns, pinv uses QR first only for matrices at least this long.
static MTL_CONST constexpr int pinv_qr_min_length = 4096;

// Target 64 MiB of padded inputs or left factors per chunk.
static MTL_CONST constexpr int chunk_elements = (64 << 20) / sizeof(float);
// One SIMD group solves a panel.
static MTL_CONST constexpr int panel_size = simd_width;
// Row updates load adjacent rows as a vector. Column updates load scalars.
static MTL_CONST constexpr int row_width = 4;
static MTL_CONST constexpr int row_entries = 4, column_entries = 8;
static MTL_CONST constexpr int fragment_size = 8;
// One thread per element of a projected 8 x 32 tile.
static MTL_CONST constexpr int panel_threads = panel_size * fragment_size;

inline int reduction_size(int m, int n) {
  return n * (m + simd_width) + 2 * m + n;
}

// A pole of the secular equation and its associated root, base² + delta.
struct Pole {
  float d, z, weight, scale;
  unsigned first;
  float base, delta, adjusted, sigma;
};

struct Params {
  int m, n;
  bool wide;
};

struct Column {
  float sigma;
  unsigned index;
};

struct State {
  int exponent;
#ifdef __METAL__
  metal::atomic_uint last_sweep;
#else
  unsigned last_sweep;
#endif
  unsigned rank;
};

#ifdef __METAL__
using namespace metal;
constexpr constant float eps = numeric_limits<float>::epsilon();
// Keep small rotations above underflow and leave room for the sum of squares.
constexpr constant int input_shift = 30;
constexpr constant float band_scale = 0x1p14f;
// Leave room for corrections near the Metal flush-to-zero limit.
constexpr constant float min_norm = 8 * FLT_MIN / eps;
constexpr constant float small_norm = 0x1p-32f;
constexpr constant float lift = 0x1p52f;

// Metal flushes subnormal operands. Lift their mantissas before scaling.
inline float scale_input(float x, int exponent) {
  if (exponent < 0 && abs(x) < FLT_MIN) {
    float mantissa = float(as_type<uint>(abs(x)));
    return copysign(ldexp(mantissa, -149 - exponent), x);
  }
  return ldexp(x, -exponent);
}

inline float restore_scale(float x, int exponent) {
  if (exponent < 0 && x < ldexp(FLT_MIN, -exponent)) {
    return as_type<float>(uint(rint(ldexp(x, 149 + exponent))));
  }
  return ldexp(x, exponent);
}

inline int matrix_exponent(
    device const float* in,
    size_t count,
    threadgroup float* partial,
    uint tid,
    uint threads) {
  const uint lane = tid % simd_width;
  float largest = 0;
  for (size_t i = tid; i < count; i += threads) {
    float x = in[i];
    largest = isfinite(x) ? max(largest, abs(x)) : INFINITY;
  }
  largest = simd_max(largest);
  if (lane == 0) {
    partial[tid / simd_width] = largest;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  largest = simd_max(lane < threads / simd_width ? partial[lane] : 0.0f);
  if (!isfinite(largest)) {
    return INT_MAX;
  }

  return (largest == 0 ? -126 : ilogb(largest)) - input_shift;
}

// Sort by descending norm, breaking ties by the original column index.
template <typename Columns>
inline uint position(Columns cols, uint n, uint j, uint lane) {
  uint rank = 0;
  for (uint i = lane; i < n; i += simd_width) {
    rank += cols[i].sigma > cols[j].sigma ||
        (cols[i].sigma == cols[j].sigma && i < j);
  }
  return simd_sum(rank);
}
#endif

} // namespace mlx::svd
