// Copyright © 2026 Apple Inc.

#pragma once

#ifdef __METAL__
#include <metal_stdlib>
#endif

#include "mlx/backend/metal/kernels/defines.h"

namespace mlx::svd {

static MTL_CONST constexpr int simd_width = 32;
// Ill-conditioned matrices can take more than 50 sweeps in FP32.
static MTL_CONST constexpr int max_sweeps = 64;
// A square FP32 matrix that fits in 32 KiB has at most 90 columns.
static MTL_CONST constexpr int max_columns = 90;

// One SIMD group solves a panel.
static MTL_CONST constexpr int panel_size = simd_width;
// Row updates load float4 values. Column updates load scalars.
static MTL_CONST constexpr int row_entries = 4;
static MTL_CONST constexpr int column_entries = 8;
static MTL_CONST constexpr int max_order =
    row_entries * simd_width * simd_width;
static MTL_CONST constexpr int fragment_size = 8;
// One thread per element of a projected 8 x 32 tile.
static MTL_CONST constexpr int panel_threads = panel_size * fragment_size;

// A pole of the secular equation and its associated root, base² + delta.
struct Pole {
  float d;
  float z;
  float weight;
  unsigned first;
  float base;
  float delta;
  float adjusted;
  float sigma;
};

struct Params {
  int m;
  int n;
  bool wide;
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
// Treat residuals below the second-order rounding error as null vectors.
constexpr constant float min_norm = eps * eps;
// Scale bands before squaring. Even (4 * max_order * band_scale)² fits in FP32.
constexpr constant float band_scale = 0x1p36f;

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
    uint lane,
    uint group,
    uint groups) {
  const uint threads = groups * simd_width;
  float largest = 0;
  for (size_t i = tid; i < count; i += threads) {
    float x = in[i];
    largest = isfinite(x) ? max(largest, abs(x)) : INFINITY;
  }
  largest = simd_max(largest);
  if (lane == 0) {
    partial[group] = largest;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  largest = simd_max(lane < groups ? partial[lane] : 0.0f);
  if (!isfinite(largest)) {
    return INT_MAX;
  }

  return largest == 0 ? -126 : ilogb(largest);
}
#endif

} // namespace mlx::svd
