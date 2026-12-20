// Copyright © 2026 Apple Inc.

#pragma once

#include "mlx/backend/metal/kernels/defines.h"

namespace mlx::qr {

// A SIMD group can form a column of Q directly for a one-panel matrix.
static MTL_CONST constexpr int simd_width = 32;
static MTL_CONST constexpr int panel_width = simd_width;
// One lane per SIMD group in the final threadgroup reduction.
static MTL_CONST constexpr int panel_threads = simd_width * simd_width;
// Steel operates on 8x8 matrix fragments.
static MTL_CONST constexpr int frag_size = 8;
// Unpack 256 elements per group, with one SIMD group per column.
static MTL_CONST constexpr int unpack_columns = 8;

// Combine two 64-row partial products per group before sharing the work.
// Cap the projection scratch space at 16 KiB per threadgroup.
static MTL_CONST constexpr int partial_rows = 64;
static MTL_CONST constexpr int project_groups = 16;
// A single SIMD group updates a square tile in registers.
static MTL_CONST constexpr int update_tile = panel_width;

// A projection grows by at most 2 * sqrt(rows), then sums up to 32 terms.
// Reserve 24 exponent bits for these products with up to INT_MAX rows.
static MTL_CONST constexpr float large_limit = 0x1p103f;
static MTL_CONST constexpr float scale_down = 0x1p-24f;
// Lift even the smallest subnormal (2^-149) into the normal range.
static MTL_CONST constexpr float scale_up = 0x1p64f;
static MTL_CONST constexpr float scaled_ulp = 0x1p-85f;

struct UpdateParams {
  int m;
  int total;
  int rows;
  int width;
  int cols;
};

} // namespace mlx::qr
