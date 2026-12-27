// Copyright © 2026 Apple Inc.

#pragma once

#include "mlx/backend/metal/kernels/defines.h"

namespace mlx::tri_inv {

// One SIMD group solves one block, with one column per lane.
static MTL_CONST constexpr int block = 32;
static MTL_CONST constexpr int small_tile = block / 2;
// Leave room to shift a pivot by the 24 bits of an FP32 significand.
static MTL_CONST constexpr float limit = 0x1p100f;
static MTL_CONST constexpr float shift = 0x1p24f;
static MTL_CONST constexpr float scaled_ulp = 0x1p-125f; // 2^-149 * shift

} // namespace mlx::tri_inv
