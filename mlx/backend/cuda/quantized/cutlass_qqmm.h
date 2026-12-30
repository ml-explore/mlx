// Copyright © 2026 Apple Inc.
#pragma once

#include "mlx/array.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/primitives.h"

namespace mlx::core {

bool cutlass_qqmm_supported(
    cu::Device& device,
    QuantizationMode mode_x,
    QuantizationMode mode_w,
    int M,
    int N,
    int K,
    Dtype out_dtype);

void cutlass_qqmm(
    cu::CommandEncoder& encoder,
    int M,
    int N,
    int K,
    array& out,
    const array& a,
    const array& b,
    const array& a_scale,
    const array& b_scale,
    QuantizationMode mode_x,
    QuantizationMode mode_w);

} // namespace mlx::core
