// Copyright © 2026 Apple Inc.

#include "mlx/backend/cuda/quantized/cutlass_qqmm.h"
#include "mlx/backend/cuda/quantized/qqmm_impl.h"

namespace mlx::core {
void qqmm_impl(
    cu::CommandEncoder&,
    int,
    int,
    int,
    bool,
    int64_t,
    bool,
    int64_t,
    array&,
    const array&,
    const array&,
    const array&,
    const array&,
    QuantizationMode,
    const GemmScalars&) {
  throw std::runtime_error(
      "[QQMatmul::eval_gpu] QQMM is only supported with CUDA 12.8 or higher.");
}

bool cutlass_qqmm_supported(
    cu::Device&,
    QuantizationMode,
    QuantizationMode,
    int,
    int,
    int,
    Dtype) {
  return false;
}

void cutlass_qqmm(
    cu::CommandEncoder&,
    int,
    int,
    int,
    array&,
    const array&,
    const array&,
    const array&,
    const array&,
    QuantizationMode,
    QuantizationMode) {
  throw std::runtime_error(
      "[QQMatmul::eval_gpu] QQMM is only supported with CUDA 12.8 or higher.");
}
} // namespace mlx::core
