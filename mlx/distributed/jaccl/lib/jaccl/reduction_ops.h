// Copyright © 2025 Apple Inc.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "jaccl/types.h"

namespace jaccl {

// Each reduction op has an in place form out[i] OP= in[i] and an out of place
// form out[i] = a[i] OP b[i]. The out of place pointers are __restrict, so
// callers must only use it when a, b and output are distinct buffers.

// NaN-propagating max/min so distributed reductions match mx.max / mx.min.
// Only real floating-point types can be NaN; complex and integer types use a
// plain comparison.
template <typename T>
constexpr bool is_real_float_v = std::is_same_v<T, float> ||
    std::is_same_v<T, float16_t> || std::is_same_v<T, bfloat16_t>
#if defined(__aarch64__)
    || std::is_same_v<T, __bf16>
#endif
    ;

template <typename T>
inline T nan_max(T a, T b) {
  if constexpr (is_real_float_v<T>) {
    if (std::isnan(static_cast<float>(a)) ||
        std::isnan(static_cast<float>(b))) {
      return static_cast<T>(std::numeric_limits<float>::quiet_NaN());
    }
  }
  return (a > b) ? a : b;
}

template <typename T>
inline T nan_min(T a, T b) {
  if constexpr (is_real_float_v<T>) {
    if (std::isnan(static_cast<float>(a)) ||
        std::isnan(static_cast<float>(b))) {
      return static_cast<T>(std::numeric_limits<float>::quiet_NaN());
    }
  }
  return (a < b) ? a : b;
}

template <typename T>
struct SumOp {
  void operator()(const T* input, T* output, size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = output[i] + input[i];
    }
  }
  void operator()(
      const T* __restrict a,
      const T* __restrict b,
      T* __restrict output,
      size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = a[i] + b[i];
    }
  }
};

template <typename T>
struct MaxOp {
  void operator()(const T* input, T* output, size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = nan_max(output[i], input[i]);
    }
  }
  void operator()(
      const T* __restrict a,
      const T* __restrict b,
      T* __restrict output,
      size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = nan_max(a[i], b[i]);
    }
  }
};

template <typename T>
struct MinOp {
  void operator()(const T* input, T* output, size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = nan_min(output[i], input[i]);
    }
  }
  void operator()(
      const T* __restrict a,
      const T* __restrict b,
      T* __restrict output,
      size_t N) const {
    for (size_t i = 0; i < N; i++) {
      output[i] = nan_min(a[i], b[i]);
    }
  }
};

//
// The last piece of the puzzle to use the native bf16 while compiling a single
// binary for all Macs is to compile these functions with
// target("arch=armv8.6-a").
//
// Now we can simply check in runtime and call them only when they are
// supported.
//

#if defined(__aarch64__)

__attribute__((target("arch=armv8.6-a"))) inline void
native_bf16_sum(const void* input, void* output, size_t N) {
  auto in = reinterpret_cast<const __bf16*>(input);
  auto out = reinterpret_cast<__bf16*>(output);
  for (size_t i = 0; i < N; i++) {
    out[i] = out[i] + in[i];
  }
}

__attribute__((target("arch=armv8.6-a"))) inline void
native_bf16_max(const void* input, void* output, size_t N) {
  auto in = reinterpret_cast<const __bf16*>(input);
  auto out = reinterpret_cast<__bf16*>(output);
  for (size_t i = 0; i < N; i++) {
    out[i] = nan_max(out[i], in[i]);
  }
}

__attribute__((target("arch=armv8.6-a"))) inline void
native_bf16_min(const void* input, void* output, size_t N) {
  auto in = reinterpret_cast<const __bf16*>(input);
  auto out = reinterpret_cast<__bf16*>(output);
  for (size_t i = 0; i < N; i++) {
    out[i] = nan_min(out[i], in[i]);
  }
}

__attribute__((target("arch=armv8.6-a"))) inline void
native_bf16_sum(const void* a, const void* b, void* output, size_t N) {
  auto pa = reinterpret_cast<const __bf16* __restrict>(a);
  auto pb = reinterpret_cast<const __bf16* __restrict>(b);
  auto out = reinterpret_cast<__bf16* __restrict>(output);
  for (size_t i = 0; i < N; i++) {
    out[i] = pa[i] + pb[i];
  }
}

__attribute__((target("arch=armv8.6-a"))) inline void
native_bf16_max(const void* a, const void* b, void* output, size_t N) {
  auto pa = reinterpret_cast<const __bf16* __restrict>(a);
  auto pb = reinterpret_cast<const __bf16* __restrict>(b);
  auto out = reinterpret_cast<__bf16* __restrict>(output);
  for (size_t i = 0; i < N; i++) {
    out[i] = nan_max(pa[i], pb[i]);
  }
}

__attribute__((target("arch=armv8.6-a"))) inline void
native_bf16_min(const void* a, const void* b, void* output, size_t N) {
  auto pa = reinterpret_cast<const __bf16* __restrict>(a);
  auto pb = reinterpret_cast<const __bf16* __restrict>(b);
  auto out = reinterpret_cast<__bf16* __restrict>(output);
  for (size_t i = 0; i < N; i++) {
    out[i] = nan_min(pa[i], pb[i]);
  }
}

template <>
struct SumOp<bfloat16_t> {
  void operator()(const bfloat16_t* input, bfloat16_t* output, size_t N) const {
    if (has_native_bf16_support()) {
      native_bf16_sum(input, output, N);
    } else {
      for (size_t i = 0; i < N; i++) {
        output[i] = output[i] + input[i];
      }
    }
  }
  void operator()(
      const bfloat16_t* __restrict a,
      const bfloat16_t* __restrict b,
      bfloat16_t* __restrict output,
      size_t N) const {
    if (has_native_bf16_support()) {
      native_bf16_sum(a, b, output, N);
    } else {
      for (size_t i = 0; i < N; i++) {
        output[i] = a[i] + b[i];
      }
    }
  }
};

template <>
struct MaxOp<bfloat16_t> {
  void operator()(const bfloat16_t* input, bfloat16_t* output, size_t N) const {
    if (has_native_bf16_support()) {
      native_bf16_max(input, output, N);
    } else {
      for (size_t i = 0; i < N; i++) {
        output[i] = nan_max(output[i], input[i]);
      }
    }
  }
  void operator()(
      const bfloat16_t* __restrict a,
      const bfloat16_t* __restrict b,
      bfloat16_t* __restrict output,
      size_t N) const {
    if (has_native_bf16_support()) {
      native_bf16_max(a, b, output, N);
    } else {
      for (size_t i = 0; i < N; i++) {
        output[i] = nan_max(a[i], b[i]);
      }
    }
  }
};

template <>
struct MinOp<bfloat16_t> {
  void operator()(const bfloat16_t* input, bfloat16_t* output, size_t N) const {
    if (has_native_bf16_support()) {
      native_bf16_min(input, output, N);
    } else {
      for (size_t i = 0; i < N; i++) {
        output[i] = nan_min(output[i], input[i]);
      }
    }
  }
  void operator()(
      const bfloat16_t* __restrict a,
      const bfloat16_t* __restrict b,
      bfloat16_t* __restrict output,
      size_t N) const {
    if (has_native_bf16_support()) {
      native_bf16_min(a, b, output, N);
    } else {
      for (size_t i = 0; i < N; i++) {
        output[i] = nan_min(a[i], b[i]);
      }
    }
  }
};

#endif // defined(__aarch64__)

// Deterministic, alias-safe K-way reduction (ptrs[r] may equal out).
// Reduces ranks in fixed 0, 1, ..., K-1 order and writes `out` only once.
template <typename T, typename ReduceOp>
inline void reduce_n(
    const ReduceOp& op,
    const T* const* ptrs,
    int K,
    T* out,
    size_t N) {
  if (K <= 0 || N == 0) {
    return;
  }
  if (K == 1) {
    if (ptrs[0] != out) {
      std::copy_n(ptrs[0], N, out);
    }
    return;
  }
  constexpr size_t kTile = 256;
  alignas(T) char tmp_storage[kTile * sizeof(T)];
  T* tmp = reinterpret_cast<T*>(tmp_storage);
  for (size_t off = 0; off < N; off += kTile) {
    const size_t n = std::min(kTile, N - off);
    op(ptrs[0] + off, ptrs[1] + off, tmp, n);
    for (int r = 2; r < K; ++r) {
      op(ptrs[r] + off, tmp, n);
    }
    std::copy_n(tmp, n, out + off);
  }
}

#if defined(__aarch64__)
__attribute__((target("arch=armv8.6-a"))) inline void native_bf16_sum_n(
    const bfloat16_t* const* ptrs,
    int K,
    bfloat16_t* out,
    size_t N) {
  auto* dst = reinterpret_cast<__bf16*>(out);
  size_t i = 0;
  if (K == 4) {
    auto* p0 = reinterpret_cast<const uint16_t*>(ptrs[0]);
    auto* p1 = reinterpret_cast<const uint16_t*>(ptrs[1]);
    auto* p2 = reinterpret_cast<const uint16_t*>(ptrs[2]);
    auto* p3 = reinterpret_cast<const uint16_t*>(ptrs[3]);
    for (; i + 16 <= N; i += 16) {
      uint16x8_t a0 = vld1q_u16(p0 + i);
      uint16x8_t a1 = vld1q_u16(p1 + i);
      uint16x8_t a2 = vld1q_u16(p2 + i);
      uint16x8_t a3 = vld1q_u16(p3 + i);
      uint16x8_t b0 = vld1q_u16(p0 + i + 8);
      uint16x8_t b1 = vld1q_u16(p1 + i + 8);
      uint16x8_t b2 = vld1q_u16(p2 + i + 8);
      uint16x8_t b3 = vld1q_u16(p3 + i + 8);
      float32x4_t lo0 = vaddq_f32(
          vaddq_f32(
              vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a0), 16)),
              vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a1), 16))),
          vaddq_f32(
              vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a2), 16)),
              vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(a3), 16))));
      float32x4_t hi0 = vaddq_f32(
          vaddq_f32(
              vreinterpretq_f32_u32(vshll_high_n_u16(a0, 16)),
              vreinterpretq_f32_u32(vshll_high_n_u16(a1, 16))),
          vaddq_f32(
              vreinterpretq_f32_u32(vshll_high_n_u16(a2, 16)),
              vreinterpretq_f32_u32(vshll_high_n_u16(a3, 16))));
      float32x4_t lo1 = vaddq_f32(
          vaddq_f32(
              vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b0), 16)),
              vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b1), 16))),
          vaddq_f32(
              vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b2), 16)),
              vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b3), 16))));
      float32x4_t hi1 = vaddq_f32(
          vaddq_f32(
              vreinterpretq_f32_u32(vshll_high_n_u16(b0, 16)),
              vreinterpretq_f32_u32(vshll_high_n_u16(b1, 16))),
          vaddq_f32(
              vreinterpretq_f32_u32(vshll_high_n_u16(b2, 16)),
              vreinterpretq_f32_u32(vshll_high_n_u16(b3, 16))));
      vst1q_bf16(dst + i, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(lo0), hi0));
      vst1q_bf16(
          dst + i + 8, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(lo1), hi1));
    }
    for (; i + 8 <= N; i += 8) {
      uint16x8_t v0 = vld1q_u16(p0 + i);
      uint16x8_t v1 = vld1q_u16(p1 + i);
      uint16x8_t v2 = vld1q_u16(p2 + i);
      uint16x8_t v3 = vld1q_u16(p3 + i);
      float32x4_t lo = vaddq_f32(
          vaddq_f32(
              vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v0), 16)),
              vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v1), 16))),
          vaddq_f32(
              vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v2), 16)),
              vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v3), 16))));
      float32x4_t hi = vaddq_f32(
          vaddq_f32(
              vreinterpretq_f32_u32(vshll_high_n_u16(v0, 16)),
              vreinterpretq_f32_u32(vshll_high_n_u16(v1, 16))),
          vaddq_f32(
              vreinterpretq_f32_u32(vshll_high_n_u16(v2, 16)),
              vreinterpretq_f32_u32(vshll_high_n_u16(v3, 16))));
      vst1q_bf16(dst + i, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(lo), hi));
    }
  } else if (K == 2) {
    auto* p0 = reinterpret_cast<const uint16_t*>(ptrs[0]);
    auto* p1 = reinterpret_cast<const uint16_t*>(ptrs[1]);
    for (; i + 8 <= N; i += 8) {
      uint16x8_t v0 = vld1q_u16(p0 + i);
      uint16x8_t v1 = vld1q_u16(p1 + i);
      float32x4_t lo = vaddq_f32(
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v0), 16)),
          vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v1), 16)));
      float32x4_t hi = vaddq_f32(
          vreinterpretq_f32_u32(vshll_high_n_u16(v0, 16)),
          vreinterpretq_f32_u32(vshll_high_n_u16(v1, 16)));
      vst1q_bf16(dst + i, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(lo), hi));
    }
  } else {
    for (; i + 8 <= N; i += 8) {
      uint16x8_t v0 = vld1q_u16(reinterpret_cast<const uint16_t*>(ptrs[0]) + i);
      float32x4_t lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(v0), 16));
      float32x4_t hi = vreinterpretq_f32_u32(vshll_high_n_u16(v0, 16));
      for (int r = 1; r < K; ++r) {
        uint16x8_t vr =
            vld1q_u16(reinterpret_cast<const uint16_t*>(ptrs[r]) + i);
        lo = vaddq_f32(
            lo, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vr), 16)));
        hi = vaddq_f32(hi, vreinterpretq_f32_u32(vshll_high_n_u16(vr, 16)));
      }
      vst1q_bf16(dst + i, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(lo), hi));
    }
  }
  for (; i < N; ++i) {
    float acc = static_cast<float>(reinterpret_cast<const __bf16*>(ptrs[0])[i]);
    for (int r = 1; r < K; ++r) {
      acc += static_cast<float>(reinterpret_cast<const __bf16*>(ptrs[r])[i]);
    }
    dst[i] = static_cast<__bf16>(acc);
  }
}

inline void neon_f32_sum_n(
    const float* const* ptrs,
    int K,
    float* out,
    size_t N) {
  size_t i = 0;
  if (K == 4) {
    const float* p0 = ptrs[0];
    const float* p1 = ptrs[1];
    const float* p2 = ptrs[2];
    const float* p3 = ptrs[3];
    for (; i + 8 <= N; i += 8) {
      float32x4_t a0 = vaddq_f32(
          vaddq_f32(vld1q_f32(p0 + i), vld1q_f32(p1 + i)),
          vaddq_f32(vld1q_f32(p2 + i), vld1q_f32(p3 + i)));
      float32x4_t a1 = vaddq_f32(
          vaddq_f32(vld1q_f32(p0 + i + 4), vld1q_f32(p1 + i + 4)),
          vaddq_f32(vld1q_f32(p2 + i + 4), vld1q_f32(p3 + i + 4)));
      vst1q_f32(out + i, a0);
      vst1q_f32(out + i + 4, a1);
    }
  } else {
    for (; i + 4 <= N; i += 4) {
      float32x4_t acc = vld1q_f32(ptrs[0] + i);
      for (int r = 1; r < K; ++r) {
        acc = vaddq_f32(acc, vld1q_f32(ptrs[r] + i));
      }
      vst1q_f32(out + i, acc);
    }
  }
  for (; i < N; ++i) {
    float acc = ptrs[0][i];
    for (int r = 1; r < K; ++r) {
      acc += ptrs[r][i];
    }
    out[i] = acc;
  }
}

template <>
inline void reduce_n<bfloat16_t, SumOp<bfloat16_t>>(
    const SumOp<bfloat16_t>&,
    const bfloat16_t* const* ptrs,
    int K,
    bfloat16_t* out,
    size_t N) {
  if (K <= 0 || N == 0) {
    return;
  }
  if (K == 1) {
    if (ptrs[0] != out) {
      std::copy_n(ptrs[0], N, out);
    }
    return;
  }
  if (has_native_bf16_support()) {
    native_bf16_sum_n(ptrs, K, out, N);
    return;
  }
  for (size_t i = 0; i < N; ++i) {
    float acc = static_cast<float>(ptrs[0][i]);
    for (int r = 1; r < K; ++r) {
      acc += static_cast<float>(ptrs[r][i]);
    }
    out[i] = static_cast<bfloat16_t>(acc);
  }
}

template <>
inline void reduce_n<float, SumOp<float>>(
    const SumOp<float>&,
    const float* const* ptrs,
    int K,
    float* out,
    size_t N) {
  if (K <= 0 || N == 0) {
    return;
  }
  if (K == 1) {
    if (ptrs[0] != out) {
      std::copy_n(ptrs[0], N, out);
    }
    return;
  }
  neon_f32_sum_n(ptrs, K, out, N);
}
#endif

} // namespace jaccl
