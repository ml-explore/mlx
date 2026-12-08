// Copyright © 2025 Apple Inc.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "jaccl/types.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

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
  // Deterministic 4-way rank-ordered sum: (((a + b) + c) + d).
  // Reads all 4 inputs per element/lane before storing so output may alias any
  // input.
  void operator()(
      const T* a,
      const T* b,
      const T* c,
      const T* d,
      T* output,
      size_t N) const {
    for (size_t i = 0; i < N; i++) {
      T ab = a[i] + b[i];
      T abc = ab + c[i];
      output[i] = abc + d[i];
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
  void operator()(
      const T* a,
      const T* b,
      const T* c,
      const T* d,
      T* output,
      size_t N) const {
    for (size_t i = 0; i < N; i++) {
      T ab = nan_max(a[i], b[i]);
      T abc = nan_max(ab, c[i]);
      output[i] = nan_max(abc, d[i]);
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
  void operator()(
      const T* a,
      const T* b,
      const T* c,
      const T* d,
      T* output,
      size_t N) const {
    for (size_t i = 0; i < N; i++) {
      T ab = nan_min(a[i], b[i]);
      T abc = nan_min(ab, c[i]);
      output[i] = nan_min(abc, d[i]);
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

__attribute__((target("arch=armv8.6-a"))) inline void native_bf16_sum4(
    const void* a,
    const void* b,
    const void* c,
    const void* d,
    void* output,
    size_t N) {
  auto pa = reinterpret_cast<const uint16_t*>(a);
  auto pb = reinterpret_cast<const uint16_t*>(b);
  auto pc = reinterpret_cast<const uint16_t*>(c);
  auto pd = reinterpret_cast<const uint16_t*>(d);
  auto out = reinterpret_cast<uint16_t*>(output);
  size_t i = 0;
  for (; i + 8 <= N; i += 8) {
    uint16x8_t va = vld1q_u16(pa + i);
    uint16x8_t vb = vld1q_u16(pb + i);
    uint16x8_t vc = vld1q_u16(pc + i);
    uint16x8_t vd = vld1q_u16(pd + i);
    float32x4_t a_lo = vcvt_f32_bf16(vreinterpret_bf16_u16(vget_low_u16(va)));
    float32x4_t b_lo = vcvt_f32_bf16(vreinterpret_bf16_u16(vget_low_u16(vb)));
    float32x4_t c_lo = vcvt_f32_bf16(vreinterpret_bf16_u16(vget_low_u16(vc)));
    float32x4_t d_lo = vcvt_f32_bf16(vreinterpret_bf16_u16(vget_low_u16(vd)));
    float32x4_t a_hi = vcvt_f32_bf16(vreinterpret_bf16_u16(vget_high_u16(va)));
    float32x4_t b_hi = vcvt_f32_bf16(vreinterpret_bf16_u16(vget_high_u16(vb)));
    float32x4_t c_hi = vcvt_f32_bf16(vreinterpret_bf16_u16(vget_high_u16(vc)));
    float32x4_t d_hi = vcvt_f32_bf16(vreinterpret_bf16_u16(vget_high_u16(vd)));
    bfloat16x4_t ab_lo = vcvt_bf16_f32(vaddq_f32(a_lo, b_lo));
    bfloat16x4_t ab_hi = vcvt_bf16_f32(vaddq_f32(a_hi, b_hi));
    bfloat16x4_t abc_lo = vcvt_bf16_f32(vaddq_f32(vcvt_f32_bf16(ab_lo), c_lo));
    bfloat16x4_t abc_hi = vcvt_bf16_f32(vaddq_f32(vcvt_f32_bf16(ab_hi), c_hi));
    bfloat16x4_t abcd_lo =
        vcvt_bf16_f32(vaddq_f32(vcvt_f32_bf16(abc_lo), d_lo));
    bfloat16x4_t abcd_hi =
        vcvt_bf16_f32(vaddq_f32(vcvt_f32_bf16(abc_hi), d_hi));
    vst1q_u16(out + i, vreinterpretq_u16_bf16(vcombine_bf16(abcd_lo, abcd_hi)));
  }
  for (; i + 4 <= N; i += 4) {
    float32x4_t x = vcvt_f32_bf16(vreinterpret_bf16_u16(vld1_u16(pa + i)));
    float32x4_t y = vcvt_f32_bf16(vreinterpret_bf16_u16(vld1_u16(pb + i)));
    float32x4_t z = vcvt_f32_bf16(vreinterpret_bf16_u16(vld1_u16(pc + i)));
    float32x4_t t = vcvt_f32_bf16(vreinterpret_bf16_u16(vld1_u16(pd + i)));
    bfloat16x4_t xy = vcvt_bf16_f32(vaddq_f32(x, y));
    bfloat16x4_t xyz = vcvt_bf16_f32(vaddq_f32(vcvt_f32_bf16(xy), z));
    vst1_u16(
        out + i,
        vreinterpret_u16_bf16(vcvt_bf16_f32(vaddq_f32(vcvt_f32_bf16(xyz), t))));
  }
  for (; i < N; i++) {
    __bf16 xy = reinterpret_cast<const __bf16*>(a)[i] +
        reinterpret_cast<const __bf16*>(b)[i];
    __bf16 xyz = xy + reinterpret_cast<const __bf16*>(c)[i];
    reinterpret_cast<__bf16*>(output)[i] =
        xyz + reinterpret_cast<const __bf16*>(d)[i];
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

__attribute__((target("arch=armv8.6-a"))) inline void native_bf16_max4(
    const void* a,
    const void* b,
    const void* c,
    const void* d,
    void* output,
    size_t N) {
  auto pa = reinterpret_cast<const __bf16*>(a);
  auto pb = reinterpret_cast<const __bf16*>(b);
  auto pc = reinterpret_cast<const __bf16*>(c);
  auto pd = reinterpret_cast<const __bf16*>(d);
  auto out = reinterpret_cast<__bf16*>(output);
  for (size_t i = 0; i < N; i++) {
    __bf16 ab = nan_max(pa[i], pb[i]);
    __bf16 abc = nan_max(ab, pc[i]);
    out[i] = nan_max(abc, pd[i]);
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

__attribute__((target("arch=armv8.6-a"))) inline void native_bf16_min4(
    const void* a,
    const void* b,
    const void* c,
    const void* d,
    void* output,
    size_t N) {
  auto pa = reinterpret_cast<const __bf16*>(a);
  auto pb = reinterpret_cast<const __bf16*>(b);
  auto pc = reinterpret_cast<const __bf16*>(c);
  auto pd = reinterpret_cast<const __bf16*>(d);
  auto out = reinterpret_cast<__bf16*>(output);
  for (size_t i = 0; i < N; i++) {
    __bf16 ab = nan_min(pa[i], pb[i]);
    __bf16 abc = nan_min(ab, pc[i]);
    out[i] = nan_min(abc, pd[i]);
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
  void operator()(
      const bfloat16_t* a,
      const bfloat16_t* b,
      const bfloat16_t* c,
      const bfloat16_t* d,
      bfloat16_t* output,
      size_t N) const {
    if (has_native_bf16_support()) {
      native_bf16_sum4(a, b, c, d, output, N);
    } else {
      for (size_t i = 0; i < N; i++) {
        bfloat16_t ab = static_cast<float>(a[i]) + static_cast<float>(b[i]);
        bfloat16_t abc = static_cast<float>(ab) + static_cast<float>(c[i]);
        output[i] = static_cast<float>(abc) + static_cast<float>(d[i]);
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
  void operator()(
      const bfloat16_t* a,
      const bfloat16_t* b,
      const bfloat16_t* c,
      const bfloat16_t* d,
      bfloat16_t* output,
      size_t N) const {
    if (has_native_bf16_support()) {
      native_bf16_max4(a, b, c, d, output, N);
    } else {
      for (size_t i = 0; i < N; i++) {
        bfloat16_t ab = nan_max(a[i], b[i]);
        bfloat16_t abc = nan_max(ab, c[i]);
        output[i] = nan_max(abc, d[i]);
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
  void operator()(
      const bfloat16_t* a,
      const bfloat16_t* b,
      const bfloat16_t* c,
      const bfloat16_t* d,
      bfloat16_t* output,
      size_t N) const {
    if (has_native_bf16_support()) {
      native_bf16_min4(a, b, c, d, output, N);
    } else {
      for (size_t i = 0; i < N; i++) {
        bfloat16_t ab = nan_min(a[i], b[i]);
        bfloat16_t abc = nan_min(ab, c[i]);
        output[i] = nan_min(abc, d[i]);
      }
    }
  }
};

#endif // defined(__aarch64__)

} // namespace jaccl
