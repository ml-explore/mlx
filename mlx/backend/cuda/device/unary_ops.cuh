// Copyright © 2025 Apple Inc.

#pragma once

#include "mlx/backend/cuda/device/fp16_math.cuh"
#include "mlx/backend/cuda/device/utils.cuh"

#include <cuda_fp8.h>
#include <math_constants.h>
#include <cuda/std/cmath>

namespace mlx::core::cu {

struct Abs {
  template <typename T>
  __device__ T operator()(T x) {
    if constexpr (cuda::std::is_unsigned_v<T>) {
      return x;
    } else {
      return cuda::std::abs(x);
    }
  }
};

// Shared part of complex arcsin and arccos. The textbook formula
// -i * log(i * z + sqrt(1 - z * z)) overflows for large z and cancels when
// i * z and the square root are close to opposite. This follows Hull,
// Fairgrieve and Tang, "Implementing the complex arcsine and arccosine
// functions using exception handling" (1997), where every sum below has
// only non-negative terms.
//
// Given x = |real(z)| and y = |imag(z)|, computes d and im such that
//   arcsin(z) = atan2(real(z), d) + i * copysign(im, imag(z))
//   arccos(z) = atan2(d, real(z)) - i * copysign(im, imag(z))
__device__ inline void
complex_arcsin_arccos(float x, float y, float& d, float& im) {
  constexpr float inf = cuda::std::numeric_limits<float>::infinity();
  constexpr float nan = cuda::std::numeric_limits<float>::quiet_NaN();
  if (cuda::std::isnan(x) || cuda::std::isnan(y)) {
    d = x == 0 ? 1.0f : nan;
    im = (cuda::std::isinf(x) || cuda::std::isinf(y)) ? inf : nan;
    return;
  }

  float hi = cuda::std::fmax(x, y);
  if (hi > 1e4f) {
    // 1 is negligible next to z * z, so im = log(2 * |z|).
    bool both_inf = cuda::std::isinf(x) && cuda::std::isinf(y);
    float ratio = both_inf ? 1.0f : cuda::std::fmin(x, y) / hi;
    d = y;
    im = 0.693147181f + cuda::std::log(hi) + 0.5f * cuda::std::log1p(ratio * ratio);
    return;
  }

  float r = cuda::std::hypot(x + 1, y);
  float s = cuda::std::hypot(x - 1, y);
  float a = 0.5f * (r + s);
  float rx = r + (x + 1);
  if (x < 1) {
    float sx = s + (1 - x);
    float t = 0.5f * (1 / rx + 1 / sx);
    d = cuda::std::sqrt(0.5f * (a + x) * (y * y / rx + sx));
    // y is kept out of the square root so that y * y can not underflow.
    im = cuda::std::log1p(y * y * t + y * cuda::std::sqrt(t * (a + 1)));
  } else {
    float sx = s + (x - 1);
    float am1 = 0.5f * (y * y / rx + sx);
    d = x == 1 ? cuda::std::sqrt(0.5f * (a + x) * (y * y / rx + s))
               : y * cuda::std::sqrt(0.5f * (a + x) * (1 / rx + 1 / sx));
    im = cuda::std::log1p(am1 + cuda::std::sqrt(am1 * (a + 1)));
  }
}

struct ArcCos {
  template <typename T>
  __device__ T operator()(T x) {
    if constexpr (is_complex_v<T>) {
      float d, im;
      complex_arcsin_arccos(
          cuda::std::abs(x.real()), cuda::std::abs(x.imag()), d, im);
      return T{cuda::std::atan2(d, x.real()), -cuda::std::copysign(im, x.imag())};
    } else {
      return cuda::std::acos(x);
    }
  }
};

struct ArcCosh {
  template <typename T>
  __device__ T operator()(T x) {
    return cuda::std::acosh(x);
  }
};

struct ArcSin {
  template <typename T>
  __device__ T operator()(T x) {
    if constexpr (is_complex_v<T>) {
      float d, im;
      complex_arcsin_arccos(
          cuda::std::abs(x.real()), cuda::std::abs(x.imag()), d, im);
      return T{cuda::std::atan2(x.real(), d), cuda::std::copysign(im, x.imag())};
    } else {
      return cuda::std::asin(x);
    }
  }
};

struct ArcSinh {
  template <typename T>
  __device__ T operator()(T x) {
    return cuda::std::asinh(x);
  }
};

struct ArcTan {
  template <typename T>
  __device__ T operator()(T x) {
    return cuda::std::atan(x);
  }
};

struct ArcTanh {
  template <typename T>
  __device__ T operator()(T x) {
    return cuda::std::atanh(x);
  }
};

struct BitwiseInvert {
  template <typename T>
  __device__ T operator()(T x) {
    return ~x;
  }
};

struct Ceil {
  template <typename T>
  __device__ T operator()(T x) {
    if constexpr (cuda::std::is_integral_v<T>) {
      return x;
    } else if constexpr (is_complex_v<T>) {
      return T{cuda::std::ceil(x.real()), cuda::std::ceil(x.imag())};
    } else {
      return cuda::std::ceil(x);
    }
  }
};

struct Conjugate {
  template <typename T>
  __device__ complex_t<T> operator()(complex_t<T> x) {
    return cuda::std::conj(x);
  }
};

struct Cos {
  template <typename T>
  __device__ T operator()(T x) {
    return cuda::std::cos(x);
  }
};

struct Cosh {
  template <typename T>
  __device__ T operator()(T x) {
    return cuda::std::cosh(x);
  }
};

struct Erf {
  template <typename T>
  __device__ T operator()(T x) {
    if constexpr (cuda::std::is_same_v<T, __half>) {
      return erf(__half2float(x));
    } else if constexpr (cuda::std::is_same_v<T, __nv_bfloat16>) {
      return erf(__bfloat162float(x));
    } else {
      return erf(x);
    }
  }
};

struct ErfInv {
  template <typename T>
  __device__ T operator()(T x) {
    if constexpr (cuda::std::is_same_v<T, __half>) {
      return erfinv(__half2float(x));
    } else if constexpr (cuda::std::is_same_v<T, __nv_bfloat16>) {
      return erfinv(__bfloat162float(x));
    } else {
      return erfinv(x);
    }
  }
};

struct Exp {
  template <typename T>
  __device__ T operator()(T x) {
    return cuda::std::exp(x);
  }
};

struct Expm1 {
  template <typename T>
  __device__ T operator()(T x) {
    return cuda::std::expm1(x);
  }
};

struct Floor {
  template <typename T>
  __device__ T operator()(T x) {
    if constexpr (cuda::std::is_integral_v<T>) {
      return x;
    } else if constexpr (is_complex_v<T>) {
      return T{cuda::std::floor(x.real()), cuda::std::floor(x.imag())};
    } else {
      return cuda::std::floor(x);
    }
  }
};

struct Imag {
  template <typename T>
  __device__ auto operator()(complex_t<T> x) {
    return x.imag();
  }
};

struct Log {
  template <typename T>
  __device__ T operator()(T x) {
    return cuda::std::log(x);
  }
};

struct Log2 {
  template <typename T>
  __device__ T operator()(T x) {
    if constexpr (is_complex_v<T>) {
      auto y = Log{}(x);
      return {y.real() / CUDART_LN2_F, y.imag() / CUDART_LN2_F};
    } else {
      return cuda::std::log2(x);
    }
  }
};

struct Log10 {
  template <typename T>
  __device__ T operator()(T x) {
    return cuda::std::log10(x);
  }
};

struct Log1p {
  template <typename T>
  __device__ T operator()(T z) {
    if constexpr (is_complex_v<T>) {
      float x = z.real();
      float y = z.imag();
      float zabs = Abs{}(z).real();
      float theta = atan2f(y, x + 1);
      if (zabs < 0.5f) {
        float r = x * (2 + x) + y * y;
        if (r == 0) { // handle underflow
          return {x, theta};
        }
        return {0.5f * log1pf(r), theta};
      } else {
        float z0 = hypotf(x + 1, y);
        return {logf(z0), theta};
      }
    } else {
      return cuda::std::log1p(z);
    }
  }
};

struct LogicalNot {
  __device__ bool operator()(bool x) {
    return !x;
  }
};

struct Negative {
  template <typename T>
  __device__ T operator()(T x) {
    if constexpr (is_complex_v<T>) {
      return T{0, 0} - x;
    } else {
      return -x;
    }
  }
};

struct Real {
  template <typename T>
  __device__ auto operator()(complex_t<T> x) {
    return x.real();
  }
};

struct Round {
  template <typename T>
  __device__ T operator()(T x) {
    if constexpr (is_complex_v<T>) {
      return {cuda::std::rint(x.real()), cuda::std::rint(x.imag())};
    } else {
      return cuda::std::rint(x);
    }
  }
};

struct Sigmoid {
  template <typename T>
  __device__ T operator()(T x) {
    T y = 1 / (1 + cuda::std::exp(cuda::std::abs(x)));
    return (x < 0) ? y : 1 - y;
  }
};

struct Sign {
  template <typename T>
  __device__ T operator()(T x) {
    if constexpr (cuda::std::is_unsigned_v<T>) {
      return x != 0;
    } else if constexpr (is_complex_v<T>) {
      if (x.real() == 0 && x.imag() == 0) {
        return x;
      } else {
        return x / Abs()(x);
      }
    } else if constexpr (cuda::std::is_same_v<T, __nv_bfloat16>) {
      auto f = static_cast<float>(x);
      return f != f ? f : static_cast<float>((f > 0) - (f < 0));
    } else {
      if (x != x) {
        return x; // NaN
      }
      return (x > T(0)) - (x < T(0));
    }
  }
};

struct SignBit {
  template <typename T>
  __device__ bool operator()(T x) {
    return cuda::std::signbit(x);
  }
};

struct Sin {
  template <typename T>
  __device__ T operator()(T x) {
    return cuda::std::sin(x);
  }
};

struct Sinh {
  template <typename T>
  __device__ T operator()(T x) {
    return cuda::std::sinh(x);
  }
};

struct Square {
  template <typename T>
  __device__ T operator()(T x) {
    return x * x;
  }
};

struct Sqrt {
  template <typename T>
  __device__ T operator()(T x) {
    return cuda::std::sqrt(x);
  }
};

struct Rsqrt {
  template <typename T>
  __device__ T operator()(T x) {
    if constexpr (is_complex_v<T>) {
      return 1.0f / Sqrt{}(x);
    } else if constexpr (cuda::std::is_same_v<T, __half>) {
      return rsqrt(__half2float(x));
    } else if constexpr (cuda::std::is_same_v<T, __nv_bfloat16>) {
      return rsqrt(__bfloat162float(x));
    } else {
      return rsqrt(x);
    }
  }
};

struct Tan {
  template <typename T>
  __device__ T operator()(T x) {
    return cuda::std::tan(x);
  }
};

struct Tanh {
  template <typename T>
  __device__ T operator()(T x) {
    return cuda::std::tanh(x);
  }
};

struct ToFP8 {
  template <typename T>
  __device__ uint8_t operator()(T x) {
    return __nv_fp8_e4m3(x).__x;
  }
};

struct FromFP8 {
  __device__ float operator()(uint8_t x) {
    return float(*(__nv_fp8_e4m3*)(&x));
  }
};

} // namespace mlx::core::cu
