#pragma once

// Required for using M_LN2 in MSVC.
#define _USE_MATH_DEFINES

#include <math.h>
#include <stdint.h>
#include <algorithm>
#include <complex>
#include <cstring>
#include <functional>
#include <limits>

#ifdef _MSC_VER
#include <intrin.h> // For _BitScanReverse
#endif

#include "mlx/types/complex.h"
#include "mlx/types/half_types.h"

namespace mlx::core::simd {
template <typename T, int N>
struct Simd;

template <typename T>
static constexpr int max_size = 1;

template <typename T>
struct Simd<T, 1> {
  static constexpr int size = 1;
  T value;
  Simd() {}
  template <typename U>
  Simd(Simd<U, 1> v) : value(v.value) {}
  template <typename U>
  Simd(U v) : value(v) {}

  T operator[](int) const {
    return value;
  }

  T& operator[](int) {
    return value;
  }
};

template <typename T, int N>
Simd<T, N> load(const T* x) {
  return *(Simd<T, N>*)x;
}

template <typename T, int N>
void store(T* dst, Simd<T, N> x) {
  // Maintain invariant that bool is either 0 or 1 as
  // simd comparison ops set all bits in the result to 1
  if constexpr (std::is_same_v<T, bool> && N > 1) {
    x = x & 1;
  }
  *(Simd<T, N>*)dst = x;
}

template <typename T>
Simd<T, 1> rint(Simd<T, 1> in) {
  if constexpr (is_complex<T>) {
    return Simd<T, 1>{
        T{std::rint(in.value.real()), std::rint(in.value.imag())}};
  } else {
    return Simd<T, 1>{std::rint(in.value)};
  }
}

template <typename T>
Simd<T, 1> rsqrt(Simd<T, 1> in) {
  return T(1.0) / sqrt(in);
}

template <typename T>
Simd<T, 1> recip(Simd<T, 1> in) {
  return T(1.0) / in;
}

template <typename T>
Simd<bool, 1> signbit(Simd<T, 1> in) {
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ < 13
  // GCC 11 and 12 crash when they vectorize std::signbit on x86. Read the
  // sign from the bits.
  if constexpr (std::is_same_v<T, double>) {
    uint64_t bits;
    std::memcpy(&bits, &in.value, sizeof(bits));
    return (bits >> 63) != 0;
  } else {
    auto x = static_cast<float>(in.value);
    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return (bits >> 31) != 0;
  }
#else
  if constexpr (std::is_same_v<T, float16_t> || std::is_same_v<T, bfloat16_t>) {
    return std::signbit(static_cast<float>(in.value));
  } else {
    return std::signbit(in.value);
  }
#endif
}

#define DEFAULT_UNARY(name, op)    \
  template <typename T>            \
  Simd<T, 1> name(Simd<T, 1> in) { \
    return op(in.value);           \
  }

DEFAULT_UNARY(operator-, std::negate{})
DEFAULT_UNARY(operator!, std::logical_not{})
DEFAULT_UNARY(acosh, std::acosh)
DEFAULT_UNARY(asinh, std::asinh)
DEFAULT_UNARY(atan, std::atan)
DEFAULT_UNARY(atanh, std::atanh)
DEFAULT_UNARY(ceil, std::ceil)
DEFAULT_UNARY(conj, std::conj)
DEFAULT_UNARY(cosh, std::cosh)
DEFAULT_UNARY(expm1, std::expm1)
DEFAULT_UNARY(floor, std::floor)
DEFAULT_UNARY(log, std::log)
DEFAULT_UNARY(log10, std::log10)
DEFAULT_UNARY(sinh, std::sinh)
DEFAULT_UNARY(sqrt, std::sqrt)
DEFAULT_UNARY(tan, std::tan)
DEFAULT_UNARY(tanh, std::tanh)

template <typename T>
Simd<T, 1> abs(Simd<T, 1> in) {
  if constexpr (std::is_unsigned_v<T>) {
    return in;
  } else {
    return std::abs(in.value);
  }
}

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
template <typename T>
void complex_arcsin_arccos(T x, T y, T& d, T& im) {
  constexpr T inf = std::numeric_limits<T>::infinity();
  constexpr T nan = std::numeric_limits<T>::quiet_NaN();
  if (std::isnan(x) || std::isnan(y)) {
    d = x == 0 ? T(1) : nan;
    im = (std::isinf(x) || std::isinf(y)) ? inf : nan;
    return;
  }

  T hi = std::max(x, y);
  if (hi > T(1e4)) {
    // 1 is negligible next to z * z, so im = log(2 * |z|).
    bool both_inf = std::isinf(x) && std::isinf(y);
    T ratio = both_inf ? T(1) : std::min(x, y) / hi;
    d = y;
    im = T(0.693147180559945309) + std::log(hi) +
        T(0.5) * std::log1p(ratio * ratio);
    return;
  }

  T r = std::hypot(x + 1, y);
  T s = std::hypot(x - 1, y);
  T a = T(0.5) * (r + s);
  T rx = r + (x + 1);
  if (x < 1) {
    T sx = s + (1 - x);
    T t = T(0.5) * (1 / rx + 1 / sx);
    d = std::sqrt(T(0.5) * (a + x) * (y * y / rx + sx));
    // y is kept out of the square root so that y * y can not underflow.
    im = std::log1p(y * y * t + y * std::sqrt(t * (a + 1)));
  } else {
    T sx = s + (x - 1);
    T am1 = T(0.5) * (y * y / rx + sx);
    d = x == 1 ? std::sqrt(T(0.5) * (a + x) * (y * y / rx + s))
               : y * std::sqrt(T(0.5) * (a + x) * (1 / rx + 1 / sx));
    im = std::log1p(am1 + std::sqrt(am1 * (a + 1)));
  }
}

template <typename T>
Simd<T, 1> acos(Simd<T, 1> in) {
  if constexpr (is_complex<T>) {
    auto x = in.value.real();
    auto y = in.value.imag();
    decltype(x) d, im;
    complex_arcsin_arccos(std::abs(x), std::abs(y), d, im);
    return Simd<T, 1>{T{std::atan2(d, x), -std::copysign(im, y)}};
  } else {
    return std::acos(in.value);
  }
}

template <typename T>
Simd<T, 1> asin(Simd<T, 1> in) {
  if constexpr (is_complex<T>) {
    auto x = in.value.real();
    auto y = in.value.imag();
    decltype(x) d, im;
    complex_arcsin_arccos(std::abs(x), std::abs(y), d, im);
    return Simd<T, 1>{T{std::atan2(x, d), std::copysign(im, y)}};
  } else {
    return std::asin(in.value);
  }
}

template <typename T>
Simd<T, 1> log1p(Simd<T, 1> in) {
  if constexpr (is_complex<T>) {
    auto x = in.value.real();
    auto y = in.value.imag();
    auto zabs = std::abs(in.value);
    auto theta = std::atan2(y, x + 1);
    if (zabs < 0.5) {
      auto r = x * (2 + x) + y * y;
      if (r == 0) { // handle underflow
        return Simd<T, 1>{T{x, theta}};
      }
      return Simd<T, 1>{T{((decltype(x))(0.5)) * std::log1p(r), theta}};
    } else {
      auto z0 = std::hypot(x + 1, y);
      return Simd<T, 1>{T{std::log(z0), theta}};
    }
  } else {
    return Simd<T, 1>{std::log1p(in.value)};
  }
}

template <typename T>
Simd<T, 1> log2(Simd<T, 1> in) {
  if constexpr (is_complex<T>) {
    auto out = std::log(in.value);
    auto scale = decltype(out.real())(M_LN2);
    return Simd<T, 1>{T{out.real() / scale, out.imag() / scale}};
  } else {
    return Simd<T, 1>{std::log2(in.value)};
  }
}

template <typename T>
Simd<T, 1> operator~(Simd<T, 1> in) {
  return ~in.value;
}

template <typename T>
auto real(Simd<T, 1> in) -> Simd<decltype(std::real(in.value)), 1> {
  return std::real(in.value);
}
template <typename T>
auto imag(Simd<T, 1> in) -> Simd<decltype(std::imag(in.value)), 1> {
  return std::imag(in.value);
}
template <typename T>
Simd<bool, 1> isnan(Simd<T, 1> in) {
  return mlx::core::isnan(in.value);
}

#define DEFAULT_BINARY(OP)                                                 \
  template <typename T1, typename T2>                                      \
  auto operator OP(Simd<T1, 1> a, Simd<T2, 1> b)                           \
      ->Simd<decltype(a.value OP b.value), 1> {                            \
    return a.value OP b.value;                                             \
  }                                                                        \
  template <typename T1, typename T2>                                      \
  auto operator OP(T1 a, Simd<T2, 1> b)->Simd<decltype(a OP b.value), 1> { \
    return a OP b.value;                                                   \
  }                                                                        \
  template <typename T1, typename T2>                                      \
  auto operator OP(Simd<T1, 1> a, T2 b)->Simd<decltype(a.value OP b), 1> { \
    return a.value OP b;                                                   \
  }

DEFAULT_BINARY(+)
DEFAULT_BINARY(-)
DEFAULT_BINARY(*)
DEFAULT_BINARY(/)
DEFAULT_BINARY(<<)
DEFAULT_BINARY(>>)
DEFAULT_BINARY(|)
DEFAULT_BINARY(^)
DEFAULT_BINARY(&)
DEFAULT_BINARY(&&)
DEFAULT_BINARY(||)

template <typename T>
Simd<T, 1> clz(Simd<T, 1> x_) {
#ifdef _MSC_VER
  // MSVC doesn't have __builtin_clz, use _BitScanReverse instead
  unsigned long index;
  if (_BitScanReverse(&index, static_cast<unsigned long>(x_.value))) {
    return static_cast<T>(31 - index);
  }
  return static_cast<T>(32); // All zeros case
#else
  return __builtin_clz(x_.value);
#endif
}

// Integer division by zero traps on x86 and returns 0 on arm64. Define the
// quotient as 0 on all platforms, which keeps a == (a / b) * b + (a % b).
template <typename T>
Simd<T, 1> divide(Simd<T, 1> a_, Simd<T, 1> b_) {
  T a = a_.value;
  T b = b_.value;
  if constexpr (std::is_integral_v<T>) {
    if (b == 0) {
      return T(0);
    }
  }
  return a / b;
}

template <typename T>
Simd<T, 1> floor_divide(Simd<T, 1> a_, Simd<T, 1> b_) {
  T a = a_.value;
  T b = b_.value;
  if constexpr (std::is_integral_v<T>) {
    // Integer division by zero gives 0. See divide above.
    if (b == 0) {
      return T(0);
    }
    T q = a / b;
    if constexpr (is_signed_v<T>) {
      if (a % b != 0 && (a < 0 != b < 0)) {
        q -= 1;
      }
    }
    return q;
  } else if constexpr (is_complex<T>) {
    return a / b;
  } else {
    return floor(divide(a_, b_));
  }
}

template <typename T>
Simd<T, 1> remainder(Simd<T, 1> a_, Simd<T, 1> b_) {
  T a = a_.value;
  T b = b_.value;
  T r;
  if constexpr (std::is_integral_v<T>) {
    if (b == 0) {
      return a;
    }
    r = a % b;
  } else {
    r = std::remainder(a, b);
  }
  if constexpr (is_signed_v<T>) {
    if (r != 0 && (r < 0 != b < 0)) {
      r += b;
    }
  }
  return r;
}

template <typename T>
Simd<T, 1> maximum(Simd<T, 1> a_, Simd<T, 1> b_) {
  T a = a_.value;
  T b = b_.value;
  if constexpr (!std::is_integral_v<T>) {
    if (mlx::core::isnan(a)) {
      return a;
    }
  }
  return (a > b) ? a : b;
}

template <typename T>
Simd<T, 1> minimum(Simd<T, 1> a_, Simd<T, 1> b_) {
  T a = a_.value;
  T b = b_.value;
  if constexpr (!std::is_integral_v<T>) {
    if (mlx::core::isnan(a)) {
      return a;
    }
  }
  return (a < b) ? a : b;
}

template <typename T>
Simd<T, 1> pow(Simd<T, 1> a, Simd<T, 1> b) {
  T base = a.value;
  T exp = b.value;
  if constexpr (!std::is_integral_v<T>) {
    return std::pow(base, exp);
  } else {
    T res = 1;
    if constexpr (std::is_signed_v<T>) {
      if (exp < 0) {
        return 0;
      }
    }
    while (exp) {
      if (exp & 1) {
        res *= base;
      }
      exp >>= 1;
      base *= base;
    }
    return res;
  }
}

template <typename T>
Simd<T, 1> atan2(Simd<T, 1> a, Simd<T, 1> b) {
  return std::atan2(a.value, b.value);
}

template <typename T>
Simd<T, 1> hypot(Simd<T, 1> a, Simd<T, 1> b) {
  if constexpr (std::is_same_v<T, double>) {
    return std::hypot(a.value, b.value);
  } else {
    return std::hypot(static_cast<float>(a.value), static_cast<float>(b.value));
  }
}

#define DEFAULT_COMPARISONS(OP)                             \
  template <typename T1, typename T2>                       \
  Simd<bool, 1> operator OP(Simd<T1, 1> a, Simd<T2, 1> b) { \
    return a.value OP b.value;                              \
  }                                                         \
  template <typename T1, typename T2>                       \
  Simd<bool, 1> operator OP(T1 a, Simd<T2, 1> b) {          \
    return a OP b.value;                                    \
  }                                                         \
  template <typename T1, typename T2>                       \
  Simd<bool, 1> operator OP(Simd<T1, 1> a, T2 b) {          \
    return a.value OP b;                                    \
  }

DEFAULT_COMPARISONS(>)
DEFAULT_COMPARISONS(<)
DEFAULT_COMPARISONS(>=)
DEFAULT_COMPARISONS(<=)
DEFAULT_COMPARISONS(==)
DEFAULT_COMPARISONS(!=)

template <typename MaskT, typename T>
Simd<T, 1> select(Simd<MaskT, 1> mask, Simd<T, 1> x, Simd<T, 1> y) {
  return mask.value ? x.value : y.value;
}

template <typename T>
Simd<T, 1> clamp(Simd<T, 1> v, Simd<T, 1> min, Simd<T, 1> max) {
  return std::clamp(v.value, min.value, max.value);
}

template <typename T, typename U>
Simd<T, 1> fma(Simd<T, 1> x, Simd<T, 1> y, U z) {
  return std::fma(x.value, y.value, Simd<T, 1>(z).value);
}

// Reductions
#define DEFAULT_REDUCTION(name, type) \
  template <typename T>               \
  type name(Simd<T, 1> x) {           \
    return x.value;                   \
  }

DEFAULT_REDUCTION(max, T)
DEFAULT_REDUCTION(min, T)
DEFAULT_REDUCTION(sum, T)
DEFAULT_REDUCTION(prod, T)
DEFAULT_REDUCTION(any, bool)
DEFAULT_REDUCTION(all, bool)

} // namespace mlx::core::simd
