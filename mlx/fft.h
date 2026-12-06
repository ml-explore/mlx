// Copyright © 2023 Apple Inc.

#pragma once

#include <cstdint>
#include <optional>
#include <variant>

#include "array.h"
#include "device.h"
#include "mlx/api.h"
#include "mlx/ops.h"
#include "utils.h"

namespace mlx::core::fft {

enum class FFTNorm {
  Backward,
  Ortho,
  Forward,
};

inline FFTNorm swap_norm(FFTNorm norm) {
  return norm == FFTNorm::Backward ? FFTNorm::Forward
      : norm == FFTNorm::Forward   ? FFTNorm::Backward
                                   : FFTNorm::Ortho;
}

/** Compute the n-dimensional Fourier Transform. */
MLX_API array fftn(
    const array& a,
    const Shape& n,
    const std::vector<int>& axes,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {});
MLX_API array fftn(
    const array& a,
    const std::vector<int>& axes,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {});
MLX_API array
fftn(const array& a, FFTNorm norm = FFTNorm::Backward, StreamOrDevice s = {});

/** Compute the n-dimensional inverse Fourier Transform. */
MLX_API array ifftn(
    const array& a,
    const Shape& n,
    const std::vector<int>& axes,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {});
MLX_API array ifftn(
    const array& a,
    const std::vector<int>& axes,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {});
MLX_API array
ifftn(const array& a, FFTNorm norm = FFTNorm::Backward, StreamOrDevice s = {});

/** Compute the one-dimensional Fourier Transform. */
inline array fft(
    const array& a,
    int n,
    int axis,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return fftn(a, {n}, {axis}, norm, s);
}
inline array fft(
    const array& a,
    int axis = -1,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return fftn(a, {axis}, norm, s);
}

/** Compute the one-dimensional inverse Fourier Transform. */
inline array ifft(
    const array& a,
    int n,
    int axis,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return ifftn(a, {n}, {axis}, norm, s);
}
inline array ifft(
    const array& a,
    int axis = -1,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return ifftn(a, {axis}, norm, s);
}

/** Compute the two-dimensional Fourier Transform. */
inline array fft2(
    const array& a,
    const Shape& n,
    const std::vector<int>& axes,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return fftn(a, n, axes, norm, s);
}
inline array fft2(
    const array& a,
    const std::vector<int>& axes = {-2, -1},
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return fftn(a, axes, norm, s);
}

/** Compute the two-dimensional inverse Fourier Transform. */
inline array ifft2(
    const array& a,
    const Shape& n,
    const std::vector<int>& axes,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return ifftn(a, n, axes, norm, s);
}
inline array ifft2(
    const array& a,
    const std::vector<int>& axes = {-2, -1},
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return ifftn(a, axes, norm, s);
}

/** Compute the n-dimensional Fourier Transform on a real input. */
MLX_API array rfftn(
    const array& a,
    const Shape& n,
    const std::vector<int>& axes,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {});
MLX_API array rfftn(
    const array& a,
    const std::vector<int>& axes,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {});
MLX_API array
rfftn(const array& a, FFTNorm norm = FFTNorm::Backward, StreamOrDevice s = {});

/** Compute the n-dimensional inverse of `rfftn`. */
MLX_API array irfftn(
    const array& a,
    const Shape& n,
    const std::vector<int>& axes,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {});
MLX_API array irfftn(
    const array& a,
    const std::vector<int>& axes,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {});
MLX_API array
irfftn(const array& a, FFTNorm norm = FFTNorm::Backward, StreamOrDevice s = {});

/** Compute the one-dimensional Fourier Transform on a real input. */
inline array rfft(
    const array& a,
    int n,
    int axis,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return rfftn(a, {n}, {axis}, norm, s);
}
inline array rfft(
    const array& a,
    int axis = -1,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return rfftn(a, {axis}, norm, s);
}
/** Compute the one-dimensional inverse of `rfft`. */
inline array irfft(
    const array& a,
    int n,
    int axis,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return irfftn(a, {n}, {axis}, norm, s);
}
inline array irfft(
    const array& a,
    int axis = -1,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return irfftn(a, {axis}, norm, s);
}

/** Compute the two-dimensional Fourier Transform on a real input. */
inline array rfft2(
    const array& a,
    const Shape& n,
    const std::vector<int>& axes,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return rfftn(a, n, axes, norm, s);
}
inline array rfft2(
    const array& a,
    const std::vector<int>& axes = {-2, -1},
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return rfftn(a, axes, norm, s);
}

/** Compute the two-dimensional inverse of `rfft2`. */
inline array irfft2(
    const array& a,
    const Shape& n,
    const std::vector<int>& axes,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return irfftn(a, n, axes, norm, s);
}
inline array irfft2(
    const array& a,
    const std::vector<int>& axes = {-2, -1},
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return irfftn(a, axes, norm, s);
}

/** Compute the one-dimensional Hermitian Fourier Transform. */
inline array hfft(
    const array& a,
    int n,
    int axis,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return irfft(conjugate(a, s), n, axis, swap_norm(norm), s);
}
inline array hfft(
    const array& a,
    int axis = -1,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return irfft(conjugate(a, s), axis, swap_norm(norm), s);
}
/** Compute the one-dimensional inverse of `hfft`. */
inline array ihfft(
    const array& a,
    int n,
    int axis,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return conjugate(rfft(a, n, axis, swap_norm(norm), s), s);
}
inline array ihfft(
    const array& a,
    int axis = -1,
    FFTNorm norm = FFTNorm::Backward,
    StreamOrDevice s = {}) {
  return conjugate(rfft(a, axis, swap_norm(norm), s), s);
}

/** Compute the discrete Fourier Transform sample frequencies. */
MLX_API array fftfreq(int n, double d, Dtype dtype, StreamOrDevice s = {});
inline array fftfreq(int n, double d = 1.0, StreamOrDevice s = {}) {
  return fftfreq(n, d, float32, s);
}

/** Compute the discrete Fourier Transform sample frequencies for
 * `rfft`/`irfft`. */
MLX_API array rfftfreq(int n, double d, Dtype dtype, StreamOrDevice s = {});
inline array rfftfreq(int n, double d = 1.0, StreamOrDevice s = {}) {
  return rfftfreq(n, d, float32, s);
}

/** Shift the zero-frequency component to the center of the spectrum. */
MLX_API array fftshift(const array& a, StreamOrDevice s = {});

/** Shift the zero-frequency component to the center of the spectrum along
 * specified axes. */
MLX_API array
fftshift(const array& a, const std::vector<int>& axes, StreamOrDevice s = {});

/** The inverse of fftshift. */
MLX_API array ifftshift(const array& a, StreamOrDevice s = {});

/** The inverse of fftshift along specified axes. */
MLX_API array
ifftshift(const array& a, const std::vector<int>& axes, StreamOrDevice s = {});

/** Compute the Short-Time Fourier Transform of the last axis of `x`. */
MLX_API array stft(
    const array& x,
    int n_fft = 2048,
    const std::optional<int>& hop_length = std::nullopt,
    const std::optional<int>& win_length = std::nullopt,
    const std::optional<array>& window = std::nullopt,
    bool center = true,
    const std::string& pad_mode = "reflect",
    FFTNorm norm = FFTNorm::Backward,
    const std::optional<bool>& onesided = std::nullopt,
    StreamOrDevice s = {});

/** Compute the inverse Short-Time Fourier Transform. */
MLX_API array istft(
    const array& stft_matrix,
    const std::optional<int>& n_fft = std::nullopt,
    const std::optional<int>& hop_length = std::nullopt,
    const std::optional<int>& win_length = std::nullopt,
    const std::optional<array>& window = std::nullopt,
    bool center = true,
    FFTNorm norm = FFTNorm::Backward,
    const std::optional<bool>& onesided = std::nullopt,
    const std::optional<int>& length = std::nullopt,
    StreamOrDevice s = {});

} // namespace mlx::core::fft
