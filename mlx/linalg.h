// Copyright © 2023 Apple Inc.

#pragma once

#include <optional>

#include "mlx/api.h"
#include "mlx/array.h"
#include "mlx/device.h"
#include "mlx/ops.h"
#include "mlx/stream.h"

namespace mlx::core::linalg {

/**
 * Compute vector or matrix norms.
 *
 * - If axis and ord are both unspecified, computes the 2-norm of flatten(x).
 * - If axis is not provided but ord is, then x must be either 1D or 2D.
 * - If axis is provided, but ord is not, then the 2-norm (or Frobenius norm
 *   for matrices) is computed along the given axes. At most 2 axes can be
 *   specified.
 * - If both axis and ord are provided, then the corresponding matrix or vector
 *   norm is computed. At most 2 axes can be specified.
 */
MLX_API array norm(
    const array& a,
    const double ord,
    const std::optional<std::vector<int>>& axis = std::nullopt,
    bool keepdims = false,
    StreamOrDevice s = {});
inline array norm(
    const array& a,
    const double ord,
    int axis,
    bool keepdims = false,
    StreamOrDevice s = {}) {
  return norm(a, ord, std::vector<int>{axis}, keepdims, s);
}
MLX_API array norm(
    const array& a,
    const std::string& ord,
    const std::optional<std::vector<int>>& axis = std::nullopt,
    bool keepdims = false,
    StreamOrDevice s = {});
inline array norm(
    const array& a,
    const std::string& ord,
    int axis,
    bool keepdims = false,
    StreamOrDevice s = {}) {
  return norm(a, ord, std::vector<int>{axis}, keepdims, s);
}
MLX_API array norm(
    const array& a,
    const std::optional<std::vector<int>>& axis = std::nullopt,
    bool keepdims = false,
    StreamOrDevice s = {});
inline array
norm(const array& a, int axis, bool keepdims = false, StreamOrDevice s = {}) {
  return norm(a, std::vector<int>{axis}, keepdims, s);
}

/**
 * Compute vector norm.
 */
MLX_API array vector_norm(
    const array& a,
    const double ord = 2.0,
    const std::optional<std::vector<int>>& axis = std::nullopt,
    bool keepdims = false,
    StreamOrDevice s = {});
inline array vector_norm(
    const array& a,
    const double ord,
    int axis,
    bool keepdims = false,
    StreamOrDevice s = {}) {
  return vector_norm(a, ord, std::vector<int>{axis}, keepdims, s);
}

MLX_API std::pair<array, array> qr(const array& a, StreamOrDevice s = {});

MLX_API std::vector<array>
svd(const array& a, bool compute_uv, StreamOrDevice s /* = {} */);
inline std::vector<array> svd(const array& a, StreamOrDevice s = {}) {
  return svd(a, true, s);
}

MLX_API array inv(const array& a, StreamOrDevice s = {});

MLX_API array
tri_inv(const array& a, bool upper = false, StreamOrDevice s = {});

MLX_API array matrix_power(const array& a, int n, StreamOrDevice s = {});

MLX_API array
cholesky(const array& a, bool upper = false, StreamOrDevice s = {});

MLX_API array pinv(const array& a, StreamOrDevice s = {});

MLX_API array matrix_rank(
    const array& a,
    const std::optional<array>& rtol = std::nullopt,
    StreamOrDevice s = {});

MLX_API array
cholesky_inv(const array& a, bool upper = false, StreamOrDevice s = {});

MLX_API std::vector<array> lu(const array& a, StreamOrDevice s = {});

MLX_API std::pair<array, array> lu_factor(
    const array& a,
    StreamOrDevice s = {});

MLX_API array solve(const array& a, const array& b, StreamOrDevice s = {});

MLX_API array solve_triangular(
    const array& a,
    const array& b,
    bool upper = false,
    StreamOrDevice s = {});

/**
 * Compute the cross product of two arrays along the given axis.
 */
MLX_API array
cross(const array& a, const array& b, int axis = -1, StreamOrDevice s = {});

MLX_API std::pair<array, array> eig(const array& a, StreamOrDevice s = {});

MLX_API array eigvals(const array& a, StreamOrDevice s = {});

MLX_API array
eigvalsh(const array& a, std::string UPLO = "L", StreamOrDevice s = {});

MLX_API std::pair<array, array>
eigh(const array& a, std::string UPLO = "L", StreamOrDevice s = {});

MLX_API array det(const array& a, StreamOrDevice s = {});

MLX_API std::pair<array, array> slogdet(const array& a, StreamOrDevice s = {});

} // namespace mlx::core::linalg
