// Copyright © 2026 Apple Inc.

// One-sided Jacobi SVD based on PyTorch's MPS kernel:
// https://github.com/pytorch/pytorch/blob/97f50bf40ea741a9fdbeaf47965e63ed6beaada6/aten/src/ATen/native/mps/kernels/SVD.metal

#include "mlx/backend/metal/kernels/svd.h"
#include "mlx/backend/metal/kernels/utils.h"

using namespace metal;
using namespace mlx::svd;

inline float conj(float x) {
  return x;
}

inline complex64_t conj(complex64_t x) {
  return {x.real, -x.imag};
}

inline float abs2(float x) {
  return x * x;
}

inline float abs2(complex64_t x) {
  return x.real * x.real + x.imag * x.imag;
}

inline float magnitude(float x) {
  return abs(x);
}

inline float magnitude(complex64_t x) {
  return ::hypot(x.real, x.imag);
}

inline float sum_lanes(float x) {
  return simd_sum(x);
}

inline complex64_t sum_lanes(complex64_t x) {
  return {simd_sum(x.real), simd_sum(x.imag)};
}

inline complex64_t scale_input(complex64_t x, int exponent) {
  return {scale_input(x.real, exponent), scale_input(x.imag, exponent)};
}

template <typename T, typename Ptr>
inline int load_matrix(
    device const T* in,
    Ptr a,
    Params params,
    threadgroup float* partial,
    uint tid,
    uint lane,
    uint group,
    uint groups) {
  const size_t count = size_t(params.m) * params.n;
  const uint threads = groups * simd_width;
  int exponent = matrix_exponent(
      reinterpret_cast<device const float*>(in),
      count * sizeof(T) / sizeof(float),
      partial,
      tid,
      lane,
      group,
      groups);
  if (exponent == INT_MAX) {
    return exponent;
  }
  // Store columns contiguously. Factor the transpose for wide inputs.
  for (size_t i = tid; i < count; i += threads) {
    size_t j = params.wide ? i : (i % params.n) * params.m + i / params.n;
    a[j] = scale_input(in[i], exponent);
  }
  return exponent;
}

// Round-robin pairing visits every column pair once per sweep.
inline uint2 column_pair(uint even, uint k, uint round) {
  uint p = k == 0 ? 0 : (k - 1 + round) % (even - 1) + 1;
  uint q = (even - 2 - k + round) % (even - 1) + 1;
  return {p, q};
}

template <typename Ptr, typename T>
inline void
rotate_columns(Ptr a, uint rows, uint2 pair, float c, T s, uint lane) {
  auto p = a + size_t(pair.x) * rows;
  auto q = a + size_t(pair.y) * rows;
  // Write c - 1 as -|s|^2 / (1 + c) to preserve small rotations.
  T h = s * T(1 / (1 + c));
  for (uint i = lane; i < rows; i += simd_width) {
    T x = p[i], y = q[i];
    p[i] = x - conj(s) * (y + h * x);
    q[i] = y + s * (x - conj(h) * y);
  }
}

// Accumulate long columns in blocks. Compensate the sum of the blocks.
template <typename T>
struct Accumulator {
  T sum = T(0);
  T error = T(0);

  void add(T value) thread {
    T y = value - error;
    T next = sum + y;
    error = (next - sum) - y;
    sum = next;
  }
};

// Limit the uncompensated dot product to four terms per lane.
constexpr constant uint block_rows = 4 * simd_width;

template <typename Ptr, typename T>
inline void column_products(
    Ptr p,
    Ptr q,
    uint m,
    uint lane,
    float sx,
    float sy,
    thread float& xx_sum,
    thread float& yy_sum,
    thread T& xy_sum) {
  Accumulator<float> xx, yy;
  Accumulator<T> xy;
  for (uint start = 0; start < m; start += block_rows) {
    float pp = 0, qq = 0;
    T pq = T(0);
    for (uint i = start + lane; i < min(m, start + block_rows);
         i += simd_width) {
      T x = p[i] * T(sx), y = q[i] * T(sy);
      pp += abs2(x);
      qq += abs2(y);
      pq += conj(x) * y;
    }
    xx.add(pp);
    yy.add(qq);
    xy.add(pq);
  }
  xx_sum = simd_sum(xx.sum);
  yy_sum = simd_sum(yy.sum);
  xy_sum = sum_lanes(xy.sum);
}

template <typename Ptr, typename T>
inline bool jacobi_pair(
    Ptr a,
    uint m,
    uint2 pair,
    uint lane,
    thread float& c,
    thread T& s) {
  auto p = a + size_t(pair.x) * m;
  auto q = a + size_t(pair.y) * m;
  float pp, qq;
  T pq;
  column_products(p, q, m, lane, 1, 1, pp, qq, pq);
  float sx = pp < small_norm * small_norm ? lift : 1;
  float sy = qq < small_norm * small_norm ? lift : 1;
  if (sx != 1 || sy != 1) {
    // Leave room for the scale ratio in the diagonal difference.
    if (pp > 0x1p72f) {
      sx = 0x1p-32f;
    }
    if (qq > 0x1p72f) {
      sy = 0x1p-32f;
    }
    column_products(p, q, m, lane, sx, sy, pp, qq, pq);
  }
  float off = magnitude(pq);
  float xnorm = precise::sqrt(pp), ynorm = precise::sqrt(qq);
  if (xnorm < min_norm * sx || ynorm < min_norm * sy ||
      off <= 4 * eps * xnorm * ynorm) {
    return false;
  }
  // Express the diagonal difference in the same scale as the dot product.
  float delta = (qq * (sx / sy) - pp * (sy / sx)) * 0.5f;
  if (off < abs(delta) * (FLT_MIN / eps)) {
    // A tiny sine can flush to zero before it multiplies the larger column.
    T scaled = pq * T((0.5f * lift) / delta);
    for (uint i = lane; i < m; i += simd_width) {
      if (delta > 0) {
        p[i] = p[i] - conj(scaled) * (q[i] * T(1 / lift));
      } else {
        q[i] = q[i] + scaled * (p[i] * T(1 / lift));
      }
    }
    c = 1;
    s = scaled * T(1 / lift);
    return true;
  }
  float t = copysign(off, delta) / (abs(delta) + ::hypot(delta, off));
  c = precise::rsqrt(1 + t * t);
  s = pq * T(c * t / off);
  rotate_columns(a, m, pair, c, s, lane);
  return true;
}

template <typename T, typename Ptr>
inline float column_norm_scaled(Ptr a, uint m, uint lane, float scale) {
  Accumulator<float> acc;
  for (uint start = 0; start < m; start += block_rows) {
    float part = 0;
    for (uint i = start + lane; i < min(m, start + block_rows);
         i += simd_width) {
      part += abs2(a[i] * T(scale));
    }
    acc.add(part);
  }
  return precise::sqrt(simd_sum(acc.sum)) / scale;
}

template <typename T, bool ComputeUV, typename Ptr>
inline float column_norm(Ptr a, uint m, uint lane) {
  float norm = column_norm_scaled<T>(a, m, lane, 1);
  // Small entries can underflow even if the largest square is nonzero.
  if (norm < small_norm) {
    norm = column_norm_scaled<T>(a, m, lane, lift);
  }
  if (norm < min_norm) {
    return 0;
  }
  if constexpr (ComputeUV) {
    for (uint i = lane; i < m; i += simd_width) {
      a[i] = a[i] * T(1 / norm);
    }
  }
  return norm;
}

// Sort by descending norm, breaking ties by the original column index.
template <
    typename T,
    bool ComputeUV,
    typename Matrix,
    typename Norms,
    typename Order>
inline void sort_columns(
    Matrix a,
    Norms sigma,
    Order order,
    device float* values,
    Params params,
    int exponent,
    uint lane,
    uint group,
    uint groups) {
  const uint m = params.m, n = params.n;
  for (uint j = group; j < n; j += groups) {
    float norm = column_norm<T, ComputeUV>(a + size_t(j) * m, m, lane);
    if (lane == 0) {
      sigma[j] = norm;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  for (uint j = group; j < n; j += groups) {
    uint pos = 0;
    for (uint i = lane; i < n; i += simd_width) {
      pos += sigma[i] > sigma[j] || (sigma[i] == sigma[j] && i < j);
    }
    pos = simd_sum(pos);
    if (lane == 0) {
      values[pos] = restore_scale(sigma[j], exponent);
      if constexpr (ComputeUV) {
        order[pos] = j;
      }
    }
  }
}

template <typename Norms, typename Order>
inline uint count_vectors(Norms sigma, Order order, uint n) {
  uint rank = 0;
  while (rank < n && sigma[order[rank]] > 0) {
    ++rank;
  }
  return rank;
}

template <typename T, bool ComputeUV>
inline void failed_svd(
    device float* values,
    device T* left,
    device T* right,
    Params params,
    uint tid,
    uint threads) {
  const size_t m = params.m, n = params.n;
  for (size_t i = tid; i < n; i += threads) {
    values[i] = NAN;
  }
  if constexpr (ComputeUV) {
    for (size_t i = tid; i < m * m; i += threads) {
      left[i] = T(NAN);
    }
    for (size_t i = tid; i < n * n; i += threads) {
      right[i] = T(NAN);
    }
  }
}

// Complete the left basis for rectangular and rank-deficient matrices.
// One SIMD group orthogonalizes coordinate vectors in two passes.
template <typename T>
inline void complete_basis(
    threadgroup T* a,
    threadgroup const uint* order,
    uint m,
    uint rank,
    uint lane) {
  for (uint k = 0; rank < m && k < m; ++k) {
    auto col = a + order[rank] * m;
    for (uint i = lane; i < m; i += simd_width) {
      col[i] = T(i == k);
    }
    for (uint pass = 0; pass < 2; ++pass) {
      for (uint j = 0; j < rank; ++j) {
        auto basis = a + order[j] * m;
        T dot = T(0);
        for (uint i = lane; i < m; i += simd_width) {
          dot += conj(basis[i]) * col[i];
        }
        dot = sum_lanes(dot);
        for (uint i = lane; i < m; i += simd_width) {
          col[i] = col[i] - dot * basis[i];
        }
      }
    }
    float norm = 0;
    for (uint i = lane; i < m; i += simd_width) {
      norm += abs2(col[i]);
    }
    norm = simd_sum(norm);
    if (norm > 8 * eps) {
      for (uint i = lane; i < m; i += simd_width) {
        col[i] = col[i] * T(precise::rsqrt(norm));
      }
      ++rank;
    }
  }
}

template <typename T, bool ComputeUV, typename Matrix>
inline bool jacobi_sweeps(
    Matrix a,
    device T* right,
    Params params,
    bool stage_v,
    threadgroup float* partial,
    uint lane,
    uint group,
    uint groups) {
  const uint m = params.m, n = params.n;
  constexpr bool device_work = is_same_v<Matrix, device T*>;
  uint even = n + (n & 1);
  for (uint sweep = 0; sweep < max_sweeps; ++sweep) {
    bool changed = false;
    for (uint round = 0; round < even - 1; ++round) {
      for (uint k = group; k < even / 2; k += groups) {
        uint2 pair = column_pair(even, k, round);
        float c;
        T s;
        if (any(pair >= n) || !jacobi_pair(a, m, pair, lane, c, s)) {
          continue;
        }
        changed = true;
        if constexpr (ComputeUV) {
          if (stage_v) {
            rotate_columns(a + m * m, n, pair, c, s, lane);
          } else {
            rotate_columns(right, n, pair, c, s, lane);
          }
        }
      }
      if (!device_work && (!ComputeUV || stage_v)) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      } else {
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
      }
    }
    if (lane == 0) {
      partial[group] = changed;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!simd_any(lane < groups && partial[lane] != 0)) {
      return true;
    }
  }

  return false;
}

template <typename T, bool ComputeUV>
[[kernel]] void svd_jacobi(
    device const T* in [[buffer(0)]],
    constant Params& params [[buffer(1)]],
    constant bool& stage_v [[buffer(2)]],
    device float* values [[buffer(3)]],
    device T* left [[buffer(4)]],
    device T* right [[buffer(5)]],
    threadgroup T* a [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  const uint m = params.m, n = params.n;
  const uint threads = groups * simd_width;
  const size_t batch = size_t(gid.z) * grid.y + gid.y;
  in += batch * m * n;
  values += batch * n;
  threadgroup float partial[simd_width];
  threadgroup float sigma[max_columns];
  threadgroup uint order[max_columns];
  int exponent = load_matrix(in, a, params, partial, tid, lane, group, groups);
  if constexpr (ComputeUV) {
    left += batch * m * m;
    right += batch * n * n;
    for (uint i = tid; i < n * n; i += threads) {
      T x = T(i / n == i % n);
      if (stage_v) {
        a[m * m + i] = x;
      } else {
        right[i] = x;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

  if (exponent == INT_MAX ||
      !jacobi_sweeps<T, ComputeUV>(
          a, right, params, stage_v, partial, lane, group, groups)) {
    failed_svd<T, ComputeUV>(values, left, right, params, tid, threads);
    return;
  }

  sort_columns<T, ComputeUV>(
      a, sigma, order, values, params, exponent, lane, group, groups);
  if constexpr (ComputeUV) {
    for (uint j = n + tid; j < m; j += threads) {
      order[j] = j;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (group == 0) {
      complete_basis(a, order, m, count_vectors(sigma, order, n), lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < m * m; i += threads) {
      uint row = i / m, col = i % m;
      left[i] = params.wide ? a[order[row] * m + col] : a[order[col] * m + row];
    }
    // Reuse the left workspace to permute the right vectors in place.
    if (!stage_v) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < n * n; i += threads) {
        a[i] = right[i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
    auto v = stage_v ? a + m * m : a;
    for (uint i = tid; i < n * n; i += threads) {
      uint row = i / n, col = i % n;
      uint idx = params.wide ? order[col] * n + row : order[row] * n + col;
      right[i] = conj(v[idx]);
    }
  }
}

// Larger matrices use device memory and one dispatch per Jacobi round.
template <typename T, bool ComputeUV>
[[kernel]] void svd_init(
    constant Params& params [[buffer(0)]],
    device State* state [[buffer(1)]],
    device T* a [[buffer(2)]],
    device T* v [[buffer(3)]],
    device const T* in [[buffer(4)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  const size_t batch = gid.y;
  const size_t offset = batch * params.m * params.n;
  threadgroup float partial[simd_width];
  int exponent = load_matrix(
      in + offset, a + offset, params, partial, tid, lane, group, groups);
  if (tid == 0) {
    state[batch].exponent = exponent;
    atomic_store_explicit(&state[batch].last_sweep, 0u, memory_order_relaxed);
  }
  if constexpr (ComputeUV) {
    const size_t n = params.n;
    v += batch * n * n;
    for (size_t i = tid; i < n * n; i += groups * simd_width) {
      v[i] = T(i / n == i % n);
    }
  }
}

template <typename T, bool ComputeUV>
[[kernel]] void svd_rotate(
    constant Params& params [[buffer(0)]],
    device State* state [[buffer(1)]],
    device T* a [[buffer(2)]],
    device T* v [[buffer(3)]],
    constant uint& sweep [[buffer(4)]],
    constant uint& round [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const size_t batch = gid.y;
  const uint m = params.m, n = params.n;
  device auto& status = state[batch];
  // Only matrices that rotated a pair in the previous sweep remain active.
  uint last = lane == 0
      ? atomic_load_explicit(&status.last_sweep, memory_order_relaxed)
      : 0;
  last = simd_broadcast_first(last);
  if (status.exponent == INT_MAX || last < sweep) {
    return;
  }
  uint2 pair = column_pair(n + (n & 1), gid.x, round);
  float c;
  T s;
  if (any(pair >= n) || !jacobi_pair(a + batch * m * n, m, pair, lane, c, s)) {
    return;
  }
  if (last == sweep && lane == 0) {
    atomic_store_explicit(&status.last_sweep, sweep + 1, memory_order_relaxed);
  }
  if constexpr (ComputeUV) {
    rotate_columns(v + batch * n * n, n, pair, c, s, lane);
  }
}

template <typename T, bool ComputeUV>
[[kernel]] void svd_sort(
    constant Params& params [[buffer(0)]],
    device State* state [[buffer(1)]],
    device T* a [[buffer(2)]],
    device T* v [[buffer(3)]],
    device float* sigma [[buffer(4)]],
    device uint* order [[buffer(5)]],
    device float* values [[buffer(6)]],
    device T* left [[buffer(7)]],
    device T* right [[buffer(8)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  const size_t batch = gid.y;
  const uint m = params.m, n = params.n;
  const uint threads = groups * simd_width;
  device auto& status = state[batch];
  a += batch * m * n;
  values += batch * n;
  sigma += batch * n;
  if constexpr (ComputeUV) {
    order += batch * n;
    left += batch * m * m;
    right += batch * n * n;
    v += batch * n * n;
  }
  // Finish slow matrices locally without scheduling more rounds for the batch.
  threadgroup float partial[simd_width];
  bool valid = status.exponent != INT_MAX;
  if (valid &&
      atomic_load_explicit(&status.last_sweep, memory_order_relaxed) ==
          max_sweeps) {
    valid = jacobi_sweeps<T, ComputeUV>(
        a, v, params, false, partial, lane, group, groups);
  }
  if (!valid) {
    if (tid == 0) {
      status.rank = UINT_MAX;
    }
    failed_svd<T, ComputeUV>(values, left, right, params, tid, threads);
    return;
  }
  sort_columns<T, ComputeUV>(
      a, sigma, order, values, params, status.exponent, lane, group, groups);
  if constexpr (ComputeUV) {
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
      status.rank = count_vectors(sigma, order, n);
    }
    for (size_t i = tid; i < size_t(n) * n; i += threads) {
      size_t row = i / n, col = i % n;
      size_t idx = params.wide ? size_t(order[col]) * n + row
                               : size_t(order[row]) * n + col;
      right[i] = conj(v[idx]);
    }
  }
}

// Start with the identity. Each reflector maps basis column k to the
// corresponding left singular vector up to a phase, and updates the rest.
template <typename T>
[[kernel]] void svd_complete(
    constant Params& params [[buffer(0)]],
    device const State* state [[buffer(1)]],
    device const T* a [[buffer(2)]],
    device const uint* order [[buffer(3)]],
    device T* left [[buffer(4)]],
    constant uint& k [[buffer(5)]],
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const size_t batch = gid.y;
  const uint m = params.m, n = params.n, j = gid.x;
  const uint rank = state[batch].rank;
  if (rank == UINT_MAX || k > rank) {
    return;
  }
  a += batch * m * n;
  order += batch * n;
  left += batch * m * m;
  const size_t stride = params.wide ? 1 : m;
  const size_t ld = params.wide ? m : 1;
  auto col = left + j * ld;
  if (k == rank) {
    // Copy the original vectors to retain their signs and complex phases.
    if (j < rank || rank == 0) {
      for (uint i = lane; i < m; i += simd_width) {
        col[i * stride] = rank == 0 ? T(i == j) : a[size_t(order[j]) * m + i];
      }
    }
    return;
  }

  if (rank == m || j <= k) {
    return;
  }

  auto x = left + k * ld;
  auto y = a + size_t(order[k]) * m;
  T dot = T(0);
  for (uint i = lane; i < m; i += simd_width) {
    dot += conj(k == 0 ? T(i == k) : x[i * stride]) * y[i];
  }
  dot = sum_lanes(dot);
  float mag = magnitude(dot);
  T phase = mag > 0 ? dot * T(1 / mag) : T(1);
  T proj = T(0);
  for (uint i = lane; i < m; i += simd_width) {
    T v = y[i] + phase * (k == 0 ? T(i == k) : x[i * stride]);
    proj += conj(v) * (k == 0 ? T(i == j) : col[i * stride]);
  }
  proj = sum_lanes(proj) * T(1 / (1 + mag));
  for (uint i = lane; i < m; i += simd_width) {
    T v = y[i] + phase * (k == 0 ? T(i == k) : x[i * stride]);
    col[i * stride] = (k == 0 ? T(i == j) : col[i * stride]) - v * proj;
  }
}

// clang-format off
#define instantiate_svd(type, name, uv)                           \
  instantiate_kernel("svd" name, svd_jacobi, type, uv)            \
  instantiate_kernel("svd_init" name, svd_init, type, uv)         \
  instantiate_kernel("svd_rotate" name, svd_rotate, type, uv)     \
  instantiate_kernel("svd_sort" name, svd_sort, type, uv)

instantiate_svd(float, "_float32", true)
instantiate_svd(float, "_vals_float32", false)
instantiate_svd(complex64_t, "_complex64", true)
instantiate_svd(complex64_t, "_vals_complex64", false)
instantiate_kernel("svd_complete_float32", svd_complete, float)
instantiate_kernel("svd_complete_complex64", svd_complete, complex64_t) // clang-format on
