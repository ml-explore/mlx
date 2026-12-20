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

// Compensate the sum of four-term blocks for long columns.
template <typename T, typename Ptr>
inline float4 products(Ptr p, Ptr q, uint m, uint lane, float sx, float sy) {
  constexpr uint block = 4 * simd_width;
  // Store the two squared norms and the real and imaginary parts of pᴴq.
  float4 sum = 0, error = 0;
  for (uint start = 0; start < m; start += block) {
    float4 part = 0;
    for (uint i = start + lane; i < min(m, start + block); i += simd_width) {
      T x = p[i] * T(sx), y = q[i] * T(sy);
      part.xy += float2(abs2(x), abs2(y));
      if constexpr (is_complex_v<T>) {
        part.zw += float2(conj(x) * y);
      } else {
        part.z += x * y;
      }
    }
    float4 term = part - error;
    float4 next = sum + term;
    error = (next - sum) - term;
    sum = next;
  }
  return simd_sum(sum);
}

template <typename T, bool UV, typename Ptr>
inline bool jacobi_pair(
    Ptr a, device T* v, Params params, uint k, uint round, uint lane) {
  const uint m = params.m, n = params.n;
  uint2 pair = column_pair(n + (n & 1), k, round);
  if (any(pair >= n)) {
    return false;
  }
  auto p = a + size_t(pair.x) * m;
  auto q = a + size_t(pair.y) * m;
  float4 gram = products<T>(p, q, m, lane, 1, 1);
  float sx = gram.x < small_norm * small_norm ? lift : 1;
  float sy = gram.y < small_norm * small_norm ? lift : 1;
  if (sx != 1 || sy != 1) {
    // Leave room for the scale ratio in the diagonal difference.
    sx = gram.x > 0x1p72f ? small_norm : sx;
    sy = gram.y > 0x1p72f ? small_norm : sy;
    gram = products<T>(p, q, m, lane, sx, sy);
  }
  T pq = gram.z;
  if constexpr (is_complex_v<T>) {
    pq = gram.zw;
  }
  float off = magnitude(pq);
  float xnorm = precise::sqrt(gram.x), ynorm = precise::sqrt(gram.y);
  if (xnorm < min_norm * sx || ynorm < min_norm * sy ||
      off <= 4 * eps * xnorm * ynorm) {
    return false;
  }
  float delta = (gram.y * (sx / sy) - gram.x * (sy / sx)) * 0.5f;
  float c = 1;
  T s;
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
    s = scaled * T(1 / lift);
  } else {
    float t = copysign(off, delta) / (abs(delta) + ::hypot(delta, off));
    c = precise::rsqrt(1 + t * t);
    s = pq * T(c * t / off);
    rotate_columns(a, m, pair, c, s, lane);
  }
  if constexpr (UV) {
    rotate_columns(v, n, pair, c, s, lane);
  }
  return true;
}

// Start with the identity. Each reflector maps basis column k to the
// corresponding left singular vector up to a phase, and updates the rest.
template <typename T, typename Matrix, typename Columns>
inline void complete_column(
    Matrix a, Columns cols, device T* left, Params params,
    uint rank, uint k, uint j, uint lane) {
  const uint m = params.m;
  const size_t stride = params.wide ? 1 : m;
  const size_t ld = params.wide ? m : 1;
  auto col = left + j * ld;
  if (k == rank) {
    // Copy the original vectors to retain their signs and complex phases.
    if (j < rank || rank == 0) {
      for (uint i = lane; i < m; i += simd_width) {
        col[i * stride] = rank == 0 ? T(i == j) : a[size_t(cols[j].index) * m + i];
      }
    }
    return;
  }

  if (rank == m || j <= k) {
    return;
  }

  auto x = left + k * ld;
  auto y = a + size_t(cols[k].index) * m;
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

// One group runs all sweeps on small matrices. Larger ones use a dispatch
// per round so each pair can rotate in its own threadgroup.
template <typename T, bool UV>
kernel void svd_rotate(
    constant Params& params, device State* state,
    device T* a, device T* left, constant uint& sweep, constant uint& round,
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  size_t b = gid.y, n = params.n;
  device auto& status = state[b];
  uint last = lane == 0
      ? atomic_load_explicit(&status.last_sweep, memory_order_relaxed)
      : 0;
  if (status.exponent == INT_MAX || simd_broadcast_first(last) < sweep) {
    return;
  }
  if constexpr (UV) {
    left += b * params.m * params.m;
  }
  a += b * params.m * n;
  if (jacobi_pair<T, UV>(a, left, params, gid.x, round, lane) &&
      lane == 0 && last == sweep) {
    atomic_store_explicit(&status.last_sweep, sweep + 1, memory_order_relaxed);
  }
}

template <typename T>
kernel void svd_complete(
    constant Params& params, device State* state, device T* a,
    device T* left, device Column* cols, constant uint& k,
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  size_t b = gid.y, m = params.m, n = params.n;
  uint rank = state[b].rank;
  if (rank != UINT_MAX && k <= rank) {
    complete_column(a + b * m * n, cols + b * n, left + b * m * m,
                    params, rank, k, gid.x, lane);
  }
}

template <bool Local, typename T>
inline auto workspace(threadgroup T* shared, device T* global, size_t offset) {
  if constexpr (Local) {
    return shared;
  } else {
    return global + offset;
  }
}

template <typename T, bool UV, bool Local>
kernel void svd_jacobi(
    constant Params& params, device State* state,
    device T* work, device T* left, device Column* columns,
    device const T* in, device float* values, device T* right,
    constant bool& finish, threadgroup T* shared [[threadgroup(0)]],
    uint3 gid [[threadgroup_position_in_grid]],
    uint3 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  const size_t b = size_t(gid.z) * grid.y + gid.y;
  const uint m = params.m, n = params.n, threads = groups * simd_width;
  constexpr auto fence = Local && !UV ? mem_flags::mem_threadgroup
      : mem_flags::mem_threadgroup | mem_flags::mem_device;
  threadgroup float partial[simd_width];
  threadgroup Column local_cols[max_columns];
  auto a = workspace<Local>(shared, work, b * m * n);
  auto cols = workspace<Local>(local_cols, columns, b * n);
  if constexpr (UV) {
    left += b * m * m;
    right += b * n * n;
  }
  // Use the left output for V until the columns have been sorted.
  auto v = left;
  values += b * n;

  int exponent;
  bool converged = false;
  if (Local || !finish) {
    size_t count = size_t(m) * n;
    in += b * count;
    auto real = reinterpret_cast<device const float*>(in);
    exponent = matrix_exponent(
        real, count * sizeof(T) / sizeof(float), partial, tid, threads);
    if (exponent != INT_MAX) {
      // Store columns contiguously. Factor the transpose for wide inputs.
      for (size_t i = tid; i < count; i += threads) {
        size_t j = params.wide ? i : (i % n) * m + i / n;
        a[j] = scale_input(in[i], exponent);
      }
      if constexpr (UV) {
        for (size_t i = tid; i < size_t(n) * n; i += threads) {
          v[i] = T(i / n == i % n);
        }
      }
    }
    if constexpr (!Local) {
      if (tid == 0) {
        state[b].exponent = exponent;
        atomic_store_explicit(&state[b].last_sweep, 0u, memory_order_relaxed);
      }
      return;
    }
    threadgroup_barrier(fence);
  } else {
    exponent = state[b].exponent;
    converged = atomic_load_explicit(
        &state[b].last_sweep, memory_order_relaxed) < max_sweeps;
  }

  // Give slow matrices additional local sweeps after the parallel rounds.
  if (exponent != INT_MAX && !converged) {
    uint even = n + (n & 1);
    for (uint sweep = 0; sweep < max_sweeps; ++sweep) {
      bool changed = false;
      for (uint round = 0; round < even - 1; ++round) {
        for (uint k = group; k < even / 2; k += groups) {
          changed |= jacobi_pair<T, UV>(a, v, params, k, round, lane);
        }
        threadgroup_barrier(fence);
      }
      if (lane == 0) {
        partial[group] = changed;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (!simd_any(lane < groups && partial[lane] != 0)) {
        converged = true;
        break;
      }
    }
  }

  if (exponent == INT_MAX || !converged) {
    for (uint i = tid; i < n; i += threads) {
      values[i] = NAN;
    }
    if constexpr (UV) {
      if (!Local && tid == 0) {
        state[b].rank = UINT_MAX;
      }
      for (size_t i = tid; i < size_t(m) * m; i += threads) {
        left[i] = T(NAN);
        if (i < size_t(n) * n) {
          right[i] = T(NAN);
        }
      }
    }
    return;
  }

  for (uint j = group; j < n; j += groups) {
    auto p = a + size_t(j) * m;
    float norm = precise::sqrt(products<T>(p, p, m, lane, 1, 1).x);
    if (norm < small_norm) {
      norm = precise::sqrt(products<T>(p, p, m, lane, lift, lift).x) / lift;
    }
    if (lane == 0) {
      cols[j].sigma = norm < min_norm ? 0 : norm;
    }
    if (UV && norm >= min_norm) {
      for (uint i = lane; i < m; i += simd_width) {
        p[i] = p[i] * T(1 / norm);
      }
    }
  }
  threadgroup_barrier(fence);

  for (uint j = group; j < n; j += groups) {
    uint pos = position(cols, n, j, lane);
    if (lane == 0) {
      values[pos] = restore_scale(cols[j].sigma, exponent);
      cols[pos].index = j;
    }
    if constexpr (UV) {
      for (uint i = lane; i < n; i += simd_width) {
        size_t idx = params.wide ? size_t(i) * n + pos : size_t(pos) * n + i;
        right[idx] = conj(v[size_t(j) * n + i]);
      }
    }
  }
  if constexpr (UV) {
    threadgroup_barrier(fence);
    uint rank = 0;
    for (uint j = lane; j < n; j += simd_width) {
      rank += cols[j].sigma > 0;
    }
    rank = simd_sum(rank);
    if constexpr (Local) {
      for (uint k = rank == m ? rank : 0; k <= rank; ++k) {
        for (uint j = group; j < m; j += groups) {
          complete_column(a, cols, left, params, rank, k, j, lane);
        }
        if (k < rank) {
          threadgroup_barrier(mem_flags::mem_device);
        }
      }
    } else if (tid == 0) {
      state[b].rank = rank;
    }
  }
}

#define instantiate_svd(type, name, uv)                           \
  instantiate_kernel("svd" name, svd_jacobi, type, uv, true)      \
  instantiate_kernel("svd_global" name, svd_jacobi, type, uv, false) \
  instantiate_kernel("svd_rotate" name, svd_rotate, type, uv)

instantiate_svd(float, "_float32", true)
instantiate_svd(float, "_vals_float32", false)
instantiate_svd(complex64_t, "_complex64", true)
instantiate_svd(complex64_t, "_vals_complex64", false)
instantiate_kernel("svd_complete_float32", svd_complete, float)
instantiate_kernel("svd_complete_complex64", svd_complete, complex64_t)
