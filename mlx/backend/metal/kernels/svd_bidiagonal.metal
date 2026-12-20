// Copyright © 2026 Apple Inc.

// Bidiagonal reduction and divide-and-conquer SVD for large matrices.

#include "mlx/backend/metal/kernels/svd.h"

using namespace metal;
using namespace mlx::svd;

kernel void svd_exponent(
    device const float* in,
    device int* exponent,
    constant uint& size,
    uint batch [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]],
    uint groups [[simdgroups_per_threadgroup]]) {
  threadgroup float partial[simd_width];
  int e = matrix_exponent(
      in + batch * size, size, partial, tid, lane, group, groups);
  if (tid == 0) {
    exponent[batch] = e;
  }
}

kernel void svd_prepare(
    device const float* in,
    device const int* exponent,
    device float* a,
    device float* basis,
    constant uint4& dims,
    uint3 pos [[thread_position_in_grid]],
    uint3 grid [[threads_per_grid]]) {
  uint m = dims.x, n = dims.y;
  in += pos.z * dims.z * dims.w;
  exponent += pos.z;
  a += pos.z * reduction_size(m, n);
  bool wide = dims.z < dims.w;
  uint2 src = wide ? pos.yx : pos.xy;
  float x = 0;
  if (src.x < dims.w && src.y < dims.z && *exponent != INT_MAX) {
    x = scale_input(in[src.y * dims.w + src.x], *exponent) * band_scale;
  }
  // Offset adjacent columns by one cache line to spread strided row loads.
  uint pitch = m + simd_width;
  a[pos.x * pitch + pos.y] = x;
  basis[(pos.z * n + pos.x) * m + pos.y] = 0;
  if (pos.y < n) {
    basis[grid.z * m * n + (pos.z * n + pos.x) * n + pos.y] = 0;
  }
  if (pos.x == 0) {
    a[n * pitch + pos.y] = x;
    a[n * pitch + m + n + pos.y] = 0;
  }
}

// Form H = I - vvᵀ. Each group handles one column or four adjacent rows
// and saves the leading entries for the next step.
template <typename T, bool Reload>
kernel void svd_transform(
    device T* a,
    device float* basis,
    device float* bands,
    constant uint* args,
    uint tid [[thread_index_in_threadgroup]],
    uint2 group_size [[threads_per_threadgroup]],
    uint2 pos [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]]) {
  uint threads = group_size.x;
  constexpr uint width = sizeof(T) / sizeof(float);
  constexpr bool row = width > 1;
  constexpr uint entries = row ? row_entries : column_entries;
  uint m = args[0], n = args[1], t = args[2], k = (t + 1) / 2;
  uint gid = pos.x;
  a += pos.y * reduction_size(m, n) / width;
  bands += pos.y * 2 * n;
  auto left_basis = basis + pos.y * m * n;
  auto right_basis = basis + grid.y * m * n + pos.y * n * n;
  uint len = row ? n : m;
  uint pitch = m + simd_width;
  uint stride = row ? pitch / width : 1;
  // The last column still needs a reflector when the matrix is tall.
  uint col = row ? k / width + gid : min(k + 1 + gid, n - 1);
  // Alternate two contiguous pivot vectors after the matrix.
  auto pivots = reinterpret_cast<device float*>(a) + n * pitch;
  auto pivot = pivots + (row ? m : 0);
  auto next = reinterpret_cast<device T*>(pivots + (row ? 0 : m));
  // Defer each right update until the next column step to avoid a strided
  // write.
  auto update = pivots + m + n;
  float right = row ? 0 : right_basis[k * n + col];
  a += row ? col : col * pitch;
  auto load = [&](uint r) {
    T value = a[r * stride];
    if constexpr (!row) {
      value = fma(-update[r], right, value);
    }
    return value;
  };
  // Long reflectors need a second read after the reduction.
  uint count = Reload ? (len - k + threads - 1) / threads : entries;
  T x[entries], dot, first;
  float b[entries], sum;
  threadgroup float norms[simd_width];
  // Reserve the last slot for the leading entry, which depends on beta.
  threadgroup T dots[simd_width + 1];
  uint lane = tid % simd_width;
  float factor = 1;
  for (;;) {
    sum = 0;
    dot = 0;
    for (uint i = 0; i < count; i++) {
      uint r = k + tid + i * threads;
      if (r < len) {
        T value = load(r);
        float p = pivot[r] * factor;
        if constexpr (!Reload) {
          x[i] = value;
          b[i] = p;
        }
        sum += p * p;
        if (i == 0) {
          first = value;
        }
        if (r != k) {
          dot += value * p;
        }
      }
    }
    sum = simd_sum(sum);
    dot = simd_sum(dot);
    if (lane == 0) {
      norms[tid / simd_width] = sum;
      dots[tid / simd_width] = dot;
    }
    if (tid == 0) {
      dots[simd_width] = first;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < threads / simd_width ? norms[lane] : 0.f);
    dot = simd_sum(lane < threads / simd_width ? dots[lane] : T(0));
    if (sum >= small_norm * small_norm || factor != 1) {
      break;
    }
    // Recompute both products before normalizing a small reflector.
    factor = 0x1p80f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float alpha = pivot[k] * factor;
  float beta = -copysign(precise::sqrt(sum), alpha);
  if (abs(beta) < min_norm * band_scale * factor) {
    beta = 0;
  }
  float norm = beta == 0 ? 0 : precise::rsqrt(beta * (beta - alpha));
  dot = fma(dots[simd_width], alpha - beta, dot) * norm;
  auto v = (row ? right_basis : left_basis) + k * len;
  for (uint i = 0; i < count; i++) {
    uint r = k + tid + i * threads;
    if (r < len) {
      float p = Reload ? pivot[r] * factor : b[i];
      float y = (r == k ? alpha - beta : p) * norm;
      T value = fma(-dot, y, Reload ? load(r) : x[i]);
      if constexpr (!row) {
        a[r] = value;
      }
      if (i == 0) {
        first = value;
      }
      if (gid == 0) {
        v[r] = y;
      }
    }
  }
  if (tid == 0) {
    next[col] = first;
    if constexpr (row) {
      reinterpret_cast<device T*>(update)[col] = dot;
    }
    if (gid == 0) {
      bands[t] = beta / factor;
    }
  }
}
instantiate_kernel("svd_columns", svd_transform, float, false);
instantiate_kernel("svd_rows", svd_transform, float4, false);
instantiate_kernel("svd_columns_long", svd_transform, float, true);
instantiate_kernel("svd_rows_long", svd_transform, float4, true);

// Split the bidiagonal at row k. In the child singular bases the matrix is
// diag(d) + eₖ zᵀ, with d[k] = 0. Its Gram matrix is diag(d²) + zzᵀ.
inline float square_diff(float a, float b) {
  return (a - b) * (a + b);
}

kernel void svd_poles(
    device const float* b,
    device const float* v,
    device Pole* f,
    constant uint2& args,
    uint2 pos [[thread_position_in_grid]]) {
  uint n = args.x, h = args.y;
  uint j = pos.x;
  b += pos.y * 2 * n;
  v += pos.y * n * n;
  f += pos.y * n;
  uint k = j / h * h + h / 2 - 1;
  if (k + 1 >= n) {
    return;
  }
  // Only the last leaf is square. Other leaves have one zero singular value.
  float last = b[2 * n - 2];
  float d = h == 2 ? (j == n - 1 ? abs(last) : 0.f) : f[j].sigma;
  float edge = h == 2 ? (j == n - 1 ? copysign(1.f, last) : 1.f)
                      : v[j * n + k + (j > k)];
  float z = b[2 * k + (j > k)] * edge;
  // Deflate weak couplings relative to the split row. Keep isolated poles.
  float scale = max(abs(b[2 * k]), abs(b[2 * k + 1]));
  constexpr float max_tol = eps * eps * band_scale * (1 << input_shift);
  float tol = clamp(eps * max(scale, d), min_norm * band_scale, max_tol);
  z = abs(z) < tol ? 0.f : z;
  // Keep the distances to nearby poles representable in a small block.
  float factor = ldexp(1.f, -ilogb(clamp(scale, 1.f / lift, 1.f)));
  f[j].d = z != 0 && d < tol ? 0.f : d * factor;
  f[j].z = z * factor;
  f[j].scale = factor;
}

// Each SIMD group finds one root of 1 + Σ zᵢ² / (dᵢ² - λ) = 0.
// Keep the signed distance to the nearer pole to resolve clustered roots.
kernel void svd_roots(
    device Pole* f,
    constant uint2& args,
    uint2 pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint gid = pos.x;
  uint j = gid % args.y, h = min(args.y, args.x - (gid - j));
  if (h <= args.y / 2) {
    return;
  }
  f += pos.y * args.x + gid - j;
  float d = f[j].d;
  float next = INFINITY, weight = 0, total = 0;
  uint first = j;
  for (uint i = lane; i < h; i += simd_width) {
    float a = f[i].d, z = f[i].z;
    if (a == d) {
      weight += z * z;
      first = min(first, i);
    } else if (a > d && z != 0) {
      next = min(next, a);
    }
    total += z * z;
  }
  next = simd_min(next);
  total = simd_sum(total);
  weight = simd_sum(weight);
  first = d == 0 ? args.y / 2 - 1 : simd_min(first);
  if (lane == 0) {
    f[j].first = first;
    f[j].weight = weight;
  }
  if (j != first || weight == 0) {
    if (lane == 0) {
      f[j].base = d;
      f[j].delta = 0;
      f[j].sigma = d / f[j].scale;
    }
    return;
  }
  float base = d, sign = 1, hi = total;
  if (isfinite(next)) {
    hi = square_diff(next, d) * 0.5f;
    float sum = 0;
    for (uint i = lane; i < h; i += simd_width) {
      float z = f[i].z;
      if (z != 0) {
        sum += z * z / (square_diff(f[i].d, d) - hi);
      }
    }
    if (1 + simd_sum(sum) < 0) {
      base = next;
      sign = -1;
    }
  }
  if (base != d) {
    weight = 0;
    for (uint i = lane; i < h; i += simd_width) {
      if (f[i].d == base) {
        weight += f[i].z * f[i].z;
      }
    }
    weight = simd_sum(weight);
  }
  // Positive FP32 bit patterns are ordered. Bisect all 31 magnitude bits.
  uint left = 0, right = as_type<uint>(hi);
  for (uint t = 0; t < 31; t++) {
    uint mid = (left + right) / 2;
    float x = as_type<float>(mid);
    float sum = 0;
    for (uint i = lane; i < h; i += simd_width) {
      float z = f[i].z;
      if (z != 0 && f[i].d != base) {
        sum += z * z / (square_diff(f[i].d, base) - sign * x);
      }
    }
    bool low = sign * x * (1 + simd_sum(sum)) < weight;
    if (low) {
      left = mid;
    } else {
      right = mid;
    }
  }
  if (lane == 0) {
    float delta = sign * as_type<float>(right);
    f[j].base = base;
    f[j].delta = delta;
    f[j].sigma = precise::sqrt(max(0.f, base * base + delta)) / f[j].scale;
  }
}

// Recover the coupling from the roots (Gu and Eisenstat). The product
// formula keeps the singular vectors orthogonal for close poles.
kernel void svd_weights(
    device Pole* f,
    constant uint2& args,
    uint2 pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint gid = pos.x;
  uint j = gid % args.y, h = min(args.y, args.x - (gid - j));
  if (h <= args.y / 2) {
    return;
  }
  f += pos.y * args.x + gid - j;
  float d = f[j].d;
  if (f[j].weight == 0) {
    if (lane == 0) {
      f[j].adjusted = 0;
    }
    return;
  }
  // Track the binary exponent separately to avoid underflow in the product.
  float product = 1, correction = 0;
  int exponent = 0;
  for (uint i = lane; i < h; i += simd_width) {
    if (f[i].first != i || f[i].weight == 0) {
      continue;
    }
    float denom = f[i].d == d ? 1 : square_diff(f[i].d, d);
    // Accumulate the product minus one when factors are close to one.
    float shift = (square_diff(f[i].base, f[i].d) + f[i].delta) / denom;
    if (f[i].d != d && abs(shift) < 0.001f) {
      correction = fma(1 + correction, shift, correction);
      continue;
    }
    float r = (square_diff(f[i].base, d) + f[i].delta) / denom;
    int e;
    product = frexp(product * abs(r), e);
    exponent += e;
  }
  float weight =
      ldexp(simd_product(product * (1 + correction)), simd_sum(exponent));
  float ratio = precise::sqrt(weight / f[j].weight);
  if (lane == 0) {
    f[j].adjusted = f[j].z * ratio;
  }
}

kernel void svd_merge(
    device const Pole* f,
    device float* coeff,
    device const float* b,
    constant uint2& args,
    uint2 pos [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint gid = pos.x;
  uint n = args.x, j = gid % args.y, h = min(args.y, n - (gid - j)),
       k = args.y / 2 - 1;
  if (h <= args.y / 2) {
    return;
  }
  f += pos.y * n + gid - j;
  b += pos.y * 2 * n;
  auto u = coeff + (pos.y * n + gid) * n + (gid - j);
  auto v = u + grid.y * n * n;
  uint owner = f[j].first;
  float w = f[j].weight;
  float norm = copysign(precise::sqrt(w), f[owner].z);
  bool live = owner == j && w > 0;
  // Avoid subtracting nearly equal terms on the reflector diagonal.
  float diagonal = 1;
  if (owner != j && w > 0 && f[j].z != 0) {
    float rest = 0;
    for (uint i = lane; i < h; i += simd_width) {
      if (i != j && f[i].d == f[j].d) {
        rest += f[i].z * f[i].z;
      }
    }
    diagonal = (simd_sum(rest) + norm * f[owner].z) /
        (norm * (norm + f[owner].z));
  }
  float2 scale = 0;
  for (uint i = lane; i < h; i += simd_width) {
    float2 a;
    if (live || j == k) {
      // v ∝ (D² - λI)⁻¹z and u ∝ Dv - eₖ before normalization.
      float den = square_diff(f[i].d, f[j].base) - f[j].delta;
      float t = f[i].adjusted == 0 ? 0 : f[i].adjusted / den;
      a.x = i == k ? -1 : f[i].d * t;
      a.y = live ? t : float(i == j);
    } else {
      // Isolate one active direction per repeated pole with a reflector.
      float y = i == j ? diagonal : 0;
      if (i != j && w > 0 && f[i].d == f[j].d) {
        y = -(f[i].z + (i == owner ? norm : 0)) * f[j].z /
            (norm * (norm + f[owner].z));
      }
      a = float2(f[j].d == 0 ? float(i == j) : y, y);
    }
    u[i] = a.x;
    v[i] = a.y;
    scale = max(scale, abs(a));
  }
  // The unnormalized vectors can overflow when squared near a pole.
  float2 rescale = 1.f / simd_max(scale);
  scale = 0;
  for (uint i = lane; i < h; i += simd_width) {
    float2 y = float2(u[i], v[i]) * rescale;
    scale += y * y;
  }
  scale = rescale * precise::rsqrt(simd_sum(scale));
  for (uint i = lane; i < h; i += simd_width) {
    u[i] *= scale.x;
    v[i] *= scale.y *
        (h == 2 && i + gid - j == n - 1 ? copysign(1.f, b[2 * n - 2]) : 1.f);
  }
}

using Mat = simdgroup_float8x8;
constexpr constant int fragments = panel_size / fragment_size;

// Compute a tile of A B. The panel update also adds the old tile.
template <int Blocks, bool Add>
inline void multiply_tile(
    device const float* a,
    device const float* b,
    device float* out,
    uint lda,
    uint n,
    uint depth) {
  Mat acc[Blocks][Blocks];
  for (int i = 0; i < Blocks; i++) {
    for (int j = 0; j < Blocks; j++) {
      if constexpr (Add) {
        simdgroup_load(acc[i][j], out + i * 8 * n + j * 8, n);
      } else {
        acc[i][j] = Mat(0.f);
      }
    }
  }
  for (uint k = 0; k < depth; k += 8) {
    Mat y[Blocks];
    for (int j = 0; j < Blocks; j++) {
      simdgroup_load(y[j], b + k * n + j * 8, n);
    }
    for (int i = 0; i < Blocks; i++) {
      Mat x;
      simdgroup_load(x, a + i * 8 * lda + k, lda);
      for (int j = 0; j < Blocks; j++) {
        simdgroup_multiply_accumulate(acc[i][j], x, y[j], acc[i][j]);
      }
    }
  }
  for (int i = 0; i < Blocks; i++) {
    for (int j = 0; j < Blocks; j++) {
      simdgroup_store(acc[i][j], out + i * 8 * n + j * 8, n);
    }
  }
}

// Multiply by the block-diagonal child bases. The final block can be short.
kernel void svd_combine(
    device const float* in,
    device const float* coeff,
    device float* out,
    constant uint2& args,
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint n = args.x, h = args.y;
  in += gid.z * n * n;
  coeff += gid.z * n * n;
  out += gid.z * n * n;
  if (h <= fragment_size) {
    for (uint j = lane; j < h * h; j += simd_width) {
      uint c = gid.y * h + j / h, r = gid.y * h + j % h;
      uint s = r / (h / 2) * (h / 2);
      float sum = 0;
      for (uint k = s; k < s + h / 2; k++) {
        sum += in[k * n + r] * coeff[c * n + k];
      }
      out[c * n + r] = sum;
    }
    return;
  }
  uint tile = h >= 2 * panel_size ? panel_size : fragment_size;
  uint col = gid.y * tile, base = col / h * h, row = base + gid.x * tile;
  if (row >= n) {
    return;
  }
  if (base + h / 2 >= n) {
    for (uint i = lane; i < tile * tile; i += simd_width) {
      uint pos = (col + i / tile) * n + row + i % tile;
      out[pos] = in[pos];
    }
    return;
  }
  uint start = row / (h / 2) * (h / 2);
  uint depth = min(h / 2, n - start);
  coeff += col * n + start;
  in += start * n + row;
  out += col * n + row;
  if (tile == panel_size) {
    multiply_tile<fragments, false>(coeff, in, out, n, n, depth);
  } else {
    multiply_tile<1, false>(coeff, in, out, n, n, depth);
  }
}

// Apply the saved reflectors in reverse panels using the compact WY form.
// Project both the vectors X and the panel Y onto Y.
kernel void svd_project(
    device const float* x,
    device const float* basis,
    device float* proj,
    constant uint* args,
    uint2 gid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  uint n = args[0], k = args[1], col = gid.x * fragment_size;
  x += gid.y * n * n + k;
  basis += (gid.y * args[2] + k) * n + k;
  proj += gid.y * (n + panel_size) * panel_size;
  auto z = col < n ? x + col * n : basis + (col - n) * n;
  Mat sum[fragments];
  for (uint j = 0; j < fragments; j++) {
    // Subtract 2I in the group that holds the leading reflector entries.
    sum[j] = Mat(sg == j && col == n + j * fragment_size ? -2.f : 0.f);
  }
  for (uint r = fragment_size * sg; r < n - k;
       r += fragment_size * (panel_threads / simd_width)) {
    Mat a;
    simdgroup_load(a, z + r, n);
    for (int j = 0; j < fragments; j++) {
      Mat b;
      simdgroup_load(b, basis + j * fragment_size * n + r, n, ulong2(0), true);
      simdgroup_multiply_accumulate(sum[j], a, b, sum[j]);
    }
  }
  threadgroup float tmp[fragment_size][panel_threads];
  for (int j = 0; j < fragments; j++) {
    simdgroup_store(sum[j], tmp[sg] + j * fragment_size, panel_size);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float s = 0;
  for (int j = 0; j < fragment_size; j++) {
    s += tmp[j][tid];
  }
  proj[col * panel_size + tid] = s;
}

// Solve the upper triangular system with one SIMD group per column.
kernel void svd_solve(
    device float* proj,
    constant uint& n,
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  proj += gid.y * (n + panel_size) * panel_size;
  float t = proj[gid.x * panel_size + lane];
  // For a nonzero reflector, 2 / (2 + error) ≈ 1 - error / 2.
  float correction = -0.5f * proj[(n + lane) * panel_size + lane];
  for (uint j = panel_size - 1; j > 0; j--) {
    float z = simd_shuffle(fma(t, correction, t), j);
    if (lane < j) {
      t = fma(-z, proj[(n + j) * panel_size + lane], t);
    }
  }
  proj[gid.x * panel_size + lane] = -fma(t, correction, t);
}

kernel void svd_update(
    device float* x,
    device const float* basis,
    device const float* proj,
    constant uint* args,
    uint3 gid [[threadgroup_position_in_grid]]) {
  uint n = args[0], k = args[1];
  uint r = gid.x * panel_size + k, c = gid.y * panel_size;
  x += (gid.z * n + c) * n + r;
  proj += (gid.z * (n + panel_size) + c) * panel_size;
  basis += (gid.z * args[2] + k) * n + r;

  multiply_tile<fragments, true>(proj, basis, x, panel_size, n, panel_size);
}

kernel void svd_extend(
    device const float* x,
    device float* left,
    constant uint4& dims,
    uint3 pos [[thread_position_in_grid]]) {
  uint m = dims.x, n = dims.y;
  left[(pos.z * m + pos.y) * m + pos.x] = all(pos.xy < n)
      ? x[(pos.z * n + pos.y) * n + pos.x]
      : float(pos.x == pos.y);
}

inline float inverse_norm(device const float* x, uint n, uint lane) {
  float sum = 0;
  for (uint i = lane; i < n; i += simd_width) {
    sum += x[i] * x[i];
  }
  return precise::rsqrt(simd_sum(sum));
}

template <bool ComputeUV>
kernel void svd_result(
    device const Pole* f,
    device const int* exponent,
    constant uint4& dims,
    device float* s,
    device const float* left,
    device const float* right,
    device float* u,
    device float* vt,
    uint2 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint m = dims.x, n = dims.y;
  uint rows = max(dims.z, dims.w), cols = min(dims.z, dims.w);
  uint j = gid.x;
  f += gid.y * n;
  s += gid.y * cols;
  if constexpr (ComputeUV) {
    left += gid.y * m * m;
    right += gid.y * n * n;
    u += gid.y * rows * rows;
    vt += gid.y * cols * cols;
  }
  bool wide = dims.z < dims.w;
  bool valid = exponent[gid.y] != INT_MAX;
  uint pos = j;
  // The zero padding leaves the remaining basis vectors in place.
  if (j < cols) {
    uint rank = 0;
    for (uint i = lane; i < cols; i += simd_width) {
      rank += f[i].sigma > f[j].sigma || (f[i].sigma == f[j].sigma && i < j);
    }
    pos = simd_sum(rank);
    if (lane == 0) {
      s[pos] =
          valid ? restore_scale(f[j].sigma / band_scale, exponent[gid.y]) : NAN;
    }
    if constexpr (ComputeUV) {
      float scale = inverse_norm(right + j * n, cols, lane);
      for (uint i = lane; i < cols; i += simd_width) {
        vt[wide ? i * cols + pos : pos * cols + i] =
            valid ? right[j * n + i] * scale : NAN;
      }
    }
  }
  if constexpr (ComputeUV) {
    float scale = inverse_norm(left + j * m, rows, lane);
    for (uint i = lane; i < rows; i += simd_width) {
      u[wide ? pos * rows + i : i * rows + pos] =
          valid ? left[j * m + i] * scale : NAN;
    }
  }
}
instantiate_kernel("svd_result", svd_result, true);
instantiate_kernel("svd_values", svd_result, false);
