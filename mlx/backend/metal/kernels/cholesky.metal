// Blocked Cholesky based on PyTorch's Metal implementation.
// https://github.com/pytorch/pytorch/blob/97f50bf40ea741a9fdbeaf47965e63ed6beaada6/aten/src/ATen/native/mps/kernels/Cholesky.metal

#include "mlx/backend/metal/kernels/utils.h"

#include "mlx/backend/metal/kernels/steel/gemm/mma.h"

using namespace metal;
using namespace mlx::steel;

// Factor the diagonal tile or solve a tile below it. Each lane owns one row.
// Treat the upper triangle as a transposed lower triangle.
template <bool Upper, bool Diagonal>
[[kernel]] void cholesky_panel(
    device float* a [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    constant uint& k [[buffer(2)]],
    uint3 tile [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
  const size_t rs = Upper ? 1 : n;
  const size_t cs = Upper ? n : 1;
  const uint r = Diagonal ? lane : (tile.x + 1) * 32 + lane;
  const uint size = n - k;
  a += size_t(tile.z) * n * n + size_t(k) * (n + 1);

  // Pad the last diagonal tile with an identity matrix.
  float row[32];
#pragma clang loop unroll(full)
  for (uint j = 0; j < 32; ++j) {
    row[j] = r < size && j <= r ? a[r * rs + j * cs] : float(r == j);
  }

#pragma clang loop unroll(full)
  for (ushort j = 0; j < 32; ++j) {
    float d = Diagonal ? row[j] : a[lane * rs + j * cs];
    float pivot = simd_broadcast(d, j);
    float value = row[j] * (Diagonal ? precise::rsqrt(pivot) : 1.0f / pivot);
    row[j] = value;
    // Keep the loop bounds constant so the row stays in registers.
#pragma clang loop unroll(full)
    for (ushort i = 0; i < 32; ++i) {
      if (i > j) {
        float l = simd_broadcast(Diagonal ? value : d, i);
        row[i] = fma(-value, l, row[i]);
      }
    }
  }

#pragma clang loop unroll(full)
  for (uint j = 0; j < 32; ++j) {
    if (r < size && j <= r) {
      a[r * rs + j * cs] = row[j];
      if (r != j) {
        a[j * rs + r * cs] = 0;
      }
    }
  }
}

// Update the trailing triangle with A -= L L^T.
template <bool Upper>
[[kernel]] void cholesky_update(
    device float* a [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    constant uint& k [[buffer(2)]],
    constant uint& start [[buffer(3)]],
    uint3 tile [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]]) {
  if (tile.x > tile.y) {
    return;
  }
  const size_t rs = Upper ? 1 : n;
  const size_t cs = Upper ? n : 1;
  const uint row = k + 32 + (Upper ? tile.x : tile.y) * 32;
  const uint col = k + 32 + (Upper ? tile.y : tile.x) * 32;
  a += size_t(tile.z) * n * n;
  using Frag = BaseMMAFrag<float, 8, 8>;
  auto xy = Frag::get_coord(lane);
  short2 dims = short2(min(32u, n - col), min(32u, n - row)) - xy;
  device float* dst = a + size_t(row + xy.y) * n + col + xy.x;
  MMATile<float, 4, 4> c;
  c.load_safe<float, 1, 1>(dst, n, dims);
#pragma clang loop unroll_count(4)
  for (uint p = start; p < k + 32; p += 8) {
    MMATile<float, 4, 1> lhs;
    MMATile<float, 1, 4> rhs;
#pragma clang loop unroll(full)
    for (short i = 0; i < 4; ++i) {
      Frag::load_safe(
          lhs.frag_at(i, 0),
          a + row * rs + p * cs,
          rs,
          cs,
          int(n - row),
          8,
          i * 8 + xy.y,
          xy.x);
      Frag::load_safe(
          rhs.frag_at(0, i),
          a + col * rs + p * cs,
          cs,
          rs,
          8,
          int(n - col),
          xy.y,
          i * 8 + xy.x);
      lhs.frag_at(i, 0) = -lhs.frag_at(i, 0);
    }
    tile_matmad(c, lhs, rhs, c);
  }
  c.store_safe<float, 1, 1>(dst, n, dims);
}

instantiate_kernel("cholesky_diag_l", cholesky_panel, false, true)
instantiate_kernel("cholesky_diag_u", cholesky_panel, true, true)
instantiate_kernel("cholesky_solve_l", cholesky_panel, false, false)
instantiate_kernel("cholesky_solve_u", cholesky_panel, true, false)
instantiate_kernel("cholesky_update_l", cholesky_update, false)
instantiate_kernel("cholesky_update_u", cholesky_update, true)
