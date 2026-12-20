// Copyright © 2026 Apple Inc.

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "mlx/backend/metal/kernels/svd.h"

using namespace metal;
using namespace mlx::svd;
using namespace mpp::tensor_ops;

using Square = extents<int, panel_size, panel_size>;
using Tile = tensor<device float, Square, tensor_inline>;

// Each child block spans at least one panel. Its depth can vary at the edge.
kernel void svd_combine_mpp(
    device float* in,
    device float* coeff,
    device float* out,
    constant uint2& args,
    uint3 gid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  uint n = args.x, h = args.y, col = gid.y * panel_size;
  uint base = col / h * h, row = base + gid.x * panel_size;
  if (row >= n) {
    return;
  }
  uint offset = gid.z * n * n;
  if (base + h / 2 >= n) {
    for (uint i = lane; i < panel_size * panel_size; i += simd_width) {
      uint pos = offset + (col + i / panel_size) * n + row + i % panel_size;
      out[pos] = in[pos];
    }
    return;
  }
  uint start = row / (h / 2) * (h / 2);
  int depth = min(h / 2, n - start);
  auto strides = array<int, 2>{1, int(n)};
  using Left = extents<int, dynamic_extent, panel_size>;
  using Right = extents<int, panel_size, dynamic_extent>;
  tensor<device float, Left, tensor_inline> a(
      coeff + offset + col * n + start, Left(depth), strides);
  tensor<device float, Right, tensor_inline> b(
      in + offset + start * n + row, Right(depth), strides);
  Tile c(out + offset + col * n + row, Square(), strides);
  constexpr auto desc = matmul2d_descriptor(
      panel_size, panel_size, int(dynamic_extent), false, false, false);
  matmul2d<desc, execution_simdgroup> op;
  op.run(a, b, c);
}

kernel void svd_update_mpp(
    device float* x,
    device float* basis,
    device float* proj,
    constant uint* args,
    uint3 gid [[threadgroup_position_in_grid]]) {
  uint n = args[0], k = args[1];
  uint row = gid.x * panel_size + k, col = gid.y * panel_size;
  auto strides = array<int, 2>{1, int(n)};
  Tile a(
      proj + (gid.z * (n + panel_size) + col) * panel_size,
      Square(),
      array<int, 2>{1, panel_size});
  Tile b(basis + (gid.z * args[2] + k) * n + row, Square(), strides);
  Tile c(x + (gid.z * n + col) * n + row, Square(), strides);
  constexpr auto desc = matmul2d_descriptor(
      panel_size,
      panel_size,
      panel_size,
      false,
      false,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  op.run(a, b, c);
}
