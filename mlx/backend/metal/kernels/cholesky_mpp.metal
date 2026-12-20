// Update the trailing triangle with L L^T or U^T U using Metal Performance Primitives.

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "mlx/backend/metal/kernels/defines.h"

using namespace metal;

template <bool Upper>
[[kernel]] void cholesky_update_mpp(
    device float* a [[buffer(0)]],
    constant int& n [[buffer(1)]],
    constant int& k [[buffer(2)]],
    constant int& start [[buffer(3)]],
    uint3 tile [[threadgroup_position_in_grid]]) {
  if (tile.x > tile.y) {
    return;
  }
  const int offset = k + 32;
  const int size = n - offset;
  const int width = offset - start;
  const int row = (Upper ? tile.x : tile.y) * 32;
  const int col = (Upper ? tile.y : tile.x) * 32;
  a += size_t(tile.z) * n * n;
  using Shape = dextents<int, 2>;
  using Tensor = tensor<device float, Shape, tensor_inline>;
  auto strides = array<int, 2>{1, n};
  device float* p =
      a + (Upper ? size_t(start) * n + offset : size_t(offset) * n + start);
  Tensor panel(p, Upper ? Shape(size, width) : Shape(width, size), strides);
  Tensor trail(a + size_t(offset) * (n + 1), Shape(size, size), strides);

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
      32,
      32,
      int(dynamic_extent),
      Upper,
      !Upper,
      /* relaxed_precision = */ false);
  mpp::tensor_ops::matmul2d<desc, execution_simdgroup> op;
  auto lhs = panel.slice(Upper ? row : 0, Upper ? 0 : row);
  auto rhs = panel.slice(Upper ? col : 0, Upper ? 0 : col);
  auto dst = trail.slice(col, row);
  auto product = op.template get_destination_cooperative_tensor<
      decltype(lhs),
      decltype(rhs),
      float>();
  op.run(lhs, rhs, product);
  decltype(product) c;
  c.load(dst);
#pragma clang loop unroll(full)
  for (ushort i = 0; i < c.get_capacity(); ++i) {
    if (c.is_valid_element(i)) {
      c[i] -= product[i];
    }
  }
  c.store(dst);
}

instantiate_kernel("cholesky_update_mpp_l", cholesky_update_mpp, false)
instantiate_kernel("cholesky_update_mpp_u", cholesky_update_mpp, true)
