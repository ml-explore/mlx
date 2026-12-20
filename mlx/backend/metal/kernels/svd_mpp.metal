// Copyright © 2026 Apple Inc.

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

#include "mlx/backend/metal/kernels/svd.h"

using namespace metal;
using namespace mlx::svd;
using namespace mpp::tensor_ops;

struct MppProduct {
  template <bool Add>
  static void multiply(device float* a, device float* b, device float* out,
                       uint n, uint depth, uint) {
    using Shape = dextents<int, 2>;
    using Tile = tensor<device float, Shape, tensor_inline>;
    auto strides = array<int, 2>{1, int(n)};
    Tile x(a, Shape(depth, panel_size), array<int, 2>{1, Add ? panel_size : int(n)});
    Tile y(b, Shape(panel_size, depth), strides);
    Tile z(out, Shape(panel_size, panel_size), strides);
    using Mode = matmul2d_descriptor::mode;
    constexpr auto desc = matmul2d_descriptor(
        panel_size, panel_size, Add ? panel_size : int(dynamic_extent),
        false, false, false, Add ? Mode::multiply_accumulate : Mode::multiply);
    matmul2d<desc, execution_simdgroup> op;
    op.run(x, y, z);
  }
};
instantiate_kernel("svd_combine_mpp", mlx::svd::svd_matmul, MppProduct, false)
instantiate_kernel("svd_update_mpp", mlx::svd::svd_matmul, MppProduct, true)
