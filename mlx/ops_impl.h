// Copyright © 2026 Apple Inc.

#pragma once

#include "mlx/api.h"
#include "mlx/array.h"
#include "mlx/stream.h"

namespace mlx::core {

MLX_API array
astype(array a, Dtype dtype, bool force_copy, StreamOrDevice s = {});

array matmul(const array& a, const array& b, bool allow_tf32, StreamOrDevice s);

array softmax(
    const array& a,
    const std::vector<int>& axes,
    bool precise,
    bool zero_if_all_neg_inf,
    StreamOrDevice s);

array wide_sum(
    const array& a,
    const std::vector<int>& axes,
    bool keepdims,
    StreamOrDevice s);

} // namespace mlx::core
