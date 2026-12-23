// Copyright © 2026 Apple Inc.

#pragma once

#include "mlx/api.h"
#include "mlx/array.h"
#include "mlx/stream.h"

namespace mlx::core {

MLX_API array
astype(array a, Dtype dtype, bool force_copy, StreamOrDevice s = {});

array matmul(const array& a, const array& b, bool allow_tf32, StreamOrDevice s);

} // namespace mlx::core
