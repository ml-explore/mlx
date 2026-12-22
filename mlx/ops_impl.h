// Copyright © 2026 Apple Inc.

#pragma once

#include "mlx/array.h"
#include "mlx/stream.h"

namespace mlx::core {

array matmul(const array& a, const array& b, bool allow_tf32, StreamOrDevice s);

} // namespace mlx::core
