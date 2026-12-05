// Copyright © 2026 Apple Inc.

#pragma once

#include <cstdint>

namespace mlx::core {

namespace cu {
class CommandEncoder;
}

class array;

void gather_mm(
    bool a_transposed,
    bool b_transposed,
    int64_t a_batch_stride,
    int64_t b_batch_stride,
    const array& a,
    const array& b,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    cu::CommandEncoder& encoder);

} // namespace mlx::core
