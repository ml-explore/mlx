// Copyright © 2026 Apple Inc.

#pragma once

#include <limits>
#include <string>

#include "mlx/array.h"
#include "mlx/graph_utils.h"
#include "mlx/small_unordered_set.h"

namespace mlx::core {

// Write the computation of the first n elements of the tape into tmp_*
// variables.
void build_tape(
    std::string& os,
    const std::vector<array>& tape,
    NodeNamer& namer,
    size_t n = std::numeric_limits<size_t>::max());

// Evaluate a Compiled primitive whose tape ends with a Reduce.
void compiled_reduce(
    const Stream& s,
    const std::string& lib_name,
    const std::vector<array>& trace_inputs,
    const std::vector<array>& tape,
    const SmallUnorderedSet<uintptr_t>& constant_ids,
    const std::vector<array>& inputs,
    array& out);

} // namespace mlx::core
