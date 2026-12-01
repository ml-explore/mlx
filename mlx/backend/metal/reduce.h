// Copyright @ 2023 - 2024 Apple Inc.

#pragma once

#include "mlx/backend/common/reduce.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"
#include "mlx/stream.h"

namespace mlx::core {

using metal::CommandEncoder;

inline std::string reduce_op_name(Reduce::ReduceType type, Dtype dtype) {
  switch (type) {
    case Reduce::And:
      return "and";
    case Reduce::Or:
      return "or";
    case Reduce::Sum:
      return "sum";
    case Reduce::Prod:
      return "prod";
    case Reduce::Min:
      return dtype == bool_ ? "and" : "min";
    case Reduce::Max:
      return dtype == bool_ ? "or" : "max";
  }
  return "";
}

void all_reduce_dispatch(
    const array& in,
    array& out,
    const std::string& op_name,
    CommandEncoder& compute_encoder,
    metal::Device& d,
    const Stream& s);

void row_reduce_general_dispatch(
    const array& in,
    array& out,
    const std::string& op_name,
    const ReductionPlan& plan,
    const std::vector<int>& axes,
    CommandEncoder& compute_encoder,
    metal::Device& d,
    const Stream& s);

void strided_reduce_general_dispatch(
    const array& in,
    array& out,
    const std::string& op_name,
    const ReductionPlan& plan,
    const std::vector<int>& axes,
    CommandEncoder& compute_encoder,
    metal::Device& d,
    const Stream& s);

} // namespace mlx::core
