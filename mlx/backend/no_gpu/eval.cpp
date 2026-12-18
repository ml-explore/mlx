// Copyright © 2025 Apple Inc.

#include <stdexcept>

#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/gpu/eval.h"

namespace mlx::core::gpu {

void init() {}

void new_stream(Stream) {
  throw std::invalid_argument(
      "[new_stream] Cannot make gpu stream without gpu backend.");
}

void new_thread_unsafe_stream(Stream) {
  throw std::invalid_argument(
      "[new_thread_unsafe_stream] Cannot make gpu stream without gpu backend.");
}

void eval(array&, bool) {
  throw std::runtime_error("[gpu::eval] GPU backend is not available");
}

void finalize(Stream) {
  throw std::runtime_error("[gpu::finalize] GPU backend is not available");
}

void synchronize(Stream) {
  throw std::runtime_error("[gpu::synchronize] GPU backend is not available");
}

void clear_streams() {}

void set_stream_budget(Stream, double, double) {
  throw std::runtime_error(
      "[gpu::set_stream_budget] GPU backend is not available");
}

void clear_stream_budget(Stream) {
  throw std::runtime_error(
      "[gpu::clear_stream_budget] GPU backend is not available");
}

void reset_stream_budget(Stream) {
  throw std::runtime_error(
      "[gpu::reset_stream_budget] GPU backend is not available");
}

double get_stream_usage(Stream) {
  throw std::runtime_error(
      "[gpu::get_stream_usage] GPU backend is not available");
}

bool check_budget(Stream) {
  throw std::runtime_error("[gpu::check_budget] GPU backend is not available");
}

void wait_for_budget(Stream) {
  throw std::runtime_error(
      "[gpu::wait_for_budget] GPU backend is not available");
}

} // namespace mlx::core::gpu
