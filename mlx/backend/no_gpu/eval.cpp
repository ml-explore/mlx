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

void commit(Stream) {
  throw std::runtime_error("[gpu::commit] GPU backend is not available");
}

void finalize(Stream) {
  throw std::runtime_error("[gpu::finalize] GPU backend is not available");
}

void synchronize(Stream) {
  throw std::runtime_error("[gpu::synchronize] GPU backend is not available");
}

void clear_streams() {}

} // namespace mlx::core::gpu
