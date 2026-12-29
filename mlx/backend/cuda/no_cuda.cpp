// Copyright © 2025 Apple Inc.

#include "mlx/backend/cuda/cuda.h"
#include "mlx/backend/cuda/dlpack.h"
#include "mlx/fast.h"

namespace mlx::core {

namespace cu {

bool is_available() {
  return false;
}

std::vector<std::string> get_arch_list() {
  return {};
}

intptr_t native_stream(Stream) {
  throw std::runtime_error("[native_stream] No CUDA back-end.");
}

void wait_for_device(int) {
  throw std::runtime_error("[wait_for_device] No CUDA back-end.");
}

int device_index(const array&) {
  throw std::runtime_error("[device_index] No CUDA back-end.");
}

allocator::Buffer wrap_memory(void*, size_t, int, bool) {
  throw std::runtime_error("[wrap_memory] No CUDA back-end.");
}

void set_ready_after(const array&, Stream) {
  throw std::runtime_error("[set_ready_after] No CUDA back-end.");
}

void* share_memory(const array&) {
  throw std::runtime_error("[share_memory] No CUDA back-end.");
}

void release_after_consumer(std::shared_ptr<array::Data>, int, bool) {
  throw std::runtime_error("[release_after_consumer] No CUDA back-end.");
}

} // namespace cu

namespace fast {

CustomKernelFunction cuda_kernel(
    const std::string&,
    const std::vector<std::string>&,
    const std::vector<std::string>&,
    const std::string&,
    const std::string&,
    bool,
    int) {
  throw std::runtime_error("[cuda_kernel] No CUDA back-end.");
}

std::vector<array> precompiled_cuda_kernel(
    const std::string&,
    const std::string&,
    const std::vector<array>&,
    const std::vector<Shape>&,
    const std::vector<Dtype>&,
    const std::vector<ScalarArg>&,
    std::tuple<int, int, int>,
    std::tuple<int, int, int>,
    int shared_memory,
    std::optional<float> init_value,
    bool ensure_row_contiguous,
    StreamOrDevice) {
  throw std::runtime_error("[cuda_kernel] No CUDA back-end.");
}

} // namespace fast

} // namespace mlx::core
