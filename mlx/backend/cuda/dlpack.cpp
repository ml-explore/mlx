// Copyright © 2026 Apple Inc.

#include "mlx/backend/cuda/dlpack.h"
#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/utils.h"
#include "mlx/backend/cuda/worker.h"
#include "mlx/primitives.h"

#include <map>
#include <mutex>

namespace mlx::core::cu {

intptr_t native_stream(Stream s) {
  return reinterpret_cast<intptr_t>(
      static_cast<cudaStream_t>(get_command_encoder(s).stream()));
}

void wait_for_device(int index) {
  // Unlike cudaDeviceSynchronize, cudaFree waits for all work on the device
  // without breaking graph captures in other threads.
  device(index).make_current();
  void* data = nullptr;
  if (cudaMalloc(&data, 1) == cudaSuccess) {
    cudaFree(data);
  } else {
    cudaDeviceSynchronize();
  }
}

int device_index(const array& a) {
  if (a.status() != array::Status::unscheduled) {
    auto* buf = static_cast<CudaBuffer*>(a.buffer().ptr());
    if (buf->device >= 0) {
      return buf->device;
    }
  } else if (
      a.has_primitive() && a.primitive().device() == mlx::core::Device::gpu) {
    return a.primitive().device().index;
  }
  auto d = default_device();
  return d == mlx::core::Device::gpu ? d.index : 0;
}

allocator::Buffer
wrap_memory(void* data, size_t size, int device, bool managed) {
  // The host can read managed memory directly on most systems.
  if (size == 0 || (managed && supports_managed_memory())) {
    device = -1;
  }
  return Buffer{new CudaBuffer{data, size, device, /* shared= */ true}};
}

void set_ready_after(const array& a, Stream s) {
  Event event(s);
  event.set_value(1);
  event.signal(s);
  a.attach_event(std::move(event));
  a.set_status(array::Status::evaluated);
}

void* share_memory(const array& a) {
  auto* buf = static_cast<CudaBuffer*>(a.buffer().ptr());
  buf->shared = true;
  return buf->data;
}

void release_after_consumer(
    std::shared_ptr<array::Data> data,
    int index,
    bool default_stream) {
  // The workers are leaked, like the command encoders of the main thread.
  static auto* workers = new std::map<int, std::shared_ptr<Worker>>();
  static std::mutex mtx;

  std::lock_guard lock(mtx);
  auto& d = device(index);
  d.make_current();
  auto& worker = (*workers)[index];
  if (!worker) {
    worker = std::make_shared<Worker>(d);
    worker->start();
  }
  // The consumer can destroy its own stream before it releases the data, so
  // never use that stream here.
  worker->add_task([data = std::move(data), index, default_stream]() {
    if (!default_stream) {
      wait_for_device(index);
    }
  });
  worker->commit(cudaStreamLegacy);
}

} // namespace mlx::core::cu
