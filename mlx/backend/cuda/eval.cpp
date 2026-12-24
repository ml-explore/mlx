// Copyright © 2025 Apple Inc.

#include "mlx/backend/gpu/eval.h"
#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/cublas_utils.h"
#include "mlx/backend/cuda/cudnn_utils.h"
#include "mlx/backend/cuda/cusolver_utils.h"
#include "mlx/backend/cuda/event.h"
#include "mlx/primitives.h"
#include "mlx/scheduler.h"
#include "mlx/utils.h"

#include <memory>

#include <nvtx3/nvtx3.hpp>

namespace mlx::core::gpu {

void init() {
  // Force initialization of CUDA, so CUDA runtime get destroyed last.
  cudaFree(nullptr);
  // Make sure native resources get destroyed after CommandEncoder.
  mlx::core::cu::CudaEvent::init_pool();
  init_cublas_handles_cache();
  init_cudnn_handles_cache();
  init_cusolver_handles_cache();
  init_cudnn_conv_cache();
  init_cudnn_sdpa_cache();
}

void new_stream(Stream s) {
  assert(s.device == Device::gpu);
  auto& encoders = cu::get_command_encoders();
  auto& d = cu::device(s.device);
  encoders.try_emplace(s.index, d);
}

void new_thread_unsafe_stream(Stream s) {
  assert(s.device == Device::gpu);
  auto& encoders = cu::get_global_command_encoders();
  auto& d = cu::device(s.device);
  encoders.try_emplace(s.index, d);
}

void eval(array& arr, bool needs_fence) {
  nvtx3::scoped_range r("gpu::eval");
  // Ensure CUDA context is active on this thread. Required when MLX is called
  // from threads that have not yet established a CUDA context (e.g. thread
  // pools, language runtimes that migrate work across OS threads).
  cu::device(arr.primitive().stream().device).make_current();
  auto outputs = arr.outputs();
  {
    // If the array is a tracer hold a reference
    // to its inputs so they don't get donated
    std::vector<array> inputs;
    if (arr.is_tracer()) {
      inputs = arr.inputs();
    }
    arr.primitive().eval_gpu(arr.inputs(), outputs);
  }
  // The kernel is queued, so a later failure must not run it again.
  arr.set_status(array::Status::evaluated);
  for (auto& sib : arr.siblings()) {
    sib.set_status(array::Status::evaluated);
  }

  auto& stream = arr.primitive().stream();
  auto& encoder = cu::get_command_encoder(stream);
  // Keep used buffers alive until kernel finishes running.
  for (auto& in : arr.inputs()) {
    // Except for the donated one.
    if (in.data_shared_ptr() != arr.data_shared_ptr()) {
      encoder.add_temporary(in);
    }
  }
  for (auto& s : arr.siblings()) {
    encoder.add_temporary(s);
  }

#ifndef NDEBUG
  encoder.verify_graph(arr.primitive().name());
#endif

  if (encoder.needs_commit()) {
    auto active = std::make_shared<scheduler::ActiveTask>(stream);
    encoder.add_completed_handler([active]() { active->done(); });
    encoder.commit();
  }
}

void commit(Stream s) {
  finalize(s);
}

void finalize(Stream s) {
  nvtx3::scoped_range r("gpu::finalize");
  cu::get_command_encoder(s).commit();
}

void synchronize(Stream s) {
  nvtx3::scoped_range r("gpu::synchronize");
  cu::get_command_encoder(s).synchronize();
}

void clear_streams() {
  auto sync = [](auto& encoders) {
    for (auto& item : encoders) {
      item.second.synchronize();
    }
  };
  sync(cu::get_command_encoders());
  if (is_main_thread()) {
    sync(cu::get_global_command_encoders());
  }

  // Graph caches reference the cuDNN handle. Destroy both before thread exit.
  clear_cudnn_conv_cache();
  clear_cudnn_sdpa_cache();
  clear_cudnn_handles_cache();

  cu::get_command_encoders().clear();
  if (is_main_thread()) {
    cu::get_global_command_encoders().clear();
  }
}

} // namespace mlx::core::gpu
