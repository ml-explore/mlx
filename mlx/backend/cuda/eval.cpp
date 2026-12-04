// Copyright © 2025 Apple Inc.

#include "mlx/backend/gpu/eval.h"
#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/cublas_utils.h"
#include "mlx/backend/cuda/cudnn_utils.h"
#include "mlx/backend/cuda/cusolver_utils.h"
#include "mlx/backend/cuda/event.h"
#include "mlx/distributed/primitives.h"
#include "mlx/primitives.h"
#include "mlx/scheduler.h"
#include "mlx/utils.h"

#include <cstdlib>

#include <nvtx3/nvtx3.hpp>

namespace mlx::core::gpu {

namespace {

// Whether to start a new CUDA graph before a collective.
//
// A CUDA graph orders its nodes only by their inputs, and the graphs of a
// stream run one after another. So:
// - Two collectives that do not depend on each other can run in either order,
//   or at once, when they share a graph, and NCCL deadlocks. A graph never
//   gets a second collective.
// - A collective overlaps only the work of its own graph that does not depend
//   on it. The collectives of the backward (e.g. the FSDP gradient
//   reduce-scatters) are read only at the end of the step, so they start a
//   graph, and the backward recorded after them runs alongside them.
//
// MLX_CUDA_COLLECTIVE_GRAPH_CUT=0 turns this off.
bool cut_before_collective(const array& arr, const cu::CommandEncoder& enc) {
  static bool enabled = [] {
    const char* v = std::getenv("MLX_CUDA_COLLECTIVE_GRAPH_CUT");
    return v == nullptr || std::atoi(v) != 0;
  }();
  return enabled && (arr.is_backward() || enc.graph_has_collective());
}

bool is_collective(const array& arr) {
  return dynamic_cast<const distributed::DistPrimitive*>(&arr.primitive()) !=
      nullptr;
}

} // namespace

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

void eval(array& arr) {
  nvtx3::scoped_range r("gpu::eval");
  // Ensure CUDA context is active on this thread. Required when MLX is called
  // from threads that have not yet established a CUDA context (e.g. thread
  // pools, language runtimes that migrate work across OS threads).
  cu::device(arr.primitive().stream().device).make_current();
  auto outputs = arr.outputs();
  auto& stream = arr.primitive().stream();
  auto& encoder = cu::get_command_encoder(stream);
  bool collective = is_collective(arr);
  if (collective && cut_before_collective(arr, encoder)) {
    // Not counted as a scheduler task (like finalize): counted, it keeps the
    // in-flight count above the limit, and wait_for_capacity commits again
    // right after the collective, which then runs alone in its graph.
    encoder.commit();
  }
  {
    // If the array is a tracer hold a reference
    // to its inputs so they don't get donated
    std::vector<array> inputs;
    if (arr.is_tracer()) {
      inputs = arr.inputs();
    }
    arr.primitive().eval_gpu(arr.inputs(), outputs);
  }
  if (collective) {
    encoder.mark_collective();
  }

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
    scheduler::notify_new_task(stream);
    encoder.add_completed_handler(
        [stream]() { scheduler::notify_task_completion(stream); });
    encoder.commit();
  }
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
