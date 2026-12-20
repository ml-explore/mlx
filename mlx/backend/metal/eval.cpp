// Copyright © 2023-2024 Apple Inc.
#include <memory>

#include "mlx/backend/gpu/eval.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/stream_budget.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/primitives.h"
#include "mlx/scheduler.h"
#include "mlx/utils.h"

namespace mlx::core::gpu {

void init() {}

void new_stream(Stream s) {
  assert(s.device == Device::gpu);
  auto& encoders = metal::get_command_encoders();
  auto& d = metal::device(s.device);
  encoders.try_emplace(s.index, d, s.index, d.residency_sets());
}

void new_thread_unsafe_stream(Stream s) {
  assert(s.device == Device::gpu);
  auto& encoders = metal::get_global_command_encoders();
  auto& d = metal::device(s.device);
  encoders.try_emplace(s.index, d, s.index, d.residency_sets());
}

void eval(array& arr, bool needs_fence) {
  auto pool = metal::new_scoped_memory_pool();
  auto s = arr.primitive().stream();
  auto& encoder = metal::get_command_encoder(s);
  auto* command_buffer = encoder.get_command_buffer();

  auto outputs = arr.outputs();
  {
    // If the array is a tracer hold a reference
    // to its inputs so they don't get donated
    std::vector<array> inputs;
    if (arr.is_tracer()) {
      inputs = arr.inputs();
    }

    debug_set_primitive_buffer_label(command_buffer, arr.primitive());
    arr.primitive().eval_gpu(arr.inputs(), outputs);
  }
  // The kernel is queued, so a later failure must not run it again.
  arr.set_status(array::Status::evaluated);
  for (auto& sib : arr.siblings()) {
    sib.set_status(array::Status::evaluated);
  }

  // Use a std::vector backed unordered_set, which is effient to insert/erase,
  // and cheap to move.
  SmallUnorderedSet<std::shared_ptr<array::Data>, 0> buffers;

  for (auto& in : arr.inputs()) {
    buffers.insert(in.data_shared_ptr());
  }
  for (auto& s : arr.siblings()) {
    buffers.insert(s.data_shared_ptr());
  }
  // Remove the output if it was donated to by an input
  if (auto it = buffers.find(arr.data_shared_ptr()); it != buffers.end()) {
    buffers.erase(it);
  }

#ifndef NDEBUG
  encoder.verify_graph(arr.primitive().name(), arr.inputs(), outputs);
#endif

  // Retain the raw buffer of output when it is passed to another stream, see
  // test_gpu_output_read_on_other_stream_lifetime for the test case.
  NS::SharedPtr<MTL::Buffer> buf;
  if (needs_fence) {
    if (auto* ptr = arr.buffer().ptr(); ptr) {
      buf = NS::RetainPtr(static_cast<MTL::Buffer*>(ptr));
    }
  }

  if (encoder.needs_commit()) {
    encoder.end_encoding();
    auto active = std::make_shared<scheduler::ActiveTask>(s);
    encoder.commit([active,
                    buffers = std::move(buffers),
                    buf = std::move(buf)]() { active->done(); });
  } else {
    command_buffer->addCompletedHandler(
        [buffers = std::move(buffers),
         buf = std::move(buf)](MTL::CommandBuffer* cbuf) {});
  }
}

void finalize(Stream s) {
  auto pool = metal::new_scoped_memory_pool();
  auto& encoder = metal::get_command_encoder(s);
  auto* cb = encoder.get_command_buffer();
  encoder.end_encoding();
  encoder.commit();
}

void synchronize(Stream s) {
  metal::get_command_encoder(s).synchronize();
}

void clear_streams() {
  metal::get_command_encoders().clear();
  if (is_main_thread()) {
    metal::get_global_command_encoders().clear();
  }
}

void set_stream_budget(Stream s, double budget, double period) {
  metal::get_stream_budget(s.index)->set(budget, period);
}

void clear_stream_budget(Stream s) {
  metal::get_stream_budget(s.index)->clear();
}

void reset_stream_budget(Stream s) {
  metal::get_stream_budget(s.index)->reset();
}

double get_stream_usage(Stream s) {
  return metal::get_stream_budget(s.index)->usage();
}

bool check_budget(Stream s) {
  // Skip the encoder lookup when no stream has a budget.
  if (!metal::any_stream_budget()) {
    return true;
  }
  return metal::get_command_encoder(s).check_budget();
}

void wait_for_budget(Stream s) {
  metal::get_command_encoder(s).wait_for_budget();
}

} // namespace mlx::core::gpu
