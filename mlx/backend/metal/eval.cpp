// Copyright © 2023-2024 Apple Inc.
#include <memory>

#include "mlx/backend/gpu/eval.h"
#include "mlx/backend/metal/device.h"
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
  // Reserve retention capacity before eval_gpu queues work so retention
  // cannot fail with bad_alloc after the kernel is encoded.
  encoder.reserve_retained(arr, needs_fence);
  {
    encoder.start_op(arr);
    // Hold a reference to the inputs that must not be donated: the inputs of a
    // tracer, and inputs that independent work still reads.
    std::vector<array> inputs;
    for (const auto& in : arr.inputs()) {
      if (arr.is_tracer() ||
          (in.is_donatable() && !encoder.can_overwrite(in.buffer()))) {
        inputs.push_back(in);
      }
    }

    debug_set_primitive_buffer_label(command_buffer, arr.primitive());
    arr.primitive().eval_gpu(arr.inputs(), outputs);
  }
  // The kernel is queued, so a later failure must not run it again.
  arr.set_status(array::Status::evaluated);
  for (auto& sib : arr.siblings()) {
    sib.set_status(array::Status::evaluated);
  }

  // Accumulate input/sibling retention into the encoder so one completion
  // handler per commit retains all buffers for this command buffer (capacity
  // was reserved above, so this cannot throw).
  encoder.retain_inputs(arr);

#ifndef NDEBUG
  encoder.verify_graph(arr.primitive().name(), arr.inputs(), outputs);
#endif

  // Retain the raw buffer of output when it is passed to another stream, see
  // test_gpu_output_read_on_other_stream_lifetime for the test case.
  if (needs_fence) {
    encoder.retain_output(arr);
  }

  if (encoder.needs_commit()) {
    encoder.end_encoding();
    auto active = std::make_shared<scheduler::ActiveTask>(s);
    encoder.commit([active]() { active->done(); });
  }
}

void commit(Stream s) {
  auto pool = metal::new_scoped_memory_pool();
  auto& encoder = metal::get_command_encoder(s);
  encoder.end_encoding();
  encoder.commit();
}

void finalize(Stream s) {
  auto pool = metal::new_scoped_memory_pool();
  metal::get_command_encoder(s).finalize();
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

} // namespace mlx::core::gpu
