// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <future>
#include <memory>

#include "mlx/array.h"
#include "mlx/stream.h"

namespace mlx::core::gpu {

void init();
void new_stream(Stream s);
void new_thread_unsafe_stream(Stream s);
void eval(array& arr, bool needs_fence);
void finalize(Stream s);
void synchronize(Stream s);
void clear_streams();

// GPU time budget of a stream. Times are in seconds.
void set_stream_budget(Stream s, double budget, double period);
void clear_stream_budget(Stream s);
void reset_stream_budget(Stream s);
double get_stream_usage(Stream s);
// Return false if the stream must wait for its budget before the next op.
bool check_budget(Stream s);
void wait_for_budget(Stream s);

} // namespace mlx::core::gpu
