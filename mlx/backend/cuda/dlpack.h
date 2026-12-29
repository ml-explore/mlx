// Copyright © 2026 Apple Inc.

#pragma once

#include <cstdint>
#include <memory>

#include "mlx/array.h"

// Helpers to share CUDA memory with other frameworks.
namespace mlx::core::cu {

/* Get the cudaStream_t of a stream as an integer. */
MLX_API intptr_t native_stream(Stream s);

/* Block until all work on the device completes, also of other frameworks. */
MLX_API void wait_for_device(int device);

/* Get the index of the CUDA device to report for an array. */
MLX_API int device_index(const array& a);

/* Wrap memory of another framework. Free the buffer with allocator::release. */
MLX_API allocator::Buffer
wrap_memory(void* data, size_t size, int device, bool managed);

/* Mark an array as ready once the work that is already in |s| completes. */
MLX_API void set_ready_after(const array& a, Stream s);

/* Get the CUDA pointer of an evaluated array for use in another framework. */
MLX_API void* share_memory(const array& a);

/* Release |data| after the GPU work that its consumer already queued. The wait
 * for a consumer on a non-default stream can delay other CUDA calls. */
MLX_API void release_after_consumer(
    std::shared_ptr<array::Data> data,
    int device,
    bool default_stream);

} // namespace mlx::core::cu
