// Copyright © 2023 Apple Inc.

#pragma once

#include <atomic>
#include <cstdlib>
#include <functional>
#include <utility>

#ifndef NDEBUG
#include <map>
#include <shared_mutex>
#include <vector>
#endif

#include "mlx/stream.h"

namespace mlx::core::allocator {
class Data;
} // namespace mlx::core::allocator

namespace mlx::core::cu {
class CommandEncoder;
allocator::Data malloc_async(size_t size, CommandEncoder& encoder);
} // namespace mlx::core::cu

namespace mlx::core {
class BufferPool;
} // namespace mlx::core

namespace mlx::core::allocator {

// Simple wrapper around buffer pointers
// WARNING: Only Buffer objects constructed from and those that wrap
//          raw pointers from mlx::allocator are supported.
class MLX_API Buffer {
 private:
  void* ptr_;

 public:
  explicit Buffer(void* ptr) : ptr_(ptr) {};

  // Get the raw data pointer from the buffer
  void* raw_ptr();

  // Get the buffer pointer from the buffer
  const void* ptr() const {
    return ptr_;
  };
  void* ptr() {
    return ptr_;
  };
};

class MLX_API Allocator {
  /** Abstract base class for a memory allocator. */
 public:
  virtual Buffer malloc(size_t size) = 0;
  // |skip_cache| frees the memory instead of keeping it for reuse.
  virtual void free(Buffer buffer, bool skip_cache = false) = 0;
  virtual size_t size(Buffer buffer) const = 0;
  virtual Buffer
  make_buffer(void* ptr, size_t size, std::function<void(void*)> deleter) {
    return Buffer{nullptr};
  };
  virtual void release(Buffer buffer) {}

#ifndef NDEBUG
  bool has_invalid_memory(const std::vector<void*>& ptrs);
#endif

  Allocator() = default;
  Allocator(const Allocator& other) = delete;
  Allocator(Allocator&& other) = delete;
  Allocator& operator=(const Allocator& other) = delete;
  Allocator& operator=(Allocator&& other) = delete;
  virtual ~Allocator() = default;

 protected:
#ifndef NDEBUG
  void track_allocation(void* data_ptr, size_t size);
  void untrack_allocation(void* data_ptr);
  void swap_allocation(void* data_ptr_a, void* data_ptr_b);
#endif

 private:
#ifndef NDEBUG
  std::map<void*, size_t> allocations_;
  std::shared_mutex allocations_mutex_;
#endif
};

MLX_API Allocator& allocator();

// Whether the active memory is above the memory limit.
MLX_API bool over_memory_limit();

using Deleter = std::function<void(Buffer)>;

// The allocator owns data from malloc
class Data {
 public:
  Data(Buffer buffer, Deleter d) : Data(buffer, std::move(d), false) {}
  Data(const Data& other) = delete;
  Data& operator=(const Data& other) = delete;
  Data(Data&& other) noexcept
      : buffer_(std::exchange(other.buffer_, Buffer(nullptr))),
        deleter_(std::exchange(other.deleter_, nullptr)),
        owned_(other.owned_.exchange(false)) {}
  ~Data() {
    if (deleter_) {
      deleter_(buffer_);
    } else if (owned_) {
      allocator().free(buffer_);
    }
  }

  Buffer buffer() const& {
    return buffer_;
  }
  Buffer buffer() const&& = delete;

  bool is_owned() const {
    return owned_;
  }

  // Do not donate or reuse the buffer. Another framework can have GPU work on
  // it that MLX cannot see.
  void disown() {
    if (owned_.exchange(false)) {
      deleter_ = [](Buffer buffer) {
        allocator().free(buffer, /* skip_cache = */ true);
      };
    }
  }

 private:
  Buffer buffer_;
  Deleter deleter_;
  std::atomic<bool> owned_{false};

  explicit Data(Buffer buffer) : buffer_(buffer), owned_(true) {}
  Data(Buffer buffer, Deleter d, bool owned)
      : buffer_(buffer), deleter_(std::move(d)), owned_(owned) {}
  friend Data malloc(size_t size);
  friend Data cu::malloc_async(size_t size, cu::CommandEncoder& encoder);
  friend class mlx::core::BufferPool;
};

inline Data malloc(size_t size) {
  return Data(allocator().malloc(size));
}

// Make a Buffer from a raw pointer of the given size without a copy.  If a
// no-copy conversion is not possible then the returned buffer.ptr() will be
// nullptr. Any buffer created with this function must be released with
// release(buffer).
//
// The deleter runs once the backend stops using the memory, which can be after
// release(buffer). If the call fails, the deleter does not run.
inline Buffer make_buffer(
    void* ptr,
    size_t size,
    std::function<void(void*)> deleter = nullptr) {
  return allocator().make_buffer(ptr, size, std::move(deleter));
};

// Release a buffer from the allocator made with make_buffer
inline void release(Buffer buffer) {
  allocator().release(buffer);
}

MLX_API bool can_reuse_alien_buffer(void* ptr);

// Called after the host has written |buffer|. Backends whose GPU reads host
// memory slowly move it to device memory.
MLX_API void move_to_device_memory(Buffer buffer, StreamOrDevice s = {});

} // namespace mlx::core::allocator
