// Copyright © 2025 Apple Inc.

#pragma once

#include "mlx/allocator.h"
#include "mlx/backend/common/buffer_cache.h"
#include "mlx/backend/cuda/cuda_utils.h"

#include <cuda_runtime.h>
#include <mutex>
#include <set>
#include <utility>

namespace mlx::core::cu {

class CommandEncoder;

using allocator::Buffer;

// Whether the host and all devices can access managed memory at the same time.
bool supports_managed_memory();

// Stores cuda-managed unified memory.
struct CudaBuffer {
  void* data;
  size_t size;
  int device; // -1 for managed
  // Set when another framework can use |data|. A move to unified memory then
  // keeps the old memory in |original| until this buffer is freed.
  bool shared;
  CudaBuffer* original;
};

class SmallSizePool {
 private:
  union Block {
    Block* next;
    CudaBuffer buf;
  };

  Block* buffer_{nullptr};
  void* data_{nullptr};
  Block* next_free_{nullptr};

 public:
  SmallSizePool();
  ~SmallSizePool();

  SmallSizePool(const SmallSizePool&) = delete;
  SmallSizePool& operator=(const SmallSizePool&) = delete;

  CudaBuffer* malloc();
  void free(CudaBuffer* buf);
  bool in_pool(CudaBuffer* buf);
};

class CudaAllocator : public allocator::Allocator {
 public:
  Buffer malloc(size_t size) override;
  Buffer malloc_async(size_t size, int device, cudaStream_t stream);
  void free(Buffer buffer, bool skip_cache) override;
  size_t size(Buffer buffer) const override;

  // Free a buffer that wraps memory of another framework.
  void release(Buffer buffer) override;

  // Replace the memory of |buf| with unified memory (managed memory or pinned
  // host memory), and copy the data over. Pass |stream| to copy asynchronously.
  void move_to_unified_memory(CudaBuffer& buf, cudaStream_t stream = nullptr);

  // Replace the memory of |buf| with memory on |device| and copy the data
  // over synchronously.
  void move_to_device_memory(CudaBuffer& buf, CommandEncoder& encoder);

  size_t get_active_memory() const;
  size_t get_peak_memory() const;
  void reset_peak_memory();
  size_t get_memory_limit();
  bool over_memory_limit();
  size_t set_memory_limit(size_t limit);
  size_t get_cache_memory() const;
  size_t set_cache_limit(size_t limit);
  void clear_cache();

 private:
  size_t memory_limit_locked();
  void free_cuda_buffer(CudaBuffer* buf);
  void* cuda_malloc_async(size_t size, int device, cudaStream_t stream);
  void
  cuda_free_async(void* data, int device = -1, cudaStream_t stream = nullptr);

  CudaAllocator();
  friend CudaAllocator& allocator();

  mutable std::mutex mutex_;
  size_t memory_limit_;
  size_t free_limit_;
  size_t total_memory_;
  size_t max_pool_size_;
  BufferCache<CudaBuffer> buffer_cache_;
  size_t active_memory_{0};
  size_t peak_memory_{0};
  std::vector<CudaStream> free_streams_;
  std::vector<cudaMemPool_t> mem_pools_;
  SmallSizePool scalar_pool_;
};

CudaAllocator& allocator();

allocator::Data malloc_async(size_t size, CommandEncoder& encoder);

} // namespace mlx::core::cu
