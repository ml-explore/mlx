// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <atomic>
#include <map>
#include <mutex>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/backend/common/buffer_cache.h"
#include "mlx/backend/metal/device.h"

namespace mlx::core::metal {

using allocator::Buffer;

class MetalAllocator : public allocator::Allocator {
  /** Allocator for Metal GPUs. */
 public:
  virtual Buffer malloc(size_t size) override;
  virtual void free(Buffer buffer) override;
  virtual size_t size(Buffer buffer) const override;
  virtual bool is_donatable(Buffer buffer) override;
  virtual int set_allocation_stream(int stream) override;
  virtual Buffer make_buffer(void* ptr, size_t size) override;
  virtual void release(Buffer buffer) override;

  size_t get_active_memory() {
    std::unique_lock lk(mutex_);
    return active_memory_;
  };
  size_t get_peak_memory() {
    std::unique_lock lk(mutex_);
    return peak_memory_;
  };
  void reset_peak_memory() {
    std::unique_lock lk(mutex_);
    peak_memory_ = 0;
  };
  size_t get_cache_memory() {
    std::unique_lock lk(mutex_);
    return buffer_cache_.cache_size();
  };
  bool over_memory_limit() {
    return over_memory_limit_.load(std::memory_order_relaxed);
  }
  size_t set_cache_limit(size_t limit);
  size_t set_memory_limit(size_t limit);
  size_t get_memory_limit();
  size_t set_wired_limit(size_t limit);
  void clear_cache();
  void retain_buffer(MTL::Buffer* buffer, int stream);
  void release_buffers(
      const SmallUnorderedSet<MTL::Buffer*, 0>& buffers,
      int stream);

 private:
  struct BufferUse {
    std::unordered_map<int, size_t> streams;
    bool released{false};
  };

  void cache_pending_buffer(MTL::Buffer* buffer, const BufferUse& use);
  void remove_pending_buffer(MTL::Buffer* buffer, const BufferUse& use);

  // The size of allocations which go on the heap until it is full. This size
  // is chosen because it is the actual minimum size of a buffer allocated from
  // the heap, a heap can have at most heap.size() / 256 buffers.
  static constexpr int small_size_ = 256;
  static constexpr int heap_size_ = 1 << 20;

  MetalAllocator(Device& d);
  ~MetalAllocator();

  void update_over_memory_limit() {
    over_memory_limit_.store(
        active_memory_ > block_limit_, std::memory_order_relaxed);
  }

  friend MetalAllocator& allocator();

  MTL::Device* device_;

  NS::SharedPtr<MTL::Heap> heap_;
  ResidencySets& residency_sets_;

  // Caching allocator
  BufferCache<MTL::Buffer> buffer_cache_;
  std::unordered_map<MTL::Buffer*, BufferUse> buffer_uses_;
  std::unordered_map<int, std::multimap<size_t, MTL::Buffer*>> pending_buffers_;

  // Allocation stats
  size_t block_limit_;
  size_t gc_limit_;
  size_t active_memory_{0};
  size_t peak_memory_{0};
  size_t max_pool_size_;
  size_t wired_limit_{0};
  size_t num_resources_{0};
  size_t resource_limit_{0};
  std::atomic<bool> over_memory_limit_{false};

  std::mutex mutex_;
};

MetalAllocator& allocator();

} // namespace mlx::core::metal
