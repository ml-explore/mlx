// Copyright © 2023-2024 Apple Inc.
#include "mlx/backend/metal/allocator.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/backend/metal/resident.h"
#include "mlx/memory.h"

#include <mach/mach.h>
#include <mach/vm_page_size.h>
#include <unistd.h>
#include <cassert>
#include <cstdlib>
#include <limits>

namespace mlx::core {

constexpr size_t resource_options =
    MTL::ResourceStorageModeShared | MTL::ResourceHazardTrackingModeUntracked;

namespace allocator {

Allocator& allocator() {
  return metal::allocator();
}

void* Buffer::raw_ptr() {
  if (!ptr_) {
    return nullptr;
  }
  auto* buf = static_cast<MTL::Buffer*>(ptr_);
  assert(buf->storageMode() != MTL::StorageModePrivate);
  return buf->contents();
}

bool can_reuse_alien_buffer(void* ptr) {
  if (!ptr) {
    return true;
  }
  auto* buf = static_cast<MTL::Buffer*>(ptr);
  return buf->storageMode() != MTL::StorageModePrivate;
}

void move_to_device_memory(Buffer, StreamOrDevice s) {}

} // namespace allocator

namespace metal {

MetalAllocator::MetalAllocator(Device& d)
    : device_(d.mtl_device()),
      residency_sets_(d.residency_sets()),
      buffer_cache_(
          vm_page_size,
          [](MTL::Buffer* buf) { return buf->length(); },
          [this](MTL::Buffer* buf) {
            if (!buf->heap()) {
              residency_sets_.erase(buf);
            }
            auto pool = metal::new_scoped_memory_pool();
            buf->release();
          }) {
  const auto& info = gpu::device_info(0);
  auto memsize = std::get<size_t>(info.at("memory_size"));
  auto max_rec_size =
      std::get<size_t>(info.at("max_recommended_working_set_size"));
  resource_limit_ = std::get<size_t>(info.at("resource_limit"));
  block_limit_ = std::min(1.5 * max_rec_size, 0.95 * memsize);
  gc_limit_ = std::min(static_cast<size_t>(0.95 * max_rec_size), block_limit_);
  max_pool_size_ = block_limit_;
  bool is_vm = std::get<std::string>(info.at("device_name")) ==
      "Apple Paravirtual device";
  if (is_vm) {
    return;
  }
  auto pool = metal::new_scoped_memory_pool();
  auto heap_desc = MTL::HeapDescriptor::alloc()->init()->autorelease();
  heap_desc->setResourceOptions(resource_options);
  heap_desc->setSize(heap_size_);
  heap_ = NS::TransferPtr(device_->newHeap(heap_desc));
  residency_sets_.insert(heap_.get());
}

MetalAllocator::~MetalAllocator() = default;

size_t MetalAllocator::set_cache_limit(size_t limit) {
  std::unique_lock lk(mutex_);
  std::swap(limit, max_pool_size_);
  return limit;
};

size_t MetalAllocator::set_memory_limit(size_t limit) {
  std::unique_lock lk(mutex_);
  std::swap(limit, block_limit_);
  skip_vm_checks_ = 0;
  update_over_memory_limit();
  gc_limit_ = std::min(
      block_limit_,
      static_cast<size_t>(0.95 * device_->recommendedMaxWorkingSetSize()));
  return limit;
};

size_t MetalAllocator::get_memory_limit() {
  std::unique_lock lk(mutex_);
  return block_limit_;
}

size_t MetalAllocator::set_wired_limit(size_t limit) {
  std::unique_lock lk(mutex_);
  std::swap(limit, wired_limit_);
  residency_sets_.resize(wired_limit_);
  return limit;
};

bool MetalAllocator::can_keep_cache(size_t required, size_t size) {
  if (required > block_limit_ || required - user_memory_ >= gc_limit_) {
    return false;
  }
  if (skip_vm_checks_) {
    --skip_vm_checks_;
    return false;
  }

  // Include resident file pages as well as the process footprint.
  task_vm_info_data_t info{};
  auto count = TASK_VM_INFO_COUNT;
  auto result = task_info(
      mach_task_self(),
      TASK_VM_INFO,
      reinterpret_cast<task_info_t>(&info),
      &count);
  if (result != KERN_SUCCESS ||
      info.phys_footprint + info.external >= gc_limit_) {
    // Under sustained pressure, retry once every 64 eligible misses.
    skip_vm_checks_ = 63;
    return false;
  }
  return info.phys_footprint + info.external < gc_limit_ - size;
}

Buffer MetalAllocator::malloc(size_t size) {
  // Metal doesn't like empty buffers
  if (size == 0) {
    return Buffer{nullptr};
  }

  // More helpful message if maximum buffer length is exceeded
  if (size > device_->maxBufferLength()) {
    std::ostringstream msg;
    msg << "[metal::malloc] Attempting to allocate " << size
        << " bytes which is greater than"
        << " the maximum allowed buffer size of " << device_->maxBufferLength()
        << " bytes.";
    throw std::runtime_error(msg.str());
  }

  // Align up memory
  if (size > vm_page_size) {
    size = vm_page_size * ((size + vm_page_size - 1) / vm_page_size);
  }

  // Try the cache
  std::unique_lock lk(mutex_);
  MTL::Buffer* buf = buffer_cache_.reuse_from_cache(size);
  if (!buf) {
    auto cache_size = buffer_cache_.cache_size();
    assert(active_memory_ <= std::numeric_limits<size_t>::max() - cache_size);
    assert(
        size <=
        std::numeric_limits<size_t>::max() - active_memory_ - cache_size);
    size_t mem_required = active_memory_ + cache_size + size;

    if (mem_required > gc_limit_ || num_resources_ >= resource_limit_) {
      auto reclaim =
          mem_required > gc_limit_ ? mem_required - gc_limit_ : cache_size;

      // User buffers can map large files with few resident pages. Keep up
      // to 128 MiB if only these buffers put us over the GC limit.
      const auto keep = std::min<size_t>(cache_size, 128 << 20);
      if (cache_size && reclaim > cache_size - keep &&
          num_resources_ < resource_limit_ &&
          can_keep_cache(mem_required, size)) {
        reclaim = cache_size - keep;
      }
      num_resources_ -= buffer_cache_.release_cached_buffers(reclaim);
    }

    // Allocate new buffer if needed
    if (num_resources_ >= resource_limit_) {
      std::ostringstream msg;
      msg << "[metal::malloc] Resource limit (" << resource_limit_
          << ") exceeded.";
      throw std::runtime_error(msg.str());
    }
    lk.unlock();
    if (size < small_size_ && heap_) {
      buf = heap_->newBuffer(size, resource_options);
    }
    if (!buf) {
      buf = device_->newBuffer(size, resource_options);
    }
    if (!buf) {
      std::ostringstream msg;
      msg << "[malloc] Unable to allocate " << size << " bytes.";
      throw std::runtime_error(msg.str());
    }
    lk.lock();
    num_resources_++;
    if (!buf->heap()) {
      residency_sets_.insert(buf);
    }
  }

  assert(buf->length() <= std::numeric_limits<size_t>::max() - active_memory_);
  active_memory_ += buf->length();
  peak_memory_ = std::max(peak_memory_, active_memory_);
  update_over_memory_limit();

  // Maintain the cache below the requested limit
  if (buffer_cache_.cache_size() > max_pool_size_) {
    num_resources_ -= buffer_cache_.release_cached_buffers(
        buffer_cache_.cache_size() - max_pool_size_);
  }

  Buffer buffer(static_cast<void*>(buf));
#ifndef NDEBUG
  track_allocation(buffer.raw_ptr(), size);
#endif
  return buffer;
}

void MetalAllocator::clear_cache() {
  std::unique_lock lk(mutex_);
  num_resources_ -= buffer_cache_.clear();
}

void MetalAllocator::free(Buffer buffer) {
  auto buf = static_cast<MTL::Buffer*>(buffer.ptr());
  if (buf == nullptr) {
    return;
  }

#ifndef NDEBUG
  untrack_allocation(buffer.raw_ptr());
#endif

  std::unique_lock lk(mutex_);
  assert(buf->length() <= active_memory_);
  active_memory_ -= buf->length();
  update_over_memory_limit();
  if (buffer_cache_.cache_size() < max_pool_size_ &&
      buffer_cache_.recycle_to_cache(buf)) {
    return;
  }
  --num_resources_;
  if (!buf->heap()) {
    residency_sets_.erase(buf);
  }
  lk.unlock();
  auto pool = metal::new_scoped_memory_pool();
  buf->release();
}

size_t MetalAllocator::size(Buffer buffer) const {
  if (const auto* p = buffer.ptr(); p) {
    return static_cast<const MTL::Buffer*>(p)->length();
  }
  return 0;
}

Buffer MetalAllocator::make_buffer(void* ptr, size_t size) {
  auto buf = device_->newBuffer(ptr, size, resource_options, nullptr);
  if (!buf) {
    return Buffer{nullptr};
  }
  // The caller owns this memory, so it is not wired. Wiring a file-backed
  // mapping would read the whole file and keep it in memory.
  std::unique_lock lk(mutex_);
  assert(buf->length() <= std::numeric_limits<size_t>::max() - active_memory_);
  user_memory_ += buf->length();
  active_memory_ += buf->length();
  update_over_memory_limit();
  peak_memory_ = std::max(peak_memory_, active_memory_);
  num_resources_++;
  return Buffer{static_cast<void*>(buf)};
}

void MetalAllocator::release(Buffer buffer) {
  auto buf = static_cast<MTL::Buffer*>(buffer.ptr());
  if (buf == nullptr) {
    return;
  }
  std::unique_lock lk(mutex_);
  assert(buf->length() <= active_memory_);
  assert(buf->length() <= user_memory_);
  user_memory_ -= buf->length();
  skip_vm_checks_ = 0;
  active_memory_ -= buf->length();
  update_over_memory_limit();
  num_resources_--;
  lk.unlock();
  auto pool = metal::new_scoped_memory_pool();
  buf->release();
}

MetalAllocator& allocator() {
  // By creating the |allocator_| on heap, the destructor of MetalAllocator
  // will not be called on exit and buffers in the cache will be leaked. This
  // can save some time at program exit.
  static MetalAllocator* allocator_ =
      new MetalAllocator(device(mlx::core::Device::gpu));
  return *allocator_;
}

} // namespace metal

namespace allocator {

bool over_memory_limit() {
  return metal::allocator().over_memory_limit();
}

} // namespace allocator

size_t set_cache_limit(size_t limit) {
  return metal::allocator().set_cache_limit(limit);
}
size_t set_memory_limit(size_t limit) {
  return metal::allocator().set_memory_limit(limit);
}
size_t get_memory_limit() {
  return metal::allocator().get_memory_limit();
}
size_t set_wired_limit(size_t limit) {
  if (limit > std::get<size_t>(
                  gpu::device_info(0).at("max_recommended_working_set_size"))) {
    throw std::invalid_argument(
        "[metal::set_wired_limit] Setting a wired limit larger than "
        "the maximum working set size is not allowed.");
  }
  return metal::allocator().set_wired_limit(limit);
}
size_t get_active_memory() {
  return metal::allocator().get_active_memory();
}
size_t get_peak_memory() {
  return metal::allocator().get_peak_memory();
}
void reset_peak_memory() {
  metal::allocator().reset_peak_memory();
}
size_t get_cache_memory() {
  return metal::allocator().get_cache_memory();
}
void clear_cache() {
  return metal::allocator().clear_cache();
}

} // namespace mlx::core
