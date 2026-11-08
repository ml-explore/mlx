// Copyright © 2023-2024 Apple Inc.
#include "mlx/backend/metal/allocator.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/backend/metal/resident.h"
#include "mlx/memory.h"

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

namespace {
thread_local int allocation_stream = -1;
}

int MetalAllocator::set_allocation_stream(int stream) {
  return std::exchange(allocation_stream, stream);
}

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
  if (auto stream = pending_buffers_.find(allocation_stream);
      stream != pending_buffers_.end()) {
    auto it = stream->second.lower_bound(size);
    if (it != stream->second.end() &&
        it->first < std::min(2 * size, size + 2 * vm_page_size)) {
      auto* buf = it->second;
      stream->second.erase(it);
      if (stream->second.empty()) {
        pending_buffers_.erase(stream);
      }
      buffer_uses_.at(buf).released = false;
      return Buffer{buf};
    }
  }
  MTL::Buffer* buf = buffer_cache_.reuse_from_cache(size);
  if (!buf) {
    auto cache_size = buffer_cache_.cache_size();
    assert(active_memory_ <= std::numeric_limits<size_t>::max() - cache_size);
    assert(
        size <=
        std::numeric_limits<size_t>::max() - active_memory_ - cache_size);
    size_t mem_required = active_memory_ + cache_size + size;

    // If we have a lot of memory pressure try to reclaim memory from the cache
    if (mem_required >= gc_limit_ || num_resources_ >= resource_limit_) {
      num_resources_ -=
          buffer_cache_.release_cached_buffers(mem_required - gc_limit_);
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

  std::unique_lock lk(mutex_);
  if (auto it = buffer_uses_.find(buf); it != buffer_uses_.end()) {
    it->second.released = true;
    cache_pending_buffer(buf, it->second);
    return;
  }
#ifndef NDEBUG
  untrack_allocation(buffer.raw_ptr());
#endif
  assert(buf->length() <= active_memory_);
  active_memory_ -= buf->length();
  update_over_memory_limit();
  if (buffer_cache_.cache_size() < max_pool_size_) {
    buffer_cache_.recycle_to_cache(buf);
  } else {
    num_resources_--;
    if (!buf->heap()) {
      residency_sets_.erase(buf);
    }
    lk.unlock();
    auto pool = metal::new_scoped_memory_pool();
    buf->release();
  }
}

bool MetalAllocator::is_donatable(Buffer buffer) {
  std::lock_guard lk(mutex_);
  auto it = buffer_uses_.find(static_cast<MTL::Buffer*>(buffer.ptr()));
  return it == buffer_uses_.end() ||
      (it->second.streams.size() == 1 &&
       it->second.streams.begin()->first == allocation_stream);
}

void MetalAllocator::cache_pending_buffer(
    MTL::Buffer* buffer,
    const BufferUse& use) {
  if (use.released && use.streams.size() == 1) {
    pending_buffers_[use.streams.begin()->first].emplace(
        buffer->length(), buffer);
  }
}

void MetalAllocator::remove_pending_buffer(
    MTL::Buffer* buffer,
    const BufferUse& use) {
  if (!use.released || use.streams.size() != 1) {
    return;
  }
  auto stream = pending_buffers_.find(use.streams.begin()->first);
  auto& buffers = stream->second;
  auto [begin, end] = buffers.equal_range(buffer->length());
  auto it = std::find_if(begin, end, [buffer](const auto& entry) {
    return entry.second == buffer;
  });
  assert(it != end);
  buffers.erase(it);
  if (buffers.empty()) {
    pending_buffers_.erase(stream);
  }
}

void MetalAllocator::retain_buffer(MTL::Buffer* buffer, int stream) {
  std::lock_guard lk(mutex_);
  auto& use = buffer_uses_[buffer];
  assert(!use.released);
  ++use.streams[stream];
}

void MetalAllocator::release_buffers(
    const SmallUnorderedSet<MTL::Buffer*, 0>& buffers,
    int stream) {
  std::vector<MTL::Buffer*> released;
  {
    std::lock_guard lk(mutex_);
    for (auto* buffer : buffers) {
      auto it = buffer_uses_.find(buffer);
      auto& use = it->second;
      remove_pending_buffer(buffer, use);
      auto count = use.streams.find(stream);
      if (--count->second == 0) {
        use.streams.erase(count);
      }
      if (use.streams.empty()) {
        if (use.released) {
          released.push_back(buffer);
        }
        buffer_uses_.erase(it);
      } else {
        cache_pending_buffer(buffer, use);
      }
    }
  }
  for (auto* buffer : released) {
    free(Buffer{buffer});
  }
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
