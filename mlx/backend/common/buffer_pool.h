// Copyright © 2026 Apple Inc.

#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>

#include "mlx/array.h"
#include "mlx/backend/common/buffer_cache.h"

namespace mlx::core {

// Lets a stream reuse freed buffers that its pending work still uses. The
// backend must run the new writes after that work.
class BufferPool : public std::enable_shared_from_this<BufferPool> {
 public:
  struct Allocation;
  using Entries = std::multimap<size_t, std::weak_ptr<Allocation>>;

  // A buffer held by its array and by the pending work that uses it.
  struct Allocation {
    allocator::Data data;
    std::weak_ptr<BufferPool> pool;
    // The eval that wrote the buffer, or 0 if another stream can use it.
    uint64_t eval_id;
    // Made in add(), so that Deleter does not allocate.
    Entries::node_type entry;
  };

  // Get a freed buffer that fits and that `can_overwrite` accepts, or null.
  template <typename F>
  std::shared_ptr<Allocation>
  reuse(size_t size, size_t page_size, F&& can_overwrite) {
    std::lock_guard lock(mutex_);
    auto it = available_.lower_bound(size);
    while (it != available_.end() && buffer_fits(it->first, size, page_size)) {
      auto allocation = it->second.lock();
      if (allocation && !can_overwrite(allocation->data.buffer())) {
        ++it;
        continue;
      }
      auto entry = available_.extract(it++);
      if (allocation) {
        allocation->eval_id = eval_id_;
        allocation->entry = std::move(entry);
        return allocation;
      }
    }
    return nullptr;
  }

  // Add a new buffer.
  std::shared_ptr<Allocation> add(allocator::Data data) {
    const size_t size = allocator::allocator().size(data.buffer());
    auto allocation = std::make_shared<Allocation>(
        Allocation{std::move(data), weak_from_this(), eval_id_});
    Entries entries;
    allocation->entry = entries.extract(entries.emplace(size, allocation));
    return allocation;
  }

  static allocator::Data make_data(std::shared_ptr<Allocation> allocation) {
    auto buffer = allocation->data.buffer();
    return allocator::Data(
        buffer, Deleter{std::move(allocation)}, /* owned = */ true);
  }

  // Get the allocation if this stream wrote the array in this eval and did not
  // share it. Work that holds only the allocation, not the array data, lets the
  // stream donate the array and reuse its buffer.
  std::shared_ptr<Allocation> find(const array& a) const {
    auto* deleter = get_deleter(a);
    return deleter && deleter->allocation->eval_id == eval_id_
        ? deleter->allocation
        : nullptr;
  }

  // Take over the buffer of an array that this stream will write to.
  void adopt(const array& a) {
    if (auto* deleter = get_deleter(a);
        deleter && deleter->allocation->eval_id != eval_id_) {
      deleter->allocation->pool = weak_from_this();
      deleter->allocation->eval_id = eval_id_;
    }
  }

  // Let another stream use the array.
  void share(const array& a) {
    if (auto allocation = find(a)) {
      allocation->eval_id = 0;
    }
  }

  // Keep the buffer out of the pool. Return false if the deleter is not from
  // make_data().
  static bool disown(allocator::Deleter& deleter) {
    auto* pool_deleter = deleter.target<Deleter>();
    if (!pool_deleter) {
      return false;
    }
    pool_deleter->allocation->pool.reset();
    pool_deleter->allocation->data.disown();
    return true;
  }

  void start_new_eval() {
    eval_id_ = new_eval_id();
  }

  void remove_expired() {
    std::lock_guard lock(mutex_);
    std::erase_if(
        available_, [](const auto& entry) { return entry.second.expired(); });
  }

 private:
  // The deleter of the data from make_data(). It returns the buffer to the pool
  // if pending work still holds it, or else to the allocator.
  struct Deleter {
    std::shared_ptr<Allocation> allocation;

    void operator()(allocator::Buffer) {
      if (auto pool = allocation->pool.lock();
          pool && allocation.use_count() > 1) {
        std::lock_guard lock(pool->mutex_);
        pool->available_.insert(std::move(allocation->entry));
      }
      allocation.reset();
    }
  };

  static const Deleter* get_deleter(const array& a) {
    const auto& data = a.data_shared_ptr();
    return data ? data->deleter_.target<Deleter>() : nullptr;
  }

  static uint64_t new_eval_id() {
    static std::atomic<uint64_t> next{1};
    return next++;
  }

  // Unique for each stream and eval.
  uint64_t eval_id_{new_eval_id()};
  std::mutex mutex_;
  Entries available_;
};

} // namespace mlx::core
