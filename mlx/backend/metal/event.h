// Copyright © 2026 Apple Inc.

#include <atomic>
#include <cstdint>

#include "mlx/backend/metal/device.h"
#include "mlx/event.h"

namespace mlx::core::metal {

class EventImpl {
 public:
  EventImpl(Device& d);
  ~EventImpl();

  void wait(uint64_t value);
  bool wait(uint64_t value, uint64_t timeout_ms);
  void signal(uint64_t value);

  void set_deferred(uint64_t value) {
    uint64_t cur = deferred_value_.load(std::memory_order_relaxed);
    while (cur < value && !deferred_value_.compare_exchange_weak(cur, value)) {
    }
  }

  bool is_deferred(uint64_t value) const {
    return deferred_value_.load(std::memory_order_acquire) >= value;
  }

  void latch_error(const Error& err) {
    if (auto msg = err.message(); msg && !snapshot_error_.valid()) {
      snapshot_error_.set_message(std::move(msg));
      error_.store(&snapshot_error_, std::memory_order_release);
    }
  }

  auto& error() {
    return error_;
  }

  auto* mtl_event() const {
    return mtl_event_.get();
  }

 private:
  // All streams outlive events so pointers would be always valid.
  std::atomic<Error*> error_;
  Error snapshot_error_;
  std::atomic<uint64_t> deferred_value_{0};

  NS::SharedPtr<MTL::SharedEvent> mtl_event_;
};

} // namespace mlx::core::metal
