// Copyright © 2024 Apple Inc.

#include "mlx/backend/metal/event.h"
#include "mlx/scheduler.h"

#if defined(__SANITIZE_THREAD__)
#define MLX_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define MLX_TSAN 1
#endif
#endif

#ifdef MLX_TSAN
#include <sanitizer/tsan_interface.h>
#endif

namespace mlx::core {

///////////////////////////////////////////////////////////////////////////////
// EventImpl implementations
///////////////////////////////////////////////////////////////////////////////

namespace metal {

EventImpl::EventImpl(Device& d) {
  auto p = new_scoped_memory_pool();
  mtl_event_ = NS::TransferPtr(d.mtl_device()->newSharedEvent());
  if (!mtl_event_) {
    throw std::runtime_error(
        "[Event::Event] Failed to create Metal shared event.");
  }
}

EventImpl::~EventImpl() {
  auto p = new_scoped_memory_pool();
  mtl_event_.reset();
}

// TSan cannot see the ordering that the Metal shared event gives.
void EventImpl::wait(uint64_t value) {
  mtl_event_->waitUntilSignaledValue(value, -1); // never times out
#ifdef MLX_TSAN
  __tsan_acquire(this);
#endif
}

void EventImpl::signal(uint64_t value) {
#ifdef MLX_TSAN
  __tsan_release(this);
#endif
  mtl_event_->setSignaledValue(value);
}

} // namespace metal

///////////////////////////////////////////////////////////////////////////////
// Event implementations
///////////////////////////////////////////////////////////////////////////////

Event::Event(Stream stream) : stream_(stream) {
  event_ = std::make_shared<metal::EventImpl>(metal::device(stream.device));
}

void Event::wait() {
  check_error();
  cast<metal::EventImpl>().wait(value());
  check_error();
}

void Event::wait(Stream stream) {
  if (stream.device == Device::cpu) {
    scheduler::wait_event(stream, *this, [value = value()](Event& self) {
      self.cast<metal::EventImpl>().wait(value);
    });
  } else {
    auto& encoder = metal::get_command_encoder(stream);
    encoder.wait_event(*this, value());
  }
}

void Event::signal(Stream stream) {
  if (stream.device == Device::cpu) {
    scheduler::signal_event(stream, *this, [value = value()](Event& self) {
      self.cast<metal::EventImpl>().signal(value);
    });
  } else {
    auto& encoder = metal::get_command_encoder(stream);
    encoder.signal_event(*this, value());
  }
}

bool Event::is_signaled() const {
  auto& impl = cast<metal::EventImpl>();
  bool signaled = impl.mtl_event()->signaledValue() >= value();
#ifdef MLX_TSAN
  if (signaled) {
    __tsan_acquire(&impl);
  }
#endif
  return signaled;
}

std::atomic<Error*>& Event::error() {
  return cast<metal::EventImpl>().error();
}

} // namespace mlx::core
