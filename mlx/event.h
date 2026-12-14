// Copyright © 2024 Apple Inc.
#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>

#include "mlx/error.h"
#include "mlx/stream.h"

namespace mlx::core {

class Event {
 public:
  Event() {};
  explicit Event(Stream stream);

  // Wait for the event to be signaled at its current value
  void wait();

  // Wait in the given stream for the event to be signaled at its current value
  void wait(Stream stream);

  // Signal the event at its current value in the given stream
  void signal(Stream stream);

  // Check if the event has been signaled at its current value
  bool is_signaled() const;

  // Associate an error to the event
  void set_error(Error& err) {
    error().store(&err);
  }

  // Snapshot an error into the event so it outlives stream error clearing
  void latch_error(const Error& err);

  // Get the error associated with the event
  Error* load_error() const {
    if (!valid()) {
      return nullptr;
    }
    return error().load();
  }

  // Throw the associated error without clearing it so shared readers observe it
  void check_error() {
    if (auto* p = load_error(); p) {
      if (auto msg = p->message()) {
        throw std::runtime_error(*msg);
      }
    }
  }

  // Check if the event is valid
  bool valid() const {
    return event_ != nullptr;
  }

  uint64_t value() const {
    return value_;
  }

  void set_value(uint64_t v) {
    value_ = v;
  }

  const Stream& stream() const {
    if (!valid()) {
      throw std::runtime_error(
          "[Event::stream] Cannot access stream on invalid event.");
    }
    return stream_;
  }

  template <typename T>
  auto& cast() const {
    return *static_cast<T*>(event_.get());
  }

 private:
  std::atomic<Error*>& error();

  const std::atomic<Error*>& error() const {
    return const_cast<Event*>(this)->error();
  }

  // Default constructed stream should never be used
  // since the event is not yet valid
  Stream stream_{0, Device::cpu};
  std::shared_ptr<void> event_{nullptr};
  uint64_t value_{0};
};

} // namespace mlx::core
