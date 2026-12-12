// Copyright © 2026 Apple Inc.

#pragma once

#include "mlx/random.h"

namespace mlx::core::random::detail {

// The key that the default key sequence of the calling thread splits next.
// This is not part of the C++ API: checkpoint swaps it so that recomputing a
// function draws the same random numbers as the first call.
struct DefaultKey {
  static const array& get() {
    return KeySequence::default_().key_;
  }
  static void set(array key) {
    KeySequence::default_().key_ = std::move(key);
  }
};

} // namespace mlx::core::random::detail
