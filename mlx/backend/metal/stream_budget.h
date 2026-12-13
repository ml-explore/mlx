// Copyright © 2026 Apple Inc.

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <limits>
#include <memory>
#include <mutex>

namespace mlx::core::metal {

class StreamBudget {
  using Clock = std::chrono::steady_clock;

 public:
  ~StreamBudget();

  void set(double budget, double period);
  void clear();
  void reset();
  double usage();

  // Max ops in a new command buffer. 0 means wait.
  int max_ops();
  // Wait until a new command buffer can start and return its max ops.
  int wait_for_ops();

  // Call when a command buffer with ops is committed. Return the reserved time.
  double commit(int ops);
  // Call when that command buffer completes. Set `measured` to false if its GPU
  // times include a wait or the buffer failed.
  void complete(
      double reserved,
      int ops,
      double gpu_start,
      double gpu_end,
      bool measured);

 private:
  static constexpr int kNoLimit = std::numeric_limits<int>::max();
  // One-sided Chebyshev: P(x >= mean + k * std) <= 1 / (1 + k^2) = 5%.
  static constexpr double kBoundK = 4.36;
  // Weight of a new sample in the running mean and variance.
  static constexpr double kAlpha = 0.1;
  // Samples needed before the measured time per op is used.
  static constexpr int kWarmupSamples = 5;
  // Time per op to use before there are enough samples.
  static constexpr double kDefaultOpSeconds = 30e-6;
  // Max command buffers of a limited stream on the GPU at once. A small cap
  // corrects a wrong time estimate sooner.
  static constexpr int kMaxInflight = 4;

  void end_windows(Clock::time_point now);
  int max_ops_locked(Clock::time_point now);
  double expected_op_time() const;

  std::mutex mtx_;
  std::condition_variable cv_;
  std::atomic<bool> limited_{false};
  double budget_{0.0};
  double period_{0.0};
  double used_{0.0};
  double reserved_{0.0};
  int inflight_{0};
  Clock::time_point window_start_;
  int window_buffers_{0};
  // GPU end time of the latest completed buffer. For measuring overlapping
  // buffers.
  double last_gpu_end_{0.0};
  double usage_{0.0};

  // Running mean and variance of the GPU time per op.
  double mean_{0.0};
  double var_{0.0};
  int samples_{0};
};

std::shared_ptr<StreamBudget> make_stream_budget(int index);
std::shared_ptr<StreamBudget> get_stream_budget(int index);
// Return true if a stream has a budget.
bool any_stream_budget();

} // namespace mlx::core::metal
