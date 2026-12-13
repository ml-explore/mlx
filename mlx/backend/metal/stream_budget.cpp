// Copyright © 2026 Apple Inc.

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_map>

#include <fmt/format.h>

#include "mlx/backend/metal/stream_budget.h"

namespace mlx::core::metal {

namespace {

struct Registry {
  std::mutex mtx;
  std::unordered_map<int, std::weak_ptr<StreamBudget>> budgets;
};

Registry& registry() {
  static auto* r = new Registry();
  return *r;
}

// Number of streams with a budget.
std::atomic n_limited{0};

} // namespace

StreamBudget::~StreamBudget() {
  if (limited_) {
    n_limited--;
  }
}

void StreamBudget::set(double budget, double period) {
  std::lock_guard lk(mtx_);
  if (!limited_.exchange(true)) {
    n_limited++;
  }
  budget_ = budget;
  period_ = period;
  used_ = 0.0;
  window_start_ = Clock::now();
  window_buffers_ = 0;
  cv_.notify_all();
}

void StreamBudget::clear() {
  std::lock_guard lk(mtx_);
  if (limited_.exchange(false)) {
    n_limited--;
  }
  used_ = 0.0;
  cv_.notify_all();
}

void StreamBudget::reset() {
  std::lock_guard lk(mtx_);
  if (!limited_) {
    return;
  }
  auto now = Clock::now();
  end_windows(now);
  used_ = std::max(used_ - budget_, 0.0);
  window_start_ = now;
  window_buffers_ = 0;
  cv_.notify_all();
}

double StreamBudget::usage() {
  std::lock_guard lk(mtx_);
  return usage_;
}

void StreamBudget::end_windows(Clock::time_point now) {
  double elapsed = std::chrono::duration<double>(now - window_start_).count();
  double n = std::floor(elapsed / period_);
  if (n >= 1) {
    used_ = std::max(used_ - n * budget_, 0.0);
    window_start_ += std::chrono::round<Clock::duration>(
        std::chrono::duration<double>(n * period_));
    window_buffers_ = 0;
  }
}

double StreamBudget::expected_op_time() const {
  return samples_ < kWarmupSamples ? kDefaultOpSeconds : mean_;
}

int StreamBudget::max_ops_locked(Clock::time_point now) {
  if (!limited_) {
    return kNoLimit;
  }
  if (budget_ == 0) {
    return 0;
  }
  end_windows(now);
  if (inflight_ >= kMaxInflight) {
    return 0;
  }
  double op_bound = samples_ < kWarmupSamples
      ? kDefaultOpSeconds
      : mean_ + kBoundK * std::sqrt(var_);
  double free = budget_ - used_ - reserved_;
  double ops = std::floor(free / op_bound);
  if (ops > 0) {
    // in case of int overflow
    return static_cast<int>(std::min(ops, (double)kNoLimit));
  }
  // The first buffer of a window can always start, so a stream with an op
  // larger than the budget still runs.
  if (window_buffers_ == 0 && inflight_ == 0 && used_ < budget_) {
    return 1;
  }
  return 0;
}

int StreamBudget::max_ops() {
  if (!limited_) {
    return kNoLimit;
  }
  std::lock_guard lk(mtx_);
  return max_ops_locked(Clock::now());
}

int StreamBudget::wait_for_ops() {
  std::unique_lock lk(mtx_);
  int ops;
  while ((ops = max_ops_locked(Clock::now())) == 0) {
    if (budget_ == 0) {
      cv_.wait(lk);
    } else {
      cv_.wait_until(
          lk, window_start_ + std::chrono::duration<double>(period_));
    }
  }
  return ops;
}

double StreamBudget::commit(int ops) {
  std::lock_guard lk(mtx_);
  inflight_++;
  window_buffers_++;
  double reserved = ops * expected_op_time();
  reserved_ += reserved;
  return reserved;
}

void StreamBudget::complete(
    double reserved,
    int ops,
    double gpu_start,
    double gpu_end,
    bool measured) {
  std::lock_guard lk(mtx_);
  inflight_ -= 1;
  reserved_ -= reserved;
  double charge;
  if (measured) {
    charge = std::max(gpu_end - std::max(gpu_start, last_gpu_end_), 0.0);
    last_gpu_end_ = std::max(last_gpu_end_, gpu_end);
    double x = (gpu_end - gpu_start) / ops;
    if (samples_ == 0) {
      mean_ = x;
    } else {
      double d = x - mean_;
      mean_ += kAlpha * d;
      var_ = (1 - kAlpha) * (var_ + kAlpha * d * d);
    }
    samples_ = std::min(samples_ + 1, kWarmupSamples);
  } else {
    // The GPU times include waits or are not valid, so use the estimate.
    charge = reserved;
  }
  used_ += charge;
  usage_ += charge;
  cv_.notify_all();
}

std::shared_ptr<StreamBudget> make_stream_budget(int index) {
  auto budget = std::make_shared<StreamBudget>();
  auto& r = registry();
  std::lock_guard lk(r.mtx);
  // Remove the entries of destroyed streams.
  std::erase_if(r.budgets, [](const auto& kv) { return kv.second.expired(); });
  r.budgets[index] = budget;
  return budget;
}

std::shared_ptr<StreamBudget> get_stream_budget(int index) {
  auto& r = registry();
  std::lock_guard lk(r.mtx);
  auto it = r.budgets.find(index);
  auto budget = it == r.budgets.end() ? nullptr : it->second.lock();
  if (!budget) {
    throw std::invalid_argument(
        fmt::format("There is no Stream(gpu, {}).", index));
  }
  return budget;
}

bool any_stream_budget() {
  return n_limited > 0;
}

} // namespace mlx::core::metal
