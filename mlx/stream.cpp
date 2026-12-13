// Copyright © 2026 Apple Inc.

#include "mlx/stream.h"
#include "mlx/backend/cpu/device_info.h"
#include "mlx/backend/cpu/eval.h"
#include "mlx/backend/gpu/device_info.h"
#include "mlx/backend/gpu/eval.h"

#include <array>
#include <cmath>
#include <map>
#include <optional>
#include <shared_mutex>

namespace mlx::core {

namespace {

auto& default_stream_storage(Device d) {
  // Each device has its own default stream in each thread.
  static thread_local auto default_streams = []() {
    std::array<std::vector<std::optional<Stream>>, 2> streams;
    streams[static_cast<size_t>(Device::cpu)].resize(cpu::device_count());
    streams[static_cast<size_t>(Device::gpu)].resize(gpu::device_count());
    return streams;
  }();
  return default_streams[static_cast<size_t>(d.type)].at(d.index);
}

auto& all_streams() {
  static std::tuple<std::vector<Stream>, std::shared_mutex> streams_and_mtx;
  return streams_and_mtx;
}

auto& thread_local_streams() {
  static std::tuple<std::vector<ThreadLocalStream>, std::mutex> streams_and_mtx;
  return streams_and_mtx;
}

} // namespace

Stream default_stream(Device d) {
  if (!gpu::is_available() && d.type == Device::gpu) {
    throw std::invalid_argument(
        "[default_stream] Cannot get gpu stream without gpu backend.");
  }
  auto& s = default_stream_storage(d);
  if (!s.has_value()) {
    s = new_stream(d.type);
  }
  return s.value();
}

std::optional<Stream> peek_default_stream(Device d) {
  return default_stream_storage(d);
}

void set_default_stream(Stream s) {
  if (!gpu::is_available() && s.device == Device::gpu) {
    throw std::invalid_argument(
        "[set_default_stream] Cannot set gpu stream without gpu backend.");
  }
  default_stream_storage(s.device) = s;
}

std::vector<Stream> get_streams() {
  auto& [streams, mtx] = all_streams();
  std::shared_lock lock(mtx);
  return streams;
}

Stream new_stream(Device d) {
  auto& [streams, mtx] = all_streams();
  std::unique_lock lock(mtx);
  int index = streams.size();
  auto& s = streams.emplace_back(index, d);
  if (d == Device::gpu) {
    gpu::new_stream(s);
  } else {
    cpu::new_stream(s);
  }
  return s;
}

Stream new_thread_unsafe_stream(Device d) {
  auto& [streams, mtx] = all_streams();
  std::unique_lock lock(mtx);
  int index = streams.size();
  auto& s = streams.emplace_back(index, d);
  if (d == Device::gpu) {
    gpu::new_thread_unsafe_stream(s);
  } else {
    cpu::new_thread_unsafe_stream(s);
  }
  return s;
}

ThreadLocalStream new_thread_local_stream(Device d) {
  auto& [streams, mtx] = thread_local_streams();
  std::lock_guard lock(mtx);
  int index = streams.size();
  return streams.emplace_back(index, d);
}

Stream stream_from_thread_local_stream(ThreadLocalStream tls) {
  static thread_local std::map<ThreadLocalStream, Stream> streams;
  auto it = streams.find(tls);
  if (it == streams.end()) {
    it = streams.emplace(tls, new_stream(tls.device)).first;
  }
  return it->second;
}

void set_stream_budget(Stream s, double budget_ms, double period_ms) {
  if (s.device != Device::gpu) {
    throw std::invalid_argument("[set_stream_budget] Expected a GPU stream.");
  }
  if (!std::isfinite(budget_ms) || budget_ms < 0) {
    throw std::invalid_argument(
        "[set_stream_budget] The budget must be finite and at least 0.");
  }
  if (!std::isfinite(period_ms) || period_ms <= 0) {
    throw std::invalid_argument(
        "[set_stream_budget] The period must be finite and above 0.");
  }
  if (budget_ms > period_ms) {
    throw std::invalid_argument(
        "[set_stream_budget] The budget must not exceed the period.");
  }
  gpu::set_stream_budget(s, budget_ms * 1e-3, period_ms * 1e-3);
}

void clear_stream_budget(Stream s) {
  if (s.device != Device::gpu) {
    throw std::invalid_argument("[clear_stream_budget] Expected a GPU stream.");
  }
  gpu::clear_stream_budget(s);
}

void reset_stream_budget(Stream s) {
  if (s.device != Device::gpu) {
    throw std::invalid_argument("[reset_stream_budget] Expected a GPU stream.");
  }
  gpu::reset_stream_budget(s);
}

double get_stream_usage(Stream s) {
  if (s.device != Device::gpu) {
    throw std::invalid_argument("[get_stream_usage] Expected a GPU stream.");
  }
  return gpu::get_stream_usage(s) * 1e3;
}

} // namespace mlx::core
