// Copyright © 2026 Apple Inc.

#include "mlx/config.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <shared_mutex>

namespace mlx::core::config {

namespace {

inline int get_env(const char* name, int default_val) {
  const char* str = std::getenv(name);
  if (!str) {
    return default_val;
  }
  return std::atoi(str);
}

inline auto config_get(ConfigDict& configs, const char* name) {
  for (auto it = configs.begin(); it != configs.end(); ++it) {
    if (it->first == name) {
      return it;
    }
  }
  return configs.end();
}

inline void config_update(ConfigDict& configs, const char* name, int val) {
  if (auto it = config_get(configs, name); it != configs.end()) {
    it->second = val;
    return;
  }
  configs.push_back({name, val});
}

auto& global_configs() {
  static std::tuple<ConfigDict, std::shared_mutex> configs_and_mtx;
  return configs_and_mtx;
}

auto& scoped_configs() {
  thread_local std::list<ConfigDict> configs = {{}}; // one item
  return configs;
}

struct CachedConfigs {
  std::array<std::pair<bool, int>, NUM_CACHED_CONFIGS> values{};
  uint64_t generation{0};
};
constinit thread_local CachedConfigs thread_cached;

auto& cached_configs() {
  return thread_cached.values;
}

auto& config_handler() {
  static ConfigHandler handler = nullptr;
  return handler;
}

constinit std::atomic<uint64_t> generation{0};

void refresh_thread_copies() {
  if (auto g = generation.load(std::memory_order_relaxed);
      g != thread_cached.generation) {
    thread_cached.generation = g;
    thread_cached.values.fill({});
    scoped_configs().back().clear();
  }
}

} // namespace

void update(const char* name, int val) {
  auto& [configs, mtx] = global_configs();
  std::unique_lock lock(mtx);
  config_update(configs, name, val);
  generation.fetch_add(1, std::memory_order_relaxed);
}

int get(const char* name, int default_val) {
  // First pass to the hook.
  if (auto& handler = config_handler()) {
    return handler(name, default_val);
  }
  refresh_thread_copies();
  // Then try scoped configs.
  auto& list = scoped_configs();
  for (auto& configs : list) {
    if (auto it = config_get(configs, name); it != configs.end()) {
      return it->second;
    }
  }
  // Then try global configs.
  auto& [configs, mtx] = global_configs();
  {
    std::shared_lock lock(mtx);
    if (auto it = config_get(configs, name); it != configs.end()) {
      list.back().push_back(*it); // copy to fast scoped configs
      return it->second;
    }
  }
  // Finally get from env.
  int val = get_env(name, default_val);
  list.back().push_back({name, val}); // copy to fast scoped configs
  clear_cached_configs();
  return val;
}

ScopedUpdate::ScopedUpdate(ConfigDict configs) {
  auto& list = scoped_configs();
  list.push_front(std::move(configs));
  it_ = list.begin();
  clear_cached_configs();
}

ScopedUpdate::ScopedUpdate(const ScopedUpdate& other) {
  auto& list = scoped_configs();
  list.push_front(*other.it_);
  it_ = list.begin();
  clear_cached_configs();
}

ScopedUpdate::~ScopedUpdate() {
  auto& list = scoped_configs();
  list.erase(it_);
  clear_cached_configs();
}

void register_config_handler(ConfigHandler handler) {
  config_handler() = handler;
}

int get_cached(CachedConfig key, const char* name, int default_val) {
  refresh_thread_copies();
  auto& configs = cached_configs();
  if (configs[key].first) {
    return configs[key].second;
  }
  int val = get(name, default_val);
  configs[key] = {true, val};
  return val;
}

void clear_cached_configs() {
  cached_configs().fill({});
}

} // namespace mlx::core::config
