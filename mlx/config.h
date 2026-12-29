// Copyright © 2026 Apple Inc.

#pragma once

#include "mlx/api.h"

#include <list>
#include <string>
#include <vector>

namespace mlx::core::config {

MLX_API void update(const char* name, int val);
MLX_API int get(const char* name, int default_val);

using ConfigDict = std::vector<std::pair<std::string, int>>;

class MLX_API ScopedUpdate {
 public:
  ScopedUpdate(ConfigDict configs);
  ScopedUpdate(const ScopedUpdate& other);
  ~ScopedUpdate();

 private:
  std::list<ConfigDict>::iterator it_;
};

inline ScopedUpdate scoped_update(ConfigDict configs) {
  return ScopedUpdate(std::move(configs));
}

using ConfigHandler = int (*)(const char* name, int default_val);

MLX_API void register_config_handler(ConfigHandler handler);

// Only used by very frequently accessed configs.
enum CachedConfig {
  MLX_MAX_OPS_PER_BUFFER,
  MLX_MAX_MB_PER_BUFFER,
  MLX_MAX_SIZE_PER_BUFFER,
  MLX_ENABLE_TF32,
  NUM_CACHED_CONFIGS,
};
MLX_API int get_cached(CachedConfig key, const char* name, int default_val);
MLX_API void clear_cached_configs();

} // namespace mlx::core::config
