// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <algorithm>
#include <charconv>
#include <type_traits>

#include "mlx/array.h"
#include "mlx/backend/metal/device.h"
#include "mlx/primitives.h"

namespace mlx::core {

MLX_API std::string type_to_name(const Dtype& t);
MLX_API std::string type_to_name(const array& a);

// Compute the grid and block dimensions, check backend/common/utils.h for docs.
MTL::Size get_block_dims(int dim0, int dim1, int dim2, int pow2 = 10);
MTL::Size get_2d_grid_dims(const Shape& shape, const Strides& strides);
MTL::Size
get_2d_grid_dims(const Shape& shape, const Strides& strides, size_t divisor);

// Metal silently truncates a grid dimension past UINT32_MAX threads, so a
// launch of n_groups threadgroups along x is split into several dispatches
// that each fit. bind(first_group) is called before every dispatch to set
// whatever that slice needs, such as buffer offsets or a starting index. The
// slice size is kept a multiple of 16 groups so buffer offsets stay aligned.
// grid_y and grid_z are passed through unchanged to every dispatch.
template <typename F>
void dispatch_threadgroups_in_slices(
    metal::CommandEncoder& compute_encoder,
    int64_t n_groups,
    size_t group_size,
    F&& bind,
    size_t grid_y = 1,
    size_t grid_z = 1) {
  const int64_t max_groups =
      static_cast<int64_t>(UINT32_MAX / group_size) & ~int64_t(15);
  const MTL::Size group_dims(group_size, 1, 1);
  for (int64_t start = 0; start < n_groups; start += max_groups) {
    const int64_t groups = std::min(max_groups, n_groups - start);
    bind(start);
    compute_encoder.dispatch_threads(
        MTL::Size(groups * group_size, grid_y, grid_z), group_dims);
  }
}

inline NS::String* make_string(std::ostringstream& os) {
  std::string string = os.str();
  return NS::String::string(string.c_str(), NS::UTF8StringEncoding);
}

inline void debug_set_stream_queue_label(MTL::CommandQueue* queue, int index) {
#ifdef MLX_METAL_DEBUG
  std::ostringstream label;
  label << "Stream " << index;
  queue->setLabel(make_string(label));
#endif
}

inline void debug_set_primitive_buffer_label(
    MTL::CommandBuffer* command_buffer,
    Primitive& primitive) {
#ifdef MLX_METAL_DEBUG
  std::ostringstream label;
  if (auto cbuf_label = command_buffer->label(); cbuf_label) {
    label << cbuf_label->utf8String();
  }
  label << primitive.name();
  command_buffer->setLabel(make_string(label));
#endif
}

template <typename T>
constexpr bool is_numeric_except_char = std::is_arithmetic_v<T> &&
    !std::is_same_v<T, char> && !std::is_same_v<T, signed char> &&
    !std::is_same_v<T, unsigned char> && !std::is_same_v<T, wchar_t>;

// For small int concat optimization
template <typename T>
constexpr bool is_concatable_int = is_numeric_except_char<T> &&
    std::is_integral_v<T> && !std::is_same_v<T, bool>;

// Force inline macro
#define MLX_MTL_INLINE __attribute__((always_inline)) inline

// Base case for fold expression
template <typename T>
MLX_MTL_INLINE void concatenate_base(std::string& acc, const T& first) {
  if constexpr (is_numeric_except_char<T>) {
    acc += std::to_string(first);
  } else {
    acc += first;
  }
}

// Writing concatenate as fold expression
template <typename... Args>
MLX_MTL_INLINE void concatenate(std::string& acc, const Args&... args) {
  (concatenate_base(acc, args), ...);
}

// Optimization for small integers (with less than 6 digits)
template <typename T>
MLX_MTL_INLINE void concatenate_small_base(std::string& acc, const T& first) {
  if constexpr (is_concatable_int<T>) {
    char buf[8];
    auto res = std::to_chars(buf, buf + sizeof(buf), first);

    // Error checking only in debug mode
#ifdef MLX_METAL_DEBUG
    if (res.ec != std::errc()) {
      std::ostringstream msg;
      msg << "concatenate_small_int expects ints with <6 digits but got "
          << first << " instead.";
      throw std::runtime_error(msg.str());
    }
#endif // MLX_METAL_DEBUG

    acc.append(buf, res.ptr - buf);

  } else if constexpr (is_numeric_except_char<T>) {
    acc += std::to_string(first);
  } else {
    acc += first;
  }
}

// Optimized concat for ints smaller than 6 digits only
template <typename... Args>
MLX_MTL_INLINE void concatenate_small_int(
    std::string& acc,
    const Args&... args) {
  (concatenate_small_base(acc, args), ...);
}

inline int get_work_per_thread(Dtype dtype) {
  return std::max(1, 8 / dtype.size());
}
inline int get_work_per_thread(Dtype dtype, size_t size) {
  constexpr size_t wpt_threshold = 1 << 16;
  return size < wpt_threshold ? 1 : std::max(1, 8 / dtype.size());
}

inline size_t ceildiv(size_t n, size_t m) {
  return (n + m - 1) / m;
}

inline void check_kernel_threadgroup_size(
    const MTL::ComputePipelineState* kernel,
    MTL::Size group_dims,
    const std::string& name) {
  auto max_size = kernel->maxTotalThreadsPerThreadgroup();
  auto requested_size = group_dims.width * group_dims.height * group_dims.depth;

  if (max_size < requested_size) {
    std::ostringstream msg;
    msg << "Maximum threads per threadgroup is " << max_size
        << " but requested " << requested_size << " for kernel " << name << ".";
    throw std::runtime_error(msg.str());
  }
}

} // namespace mlx::core
