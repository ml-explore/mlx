// Copyright © 2023-2024 Apple Inc.

#include <metal_math>

#include "mlx/backend/metal/kernels/utils.h"

constant bool forward [[function_constant(1)]];
constant bool traditional [[function_constant(2)]];
constant bool hs_transpose [[function_constant(3)]];

template <typename T>
void rope_single_impl(
    const device T* in,
    device T* out,
    constant const int& offset,
    const float inv_freq,
    constant const float& scale,
    constant const int64_t& stride,
    uint2 pos,
    uint2 grid) {
  float L = scale * static_cast<float>(offset);

  // Compute costheta, sintheta using precise range reduction for long context
  float theta = L * inv_freq;
  float costheta = metal::precise::cos(theta);
  float sintheta = metal::precise::sin(theta);

  // Compute the input and output indices
  uint index_1, index_2;
  if (traditional) {
    index_1 = 2 * pos.x + pos.y * stride;
    index_2 = index_1 + 1;
  } else {
    index_1 = pos.x + pos.y * stride;
    index_2 = index_1 + grid.x;
  }

  // Read and write the output
  float x1 = static_cast<float>(in[index_1]);
  float x2 = static_cast<float>(in[index_2]);
  float rx1;
  float rx2;
  if (forward) {
    rx1 = x1 * costheta - x2 * sintheta;
    rx2 = x1 * sintheta + x2 * costheta;
  } else {
    rx1 = x2 * sintheta + x1 * costheta;
    rx2 = x2 * costheta - x1 * sintheta;
  }
  out[index_1] = static_cast<T>(rx1);
  out[index_2] = static_cast<T>(rx2);
}

template <typename T>
[[kernel]] void rope_single(
    const device T* in [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant const int& offset,
    constant const float& scale,
    constant const int64_t& stride,
    constant const float* base [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]]) {
  rope_single_impl(in, out, offset, base[pos.x], scale, stride, pos, grid);
}

template <typename T>
[[kernel]] void rope_single_freqs(
    const device T* in [[buffer(0)]],
    device T* out [[buffer(1)]],
    constant const int& offset,
    constant const float& scale,
    constant const int64_t& stride,
    const device float* base [[buffer(5)]],
    uint2 pos [[thread_position_in_grid]],
    uint2 grid [[threads_per_grid]]) {
  rope_single_impl(in, out, offset, base[pos.x], scale, stride, pos, grid);
}

template <typename T, typename IdxT, int N = 1>
void rope_impl(
    const device T* in,
    device T* out,
    const device int* offset,
    const float inv_freq,
    constant const float& scale,
    constant const size_t strides[2],
    constant const size_t out_strides[2],
    constant const int& offset_stride,
    constant const int& n_head,
    uint3 pos,
    uint3 grid) {
  auto n_head_up = N * ((n_head + N - 1) / N);
  auto head_idx = static_cast<int>((pos.z * N) % n_head_up);
  auto batch_idx = (pos.z * N) / n_head_up;
  auto batch_offset = offset[batch_idx * offset_stride];
  float L = scale * static_cast<float>(pos.y + batch_offset);
  auto mat_idx = batch_idx * n_head + head_idx;

  // Compute costheta, sintheta using precise range reduction for long context
  float theta = L * inv_freq;
  float costheta = metal::precise::cos(theta);
  float sintheta = metal::precise::sin(theta);

  // Compute the input and output indices
  IdxT in_index_1;
  if (hs_transpose) {
    IdxT batch_stride = grid.y * IdxT(strides[1]);
    in_index_1 =
        batch_idx * batch_stride + pos.y * strides[1] + head_idx * strides[0];
  } else {
    in_index_1 = pos.y * IdxT(strides[1]) + mat_idx * IdxT(strides[0]);
  }
  IdxT in_index_2;
  IdxT out_index_1 =
      pos.y * IdxT(out_strides[1]) + mat_idx * IdxT(out_strides[0]);
  IdxT out_index_2;
  if (traditional) {
    in_index_1 += 2 * pos.x;
    in_index_2 = in_index_1 + 1;
    out_index_1 += 2 * pos.x;
    out_index_2 = out_index_1 + 1;
  } else {
    in_index_1 += pos.x;
    in_index_2 = in_index_1 + grid.x;
    out_index_1 += pos.x;
    out_index_2 = out_index_1 + grid.x;
  }

  // Read and write the output
  float x1 = static_cast<float>(in[in_index_1]);
  float x2 = static_cast<float>(in[in_index_2]);
  float rx1;
  float rx2;
  if (forward) {
    rx1 = x1 * costheta - x2 * sintheta;
    rx2 = x1 * sintheta + x2 * costheta;
  } else {
    rx1 = x2 * sintheta + x1 * costheta;
    rx2 = x2 * costheta - x1 * sintheta;
  }
  out[out_index_1] = static_cast<T>(rx1);
  out[out_index_2] = static_cast<T>(rx2);
}

template <typename T, typename IdxT, int N = 1>
[[kernel]] void rope(
    const device T* in [[buffer(0)]],
    device T* out [[buffer(1)]],
    const device int* offset [[buffer(2)]],
    constant const float& scale,
    constant const size_t strides[2],
    constant const size_t out_strides[2],
    constant const int& offset_stride,
    constant const int& n_head,
    constant const float* base [[buffer(8)]],
    uint3 pos [[thread_position_in_grid]],
    uint3 grid [[threads_per_grid]]) {
  rope_impl<T, IdxT, N>(
      in,
      out,
      offset,
      base[pos.x],
      scale,
      strides,
      out_strides,
      offset_stride,
      n_head,
      pos,
      grid);
}

template <typename T, typename IdxT, int N = 1>
[[kernel]] void rope_freqs(
    const device T* in [[buffer(0)]],
    device T* out [[buffer(1)]],
    const device int* offset [[buffer(2)]],
    constant const float& scale,
    constant const size_t strides[2],
    constant const size_t out_strides[2],
    constant const int& offset_stride,
    constant const int& n_head,
    const device float* base [[buffer(8)]],
    uint3 pos [[thread_position_in_grid]],
    uint3 grid [[threads_per_grid]]) {
  rope_impl<T, IdxT, N>(
      in,
      out,
      offset,
      base[pos.x],
      scale,
      strides,
      out_strides,
      offset_stride,
      n_head,
      pos,
      grid);
}

// Explicit template instantiations
#define instantiate_rope_single(type)                          \
  template [[host_name("rope_single_" #type)]] [[kernel]] void \
  rope_single<type>(                                           \
      const device type* in [[buffer(0)]],                     \
      device type* out [[buffer(1)]],                          \
      constant const int& offset,                              \
      constant const float& scale,                             \
      constant const int64_t& stride,                          \
      constant const float* base [[buffer(5)]],                \
      uint2 pos [[thread_position_in_grid]],                   \
      uint2 grid [[threads_per_grid]]);                        \
  template [[host_name("rope_single_freqs_" #type)]] [[kernel]] void \
  rope_single_freqs<type>(                                     \
      const device type* in [[buffer(0)]],                     \
      device type* out [[buffer(1)]],                          \
      constant const int& offset,                              \
      constant const float& scale,                             \
      constant const int64_t& stride,                          \
      const device float* base [[buffer(5)]],                  \
      uint2 pos [[thread_position_in_grid]],                   \
      uint2 grid [[threads_per_grid]]);

#define instantiate_rope_all(type, itype)                                  \
  template [[host_name("rope_" #type "_" #itype)]] [[kernel]] void          \
  rope<type, itype>(                                                       \
      const device type* in [[buffer(0)]],                                 \
      device type* out [[buffer(1)]],                                      \
      const device int* offset [[buffer(2)]],                              \
      constant const float& scale,                                         \
      constant const size_t strides[2],                                    \
      constant const size_t out_strides[2],                                \
      constant const int& offset_stride,                                   \
      constant const int& n_head,                                          \
      constant const float* base [[buffer(8)]],                            \
      uint3 pos [[thread_position_in_grid]],                               \
      uint3 grid [[threads_per_grid]]);                                    \
  template [[host_name("rope_freqs_" #type "_" #itype)]] [[kernel]] void    \
  rope_freqs<type, itype>(                                                 \
      const device type* in [[buffer(0)]],                                 \
      device type* out [[buffer(1)]],                                      \
      const device int* offset [[buffer(2)]],                              \
      constant const float& scale,                                         \
      constant const size_t strides[2],                                    \
      constant const size_t out_strides[2],                                \
      constant const int& offset_stride,                                   \
      constant const int& n_head,                                          \
      const device float* base [[buffer(8)]],                              \
      uint3 pos [[thread_position_in_grid]],                               \
      uint3 grid [[threads_per_grid]]);

instantiate_rope_single(float)
instantiate_rope_single(bfloat16_t)
instantiate_rope_single(half)

instantiate_rope_all(float, uint32_t)
instantiate_rope_all(bfloat16_t, uint32_t)
instantiate_rope_all(half, uint32_t)
instantiate_rope_all(float, uint64_t)
instantiate_rope_all(bfloat16_t, uint64_t)
instantiate_rope_all(half, uint64_t)
