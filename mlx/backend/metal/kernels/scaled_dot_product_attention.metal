#include <metal_stdlib>

// clang-format off
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/sdpa_blocked.h"
#include "mlx/backend/metal/kernels/sdpa_vector.h"

using namespace metal;

instantiate_kernel(
    "sdpa_blocked_scale_copy_bfloat16",
    sdpa_blocked_scale_copy,
    bfloat16_t)
instantiate_kernel(
    "sdpa_blocked_scale_copy_float16",
    sdpa_blocked_scale_copy,
    float16_t)
instantiate_kernel(
    "sdpa_blocked_causal_mask_bfloat16",
    sdpa_blocked_causal_mask,
    bfloat16_t)
instantiate_kernel(
    "sdpa_blocked_causal_mask_float16",
    sdpa_blocked_causal_mask,
    float16_t)

// SDPA vector instantiations
#define instantiate_sdpa_vector_aggregation(type, value_dim) \
  instantiate_kernel(                                        \
      "sdpa_vector_2pass_2_" #type "_" #value_dim,           \
      sdpa_vector_2pass_2,                                   \
      type,                                                  \
      value_dim)

#define instantiate_sdpa_vector(type, qk_dim, value_dim)       \
  instantiate_kernel(                                          \
      "sdpa_vector_" #type "_" #qk_dim "_" #value_dim,         \
      sdpa_vector,                                             \
      type,                                                    \
      qk_dim,                                                  \
      value_dim)                                               \
  instantiate_kernel(                                          \
      "sdpa_vector_2pass_1_" #type "_" #qk_dim "_" #value_dim, \
      sdpa_vector_2pass_1,                                     \
      type,                                                    \
      qk_dim,                                                  \
      value_dim)

#define instantiate_sdpa_vector_gqa(type, qk_dim, value_dim, g, hpt)      \
  instantiate_kernel(                                                     \
      "sdpa_vector_2pass_1_gqa_" #g "_" #type "_" #qk_dim "_" #value_dim, \
      sdpa_vector_2pass_1_gqa,                                            \
      type,                                                               \
      qk_dim,                                                             \
      value_dim,                                                          \
      g,                                                                  \
      hpt)

#define instantiate_sdpa_vector_heads(type)      \
  instantiate_sdpa_vector(type, 64, 64)          \
  instantiate_sdpa_vector(type, 96, 64)          \
  instantiate_sdpa_vector(type, 96, 96)          \
  instantiate_sdpa_vector(type, 128, 128)        \
  instantiate_sdpa_vector(type, 192, 128)        \
  instantiate_sdpa_vector(type, 192, 192)        \
  instantiate_sdpa_vector(type, 256, 256)        \
  instantiate_sdpa_vector(type, 512, 512)        \
  instantiate_sdpa_vector_gqa(type, 64, 64, 8, 8)     \
  instantiate_sdpa_vector_gqa(type, 128, 128, 8, 4)   \
  instantiate_sdpa_vector_gqa(type, 128, 128, 12, 4)  \
  instantiate_sdpa_vector_gqa(type, 128, 128, 16, 2)  \
  instantiate_sdpa_vector_aggregation(type, 64)  \
  instantiate_sdpa_vector_aggregation(type, 96)  \
  instantiate_sdpa_vector_aggregation(type, 128) \
  instantiate_sdpa_vector_aggregation(type, 192) \
  instantiate_sdpa_vector_aggregation(type, 256) \
  instantiate_sdpa_vector_aggregation(type, 512)

instantiate_sdpa_vector_heads(float)
instantiate_sdpa_vector_heads(bfloat16_t)
instantiate_sdpa_vector_heads(float16_t)

#define instantiate_sdpa_vector_tk1(type, dim)                     \
  instantiate_kernel(                                              \
      "sdpa_vector_2pass_1_" #type "_" #dim "_" #dim "_tk1",      \
      sdpa_vector_2pass_1,                                         \
      type,                                                        \
      dim,                                                         \
      dim,                                                         \
      1)

instantiate_sdpa_vector_tk1(float16_t, 256)
instantiate_sdpa_vector_tk1(bfloat16_t, 256)
instantiate_sdpa_vector_tk1(float, 192)
instantiate_sdpa_vector_tk1(float, 256)
instantiate_sdpa_vector_tk1(float16_t, 512)
instantiate_sdpa_vector_tk1(bfloat16_t, 512)
instantiate_sdpa_vector_tk1(float, 512)

#define instantiate_sdpa_split_reduce(type, value_dim) \
  instantiate_kernel(                                  \
      "sdpa_split_reduce_" #type "_" #value_dim,       \
      sdpa_split_reduce,                               \
      type,                                            \
      value_dim)

#define instantiate_sdpa_split_reduce_heads(type) \
  instantiate_sdpa_split_reduce(type, 64)         \
  instantiate_sdpa_split_reduce(type, 72)         \
  instantiate_sdpa_split_reduce(type, 80)         \
  instantiate_sdpa_split_reduce(type, 96)         \
  instantiate_sdpa_split_reduce(type, 128)        \
  instantiate_sdpa_split_reduce(type, 192)        \
  instantiate_sdpa_split_reduce(type, 256)

instantiate_sdpa_split_reduce_heads(float)
instantiate_sdpa_split_reduce_heads(bfloat16_t)
instantiate_sdpa_split_reduce_heads(float16_t)
// clang-format on
