// Copyright © 2025 Apple Inc.
#pragma once

#include "mlx/backend/cuda/ptx.cuh"
#include "mlx/backend/cuda/quantized/mxfp8_quantize.cuh"
#include "mlx/backend/cuda/quantized/nvfp4_quantize.cuh"
#include "mlx/backend/cuda/vector_types.cuh"
#include "mlx/dtype_utils.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cutlass/float8.h>
#include <cutlass/numeric_conversion.h>

constexpr float F8E4M3_MAX = 448.0f;
constexpr float F4E2M1_MAX = 6.0f;
constexpr size_t TMA_SHMEM_ALIGNMENT = 128;
constexpr size_t BUFFS_NUM = 2;

namespace mlx::core {
namespace cu {

template <int bits>
struct Dequantize {
  __device__ float operator()(uint8_t x) {
    if constexpr (bits == 8) {
      return float(*(cutlass::float_e4m3_t*)(&x));
    } else {
      return float(*(cutlass::float_e2m1_t*)(&x));
    }
  }
};

template <typename T>
__device__ __forceinline__ void absmax_x2(T& out, const T& x1, const T& x2) {
  if constexpr (
      (std::is_same<T, __nv_bfloat162>::value) ||
      (std::is_same<T, __half2>::value)) {
    T a = x1;
    T b = x2;
    out = __hmax2(__habs2(a), __habs2(b));
  } else if constexpr (std::is_same<T, float2>::value) {
    float2 a = x1;
    float2 b = x2;
    out.x = fmaxf(fabsf(a.x), fabsf(b.x));
    out.y = fmaxf(fabsf(a.y), fabsf(b.y));
  }
}

__device__ __forceinline__ float exp2f_rcp_f32(uint8_t biased_exp) {
  if (biased_exp == 255) {
    return __int_as_float(0x7fffffff);
  }
  if (biased_exp == 254) {
    return __int_as_float(0x00400000);
  }
  return __int_as_float(static_cast<uint32_t>(254 - biased_exp) << 23);
}

__device__ __forceinline__ void copy_2d_to_shared(
    void* dst,
    const CUtensorMap* tensor_map,
    uint32_t tile_x,
    uint32_t tile_y,
    uint32_t num_bytes,
    uint64_t* barrier,
    const bool is_master_thread) {
#if defined(CUTE_ARCH_TMA_SM90_ENABLED)
  if (is_master_thread) {
    // Arrive and tell how many bytes are expected
    ptx::mbarrier_arrive_expect_tx(barrier, num_bytes);
    // Initiate bulk tensor copy
    ptx::cp_async_bulk_tensor_2d_global_to_shared(
        dst, tensor_map, tile_x, tile_y, barrier);
  } else {
    // Other threads just arrive
    ptx::mbarrier_arrive(barrier);
  }
#endif // defined(CUTE_ARCH_TMA_SM90_ENABLED)
}

namespace cg = cooperative_groups;

template <typename T, int group_size, int bits, bool use_mx_scale, bool USE_SR>
__global__ void fp_quantize_dequantize(
    T* w,
    T* out,
    size_t size,
    float* global_scale = nullptr) {
  const bool use_global_scale = global_scale != nullptr;
  const float scale_enc =
      use_global_scale ? (F8E4M3_MAX * F4E2M1_MAX) / *global_scale : 1.0f;
  const float inv_scale_enc = use_global_scale ? 1.0f / scale_enc : 1.0f;

  using Tx2 = Vector2_t<T>;
  uint32_t rbits = 0; // reserved bits for future use

  size_t thread_idx = cg::this_grid().thread_rank();
  size_t base_idx = thread_idx * group_size;

  if (base_idx >= size) {
    return;
  }

  auto w_tile = load_vector<group_size, T>(w, thread_idx);
  float scale_dec_b = 0.0f;

  Tx2 amax_2x = Tx2{0.0f, 0.0f};

#pragma unroll
  for (int i = 0; i < group_size; i += 2) {
    auto pair = Tx2{w_tile[i], w_tile[i + 1]};
    absmax_x2<Tx2>(amax_2x, amax_2x, pair);
  }

  scale_dec_b = static_cast<float>(
      max(fabsf(static_cast<float>(amax_2x.x)),
          fabsf(static_cast<float>(amax_2x.y))));

  scale_dec_b /= bits == 4 ? F4E2M1_MAX : F8E4M3_MAX;
  scale_dec_b *= scale_enc;
  // Convert to mx scale or nv scale
  using ScaleType = std::conditional_t<
      use_mx_scale,
      cutlass::float_ue8m0_t,
      cutlass::float_e4m3_t>;
  auto s = ScaleType(scale_dec_b);
  float scale_enc_b = scale_enc / float(s);
  float scale_dec = float(s) * inv_scale_enc;
  AlignedVector<T, group_size> w_hat;

#pragma unroll
  for (int i = 0; i < group_size / 8; i++) {
    auto& w = *reinterpret_cast<cutlass::Array<T, 8>*>(&w_tile[i * 8]);
    cutlass::NumericArrayConverter<float, T, 8> fp32_t;
    auto scaled = fp32_t(w) * scale_enc_b;
    cutlass::Array<float, 8> dq;
    if constexpr (bits == 8) {
      cutlass::NumericArrayConverter<cutlass::float_e4m3_t, float, 8> fp8_fp32;
      auto quant = fp8_fp32(scaled);
      cutlass::NumericArrayConverter<float, cutlass::float_e4m3_t, 8> fp32_fp8;
      dq = fp32_fp8(quant);
    } else {
      cutlass::NumericArrayConverter<cutlass::float_e2m1_t, float, 8> fp4_fp32;
      auto quant = fp4_fp32(scaled);
      cutlass::NumericArrayConverter<float, cutlass::float_e2m1_t, 8> fp32_fp4;
      dq = fp32_fp4(quant);
    }
    cutlass::NumericArrayConverter<T, float, 8> t_fp32;
    *reinterpret_cast<cutlass::Array<T, 8>*>(&w_hat[i * 8]) =
        t_fp32(dq * scale_dec);
  }
  store_vector<group_size>(out, thread_idx, w_hat);
}

template <typename T, int group_size, int bits, bool use_mx_scale, bool USE_SR>
__global__ void fp_quantize_rowwise(
    T* w,
    uint8_t* out,
    uint8_t* scales,
    size_t size,
    float* global_scale = nullptr) {
  // NVFP4 conversion:
  // Global encode scale: (448 × 6) / *global_scale
  // Per-block decode scale: S_dec_b = (block_amax / 6) × S_enc → stored as FP8
  // E4M3 Per-block encode scale: S_enc_b = S_enc / S_dec_b
  const bool use_global_scale = global_scale != nullptr;
  const float scale_enc =
      use_global_scale ? (F8E4M3_MAX * F4E2M1_MAX) / *global_scale : 1.0f;

  using Tx2 = Vector2_t<T>;
  using Tx4 = Vector4_t<T>;
  uint32_t rbits = 0; // reserved bits for future use

  size_t thread_idx = cg::this_grid().thread_rank();
  size_t base_idx = thread_idx * group_size;

  if (base_idx >= size) {
    return;
  }

  auto w_tile = load_vector<group_size, T>(w, thread_idx);
  float scale_dec_b = 0.0f;

  Tx2 amax_2x = Tx2{0.0f, 0.0f};

#pragma unroll
  for (int i = 0; i < group_size; i += 2) {
    auto pair = Tx2{w_tile[i], w_tile[i + 1]};
    absmax_x2<Tx2>(amax_2x, amax_2x, pair);
  }

  scale_dec_b = static_cast<float>(
      max(fabsf(static_cast<float>(amax_2x.x)),
          fabsf(static_cast<float>(amax_2x.y))));

  scale_dec_b /= bits == 4 ? F4E2M1_MAX : F8E4M3_MAX;
  scale_dec_b *= scale_enc;
  // Convert to mx scale or nv scale
  using ScaleType = std::conditional_t<
      use_mx_scale,
      cutlass::float_ue8m0_t,
      cutlass::float_e4m3_t>;
  auto s = ScaleType(scale_dec_b);
  uint8_t q_scale = s.storage;
  float scale_enc_b =
      use_mx_scale ? exp2f_rcp_f32(q_scale) : (scale_enc / float(s));

  scales[thread_idx] = q_scale;
  constexpr int elem_per_byte = bits == 8 ? 1 : 2;
  AlignedVector<uint8_t, group_size / elem_per_byte> quantized;

#pragma unroll
  for (int i = 0; i < group_size / 4; i++) {
    Tx4 w_Tx4 = *reinterpret_cast<Tx4*>(&w_tile[i * 4]);
    if constexpr (bits == 8) {
      uint32_t quantized_val =
          scale_cvt_Tx4_to_fp8x4<T, USE_SR>(w_Tx4, scale_enc_b, rbits);
      *reinterpret_cast<uint32_t*>(&quantized[i * 4]) = quantized_val;
    } else {
      uint16_t quantized_val =
          scale_cvt_Tx4_to_fp4x4<T, USE_SR>(w_Tx4, scale_enc_b, rbits);
      *reinterpret_cast<uint16_t*>(&quantized[i * 2]) = quantized_val;
    }
  }
  store_vector<group_size / elem_per_byte>(out, thread_idx, quantized);
}

// Two lanes cooperate on each 32-element MX block (16 elements = 32B per lane).
template <typename T, int bits, int BLOCKS_PER_LANE>
__global__ void __launch_bounds__(256) fp_quantize_rowwise_mx(
    const uint4* __restrict__ input,
    uint8_t* __restrict__ out,
    uint8_t* __restrict__ scales,
    const int64_t num_blocks) {
  using Tx2 = Vector2_t<T>;
  using Tx4 = Vector4_t<T>;
  constexpr int LANES_PER_BLOCK = 2;
  constexpr int BLOCKS_PER_WARP = 32 / LANES_PER_BLOCK;
  constexpr float inv_max =
      (bits == 4) ? (1.0f / F4E2M1_MAX) : (1.0f / F8E4M3_MAX);

  const int lane = threadIdx.x & 31;
  const int warp_in_cta = threadIdx.x >> 5;
  const int block_in_warp = lane >> 1;
  const int half = lane & 1;
  const int64_t warp_id = static_cast<int64_t>(blockIdx.x) * 8 + warp_in_cta;
  const int64_t first_block = warp_id * (BLOCKS_PER_WARP * BLOCKS_PER_LANE);

  uint4 in_vecs[BLOCKS_PER_LANE][2];

#pragma unroll
  for (int u = 0; u < BLOCKS_PER_LANE; ++u) {
    const int64_t b = first_block + u * BLOCKS_PER_WARP + block_in_warp;
    if (b < num_blocks) {
      const uint4* p = input + b * 4 + half * 2;
      in_vecs[u][0] = __ldg(p);
      in_vecs[u][1] = __ldg(p + 1);
    } else {
      in_vecs[u][0] = make_uint4(0, 0, 0, 0);
      in_vecs[u][1] = make_uint4(0, 0, 0, 0);
    }
  }

#pragma unroll
  for (int u = 0; u < BLOCKS_PER_LANE; ++u) {
    const int64_t b = first_block + u * BLOCKS_PER_WARP + block_in_warp;
    const bool live = b < num_blocks;

    // Balanced depth-3 absmax tree over 8 pairs.
    const Tx2* pairs = reinterpret_cast<const Tx2*>(in_vecs[u]);
    Tx2 l0[4], l1[2], half_amax;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      absmax_x2(l0[i], pairs[2 * i], pairs[2 * i + 1]);
    }
    absmax_x2(l1[0], l0[0], l0[1]);
    absmax_x2(l1[1], l0[2], l0[3]);
    absmax_x2(half_amax, l1[0], l1[1]);

    uint32_t half_bits = reinterpret_cast<const uint32_t&>(half_amax);
    uint32_t other_bits = __shfl_xor_sync(0xFFFFFFFFu, half_bits, 1);
    Tx2 other_amax, block_amax_2x;
    reinterpret_cast<uint32_t&>(other_amax) = other_bits;
    absmax_x2(block_amax_2x, half_amax, other_amax);

    if (!live) {
      continue;
    }

    float amax = fmaxf(
        fabsf(static_cast<float>(block_amax_2x.x)),
        fabsf(static_cast<float>(block_amax_2x.y)));
    uint8_t q_scale = cutlass::float_ue8m0_t(amax * inv_max).storage;
    if (half == 0) {
      scales[b] = q_scale;
    }

    float r = exp2f_rcp_f32(q_scale);
    const Tx4* x4s = reinterpret_cast<const Tx4*>(in_vecs[u]);
    if constexpr (bits == 8) {
      uint32_t q[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        q[i] = scale_cvt_Tx4_to_fp8x4<T, false>(x4s[i], r, 0);
      }
      reinterpret_cast<uint4*>(out + b * 32 + half * 16)[0] =
          make_uint4(q[0], q[1], q[2], q[3]);
    } else {
      uint16_t q[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        q[i] = scale_cvt_Tx4_to_fp4x4<T, false>(x4s[i], r, 0);
      }
      uint32_t lo =
          static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
      uint32_t hi =
          static_cast<uint32_t>(q[2]) | (static_cast<uint32_t>(q[3]) << 16);
      reinterpret_cast<uint2*>(out + b * 16 + half * 8)[0] = make_uint2(lo, hi);
    }
  }
}

// Tile-mapped rowwise MX quantization with fused GEMM scale swizzling.
// Each CTA handles one 128x128 tile (128 rows x 4 MX blocks = one 512B swizzled
// scale tile), writing all 32 uint4 scale words contiguously with zero smem.
template <typename T, int bits>
__global__ void __launch_bounds__(256) fp_quantize_rowwise_mx_swizzled(
    const uint4* __restrict__ input,
    uint8_t* __restrict__ out,
    uint8_t* __restrict__ scales,
    const int64_t M,
    const int64_t K) {
  using Tx2 = Vector2_t<T>;
  using Tx4 = Vector4_t<T>;
  constexpr float inv_max =
      (bits == 4) ? (1.0f / F4E2M1_MAX) : (1.0f / F8E4M3_MAX);

  const int r0 = threadIdx.x >> 3; // 0..31
  const int lane_in_row = threadIdx.x & 7; // 0..7 (4 blocks x 2 halves)
  const int64_t tile_k = static_cast<int64_t>(blockIdx.x);
  const int64_t tile_m = static_cast<int64_t>(blockIdx.y);
  const int64_t num_tiles_k = static_cast<int64_t>(gridDim.x);
  const int64_t in_row_stride_u4 = K >> 3;
  const int64_t out_row_stride = (bits == 8) ? K : (K >> 1);
  const int64_t out_col_base = (bits == 8) ? (tile_k << 7) : (tile_k << 6);

  uint32_t packed_r[4];

#pragma unroll
  for (int r1 = 0; r1 < 4; ++r1) {
    const int64_t row = (tile_m << 7) + (r1 << 5) + r0;
    const bool live = row < M;

    uint4 v0 = make_uint4(0, 0, 0, 0);
    uint4 v1 = make_uint4(0, 0, 0, 0);
    if (live) {
      const uint4* p =
          input + row * in_row_stride_u4 + (tile_k << 4) + (lane_in_row << 1);
      v0 = __ldg(p);
      v1 = __ldg(p + 1);
    }

    uint4 in_vec[2] = {v0, v1};
    const Tx2* pairs = reinterpret_cast<const Tx2*>(in_vec);
    Tx2 l0[4], l1[2], half_amax;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      absmax_x2(l0[i], pairs[2 * i], pairs[2 * i + 1]);
    }
    absmax_x2(l1[0], l0[0], l0[1]);
    absmax_x2(l1[1], l0[2], l0[3]);
    absmax_x2(half_amax, l1[0], l1[1]);

    uint32_t half_bits = reinterpret_cast<const uint32_t&>(half_amax);
    uint32_t other_bits = __shfl_xor_sync(0xFFFFFFFFu, half_bits, 1);
    Tx2 other_amax, block_amax_2x;
    reinterpret_cast<uint32_t&>(other_amax) = other_bits;
    absmax_x2(block_amax_2x, half_amax, other_amax);

    uint8_t q_scale = 0;
    if (live) {
      float amax = fmaxf(
          fabsf(static_cast<float>(block_amax_2x.x)),
          fabsf(static_cast<float>(block_amax_2x.y)));
      q_scale = cutlass::float_ue8m0_t(amax * inv_max).storage;
    }

    // All 32 lanes participate in warp shuffles; lane_in_row == 0 collects 4B.
    uint32_t s0 = static_cast<uint32_t>(q_scale);
    uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 2);
    uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 4);
    uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 6);
    packed_r[r1] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);

    if (live) {
      float r = exp2f_rcp_f32(q_scale);
      const Tx4* x4s = reinterpret_cast<const Tx4*>(in_vec);
      if constexpr (bits == 8) {
        uint32_t q[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          q[i] = scale_cvt_Tx4_to_fp8x4<T, false>(x4s[i], r, 0);
        }
        reinterpret_cast<uint4*>(
            out + row * out_row_stride + out_col_base + (lane_in_row << 4))[0] =
            make_uint4(q[0], q[1], q[2], q[3]);
      } else {
        uint16_t q[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          q[i] = scale_cvt_Tx4_to_fp4x4<T, false>(x4s[i], r, 0);
        }
        uint32_t lo =
            static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
        uint32_t hi =
            static_cast<uint32_t>(q[2]) | (static_cast<uint32_t>(q[3]) << 16);
        reinterpret_cast<uint2*>(
            out + row * out_row_stride + out_col_base + (lane_in_row << 3))[0] =
            make_uint2(lo, hi);
      }
    }
  }

  if (lane_in_row == 0) {
    const int64_t tile_idx = tile_m * num_tiles_k + tile_k;
    reinterpret_cast<uint4*>(scales + (tile_idx << 9))[r0] =
        make_uint4(packed_r[0], packed_r[1], packed_r[2], packed_r[3]);
  }
}

template <
    typename T,
    int bits,
    bool USE_SR,
    int THREADS_PER_BLOCK,
    int COLS_PER_BLOCK,
    int ROWS_PER_BLOCK,
    bool SWIZZLE_SCALES>
__global__ void __launch_bounds__(THREADS_PER_BLOCK)
    fp_quantize_columnwise_mx_tma(
        const __grid_constant__ CUtensorMap tensor_map_input,
        const __grid_constant__ CUtensorMap tensor_map_output,
        uint8_t* __restrict__ scales,
        const size_t rows,
        const size_t cols) {
#if defined(CUTE_ARCH_TMA_SM90_ENABLED)
  using Tx2 = Vector2_t<T>;
  using Tx4 = Vector4_t<T>;

  constexpr size_t TILE_M = 32;
  constexpr size_t TILE_K = COLS_PER_BLOCK;
  constexpr size_t STEPS = ROWS_PER_BLOCK / TILE_M;
  constexpr int elem_per_byte = (bits == 8) ? 1 : 2;
  constexpr size_t OUT_ROW_BYTES = ROWS_PER_BLOCK / elem_per_byte;
  static_assert(OUT_ROW_BYTES == 128);
  constexpr float inv_max =
      (bits == 4) ? (1.0f / F4E2M1_MAX) : (1.0f / F8E4M3_MAX);

  const auto block_idx = cg::this_thread_block().group_index();
  const auto idx_in_block = cg::this_thread_block().thread_index();
  const int tidx = idx_in_block.x;
  const bool is_master = (tidx == 0);

  const size_t block_offset_col = block_idx.x * COLS_PER_BLOCK;
  const size_t block_offset_row = block_idx.y * ROWS_PER_BLOCK;

  constexpr size_t BUFF_ELEMS = TILE_M * TILE_K;
  constexpr uint32_t tile_bytes = static_cast<uint32_t>(BUFF_ELEMS * sizeof(T));

  __shared__ alignas(128) T in_smem[BUFF_ELEMS * BUFFS_NUM];
  __shared__ alignas(128) uint8_t out_smem[TILE_K * OUT_ROW_BYTES];
  __shared__ alignas(16) uint32_t scales_smem[SWIZZLE_SCALES ? 128 : 1];
  __shared__ alignas(8) uint64_t mbar[STEPS];

  T thread_data[TILE_M];
  uint8_t thread_scales[STEPS];
#pragma unroll
  for (size_t i = 0; i < STEPS; ++i) {
    thread_scales[i] = 0;
  }

  uint32_t rbits = 0;
  const size_t scale_stride = rows / TILE_M;
  const size_t global_col = block_offset_col + tidx;
  const size_t row_swz = static_cast<size_t>(tidx & 7);

  if (is_master) {
#pragma unroll
    for (int iter = 0; iter < STEPS; ++iter) {
      ptx::mbarrier_init(&mbar[iter], THREADS_PER_BLOCK);
    }
    ptx::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  if (block_offset_row < rows) {
    copy_2d_to_shared(
        &in_smem[0],
        &tensor_map_input,
        static_cast<uint32_t>(block_offset_col),
        static_cast<uint32_t>(block_offset_row),
        tile_bytes,
        &mbar[0],
        is_master);
  }

  size_t valid_steps = 0;

#pragma unroll
  for (size_t step = 0; step < STEPS; ++step) {
    const size_t global_row = block_offset_row + step * TILE_M;
    if (global_row >= rows) {
      break;
    }
    valid_steps = step + 1;

    const size_t buff = step % BUFFS_NUM;
    const size_t next_step = step + 1;
    const size_t next_row_offset = block_offset_row + next_step * TILE_M;

    if (next_step < STEPS && next_row_offset < rows) {
      const size_t next_buff = next_step % BUFFS_NUM;
      copy_2d_to_shared(
          &in_smem[next_buff * BUFF_ELEMS],
          &tensor_map_input,
          static_cast<uint32_t>(block_offset_col),
          static_cast<uint32_t>(next_row_offset),
          tile_bytes,
          &mbar[next_step],
          is_master);
    }

    ptx::fence_proxy_async_shared_cta();
    ptx::mbarrier_wait_parity(&mbar[step], 0);

    const size_t buff_offset = buff * BUFF_ELEMS;
#pragma unroll
    for (int row = 0; row < TILE_M; ++row) {
      thread_data[row] = in_smem[buff_offset + row * TILE_K + tidx];
    }
    __syncthreads();

    const Tx2* pairs = reinterpret_cast<const Tx2*>(thread_data);
    Tx2 l0[8], l1[4], l2[2], amax_2x;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      absmax_x2(l0[i], pairs[2 * i], pairs[2 * i + 1]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      absmax_x2(l1[i], l0[2 * i], l0[2 * i + 1]);
    }
    absmax_x2(l2[0], l1[0], l1[1]);
    absmax_x2(l2[1], l1[2], l1[3]);
    absmax_x2(amax_2x, l2[0], l2[1]);

    float scale = fmaxf(
                      fabsf(static_cast<float>(amax_2x.x)),
                      fabsf(static_cast<float>(amax_2x.y))) *
        inv_max;
    uint8_t q_scale = cutlass::float_ue8m0_t(scale).storage;
    if (global_col < cols) {
      thread_scales[step] = q_scale;
    }

    float inv_scale = exp2f_rcp_f32(q_scale);
    constexpr int GROUPS = TILE_M / 4;
    const size_t row_base = static_cast<size_t>(tidx) * OUT_ROW_BYTES;
    if constexpr (bits == 8) {
      uint32_t q[GROUPS];
#pragma unroll
      for (int j = 0; j < GROUPS; ++j) {
        Tx4 w_Tx4 = *reinterpret_cast<Tx4*>(&thread_data[j * 4]);
        q[j] = cu::scale_cvt_Tx4_to_fp8x4<T, USE_SR>(w_Tx4, inv_scale, rbits);
      }
      const size_t c0 = (step * 2) ^ row_swz;
      const size_t c1 = (step * 2 + 1) ^ row_swz;
      *reinterpret_cast<uint4*>(&out_smem[row_base + c0 * 16]) =
          make_uint4(q[0], q[1], q[2], q[3]);
      *reinterpret_cast<uint4*>(&out_smem[row_base + c1 * 16]) =
          make_uint4(q[4], q[5], q[6], q[7]);
    } else {
      uint16_t q[GROUPS];
#pragma unroll
      for (int j = 0; j < GROUPS; ++j) {
        Tx4 w_Tx4 = *reinterpret_cast<Tx4*>(&thread_data[j * 4]);
        q[j] = cu::scale_cvt_Tx4_to_fp4x4<T, USE_SR>(w_Tx4, inv_scale, rbits);
      }
      uint32_t w0 = static_cast<uint32_t>(q[0]) |
          (static_cast<uint32_t>(q[1]) << 16);
      uint32_t w1 = static_cast<uint32_t>(q[2]) |
          (static_cast<uint32_t>(q[3]) << 16);
      uint32_t w2 = static_cast<uint32_t>(q[4]) |
          (static_cast<uint32_t>(q[5]) << 16);
      uint32_t w3 = static_cast<uint32_t>(q[6]) |
          (static_cast<uint32_t>(q[7]) << 16);
      const size_t c = step ^ row_swz;
      *reinterpret_cast<uint4*>(&out_smem[row_base + c * 16]) =
          make_uint4(w0, w1, w2, w3);
    }
  }

  // Launch TMA store first, then write scales while TMA S2G is in flight.
  __syncthreads();
  ptx::fence_proxy_async_shared_cta();
  __syncthreads();

  if (is_master && valid_steps > 0) {
    const uint32_t out_x =
        static_cast<uint32_t>(block_offset_row / elem_per_byte);
    const uint32_t out_y = static_cast<uint32_t>(block_offset_col);
    ptx::cp_async_bulk_tensor_2d_shared_to_global(
        reinterpret_cast<const uint64_t*>(&tensor_map_output),
        out_x,
        out_y,
        reinterpret_cast<uint64_t*>(&out_smem[0]));
    ptx::cp_async_bulk_commit_group();
  }

  if constexpr (SWIZZLE_SCALES) {
    static_assert(COLS_PER_BLOCK == 128);
    constexpr size_t SCALE_TILES = STEPS / 4;
    const size_t num_tiles_k = (scale_stride + 3) / 4;
    const size_t tile_k_base = block_offset_row / 128;
    const size_t swz_word_idx =
        static_cast<size_t>((tidx & 31) * 4 + (tidx >> 5));
#pragma unroll
    for (size_t st = 0; st < SCALE_TILES; ++st) {
      const size_t tile_k = tile_k_base + st;
      if (tile_k >= num_tiles_k) {
        break;
      }
      uint32_t packed = static_cast<uint32_t>(thread_scales[st * 4 + 0]) |
          (static_cast<uint32_t>(thread_scales[st * 4 + 1]) << 8) |
          (static_cast<uint32_t>(thread_scales[st * 4 + 2]) << 16) |
          (static_cast<uint32_t>(thread_scales[st * 4 + 3]) << 24);
      scales_smem[swz_word_idx] = packed;
      __syncthreads();
      const size_t tile_off =
          ((static_cast<size_t>(block_idx.x) * num_tiles_k + tile_k) << 9);
      reinterpret_cast<uint32_t*>(scales + tile_off)[tidx] = scales_smem[tidx];
      if constexpr (SCALE_TILES > 1) {
        __syncthreads();
      }
    }
  } else if (global_col < cols && valid_steps > 0) {
    uint8_t* dst =
        scales + global_col * scale_stride + (block_offset_row / TILE_M);
    if (valid_steps == STEPS &&
        (reinterpret_cast<uintptr_t>(dst) % STEPS == 0)) {
      if constexpr (STEPS == 4) {
        *reinterpret_cast<uint32_t*>(dst) =
            *reinterpret_cast<const uint32_t*>(thread_scales);
      } else if constexpr (STEPS == 8) {
        *reinterpret_cast<uint64_t*>(dst) =
            *reinterpret_cast<const uint64_t*>(thread_scales);
      }
    } else {
      for (size_t s = 0; s < valid_steps; ++s) {
        dst[s] = thread_scales[s];
      }
    }
  }

  if (is_master && valid_steps > 0) {
    ptx::cp_async_bulk_wait_group_read<0>();
  }
  __syncthreads();
  if (is_master) {
#pragma unroll
    for (int iter = 0; iter < STEPS; ++iter) {
      ptx::mbarrier_invalidate(&mbar[iter]);
    }
  }
#endif // defined(CUTE_ARCH_TMA_SM90_ENABLED)
}

// TODO: add kernel with tma instructions
template <typename T, int group_size, int bits, bool use_mx_scale, bool USE_SR>
__global__ void fp_quantize_columnwise_fallback(
    T* w,
    uint8_t* out,
    uint8_t* scales,
    size_t size,
    int M,
    int K,
    float* global_scale = nullptr) {
  // Input: [M, K] with strides [1, M] (M-major)
  // Quantized output: [M, K/elem_per_byte] row-major (K-major)
  // Scales: [M, K/group_size] row-major (K-major)
  // Quantize along K (last dimension, groups of group_size elements)
  const bool use_global_scale = global_scale != nullptr;
  const float scale_enc =
      use_global_scale ? (F8E4M3_MAX * F4E2M1_MAX) / *global_scale : 1.0f;

  using Tx2 = Vector2_t<T>;
  using Tx4 = Vector4_t<T>;
  uint32_t rbits = 0;

  auto block_idx = cg::this_thread_block().group_index();
  auto idx_in_block = cg::this_thread_block().thread_index();

  constexpr int BLOCK_X = 16;
  constexpr int BLOCK_Y = 32;
  constexpr int elem_per_byte = (bits == 8) ? 1 : 2;
  constexpr int bytes_per_group = group_size / elem_per_byte;

  constexpr int rows_per_block = BLOCK_X;
  constexpr int cols_per_block = BLOCK_Y * group_size;
  constexpr int local_cols = cols_per_block / elem_per_byte;
  constexpr int bytes_per_block = rows_per_block * local_cols;

  constexpr int SMEM_PAD = 4;
  constexpr int padded_local_cols = local_cols + SMEM_PAD;

  auto tidx = idx_in_block.x;
  auto tidy = idx_in_block.y;

  int num_col_blocks = (K + cols_per_block - 1) / cols_per_block;
  auto bidx = block_idx.x % num_col_blocks;
  auto bidy = block_idx.x / num_col_blocks;

  T thread_data[group_size];

  __shared__ uint8_t quantized_smem[rows_per_block * padded_local_cols];
  __shared__ uint8_t scales_smem[BLOCK_X][BLOCK_Y + SMEM_PAD];

  int row_base = bidy * rows_per_block + tidx;
  int col_base = bidx * cols_per_block + tidy * group_size;

  bool valid = (row_base < M) && (col_base + group_size <= K);
  if (valid) {
#pragma unroll
    for (int i = 0; i < group_size; i++) {
      auto index = row_base + (col_base + i) * M;
      thread_data[i] = w[index];
    }

    // Compute scale
    Tx2 amax_2x = Tx2{0.0f, 0.0f};
#pragma unroll
    for (int r = 0; r < group_size; r += 2) {
      auto pair = Tx2{thread_data[r], thread_data[r + 1]};
      absmax_x2<Tx2>(amax_2x, amax_2x, pair);
    }
    float scale_dec_b =
        max(fabsf(static_cast<float>(amax_2x.x)),
            fabsf(static_cast<float>(amax_2x.y)));
    scale_dec_b /= bits == 4 ? F4E2M1_MAX : F8E4M3_MAX;
    scale_dec_b *= scale_enc;
    // Convert to mx scale or nv scale
    using ScaleType = std::conditional_t<
        use_mx_scale,
        cutlass::float_ue8m0_t,
        cutlass::float_e4m3_t>;
    auto s = ScaleType(scale_dec_b);
    float scale_enc_b = scale_enc / float(s);
    scales_smem[tidx][tidy] = s.storage;

    int shared_idx = tidx * padded_local_cols + tidy * bytes_per_group;

#pragma unroll
    for (int j = 0; j < group_size / 4; j++) {
      Tx4 w_Tx4 = *reinterpret_cast<Tx4*>(&thread_data[j * 4]);
      if constexpr (bits == 8) {
        uint32_t quantized_val =
            scale_cvt_Tx4_to_fp8x4<T, USE_SR>(w_Tx4, scale_enc_b, rbits);
        *reinterpret_cast<uint32_t*>(&quantized_smem[shared_idx + j * 4]) =
            quantized_val;
      } else {
        uint16_t quantized_val =
            scale_cvt_Tx4_to_fp4x4<T, USE_SR>(w_Tx4, scale_enc_b, rbits);
        *reinterpret_cast<uint16_t*>(&quantized_smem[shared_idx + j * 2]) =
            quantized_val;
      }
    }
  }
  __syncthreads();

  int output_cols = K / elem_per_byte;
  int num_groups_per_row = K / group_size;
  int linear_tid = tidx + tidy * BLOCK_X;
  // Write back quantized values
#pragma unroll
  for (int i = linear_tid; i < bytes_per_block; i += BLOCK_X * BLOCK_Y) {
    int local_row = i / local_cols;
    int local_col = i % local_cols;

    int global_row = bidy * rows_per_block + local_row;
    int global_col = bidx * local_cols + local_col;

    if (global_row < M && global_col < output_cols) {
      int physical_idx = local_row * padded_local_cols + local_col;
      out[global_row * output_cols + global_col] = quantized_smem[physical_idx];
    }
  }
  // Write back scales
  constexpr int num_scales = BLOCK_X * BLOCK_Y;
#pragma unroll
  for (int i = linear_tid; i < num_scales; i += BLOCK_X * BLOCK_Y) {
    int local_row = i / BLOCK_Y;
    int local_col = i % BLOCK_Y;

    int global_row = bidy * BLOCK_X + local_row;
    int global_col = bidx * BLOCK_Y + local_col;

    if (global_row < M && global_col < num_groups_per_row) {
      scales[global_row * num_groups_per_row + global_col] =
          scales_smem[local_row][local_col];
    }
  }
}

template <typename T, int group_size, int bits, bool use_mx_scale>
__global__ void fp_dequantize(
    const uint8_t* w,
    const uint8_t* scales,
    T* out,
    size_t size,
    float* global_scale = nullptr) {
  auto block_size = cg::this_thread_block().dim_threads();
  auto block_idx = cg::this_thread_block().group_index();
  auto idx_in_block = cg::this_thread_block().thread_index();

  auto tidx = block_idx.x * block_size.x + idx_in_block.x;
  auto tidy = block_idx.y * block_size.y + idx_in_block.y;

  auto grid_dim_x = cg::this_grid().dim_blocks().x * block_size.x;

  constexpr int pack_factor = bits == 8 ? 1 : 2;
  const bool use_global_scale = global_scale != nullptr;
  const float inv_scale_enc = use_mx_scale
      ? 1.0f
      : (use_global_scale ? (*global_scale) / (F8E4M3_MAX * F4E2M1_MAX) : 1.0f);
  size_t offset = tidx + grid_dim_x * size_t(tidy);
  size_t oindex = offset * pack_factor;

  if (oindex >= size) {
    return;
  }

  size_t gindex = oindex / group_size;
  using ScaleType = std::conditional_t<
      use_mx_scale,
      cutlass::float_ue8m0_t,
      cutlass::float_e4m3_t>;
  auto scale = float(((ScaleType*)(scales))[gindex]) * inv_scale_enc;

  out += oindex;

  uint32_t val = w[offset];
#pragma clang loop unroll(full)
  for (int i = 0; i < pack_factor; i++) {
    uint8_t d;
    if (bits == 4) {
      d = (val >> (bits * i)) & 0x0f;
    } else if (bits == 8) {
      d = val;
    }
    out[i] = static_cast<T>(scale * Dequantize<bits>{}(d));
  }
}

} // namespace cu
} // namespace mlx::core
