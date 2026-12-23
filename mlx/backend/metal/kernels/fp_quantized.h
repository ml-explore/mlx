// Copyright © 2025-2026 Apple Inc.

#include <metal_simdgroup>
#include <metal_stdlib>

#include "mlx/backend/metal/kernels/fp4.h"
#include "mlx/backend/metal/kernels/fp8.h"

constant bool align_M [[function_constant(200)]];
constant bool align_N [[function_constant(201)]];
constant bool align_K [[function_constant(202)]];

using namespace metal;

#define MLX_MTL_CONST static constant constexpr const

MLX_MTL_CONST int SIMD_SIZE = 32;
MLX_MTL_CONST int QUAD_SIZE = 4;

template <int wsize = 8, int bits = 4>
inline constexpr short get_pack_factor() {
  return wsize / bits;
}

template <int wsize = 8>
inline constexpr short get_bytes_per_pack() {
  return wsize / 8;
}

// The fp8 mode (group size 128) is block scaled: instead of one uint8 scale
// per group of a row it has one float scale per [group_size, group_size] tile
// of the matrix, so the scale of element (r, c) is
// scales[r / group_size, c / group_size].
template <int group_size>
MLX_MTL_CONST bool is_block_scaled = (group_size == 128);

template <int group_size>
using fp_scale_t =
    metal::conditional_t<is_block_scaled<group_size>, float, uint8_t>;

template <int group_size>
inline int scales_per_row(int size) {
  if constexpr (is_block_scaled<group_size>) {
    return (size + group_size - 1) / group_size;
  } else {
    return size / group_size;
  }
}

template <int group_size>
inline int num_scale_rows(int rows) {
  if constexpr (is_block_scaled<group_size>) {
    return (rows + group_size - 1) / group_size;
  } else {
    return rows;
  }
}

template <int group_size>
inline int scale_row_offset(int base_row, int row, int stride) {
  if constexpr (is_block_scaled<group_size>) {
    return ((base_row + row) / group_size - base_row / group_size) * stride;
  } else {
    return row * stride;
  }
}

template <int group_size>
inline int scale_row_start(int row, int stride) {
  if constexpr (is_block_scaled<group_size>) {
    return (row / group_size) * stride;
  } else {
    return row * stride;
  }
}

template <typename T, int group_size>
static inline T dequantize_scale(uint8_t s) {
  if constexpr (group_size == 16) {
    // Use nv scale
    return T(*(thread fp8_e4m3*)(&s));
  } else {
    return T(*(thread fp8_e8m0*)(&s));
  }
}

template <typename T, int group_size>
inline T load_scale(const device fp_scale_t<group_size>* s) {
  if constexpr (is_block_scaled<group_size>) {
    return T(*s);
  } else {
    return dequantize_scale<T, group_size>(*s);
  }
}

template <int bits>
struct Quantize {
  uint8_t operator()(float x) thread {
    if (bits == 8) {
      return fp8_e4m3(x).bits;
    } else {
      return fp4_e2m1(x).bits;
    }
  }
};

template <int bits, typename U = float>
struct Dequantize {
  U operator()(uint8_t x) thread {
    if constexpr (bits == 8) {
      return U(*(thread fp8_e4m3*)(&x));
    } else {
      return U(*(thread fp4_e2m1*)(&x));
    }
  }
};

template <typename T, typename U, int values_per_thread>
inline void load_vector(const device T* x, thread U* x_thread) {
#pragma unroll
  for (int i = 0; i < values_per_thread; i++) {
    x_thread[i] = x[i];
  }
}

template <typename T, typename U, int values_per_thread>
inline void load_vector_safe(const device T* x, thread U* x_thread, int N) {
  for (int i = 0; i < N; i++) {
    x_thread[i] = x[i];
  }

  for (int i = N; i < values_per_thread; i++) {
    x_thread[i] = 0;
  }
}

template <typename U, int values_per_thread, int bits>
inline U qdot(const device uint8_t* w, const thread U* x_thread, U scale) {
  U accum = 0;
  if constexpr (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * Dequantize<4>{}(ws[i]) +
           x_thread[4 * i + 1] * Dequantize<4>{}(ws[i] >> 4) +
           x_thread[4 * i + 2] * Dequantize<4>{}(ws[i] >> 8) +
           x_thread[4 * i + 3] * Dequantize<4>{}(ws[i] >> 12));
    }
  } else {
    for (int i = 0; i < values_per_thread; i++) {
      accum += x_thread[i] * Dequantize<8>{}(w[i]);
    }
  }

  return scale * accum;
}

template <typename U, int values_per_thread, int bits>
inline U
qdot_safe(const device uint8_t* w, const thread U* x_thread, U scale, int N) {
  U accum = 0;

  if constexpr (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (N / 4); i++) {
      accum +=
          (x_thread[4 * i] * Dequantize<4>{}(ws[i]) +
           x_thread[4 * i + 1] * Dequantize<4>{}(ws[i] >> 4) +
           x_thread[4 * i + 2] * Dequantize<4>{}(ws[i] >> 8) +
           x_thread[4 * i + 3] * Dequantize<4>{}(ws[i] >> 12));
    }
  } else {
    for (int i = 0; i < N; i++) {
      accum += x_thread[i] * Dequantize<8>{}(w[i]);
    }
  }
  return scale * accum;
}

template <typename U, int values_per_thread, int bits>
inline void qouter(const thread uint8_t* w, U x, U scale, thread U* result) {
  if constexpr (bits == 4) {
    for (int i = 0; i < (values_per_thread / 2); i++) {
      result[2 * i] += x * scale * Dequantize<4>{}(w[i]);
      result[2 * i + 1] += x * scale * Dequantize<4>{}(w[i] >> 4);
    }
  } else {
    for (int i = 0; i < values_per_thread; i++) {
      result[i] += x * scale * Dequantize<8>{}(w[i]);
    }
  }
}

template <typename U, int bits>
inline void dequantize(uint8_t w, float scale, threadgroup U* w_local) {
  if constexpr (bits == 4) {
    w_local[0] = static_cast<U>(scale * Dequantize<4, float>{}(w));
    w_local[1] = static_cast<U>(scale * Dequantize<4, float>{}(w >> 4));
  } else {
    w_local[0] = static_cast<U>(scale * Dequantize<8, float>{}(w));
  }
}

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size,
    short group_size,
    short bits>
struct QuantizedBlockLoader {
  MLX_MTL_CONST short pack_factor = get_pack_factor<8, bits>();
  MLX_MTL_CONST short bytes_per_pack = get_bytes_per_pack();
  MLX_MTL_CONST short BCOLS_PACKED = BCOLS / pack_factor;
  MLX_MTL_CONST short n_reads =
      (BCOLS_PACKED * BROWS < tgp_size) ? 1 : (BCOLS_PACKED * BROWS) / tgp_size;
  MLX_MTL_CONST short group_steps = group_size < BCOLS ? 1 : group_size / BCOLS;
  MLX_MTL_CONST short scale_step = group_size < BCOLS ? BCOLS / group_size : 1;

  MLX_MTL_CONST bool partial_cols = group_size % BCOLS != 0;

  static_assert(
      (n_reads * pack_factor) <= group_size,
      "The number of reads per thread must be less than the group size.");
  static_assert(
      !is_block_scaled<group_size> || group_size % BROWS == 0,
      "The rows of a tile must share their block scales.");
  static_assert(
      group_size % (n_reads * pack_factor) == 0,
      "The group size must be a multiple of the columns read per thread.");

  const int src_ld;
  const int tile_stride;
  short group_step_cnt;
  const int group_stride;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  const device fp_scale_t<group_size>* scales;

  QuantizedBlockLoader(
      const device uint8_t* src_,
      const device fp_scale_t<group_size>* scales_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread
      : src_ld(src_ld_),
        tile_stride(
            reduction_dim ? BCOLS_PACKED* bytes_per_pack
                          : BROWS * src_ld * bytes_per_pack / pack_factor),
        group_step_cnt(0),
        group_stride(BROWS* src_ld / group_size),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads* thread_idx / BCOLS_PACKED),
        bj((n_reads * thread_idx) % BCOLS_PACKED),
        dst(dst_ + bi * dst_ld + bj * pack_factor),
        src(src_ + bi * src_ld * bytes_per_pack / pack_factor +
            bj * bytes_per_pack),
        scales(
            scales_ +
            (is_block_scaled<group_size> ? 0 : bi * src_ld / group_size) +
            (bj * pack_factor) / group_size) {}

  float read_scale() const thread {
    if constexpr (is_block_scaled<group_size>) {
      return *scales;
    } else {
      return float(load_scale<T, group_size>(scales));
    }
  }

  void load_unsafe() const thread {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }

    float scale = read_scale();
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, bits>(
          src[i * bytes_per_pack], scale, dst + i * pack_factor);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }

    if (bi >= src_tile_dim.y) {
      for (int i = 0; i < n_reads * pack_factor; i++) {
        dst[i] = T(0);
      }
      return;
    }

    float scale = read_scale();
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, bits>(
          src[i * bytes_per_pack], scale, dst + i * pack_factor);
    }
  }

  void next() thread {
    src += tile_stride;
    if (reduction_dim == 1) {
      if (group_steps > 1) {
        group_step_cnt++;
        if (group_step_cnt == group_steps) {
          group_step_cnt = 0;
          scales++;
        }
      } else {
        scales += scale_step;
      }
    } else if (is_block_scaled<group_size>) {
      group_step_cnt++;
      if (group_step_cnt == group_size / BROWS) {
        group_step_cnt = 0;
        scales += src_ld / group_size;
      }
    } else {
      scales += group_stride;
    }
  }
};

template <
    short BROWS,
    short BCOLS,
    short dst_ld,
    short tgp_size,
    short group_size>
struct Fp4HalfLoader {
  MLX_MTL_CONST short BCOLS_PACKED = BCOLS / 2;
  MLX_MTL_CONST short n_reads = (BCOLS_PACKED * BROWS) / tgp_size;
  MLX_MTL_CONST short n_words = n_reads / 4;

  static_assert(
      n_reads == 4 || n_reads == 8,
      "Each thread reads one or two words of one group");
  static_assert(BCOLS % group_size == 0, "The block holds whole groups");

  const int src_ld;
  const short bi;
  const short bj;

  threadgroup half* dst;
  const device uint8_t* src;
  const device uint8_t* scales;

  Fp4HalfLoader(
      const device uint8_t* src_,
      const device uint8_t* scales_,
      const int src_ld_,
      threadgroup half* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread
      : src_ld(src_ld_),
        bi(n_reads*(simd_group_id * 32 + simd_lane_id) / BCOLS_PACKED),
        bj((n_reads * (simd_group_id * 32 + simd_lane_id)) % BCOLS_PACKED),
        dst(dst_ + bi * dst_ld + 2 * bj),
        src(src_ + bi * src_ld / 2 + bj),
        scales(scales_ + bi * src_ld / group_size + 2 * bj / group_size) {}

  void load_unsafe() const thread {
    const half2 s = half2(dequantize_scale<half, group_size>(*scales));
    for (short i = 0; i < n_words; i++) {
      const uint q = ((const device uint*)src)[i];
      half2 v0 =
          as_type<half2>(((q & 0x00070007) << 9) | ((q & 0x00080008) << 12));
      half2 v1 =
          as_type<half2>(((q & 0x00700070) << 5) | ((q & 0x00800080) << 8));
      half2 v2 =
          as_type<half2>(((q & 0x07000700) << 1) | ((q & 0x08000800) << 4));
      half2 v3 = as_type<half2>(((q & 0x70007000) >> 3) | (q & 0x80008000));
      v0 = (v0 * half2(16384.0h)) * s;
      v1 = (v1 * half2(16384.0h)) * s;
      v2 = (v2 * half2(16384.0h)) * s;
      v3 = (v3 * half2(16384.0h)) * s;
      *(threadgroup uint4*)(dst + 8 * i) = uint4(
          as_type<uint>(half2(v0.x, v1.x)),
          as_type<uint>(half2(v2.x, v3.x)),
          as_type<uint>(half2(v0.y, v1.y)),
          as_type<uint>(half2(v2.y, v3.y)));
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (bi < src_tile_dim.y && 2 * bj < src_tile_dim.x) {
      load_unsafe();
    } else {
      for (short i = 0; i < n_words; i++) {
        *(threadgroup uint4*)(dst + 8 * i) = uint4(0);
      }
    }
  }

  void next() thread {
    src += BCOLS_PACKED;
    scales += BCOLS / group_size;
  }
};

// Use Fp4HalfLoader when dequantizing fp4 into half. Also use it for
// dequantizing nvfp4 into bfloat16, which has no loss.
template <typename T, int group_size, int bits>
inline constexpr bool use_fp4_half_loader() {
  return (metal::is_same_v<T, half> && bits == 4) ||
      (metal::is_same_v<T, bfloat16_t> && bits == 4 && group_size == 16);
}

template <typename T, int group_size, int bits, int D>
METAL_FUNC void fp_qmv_quad_impl(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device T* x,
    device T* y,
    constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint quad_gid [[quadgroup_index_in_threadgroup]],
    uint quad_lid [[thread_index_in_quadgroup]]) {
  constexpr int quads_per_simd = SIMD_SIZE / QUAD_SIZE;
  constexpr int pack_factor = get_pack_factor<32, bits>();
  constexpr int values_per_thread = D / QUAD_SIZE;
  constexpr int steps_per_thread =
      values_per_thread < group_size ? 1 : values_per_thread / group_size;
  constexpr int values_per_step = values_per_thread / steps_per_thread;
  constexpr int packs_per_thread = values_per_thread / pack_factor;
  constexpr int packs_per_step = values_per_step / pack_factor;
  constexpr int results_per_quadgroup = 8;

  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_quadgroup] = {0};

  // Adjust positions
  const int in_vec_size_w = in_vec_size / pack_factor;
  const int in_vec_size_g = scales_per_row<group_size>(in_vec_size);
  const int out_row = tid.y * quads_per_simd * results_per_quadgroup + quad_gid;

  w += out_row * in_vec_size_w + quad_lid * packs_per_thread;
  scales += scale_row_start<group_size>(out_row, in_vec_size_g) +
      (quad_lid * values_per_thread) / group_size;
  x += tid.x * in_vec_size + quad_lid * values_per_thread;
  y += tid.x * out_vec_size + out_row;

  load_vector<T, U, values_per_thread>(x, x_thread);

  for (int row = 0; row < results_per_quadgroup; row++) {
    auto wl = (const device uint8_t*)(w + row * in_vec_size_w * quads_per_simd);
    const device auto* sl = scales +
        scale_row_offset<group_size>(
                                out_row, row * quads_per_simd, in_vec_size_g);
#pragma unroll
    for (int k = 0; k < steps_per_thread; ++k) {
      if (row * quads_per_simd + out_row < out_vec_size) {
        U s = load_scale<U, group_size>(sl);
        result[row] += qdot<U, values_per_step, bits>(
            wl, x_thread + k * values_per_step, s);
      }
      sl++;
      wl += (sizeof(uint32_t) / sizeof(uint8_t)) * packs_per_step;
    }
  }

  for (int row = 0; row < results_per_quadgroup; row++) {
    result[row] = quad_sum(result[row]);
    if (quad_lid == 0 && row * quads_per_simd + out_row < out_vec_size) {
      y[row * quads_per_simd] = static_cast<T>(result[row]);
    }
  }
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool partial_rows = false,
    int results_per_simdgroup = 4>
METAL_FUNC void fp_qmv_fast_impl(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int packs_per_thread = 2;
  constexpr int num_simdgroups = 2;
  constexpr int pack_factor = get_pack_factor<32, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack<32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;

  typedef float U;
  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  // Adjust positions
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = scales_per_row<group_size>(in_vec_size);
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;

  // Reuse the last valid row for reads beyond the output tile.
  int last_row = results_per_simdgroup - 1;
  if constexpr (partial_rows) {
    if (out_row >= out_vec_size) {
      return;
    }
    last_row = min(last_row, out_vec_size - 1 - out_row);
  }

  ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  scales += scale_row_start<group_size>(out_row, in_vec_size_g) +
      simd_lid / scale_step_per_thread;
  x += tid.x * in_vec_size + simd_lid * values_per_thread;
  y += tid.x * out_vec_size + out_row;

  for (int k = 0; k < in_vec_size; k += block_size) {
    load_vector<T, U, values_per_thread>(x, x_thread);

    for (int row = 0; row < results_per_simdgroup; row++) {
      int src = row;
      if constexpr (partial_rows) {
        src = min(row, last_row);
      }
      auto wl = (const device uint8_t*)(ws + src * in_vec_size_w);
      const device auto* sl =
          scales + scale_row_offset<group_size>(out_row, src, in_vec_size_g);

      U s = load_scale<U, group_size>(sl);
      result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s);
    }

    ws += block_size * bytes_per_pack / pack_factor;
    scales += block_size / group_size;
    x += block_size;
  }

  float inv_scale_enc = 1.0f;
  if constexpr (has_global_scale) {
    inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX);
  }

  for (int row = 0; row < results_per_simdgroup; row++) {
    result[row] = simd_sum(result[row]);
    if (simd_lid == 0 && row <= last_row) {
      if constexpr (has_global_scale) {
        y[row] = static_cast<T>(result[row] * inv_scale_enc);
      } else {
        y[row] = static_cast<T>(result[row]);
      }
    }
  }
}

template <typename T, int group_size, int bits, bool has_global_scale = false>
METAL_FUNC void fp_qmv_impl(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int packs_per_thread = 1;
  constexpr int pack_factor = get_pack_factor<32, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack<32>();

  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * SIMD_SIZE;
  constexpr int scale_step_per_thread = group_size / values_per_thread;

  const device uint8_t* ws = (const device uint8_t*)w;

  typedef float U;

  thread U x_thread[values_per_thread];
  thread U result[results_per_simdgroup] = {0};

  // Adjust positions
  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = scales_per_row<group_size>(in_vec_size);
  const int out_row = tid.y * (num_simdgroups * results_per_simdgroup) +
      simd_gid * results_per_simdgroup;
  const int used_out_row = min(out_vec_size - results_per_simdgroup, out_row);

  if (out_row >= out_vec_size) {
    return;
  }

  float inv_scale_enc = 1.0f;
  if constexpr (has_global_scale) {
    inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX);
  }

  // In this case we need to properly guard all our reads because there isn't
  // even 1 tile in the matrix
  if (out_vec_size < (num_simdgroups * results_per_simdgroup)) {
    ws +=
        out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
    scales += scale_row_start<group_size>(out_row, in_vec_size_g) +
        simd_lid / scale_step_per_thread;
    x += tid.x * in_vec_size + simd_lid * values_per_thread;
    y += tid.x * out_vec_size + out_row;

    int k = 0;
    for (; k < in_vec_size - block_size; k += block_size) {
      load_vector<T, U, values_per_thread>(x, x_thread);

      for (int row = 0;
           row < results_per_simdgroup && out_row + row < out_vec_size;
           row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device auto* sl =
            scales + scale_row_offset<group_size>(out_row, row, in_vec_size_g);

        U s = load_scale<U, group_size>(sl);
        result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s);
      }

      ws += block_size * bytes_per_pack / pack_factor;
      scales += block_size / group_size;
      x += block_size;
    }
    const int remaining = clamp(
        static_cast<int>(in_vec_size - k - simd_lid * values_per_thread),
        0,
        values_per_thread);
    if (remaining > 0) {
      load_vector_safe<T, U, values_per_thread>(x, x_thread, remaining);

      for (int row = 0;
           row < results_per_simdgroup && out_row + row < out_vec_size;
           row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device auto* sl =
            scales + scale_row_offset<group_size>(out_row, row, in_vec_size_g);

        U s = load_scale<U, group_size>(sl);
        result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s);
      }
    }

    for (int row = 0;
         row < results_per_simdgroup && out_row + row < out_vec_size;
         row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        if constexpr (has_global_scale) {
          y[row] = static_cast<T>(result[row] * inv_scale_enc);
        } else {
          y[row] = static_cast<T>(result[row]);
        }
      }
    }
  }

  // In this case the last tile is moved back to redo some output values
  else {
    ws += used_out_row * in_vec_size_w +
        simd_lid * packs_per_thread * bytes_per_pack;
    scales += scale_row_start<group_size>(used_out_row, in_vec_size_g) +
        simd_lid / scale_step_per_thread;
    x += tid.x * in_vec_size + simd_lid * values_per_thread;
    y += tid.x * out_vec_size + used_out_row;

    int k = 0;
    for (; k < in_vec_size - block_size; k += block_size) {
      load_vector<T, U, values_per_thread>(x, x_thread);

      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device auto* sl = scales +
            scale_row_offset<group_size>(used_out_row, row, in_vec_size_g);

        U s = load_scale<U, group_size>(sl);
        result[row] += qdot<U, values_per_thread, bits>(wl, x_thread, s);
      }

      ws += block_size * bytes_per_pack / pack_factor;
      scales += block_size / group_size;
      x += block_size;
    }
    const int remaining = clamp(
        static_cast<int>(in_vec_size - k - simd_lid * values_per_thread),
        0,
        values_per_thread);
    if (remaining > 0) {
      load_vector_safe<T, U, values_per_thread>(x, x_thread, remaining);

      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        const device auto* sl = scales +
            scale_row_offset<group_size>(used_out_row, row, in_vec_size_g);

        U s = load_scale<U, group_size>(sl);
        result[row] +=
            qdot_safe<U, values_per_thread, bits>(wl, x_thread, s, remaining);
      }
    }
    for (int row = 0; row < results_per_simdgroup; row++) {
      result[row] = simd_sum(result[row]);
      if (simd_lid == 0) {
        if constexpr (has_global_scale) {
          y[row] = static_cast<T>(result[row] * inv_scale_enc);
        } else {
          y[row] = static_cast<T>(result[row]);
        }
      }
    }
  }
}

// Quantized matrix-vector for a small batch of input vectors, the M in
// [2, vector_limit) band between qmv (M==1) and qmm. Each thread owns one
// output row that k_lanes lanes reduce over K; the vecs_per_tg vectors are
// streamed so each weight group is dequantized once and reused across them.
template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    int vecs_per_tg,
    int k_lanes>
METAL_FUNC void fp_qmv_wide_impl(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int num_simdgroups = 2;
  constexpr int results_per_simdgroup = SIMD_SIZE / k_lanes;
  constexpr int pack_factor = get_pack_factor<32, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack<32>();
  constexpr int chunk = is_block_scaled<group_size> ? 32 : group_size;
  constexpr int nf4 = chunk / 4; // float4 lanes per quant group

  typedef float U;

  const short k_lane =
      simd_lid % k_lanes; // this lane's slot in the K reduction
  const short sg_row = simd_lid / k_lanes; // which output row of the simdgroup

  const int out_row = tid.y * (results_per_simdgroup * num_simdgroups) +
      results_per_simdgroup * simd_gid + sg_row;
  const int vec0 = tid.x * vecs_per_tg; // first input vector handled here

  const int row = min(out_row, out_vec_size - 1);

  const int in_vec_size_w = in_vec_size * bytes_per_pack / pack_factor;
  const int in_vec_size_g = in_vec_size / chunk;
  const device uint8_t* wrow = (const device uint8_t*)w + row * in_vec_size_w;
  const device auto* srow = scales +
      scale_row_start<group_size>(row, scales_per_row<group_size>(in_vec_size));

  // One device pointer per streamed vector; the clamp keeps an out-of-range
  // tail slot reading a valid row (it is never written below).
  const device T* xv[vecs_per_tg];
  for (int v = 0; v < vecs_per_tg; v++) {
    xv[v] = x + min(vec0 + v, M - 1) * in_vec_size;
  }

  U result[vecs_per_tg] = {0};

  // Each lane reduces a strided subset of the row's quant groups: one group is
  // dequantized to float4 lanes and dot()'d against each streamed vector. One
  // group per iteration keeps weight-register pressure low for occupancy.
  for (int g = k_lane; g < in_vec_size_g; g += k_lanes) {
    const int k0 = g * chunk;
    U s = load_scale<U, group_size>(srow + k0 / group_size);
    const device uint8_t* wg = wrow + k0 * bytes_per_pack / pack_factor;

    float4 w4[nf4];
    if constexpr (bits == 4) {
      const device uint16_t* wq = (const device uint16_t*)wg;
#pragma unroll
      for (int i = 0; i < nf4; i++) {
        w4[i] = float4(
            Dequantize<4>{}(wq[i]),
            Dequantize<4>{}(wq[i] >> 4),
            Dequantize<4>{}(wq[i] >> 8),
            Dequantize<4>{}(wq[i] >> 12));
      }
    } else {
#pragma unroll
      for (int i = 0; i < nf4; i++) {
        w4[i] = float4(
            Dequantize<8>{}(wg[4 * i]),
            Dequantize<8>{}(wg[4 * i + 1]),
            Dequantize<8>{}(wg[4 * i + 2]),
            Dequantize<8>{}(wg[4 * i + 3]));
      }
    }

#pragma unroll
    for (int v = 0; v < vecs_per_tg; v++) {
      const device vec<T, 4>* xv4 = (const device vec<T, 4>*)(xv[v] + k0);
      float acc = 0;
#pragma unroll
      for (int j = 0; j < nf4; j++) {
        acc += dot(w4[j], float4(xv4[j]));
      }
      result[v] += s * acc;
    }
  }

  // Reduce each vector's partial over its k_lanes with a shuffle ladder:
  // simd_sum would mix the results_per_simdgroup rows a simdgroup spans.
  for (int v = 0; v < vecs_per_tg; v++) {
    if constexpr (k_lanes >= 32) {
      result[v] += simd_shuffle_down(result[v], 16);
    }
    if constexpr (k_lanes >= 16) {
      result[v] += simd_shuffle_down(result[v], 8);
    }
    if constexpr (k_lanes >= 8) {
      result[v] += simd_shuffle_down(result[v], 4);
    }
    if constexpr (k_lanes >= 4) {
      result[v] += simd_shuffle_down(result[v], 2);
    }
    if constexpr (k_lanes >= 2) {
      result[v] += simd_shuffle_down(result[v], 1);
    }
  }

  float inv_scale_enc = 1.0f;
  if constexpr (has_global_scale) {
    inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX);
  }

  if (k_lane == 0 && out_row < out_vec_size) {
    for (int v = 0; v < vecs_per_tg; v++) {
      if (vec0 + v < M) {
        if constexpr (has_global_scale) {
          y[(vec0 + v) * out_vec_size + out_row] =
              static_cast<T>(result[v] * inv_scale_enc);
        } else {
          y[(vec0 + v) * out_vec_size + out_row] = static_cast<T>(result[v]);
        }
      }
    }
  }
}

template <typename T, int group_size, int bits, bool has_global_scale = false>
METAL_FUNC void fp_qvm_impl(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const int in_vec_size,
    const int out_vec_size,
    const int in_vec_stride,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int num_simdgroups = 2;
  constexpr int pack_factor = get_pack_factor<32, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();

  constexpr int tn = group_size / pack_factor;
  constexpr int block_size = SIMD_SIZE;

  using W_T = uint32_t;
  const device W_T* ws = (const device W_T*)w;

  typedef float U;
  typedef struct {
    W_T wi[tn * bytes_per_pack];
  } vec_w;

  thread vec_w w_local;
  thread U result[tn * pack_factor] = {0};
  thread U scale = 0;
  thread U x_local = 0;

  // Adjust positions
  const int out_vec_size_w = out_vec_size * bytes_per_pack / pack_factor;
  const int out_vec_size_g = scales_per_row<group_size>(out_vec_size);
  // 32 * (tid.y * 2 + simd_gid)
  int out_col = pack_factor * tn * (tid.y * num_simdgroups + simd_gid);
  ws += out_col * bytes_per_pack / pack_factor + simd_lid * out_vec_size_w;
  int in_row = simd_lid;
  scales += out_col / group_size +
      scale_row_start<group_size>(in_row, out_vec_size_g);
  x += tid.x * in_vec_stride + simd_lid;
  y += tid.x * out_vec_size + out_col;

  if (out_col >= out_vec_size) {
    return;
  }

  float inv_scale_enc = 1.0f;
  if constexpr (has_global_scale) {
    inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX);
  }

  // Loop over in_vec in blocks of block_size
  int remaining = in_vec_size % block_size;
  if (remaining == 0) {
    for (int i = 0; i < in_vec_size; i += block_size) {
      x_local = *x;
      scale = load_scale<U, group_size>(scales);
      w_local = *((device vec_w*)ws);
      qouter<U, tn * pack_factor, bits>(
          (thread uint8_t*)&w_local, x_local, scale, result);

      x += block_size;
      scales +=
          scale_row_offset<group_size>(in_row, block_size, out_vec_size_g);
      in_row += block_size;
      ws += block_size * out_vec_size_w;
    }
  } else {
    for (int i = block_size; i < in_vec_size; i += block_size) {
      x_local = *x;
      scale = load_scale<U, group_size>(scales);
      w_local = *((device vec_w*)ws);

      qouter<U, tn * pack_factor, bits>(
          (thread uint8_t*)&w_local, x_local, scale, result);

      x += block_size;
      scales +=
          scale_row_offset<group_size>(in_row, block_size, out_vec_size_g);
      in_row += block_size;
      ws += block_size * out_vec_size_w;
    }
    if (static_cast<int>(simd_lid) < remaining) {
      x_local = *x;
      scale = load_scale<U, group_size>(scales);
      w_local = *((device vec_w*)ws);
    } else {
      x_local = 0;
      scale = 0;
    }
    qouter<U, tn * pack_factor, bits>(
        (thread uint8_t*)&w_local, x_local, scale, result);
  }

// Accumulate in the simdgroup
#pragma clang loop unroll(full)
  for (int k = 0; k < tn * pack_factor; k++) {
    result[k] = simd_sum(result[k]);
  }

  // Store the result
  if (simd_lid == 0) {
#pragma clang loop unroll(full)
    for (int k = 0; k < tn * pack_factor; k++) {
      if constexpr (has_global_scale) {
        y[k] = static_cast<T>(result[k] * inv_scale_enc);
      } else {
        y[k] = static_cast<T>(result[k]);
      }
    }
  }
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool aligned_N,
    typename U = T,
    int BM = 32,
    int BK = 32,
    int BN = 32,
    typename TW>
METAL_FUNC void fp_qmm_t_impl(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    device U* y,
    threadgroup T* Xs,
    threadgroup TW* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& K_eff,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  (void)lid;

  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();

  constexpr int BK_padded = (BK + 16 / sizeof(T));

  // Instantiate the appropriate BlockMMA and Loader
  using mma_t = mlx::steel::
      BlockMMA<T, U, BM, BN, BK, WM, WN, false, true, BK_padded, BK_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
  // Use shortcut when loading fp4 quants to half weights
  using loader_w_t = metal::conditional_t<
      metal::is_same_v<TW, half> && (bits == 4),
      Fp4HalfLoader<BN, BK, BK_padded, WM * WN * SIMD_SIZE, group_size>,
      QuantizedBlockLoader<
          T,
          BN,
          BK,
          BK_padded,
          1,
          WM * WN * SIMD_SIZE,
          group_size,
          bits>>;

  // Set the block
  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;

  auto wl = (const device uint8_t*)w;

  x += y_row * static_cast<int64_t>(K);
  wl += y_col * K_w;
  scales += scale_row_start<group_size>(y_col, K_g);
  y += y_row * static_cast<int64_t>(N) + y_col;

  // Make the x loader and mma operation
  const short num_els = min(BM, M - y_row);
  const short num_outs = min(BN, N - y_col);
  loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
  loader_w_t loader_w(wl, scales, K, Ws, simd_gid, simd_lid);
  mma_t mma_op(simd_gid, simd_lid);

  constexpr bool partial_k = group_size % BK != 0;
  const int k_blocks = K_eff / BK;
  const short num_k = partial_k ? short(K_eff - k_blocks * BK) : short(0);
  if (num_els < BM) {
    if (!aligned_N && num_outs < BN) {
      for (int k = 0; k < k_blocks; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < k_blocks; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
    if constexpr (partial_k) {
      if (num_k > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(num_k, num_els));
        loader_w.load_safe(short2(num_k, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
      }
    }
  } else {
    if (!aligned_N && num_outs < BN) {
      for (int k = 0; k < k_blocks; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_safe(short2(BK, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < k_blocks; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
    if constexpr (partial_k) {
      if (num_k > 0) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(num_k, BM));
        loader_w.load_safe(short2(num_k, num_outs));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
      }
    }
  }

  if constexpr (has_global_scale) {
    const float inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(mma_op.Ctile)::kElemsPerTile; i++) {
      mma_op.Ctile.elems()[i] *= inv_scale_enc;
    }
  }

  // Store results to device memory
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_els < BM || num_outs < BN) {
    mma_op.store_result_safe(y, N, short2(num_outs, num_els));
  } else {
    mma_op.store_result(y, N);
  }
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    int BM = 32,
    int BK = 32,
    int BN = 32>
METAL_FUNC void fp_qmm_n_impl(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    threadgroup T* Xs,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  (void)lid;

  constexpr int WM = 2;
  constexpr int WN = 2;
  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  // Instantiate the appropriate BlockMMA and Loader
  using mma_t = mlx::steel::
      BlockMMA<T, T, BM, BN, BK, WM, WN, false, false, BK_padded, BN_padded>;
  using loader_x_t = mlx::steel::
      BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE, 1, 4>;
  using loader_w_t = QuantizedBlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      0,
      WM * WN * SIMD_SIZE,
      group_size,
      bits>;

  auto wl = (const device uint8_t*)w;

  // Set the block
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;
  x += y_row * static_cast<int64_t>(K);
  wl += y_col * bytes_per_pack / pack_factor;
  scales += y_col / group_size;
  y += y_row * static_cast<int64_t>(N) + y_col;

  // Make the x loader and mma operation
  const short num_els = min(BM, M - y_row);
  loader_x_t loader_x(x, K, Xs, simd_gid, simd_lid);
  loader_w_t loader_w(wl, scales, N, Ws, simd_gid, simd_lid);
  mma_t mma_op(simd_gid, simd_lid);

  constexpr bool partial_n = group_size % BN != 0;
  const short num_outs = partial_n ? short(min(BN, N - y_col)) : short(BN);

  if (num_els < BM) {
    if ((K % BK) != 0) {
      const int k_blocks = K / BK;
      for (int k = 0; k < k_blocks; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        if constexpr (partial_n) {
          loader_w.load_safe(short2(num_outs, BK));
        } else {
          loader_w.load_unsafe();
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
      const short num_k = K - k_blocks * BK;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_x.load_safe(short2(num_k, num_els));
      loader_w.load_safe(short2(num_outs, num_k));
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(Xs, Ws);
    } else if (num_outs < BN) {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_safe(short2(num_outs, BK));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_safe(short2(BK, num_els));
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  } else {
    if ((K % BK) != 0) {
      const int k_blocks = K / BK;
      for (int k = 0; k < k_blocks; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        if constexpr (partial_n) {
          loader_w.load_safe(short2(num_outs, BK));
        } else {
          loader_w.load_unsafe();
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
      const short num_k = K - k_blocks * BK;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      loader_x.load_safe(short2(num_k, BM));
      loader_w.load_safe(short2(num_outs, num_k));
      threadgroup_barrier(mem_flags::mem_threadgroup);
      mma_op.mma(Xs, Ws);
    } else if (num_outs < BN) {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_safe(short2(num_outs, BK));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    } else {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_x.load_unsafe();
        loader_w.load_unsafe();
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_op.mma(Xs, Ws);
        loader_x.next();
        loader_w.next();
      }
    }
  }

  if constexpr (has_global_scale) {
    const float inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(mma_op.Ctile)::kElemsPerTile; i++) {
      mma_op.Ctile.elems()[i] *= inv_scale_enc;
    }
  }

  // Store results to device memory
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (num_els < BM || num_outs < BN) {
    mma_op.store_result_safe(y, N, short2(num_outs, num_els));
  } else {
    mma_op.store_result(y, N);
  }
}

template <typename T, typename S>
METAL_FUNC void adjust_matrix_offsets(
    const device T*& x,
    const device uint32_t*& w,
    const device S*& scales,
    device T*& y,
    int output_stride,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]]) {
  // Set the input/output matrices
  uint32_t x_idx = tid.z;
  uint32_t w_idx = tid.z;
  if (x_batch_ndims == 1) {
    x += x_idx * x_strides[0];
  } else {
    x += elem_to_loc<int64_t>(x_idx, x_shape, x_strides, x_batch_ndims);
  }
  if (w_batch_ndims == 1) {
    w += w_idx * w_strides[0];
    scales += w_idx * s_strides[0];
  } else {
    ulong2 idx = elem_to_loc_broadcast(
        w_idx, w_shape, w_strides, s_strides, w_batch_ndims);
    w += idx.x;
    scales += idx.y;
  }
  y += tid.z * output_stride;
}

template <bool has_global_scale, typename T, typename S>
METAL_FUNC void adjust_matrix_offsets(
    const device T*& x,
    const device uint32_t*& w,
    const device S*& scales,
    const device float*& global_scale,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T*& y,
    int output_stride,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]]) {
  // Set the input/output matrices
  uint32_t x_idx;
  uint32_t w_idx;
  if (batch_ndims == 1) {
    x_idx = lhs_indices[tid.z * lhs_strides[0]];
    w_idx = rhs_indices[tid.z * rhs_strides[0]];
  } else {
    ulong2 idx = elem_to_loc_broadcast(
        tid.z, batch_shape, lhs_strides, rhs_strides, batch_ndims);
    x_idx = lhs_indices[idx.x];
    w_idx = rhs_indices[idx.y];
  }
  if (x_batch_ndims == 1) {
    x += x_idx * x_strides[0];
  } else {
    x += elem_to_loc<int64_t>(x_idx, x_shape, x_strides, x_batch_ndims);
  }
  if (w_batch_ndims == 1) {
    w += w_idx * w_strides[0];
    scales += w_idx * s_strides[0];
  } else {
    ulong2 idx = elem_to_loc_broadcast(
        w_idx, w_shape, w_strides, s_strides, w_batch_ndims);
    w += idx.x;
    scales += idx.y;
  }
  // One global scale per expert, contiguous over the batch dims of w.
  if constexpr (has_global_scale) {
    global_scale += w_idx;
  }
  y += tid.z * output_stride;
}

template <typename T, int group_size, int bits, int D, bool batched>
[[kernel]] void fp_qmv_quad(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint quad_gid [[quadgroup_index_in_threadgroup]],
    uint quad_lid [[thread_index_in_quadgroup]]) {
  if (batched) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets(
        x,
        w,
        scales,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }
  fp_qmv_quad_impl<T, group_size, bits, D>(
      w, scales, x, y, in_vec_size, out_vec_size, tid, quad_gid, quad_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool batched,
    bool partial_rows = false,
    int results_per_simdgroup = 4>
[[kernel]] void fp_qmv_fast(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (batched) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets(
        x,
        w,
        scales,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }
  fp_qmv_fast_impl<
      T,
      group_size,
      bits,
      has_global_scale,
      partial_rows,
      results_per_simdgroup>(
      w,
      scales,
      global_scale,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool batched,
    bool partial_rows = false, // unused
    int results_per_simdgroup = 4>
[[kernel]] void fp_qmv(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (batched) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets(
        x,
        w,
        scales,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }
  fp_qmv_impl<T, group_size, bits, has_global_scale>(
      w,
      scales,
      global_scale,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    int vecs_per_tg,
    int k_lanes,
    bool batched>
[[kernel]] void fp_qmv_wide(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (batched) {
    adjust_matrix_offsets(
        x,
        w,
        scales,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }
  fp_qmv_wide_impl<T, group_size, bits, has_global_scale, vecs_per_tg, k_lanes>(
      w,
      scales,
      global_scale,
      x,
      y,
      in_vec_size,
      out_vec_size,
      M,
      tid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    int WK = 8,
    int BN = 32,
    int TM = 1>
[[kernel]] void fp_qmv_mma(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(BN % 8 == 0, "BN should be divisible by 8");
  static_assert(TM == 1 || TM == 2, "qmv_mma takes at most 16 rows");
  static_assert(
      (group_size == 16 && bits == 4) ||
          (group_size == 32 && (bits == 4 || bits == 8)) ||
          is_block_scaled<group_size>,
      "qmv_mma reads nvfp4, mxfp4, mxfp8 and fp8");

  using Frag = mlx::steel::BaseMMAFrag<float, 8, 8>;
  using frag_t = typename Frag::frag_type;
  using scale_t = metal::conditional_t<group_size == 16, half2, float>;
  constexpr int BK = 128;
  constexpr short TN = BN / 8;
  constexpr int pack_factor = 8 / bits;
  constexpr short loads = bits / 4;

  const short2 coord = Frag::get_coord(simd_lid);
  const short fn = coord.x;
  const short fm = coord.y;
  const int row_bytes = K / pack_factor;
  const int row_scales = scales_per_row<group_size>(K);

  const int y_col = tid.x * BN;
  auto wl = (const device uint8_t*)w +
      (y_col + fm) * static_cast<int64_t>(row_bytes) + 16 * fn / pack_factor;
  scales +=
      (is_block_scaled<group_size> ? (y_col + fm) / group_size : y_col + fm) *
          static_cast<int64_t>(row_scales) +
      16 * fn / group_size;
  x += fn * static_cast<int64_t>(K) + 16 * fm;

  bool x_rows[TM][2];
  frag_t C[TN][TM];
  STEEL_PRAGMA_UNROLL
  for (short mt = 0; mt < TM; mt++) {
    STEEL_PRAGMA_UNROLL
    for (short j = 0; j < 2; j++) {
      x_rows[mt][j] = 8 * mt + fn + j < M;
    }
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; t++) {
      C[t][mt] = frag_t(0);
    }
  }

  for (int k = simd_gid * BK; k < K; k += WK * BK) {
    vec<T, 8> xs[TM][2][2];
    STEEL_PRAGMA_UNROLL
    for (short mt = 0; mt < TM; mt++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 2; j++) {
        const device T* xr = x + (8 * mt + j) * static_cast<int64_t>(K) + k;
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; h++) {
          xs[mt][j][h] = x_rows[mt][j] ? *(const device vec<T, 8>*)(xr + 8 * h)
                                       : vec<T, 8>(0);
        }
      }
    }
    uint4 ws[TN][loads];
    scale_t sc[TN];
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; t++) {
      const device uint8_t* wt =
          wl + 8 * t * static_cast<int64_t>(row_bytes) + k / pack_factor;
      STEEL_PRAGMA_UNROLL
      for (short l = 0; l < loads; l++) {
        ws[t][l] = *(const device uint4*)(wt + 16 * l);
      }
      const device fp_scale_t<group_size>* st = scales +
          scale_row_offset<group_size>(y_col + fm, 8 * t, row_scales) +
          k / group_size;
      if constexpr (group_size == 16) {
        const ushort s = *(const device ushort*)st;
        sc[t] = half2(
            dequantize_scale<half, group_size>(s & 0xff),
            dequantize_scale<half, group_size>(s >> 8));
      } else {
        sc[t] =
            load_scale<float, group_size>(st) * (bits == 4 ? 16384.0f : 256.0f);
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < 4; g++) {
      frag_t b[4][TM];
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 4; i++) {
        const short f = 4 * g + i;
        STEEL_PRAGMA_UNROLL
        for (short mt = 0; mt < TM; mt++) {
          b[i][mt] = frag_t(
              float(xs[mt][0][f / 8][f % 8]), float(xs[mt][1][f / 8][f % 8]));
        }
      }
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; t++) {
        uint p[4];
        if constexpr (bits == 4) {
          const uint lo = ws[t][0][g / 2];
          const uint hi = ws[t][0][2 + g / 2];
          const uint q = (g % 2) == 0 ? (lo & 0xffff) | (hi << 16)
                                      : (lo >> 16) | (hi & 0xffff0000);
          p[0] = ((q & 0x00070007) << 9) | ((q & 0x00080008) << 12);
          p[1] = ((q & 0x00700070) << 5) | ((q & 0x00800080) << 8);
          p[2] = ((q & 0x07000700) << 1) | ((q & 0x08000800) << 4);
          p[3] = ((q & 0x70007000) >> 3) | (q & 0x80008000);
        } else {
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < 4; i++) {
            const uint q = ((ws[t][0][g] >> (8 * i)) & 0xff) |
                (((ws[t][1][g] >> (8 * i)) & 0xff) << 16);
            p[i] = ((q & 0x00800080) << 8) | ((q & 0x007f007f) << 7);
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < 4; i++) {
          frag_t a;
          if constexpr (group_size == 16) {
            const half2 v = (as_type<half2>(p[i]) * half2(16384.0h)) * sc[t];
            a = frag_t(float(v.x), float(v.y));
          } else {
            const half2 v = as_type<half2>(p[i]);
            a = frag_t(float(v.x) * sc[t], float(v.y) * sc[t]);
          }
          STEEL_PRAGMA_UNROLL
          for (short mt = 0; mt < TM; mt++) {
            Frag::mma(C[t][mt], a, b[i][mt], C[t][mt]);
          }
        }
      }
    }
  }

  constexpr int tile_elems = TN * TM * 2;
  threadgroup float Ps[(WK - 1) * tile_elems * 32];
  if (simd_gid > 0) {
    threadgroup float* p = Ps + (simd_gid - 1) * tile_elems * 32 + simd_lid;
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; t++) {
      STEEL_PRAGMA_UNROLL
      for (short mt = 0; mt < TM; mt++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 2; j++) {
          p[((t * TM + mt) * 2 + j) * 32] = C[t][mt][j];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0) {
    for (int s = 0; s < WK - 1; s++) {
      const threadgroup float* p = Ps + s * tile_elems * 32 + simd_lid;
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; t++) {
        STEEL_PRAGMA_UNROLL
        for (short mt = 0; mt < TM; mt++) {
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 2; j++) {
            C[t][mt][j] += p[((t * TM + mt) * 2 + j) * 32];
          }
        }
      }
    }
    float inv_scale_enc = 1.0f;
    if constexpr (has_global_scale) {
      inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX);
    }
    STEEL_PRAGMA_UNROLL
    for (short mt = 0; mt < TM; mt++) {
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 2; j++) {
        if (x_rows[mt][j]) {
          device T* yr =
              y + (8 * mt + fn + j) * static_cast<int64_t>(N) + y_col + fm;
          STEEL_PRAGMA_UNROLL
          for (short t = 0; t < TN; t++) {
            if constexpr (has_global_scale) {
              yr[8 * t] = static_cast<T>(C[t][mt][j] * inv_scale_enc);
            } else {
              yr[8 * t] = static_cast<T>(C[t][mt][j]);
            }
          }
        }
      }
    }
  }
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool batched>
[[kernel]] void fp_qvm(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  if (batched) {
    int M = x_shape[x_batch_ndims];
    adjust_matrix_offsets(
        x,
        w,
        scales,
        y,
        out_vec_size * M,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }
  fp_qvm_impl<T, group_size, bits, has_global_scale>(
      w,
      scales,
      global_scale,
      x,
      y,
      in_vec_size,
      out_vec_size,
      in_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    const int group_size,
    int bits,
    bool has_global_scale,
    int split_k = 32>
[[kernel]] void fp_qvm_splitk(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int& final_block_size,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets(
      x,
      w,
      scales,
      y,
      out_vec_size * M,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      tid);

  // When (in_vec_size % split_k != 0) the final block needs to be smaller
  int in_vec_size_adj =
      tid.z % split_k == split_k - 1 ? final_block_size : in_vec_size;

  // The in_vec_stride is the full K dimension, not the partition size
  int in_vec_stride = (split_k - 1) * in_vec_size + final_block_size;

  fp_qvm_impl<T, group_size, bits, has_global_scale>(
      w,
      scales,
      global_scale,
      x,
      y,
      in_vec_size_adj,
      out_vec_size,
      in_vec_stride,
      tid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool aligned_N,
    bool batched,
    int BM = 32,
    int BK = 32,
    int BN = 32>
[[kernel]] void fp_qmm_t(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  using TW =
      metal::conditional_t<use_fp4_half_loader<T, group_size, bits>(), half, T>;

  threadgroup T Xs[BM * BK_padded];
  threadgroup TW Ws[BN * BK_padded];

  if (batched) {
    adjust_matrix_offsets(
        x,
        w,
        scales,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }
  fp_qmm_t_impl<
      T,
      group_size,
      bits,
      has_global_scale,
      aligned_N,
      T,
      BM,
      BK,
      BN>(
      w,
      scales,
      global_scale,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      K,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool aligned_N, // unused
    bool batched,
    int BM = 32,
    int BK = 32,
    int BN = 32>
[[kernel]] void fp_qmm_n(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];

  if (batched) {
    adjust_matrix_offsets(
        x,
        w,
        scales,
        y,
        M * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }

  fp_qmm_n_impl<T, group_size, bits, has_global_scale, BM, BK, BN>(
      w,
      scales,
      global_scale,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits, bool has_global_scale = false>
[[kernel]] void fp_gather_qmv_fast(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets<has_global_scale>(
      x,
      w,
      scales,
      global_scale,
      lhs_indices,
      rhs_indices,
      y,
      out_vec_size * M,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      tid);
  fp_qmv_fast_impl<T, group_size, bits, has_global_scale, false>(
      w,
      scales,
      global_scale,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits, bool has_global_scale = false>
[[kernel]] void fp_gather_qmv(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets<has_global_scale>(
      x,
      w,
      scales,
      global_scale,
      lhs_indices,
      rhs_indices,
      y,
      out_vec_size * M,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      tid);
  fp_qmv_impl<T, group_size, bits, has_global_scale>(
      w,
      scales,
      global_scale,
      x,
      y,
      in_vec_size,
      out_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <typename T, int group_size, int bits, bool has_global_scale = false>
[[kernel]] void fp_gather_qvm(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T* y,
    const constant int& in_vec_size,
    const constant int& out_vec_size,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  int M = x_shape[x_batch_ndims];
  adjust_matrix_offsets<has_global_scale>(
      x,
      w,
      scales,
      global_scale,
      lhs_indices,
      rhs_indices,
      y,
      out_vec_size * M,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      tid);
  fp_qvm_impl<T, group_size, bits, has_global_scale>(
      w,
      scales,
      global_scale,
      x,
      y,
      in_vec_size,
      out_vec_size,
      in_vec_size,
      tid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool aligned_N,
    bool batched, // unused
    int BM = 32,
    int BK = 32,
    int BN = 32>
[[kernel]] void fp_gather_qmm_t(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BN * BK_padded];

  adjust_matrix_offsets<has_global_scale>(
      x,
      w,
      scales,
      global_scale,
      lhs_indices,
      rhs_indices,
      y,
      M * N,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      tid);
  fp_qmm_t_impl<
      T,
      group_size,
      bits,
      has_global_scale,
      aligned_N,
      T,
      BM,
      BK,
      BN>(
      w,
      scales,
      global_scale,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      K,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool aligned_N,
    bool batched, // unused
    int BM = 32,
    int BK = 32,
    int BN = 32>
[[kernel]] void fp_qmm_t_splitk(
    const device uint32_t* w [[buffer(0)]],
    const device fp_scale_t<group_size>* scales [[buffer(1)]],
    const device float* global_scale [[buffer(2)]],
    const device T* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    const constant int& K [[buffer(5)]],
    const constant int& N [[buffer(6)]],
    const constant int& M [[buffer(7)]],
    const constant int& k_partition_size [[buffer(8)]],
    const constant int& split_k_partition_stride [[buffer(9)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();
  using TW =
      metal::conditional_t<use_fp4_half_loader<T, group_size, bits>(), half, T>;

  threadgroup T Xs[BM * BK_padded];
  threadgroup TW Ws[BN * BK_padded];

  const int k_start = tid.z * k_partition_size;
  x += k_start;

  auto wl = (const device uint8_t*)w;
  wl += k_start * bytes_per_pack / pack_factor;
  scales += k_start / group_size;
  y += tid.z * static_cast<int64_t>(split_k_partition_stride);

  fp_qmm_t_impl<
      T,
      group_size,
      bits,
      has_global_scale,
      aligned_N,
      float,
      BM,
      BK,
      BN>(
      (const device uint32_t*)wl,
      scales,
      global_scale,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      k_partition_size,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unimplemented
    bool aligned_N, // unused
    bool batched, // unused
    int BM = 32,
    int BK = 32,
    int BN = 32>
[[kernel]] void fp_gather_qmm_n(
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device T* x,
    const device uint32_t* lhs_indices,
    const device uint32_t* rhs_indices,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const constant int& x_batch_ndims,
    const constant int* x_shape,
    const constant int64_t* x_strides,
    const constant int& w_batch_ndims,
    const constant int* w_shape,
    const constant int64_t* w_strides,
    const constant int64_t* s_strides,
    const constant int& batch_ndims,
    const constant int* batch_shape,
    const constant int64_t* lhs_strides,
    const constant int64_t* rhs_strides,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  (void)lid;

  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[BK * BN_padded];

  adjust_matrix_offsets<has_global_scale>(
      x,
      w,
      scales,
      global_scale,
      lhs_indices,
      rhs_indices,
      y,
      M * N,
      batch_ndims,
      batch_shape,
      lhs_strides,
      rhs_strides,
      x_batch_ndims,
      x_shape,
      x_strides,
      w_batch_ndims,
      w_shape,
      w_strides,
      s_strides,
      tid);
  fp_qmm_n_impl<T, group_size, bits, has_global_scale, BM, BK, BN>(
      w,
      scales,
      global_scale,
      x,
      y,
      Xs,
      Ws,
      K,
      N,
      M,
      tid,
      lid,
      simd_gid,
      simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool transpose,
    int BM = 16,
    int BN = 32,
    int BK = 32,
    int WM = 1,
    int WN = 2>
[[kernel]] void fp_gather_qmm_rhs(
    const device T* x,
    const device uint32_t* w,
    const device fp_scale_t<group_size>* scales,
    const device float* global_scale,
    const device int32_t* offsets,
    device T* y,
    const constant int& M,
    const constant int& N,
    const constant int& K,
    const constant int& num_groups,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_group_id [[simdgroup_index_in_threadgroup]],
    uint simd_lane_id [[thread_index_in_simdgroup]]) {
  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();
  constexpr int BK_padded = (BK + 16 / sizeof(T));
  constexpr int BN_padded = (BN + 16 / sizeof(T));

  using mma_t = mlx::steel::BlockMMA<
      T,
      T,
      BM,
      BN,
      BK,
      WM,
      WN,
      false,
      transpose,
      BK_padded,
      transpose ? BK_padded : BN_padded>;
  using loader_x_t =
      mlx::steel::BlockLoader<T, BM, BK, BK_padded, 1, WM * WN * SIMD_SIZE>;
  using loader_w_t = QuantizedBlockLoader<
      T,
      transpose ? BN : BK,
      transpose ? BK : BN,
      transpose ? BK_padded : BN_padded,
      transpose,
      WM * WN * SIMD_SIZE,
      group_size,
      bits>;

  threadgroup T Xs[BM * BK_padded];
  threadgroup T Ws[transpose ? BN * BK_padded : BK * BN_padded];

  // Compute the block
  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = scales_per_row<group_size>(K);
  const int N_w = N * bytes_per_pack / pack_factor;
  const int N_g = scales_per_row<group_size>(N);
  const int K_it = K / BK;
  const size_t stride_w = transpose ? N * K_w : K * N_w;
  const size_t stride_s =
      size_t(num_scale_rows<group_size>(transpose ? N : K)) *
      (transpose ? K_g : N_g);
  int y_row;
  int group;
  short tgp_bm;
  if (!schedule_row_tile<BM>(
          offsets, num_groups, M, tid.y, simd_lane_id, y_row, group, tgp_bm)) {
    return;
  }
  const int y_col = tid.x * BN;
  const size_t y_row_long = size_t(y_row);
  const size_t y_col_long = size_t(y_col);

  // Prepare threadgroup bounds
  const short tgp_bn = align_N ? BN : short(min(BN, N - y_col));

  // Calculate the final tiles in the case that K is not aligned
  const int k_remain = K - K_it * BK;
  const short2 tile_x = short2(k_remain, tgp_bm);
  const short2 tile_w =
      transpose ? short2(k_remain, tgp_bn) : short2(tgp_bn, k_remain);

  // Move x and output to the correct block
  auto wl = (const device uint8_t*)w;
  x += y_row_long * K;
  y += y_row_long * N + y_col_long;
  wl += transpose ? y_col_long * K_w : y_col * bytes_per_pack / pack_factor;
  scales += transpose ? size_t(scale_row_start<group_size>(y_col, K_g))
                      : y_col / group_size;

  // Prepare threadgroup mma operation
  thread mma_t mma_op(simd_group_id, simd_lane_id);

  // Prepare threadgroup loading operations
  thread loader_x_t loader_x(x, K, Xs, simd_group_id, simd_lane_id);
  thread loader_w_t loader_w(
      wl + group * stride_w,
      scales + group * stride_s,
      transpose ? K : N,
      Ws,
      simd_group_id,
      simd_lane_id);

  // Tile aligned so check outside of the hot loop
  if (tgp_bm == BM && (align_N || tgp_bn == BN)) {
    gemm_loop_aligned(Xs, Ws, mma_op, loader_x, loader_w, K_it);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
  }

  // Tile partially aligned check rows
  else if (align_N || tgp_bn == BN) {
    gemm_loop_unaligned<false, true, transpose>(
        Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
  }

  // Tile partially aligned check cols
  else if (tgp_bm == BM) {
    gemm_loop_unaligned<true, false, transpose>(
        Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
  }

  // Nothing aligned so check both rows and cols
  else {
    gemm_loop_unaligned<false, false, transpose>(
        Xs, Ws, mma_op, loader_x, loader_w, K_it, tgp_bm, tgp_bn, BK);
    if (!align_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      gemm_loop_finalize(Xs, Ws, mma_op, loader_x, loader_w, tile_x, tile_w);
    }
  }

  if constexpr (has_global_scale) {
    const float inv_scale_enc = global_scale[group] / (F8E4M3_MAX * F4E2M1_MAX);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < decltype(mma_op.Ctile)::kElemsPerTile; i++) {
      mma_op.Ctile.elems()[i] *= inv_scale_enc;
    }
  }

  if (tgp_bm == BM && (align_N || tgp_bn == BN)) {
    mma_op.store_result(y, N);
  } else {
    mma_op.store_result_safe(
        y, N, short2((align_N || tgp_bn == BN) ? BN : tgp_bn, tgp_bm));
  }
}

template <typename T, int group_size, int bits, bool has_global_scale>
[[kernel]] void fp_quantize(
    const device T* w [[buffer(0)]],
    device uint8_t* out [[buffer(1)]],
    device uint8_t* scales [[buffer(2)]],
    const device float* global_scale [[buffer(3)]],
    uint2 tidx [[thread_position_in_grid]],
    uint2 grid_dim [[threads_per_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr bool use_mx_scale = group_size == 32;
  size_t index = tidx.x + grid_dim.x * size_t(tidx.y);

  float scale_enc = 1.0f;
  if constexpr (has_global_scale) {
    scale_enc = (F8E4M3_MAX * F4E2M1_MAX) / *global_scale;
  }

  float scale_dec_b;
  float w_thread = w[index];
  if constexpr (use_mx_scale) {
    scale_dec_b = simd_max(abs(w_thread));
  } else {
    float w_max_l = simd_max(simd_lid < 16 ? abs(w_thread) : 0.0);
    float w_max_r = simd_max(simd_lid >= 16 ? abs(w_thread) : 0.0);
    scale_dec_b = simd_lid < 16 ? w_max_l : w_max_r;
  }
  scale_dec_b /= bits == 4 ? F4E2M1_MAX : F8E4M3_MAX;
  if constexpr (has_global_scale) {
    scale_dec_b *= scale_enc;
  } else if constexpr (use_mx_scale) {
    scale_dec_b = mx_scale_round_up(scale_dec_b);
  }

  using ScaleType = metal::conditional_t<use_mx_scale, fp8_e8m0, fp8_e4m3>;
  auto s = ScaleType(scale_dec_b);
  uint8_t q_scale = s.bits;
  size_t gindex = index / group_size;
  if (index % group_size == 0) {
    scales[gindex] = q_scale;
  }

  float scale_enc_b = float(s);
  scale_enc_b = (scale_enc_b == 0) ? 0.0f : (scale_enc / scale_enc_b);
  uint8_t output = Quantize<bits>{}(w_thread * scale_enc_b);
  if (bits == 4) {
    uint8_t sval = simd_shuffle_down(output, 1);
    output |= sval << bits;
  }
  constexpr int pack_factor = bits == 8 ? 1 : 2;
  if (index % pack_factor == 0) {
    out[index / pack_factor] = output;
  }
}

template <typename T, int group_size, int bits, bool has_global_scale>
[[kernel]] void fp_dequantize(
    const device uint8_t* w [[buffer(0)]],
    const device uint8_t* scales [[buffer(1)]],
    const device float* global_scale [[buffer(2)]],
    device T* out [[buffer(3)]],
    uint2 index [[thread_position_in_grid]],
    uint2 grid_dim [[threads_per_grid]]) {
  constexpr bool use_mx_scale = group_size == 32;
  constexpr int pack_factor = bits == 8 ? 1 : 2;
  size_t offset = index.x + grid_dim.x * size_t(index.y);
  size_t oindex = offset * pack_factor;
  size_t gindex = oindex / group_size;

  out += oindex;

  float inv_scale_enc = 1.0f;
  if constexpr (has_global_scale) {
    inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX);
  }

  using ScaleType = metal::conditional_t<use_mx_scale, fp8_e8m0, fp8_e4m3>;
  auto q_scale = ((device ScaleType*)(scales))[gindex];
  auto scale = float(q_scale);
  if constexpr (has_global_scale) {
    scale *= inv_scale_enc;
  }

  uint val = w[offset];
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

template <typename T, int group_size, int bits, bool has_global_scale>
[[kernel]] void fp_quantize_dequantize(
    const device T* w [[buffer(0)]],
    const device float* global_scale [[buffer(1)]],
    device T* out [[buffer(2)]],
    uint2 tidx [[thread_position_in_grid]],
    uint2 grid_dim [[threads_per_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr bool use_mx_scale = group_size == 32;
  size_t index = tidx.x + grid_dim.x * size_t(tidx.y);

  float scale_enc = 1.0f;
  if constexpr (has_global_scale) {
    scale_enc = (F8E4M3_MAX * F4E2M1_MAX) / *global_scale;
  }

  float scale_dec_b;
  float w_thread = w[index];
  if constexpr (use_mx_scale) {
    scale_dec_b = simd_max(abs(w_thread));
  } else {
    float w_max_l = simd_max(simd_lid < 16 ? abs(w_thread) : 0.0);
    float w_max_r = simd_max(simd_lid >= 16 ? abs(w_thread) : 0.0);
    scale_dec_b = simd_lid < 16 ? w_max_l : w_max_r;
  }
  scale_dec_b /= bits == 4 ? F4E2M1_MAX : F8E4M3_MAX;
  if constexpr (has_global_scale) {
    scale_dec_b *= scale_enc;
  } else if constexpr (use_mx_scale) {
    scale_dec_b = mx_scale_round_up(scale_dec_b);
  }

  using ScaleType = metal::conditional_t<use_mx_scale, fp8_e8m0, fp8_e4m3>;
  auto scale = float(ScaleType(scale_dec_b));

  float scale_enc_b = (scale == 0) ? 0.0f : (scale_enc / scale);
  uint8_t output = Quantize<bits>{}(w_thread * scale_enc_b);

  out[index] = static_cast<T>((scale / scale_enc) * Dequantize<bits>{}(output));
}
