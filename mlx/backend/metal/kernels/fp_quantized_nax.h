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

template <int wsize = 8, int bits>
inline constexpr short get_pack_factor() {
  return wsize / bits;
}

template <int wsize = 8>
inline constexpr short get_bytes_per_pack() {
  return wsize / 8;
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

  MLX_MTL_CONST short n_reads_per_scale = (n_reads * pack_factor) <= group_size
      ? n_reads
      : (group_size / pack_factor);
  MLX_MTL_CONST short n_steps_per_read = n_reads / n_reads_per_scale;

  MLX_MTL_CONST short n_groups = BCOLS / group_size;

  const int src_ld;
  const int tile_stride;
  const int group_stride;

  const short thread_idx;
  const short bi;
  const short bj;

  const short group_id;

  threadgroup T* dst;
  const device uint8_t* src;
  const device uint8_t* scales;

  QuantizedBlockLoader(
      const device uint8_t* src_,
      const device uint8_t* scales_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]]) thread
      : src_ld(src_ld_),
        tile_stride(
            reduction_dim ? BCOLS_PACKED* bytes_per_pack
                          : BROWS * src_ld * bytes_per_pack / pack_factor),
        group_stride(BROWS* src_ld / group_size),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads* thread_idx / BCOLS_PACKED),
        bj((n_reads * thread_idx) % BCOLS_PACKED),
        group_id((bj * pack_factor) / group_size),
        dst(dst_ + bi * dst_ld + bj * pack_factor),
        src(src_ + bi * src_ld * bytes_per_pack / pack_factor +
            bj * bytes_per_pack),
        scales(scales_ + bi * src_ld / group_size + group_id) {}

  void load_unsafe() const thread {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }

    int k = 0;
    for (int i = 0; i < n_steps_per_read; i++) {
      float scale = float(dequantize_scale<T, group_size>(scales[i]));
      for (int j = 0; j < n_reads_per_scale; j++) {
        dequantize<T, bits>(
            src[k * bytes_per_pack], scale, dst + k * pack_factor);
        k++;
      }
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }

    // Do not read columns past the tile, they can be past the buffer end.
    if (bi >= src_tile_dim.y || bj * pack_factor >= src_tile_dim.x) {
      for (int i = 0; i < n_reads * pack_factor; i++) {
        dst[i] = T(0);
      }
      return;
    }

    int k = 0;
    for (int i = 0; i < n_steps_per_read; i++) {
      if ((bj + k) * pack_factor >= src_tile_dim.x) {
        for (int j = k * pack_factor; j < n_reads * pack_factor; j++) {
          dst[j] = T(0);
        }
        return;
      }
      float scale = float(dequantize_scale<T, group_size>(scales[i]));
      for (int j = 0; j < n_reads_per_scale; j++) {
        dequantize<T, bits>(
            src[k * bytes_per_pack], scale, dst + k * pack_factor);
        k++;
      }
    }
  }

  void next() thread {
    src += tile_stride;
    if (reduction_dim == 1) {
      scales += n_groups;
    } else {
      scales += group_stride;
    }
  }
};

using namespace mlx::steel;

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool aligned_N,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2,
    typename Wtype = bfloat,
    typename U = T>
METAL_FUNC void fp_qmm_t_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device T* x,
    device U* y,
    threadgroup Wtype* Ws,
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

  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();

  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));

  // Instantiate Loader
  using loader_w_t = QuantizedBlockLoader<
      Wtype,
      BN,
      BK,
      BK_padded,
      1,
      WM * WN * SIMD_SIZE,
      group_size,
      bits>;

  // Set the block
  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;

  auto wl = (const device uint8_t*)w;

  x += y_row * static_cast<int64_t>(K);
  wl += y_col * K_w;
  scales += y_col * K_g;
  y += y_row * static_cast<int64_t>(N) + y_col;

  // Make the weight loader
  loader_w_t loader_w(wl, scales, K, Ws, simd_gid, simd_lid);

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  const short tm = SM * (simd_gid / WN);
  const short tn = SN * (simd_gid % WN);

  constexpr bool transpose_a = false;
  constexpr bool transpose_b = true;

  const short sgp_sm = min(int(SM), M - (y_row + tm));
  const bool is_unaligned_sm = (sgp_sm != SM);

  const short sgp_sn = aligned_N ? SN : min(int(SN), N - (y_col + tn));

  const short tgp_bn = aligned_N ? BN : min(BN, int(N - (y_col)));
  const bool is_unaligned_bn = aligned_N ? false : (tgp_bn != BN);

  using AccumType = float;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  x += tm * K;

  dispatch_bool(!is_unaligned_sm, [&](auto kAlignedM) {
    dispatch_bool(aligned_N || !is_unaligned_bn, [&](auto kAlignedN) {
      for (int k = 0; k < K_eff; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (kAlignedN.value) {
          loader_w.load_unsafe();
        } else {
          loader_w.load_safe(short2(BK, tgp_bn));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < BK; kk1 += SK) {
          NAXTile<T, TM, TK> Atile;
          NAXTile<Wtype, TN, TK> Btile;

          volatile int compiler_barrier;

          if constexpr (kAlignedM.value) {
            Atile.load(x + kk1, K);
          } else {
            Atile.load_safe(x + kk1, K, short2(SK, sgp_sm));
          }

          Btile.template load<Wtype, BK_padded, 1>(Ws + tn * BK_padded + kk1);

          tile_matmad_nax(
              Dtile,
              Atile,
              metal::bool_constant<transpose_a>{},
              Btile,
              metal::bool_constant<transpose_b>{});

          (void)compiler_barrier;
        }

        x += BK;
        loader_w.next();
      }

      if constexpr (has_global_scale) {
        const float inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX);
        STEEL_PRAGMA_UNROLL
        for (short i = 0; i < Dtile.kElemsPerTile; i++) {
          Dtile.elems()[i] *= inv_scale_enc;
        }
      }

      // Store results to device memory
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if constexpr (kAlignedM.value && kAlignedN.value) {
        Dtile.store(y + tm * N + tn, N);
      } else if (kAlignedM.value && sgp_sn == SN) {
        Dtile.store(y + tm * N + tn, N);
      } else {
        Dtile.store_safe(y + tm * N + tn, N, short2(sgp_sn, sgp_sm));
      }
    });
  });
}

template <typename Wtype, int group_size, int bits>
METAL_FUNC vec<Wtype, 4> dequantize_fp_x4(uint q, uint8_t s) {
  half2 a;
  half2 b;
  if constexpr (bits == 4) {
    const uint lo = (q & 0x000f) | ((q & 0x00f0) << 12);
    const uint hi = ((q >> 8) & 0x000f) | ((q & 0xf000) << 4);
    a = as_type<half2>(((lo & 0x00070007) << 9) | ((lo & 0x00080008) << 12));
    b = as_type<half2>(((hi & 0x00070007) << 9) | ((hi & 0x00080008) << 12));
  } else {
    const uint lo = (q & 0x000000ff) | ((q & 0x0000ff00) << 8);
    const uint hi = ((q >> 16) & 0x000000ff) | ((q >> 8) & 0x00ff0000);
    a = as_type<half2>(((lo & 0x00800080) << 8) | ((lo & 0x007f007f) << 7));
    b = as_type<half2>(((hi & 0x00800080) << 8) | ((hi & 0x007f007f) << 7));
  }
  if constexpr (group_size == 16) {
    const half scale = dequantize_scale<half, group_size>(s);
    a = (a * half2(16384.0h)) * scale;
    b = (b * half2(16384.0h)) * scale;
    return vec<Wtype, 4>(Wtype(a.x), Wtype(a.y), Wtype(b.x), Wtype(b.y));
  } else {
    const float scale = dequantize_scale<float, group_size>(s) *
        (bits == 4 ? 16384.0f : 256.0f);
    return vec<Wtype, 4>(
        Wtype(float(a.x) * scale),
        Wtype(float(a.y) * scale),
        Wtype(float(b.x) * scale),
        Wtype(float(b.y) * scale));
  }
}

// QuantizedBlockLoader's thread mapping split into two steps: fetch() reads the
// packed words and scales for one BK step into registers, store() dequantizes
// them into threadgroup memory.
template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short tgp_size,
    short group_size,
    short bits>
struct FpQuantizedBlockLoaderStaged {
  MLX_MTL_CONST short pack_factor = get_pack_factor<8, bits>();
  MLX_MTL_CONST short BCOLS_PACKED = BCOLS / pack_factor;
  MLX_MTL_CONST short n_reads = (BCOLS_PACKED * BROWS) / tgp_size;
  MLX_MTL_CONST short n_words = n_reads / 4;
  MLX_MTL_CONST short n_vals = n_reads * pack_factor;
  MLX_MTL_CONST short n_scales = (n_vals + group_size - 1) / group_size;

  static_assert(
      BCOLS_PACKED * BROWS >= tgp_size && n_words * 4 == n_reads,
      "Every thread loads whole words");
  static_assert(
      n_vals <= BCOLS && n_vals % 8 == 0 &&
          (n_vals % group_size == 0 || group_size % n_vals == 0),
      "A thread's values must lie in one row and whole groups");

  const short thread_idx;
  const short bi;
  const short bj;
  const device uint8_t* src;
  const device uint8_t* scales;
  uint32_t raw[n_words];
  uint8_t s[n_scales];

  FpQuantizedBlockLoaderStaged(
      const device uint8_t* src_,
      const device uint8_t* scales_,
      const int src_ld,
      ushort simd_group_id,
      ushort simd_lane_id) thread
      : thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads* thread_idx / BCOLS_PACKED),
        bj((n_reads * thread_idx) % BCOLS_PACKED),
        src(src_ + bi * src_ld / pack_factor + bj),
        scales(scales_ + bi * src_ld / group_size) {}

  // k: first column of the step
  void fetch(const int k) thread {
    auto p = (const device uint32_t*)(src + k / pack_factor);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_words; i++) {
      raw[i] = p[i];
    }
    const int g = (k + bj * pack_factor) / group_size;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_scales; i++) {
      s[i] = scales[g + i];
    }
  }

  // Dequantize 4 values at a time, then write 8 values per store
  void store(threadgroup T* dst) const thread {
    constexpr short vals_per_word = 4 * pack_factor;
    T v[n_vals];
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_vals; i += 4) {
      const uint q = raw[i / vals_per_word] >> (bits * (i % vals_per_word));
      const vec<T, 4> d =
          dequantize_fp_x4<T, group_size, bits>(q, s[i / group_size]);
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < 4; j++) {
        v[i + j] = d[j];
      }
    }
    dst += bi * dst_ld + bj * pack_factor;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < n_vals; i += 8) {
      *(threadgroup vec<T, 8>*)(dst + i) = *(thread vec<T, 8>*)(v + i);
    }
  }
};

// Each simdgroup computes SM rows and prefetches the next activation tile.
// Weights use two threadgroup buffers with one barrier between K steps.
template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    typename Wtype,
    typename U = T,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int SM = 16>
METAL_FUNC void fp_qmm_t_nax_staged_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device T* x,
    device U* y,
    threadgroup Wtype* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    const int k_end,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  static_assert(BK == 64 && BN == 64, "64-column tiles");
  static_assert(SM > 0 && SM % 16 == 0 && BM % SM == 0, "Whole row fragments");
  static_assert(
      sizeof(T) == 2 && sizeof(Wtype) == 2,
      "Two tiles fit threadgroup memory for 16-bit types");

  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));
  constexpr int tile_size = BN * BK_padded;

  using loader_w_t = FpQuantizedBlockLoaderStaged<
      Wtype,
      BN,
      BK,
      BK_padded,
      (BM / SM) * SIMD_SIZE,
      group_size,
      bits>;
  using a_frag_t = typename BaseNAXFrag::template dtype_frag_t<T>;
  using b_frag_t = typename BaseNAXFrag::template dtype_frag_t<Wtype>;

  const int K_w = K / pack_factor;
  const int K_g = K / group_size;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;

  loader_w_t loader_w(
      (const device uint8_t*)w + y_col * K_w,
      scales + y_col * K_g,
      K,
      simd_gid,
      simd_lid);

  // This simdgroup's rows and the two rows each thread holds in a fragment
  const int tile_rows = min(BM, M - y_row);
  constexpr int TM = SM / 16;
  const int sm = SM * int(simd_gid);
  const int rows = min(SM, tile_rows - sm);
  const short2 sc = BaseNAXFrag::get_coord();
  const device T* x0[TM];
  const device T* x1[TM];
  STEEL_PRAGMA_UNROLL
  for (short m = 0; m < TM; m++) {
    const int r0 = min(sm + m * 16 + int(sc.y), tile_rows - 1);
    const int r1 = min(sm + m * 16 + int(sc.y) + 8, tile_rows - 1);
    x0[m] = x + (y_row + r0) * static_cast<int64_t>(K) + sc.x;
    x1[m] = x + (y_row + r1) * static_cast<int64_t>(K) + sc.x;
  }

  NAXTile<float, TM, BN / 16> Dtile;
  Dtile.clear();
  vec<T, 4> a_cur[BK / 16][TM][2];
  vec<T, 4> a_next[BK / 16][TM][2];

  loader_w.fetch(0);
  loader_w.store(Ws);
  if (rows > 0) {
    STEEL_PRAGMA_UNROLL
    for (short s = 0; s < BK / 16; s++) {
      STEEL_PRAGMA_UNROLL
      for (short m = 0; m < TM; m++) {
        a_cur[s][m][0] = *(const device vec<T, 4>*)(x0[m] + s * 16);
        a_cur[s][m][1] = *(const device vec<T, 4>*)(x1[m] + s * 16);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int k = 0, it = 0; k < k_end; k += BK, it++) {
    const bool more = k + BK < k_end;
    if (more) {
      loader_w.fetch(k + BK);
    }
    if (rows > 0) {
      const int kn = more ? k + BK : k;
      STEEL_PRAGMA_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        STEEL_PRAGMA_UNROLL
        for (short m = 0; m < TM; m++) {
          a_next[s][m][0] = *(const device vec<T, 4>*)(x0[m] + kn + s * 16);
          a_next[s][m][1] = *(const device vec<T, 4>*)(x1[m] + kn + s * 16);
        }
      }
      const threadgroup Wtype* ws =
          Ws + (it & 1) * tile_size + sc.y * BK_padded + sc.x;
      STEEL_PRAGMA_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < BN / 16; j += 2) {
          const threadgroup Wtype* p0 = ws + (j * 16) * BK_padded + s * 16;
          const threadgroup Wtype* p1 = p0 + 16 * BK_padded;
          b_frag_t b0;
          b_frag_t b1;
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const vec<Wtype, 4> u0 =
                *(const threadgroup vec<Wtype, 4>*)(p0 + h * 8 * BK_padded);
            const vec<Wtype, 4> u1 =
                *(const threadgroup vec<Wtype, 4>*)(p1 + h * 8 * BK_padded);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              b0[h * 4 + c] = u0[c];
              b1[h * 4 + c] = u1[c];
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short m = 0; m < TM; m++) {
            a_frag_t a;
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              a[c] = a_cur[s][m][0][c];
              a[4 + c] = a_cur[s][m][1][c];
            }
            BaseNAXFrag::mma(
                Dtile.frag_at(m, j),
                Dtile.frag_at(m, j + 1),
                a,
                metal::bool_constant<false>{},
                b0,
                b1,
                metal::bool_constant<true>{});
          }
        }
      }
      STEEL_PRAGMA_UNROLL
      for (short s = 0; s < BK / 16; s++) {
        STEEL_PRAGMA_UNROLL
        for (short m = 0; m < TM; m++) {
          a_cur[s][m][0] = a_next[s][m][0];
          a_cur[s][m][1] = a_next[s][m][1];
        }
      }
    }
    if (more) {
      loader_w.store(Ws + ((it + 1) & 1) * tile_size);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (rows <= 0) {
    return;
  }
  if constexpr (has_global_scale) {
    const float inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < Dtile.kElemsPerTile; i++) {
      Dtile.elems()[i] *= inv_scale_enc;
    }
  }
  y += (y_row + sm) * static_cast<int64_t>(N) + y_col;
  if (rows == SM) {
    Dtile.store(y, N);
  } else {
    Dtile.store_safe(y, N, short2(BN, rows));
  }
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale = false,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2,
    typename Wtype = bfloat>
METAL_FUNC void fp_qmm_n_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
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
  (void)M;

  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();

  constexpr int BN_padded = (BN + 16 / sizeof(T));

  using loader_w_t = QuantizedBlockLoader<
      T,
      BK,
      BN,
      BN_padded,
      0,
      WM * WN * SIMD_SIZE,
      group_size,
      bits>;

  // Set the block
  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int y_row = tid.y * BM;
  const int y_col = tid.x * BN;

  auto wl = (const device uint8_t*)w;

  x += y_row * static_cast<int64_t>(K);
  wl += y_col * K_w;
  scales += y_col * K_g;
  y += y_row * static_cast<int64_t>(N) + y_col;

  // Make the x loader and mma operation
  // const short num_els = min(BM, M - y_row);
  // const short num_outs = min(BN, N - y_col);
  loader_w_t loader_w(wl, scales, K, Ws, simd_gid, simd_lid);

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  const short tm = SM * (simd_gid / WN);
  const short tn = SN * (simd_gid % WN);

  const short ldb_tgp = BN_padded;

  constexpr bool transpose_a = false;
  constexpr bool transpose_b = false;

  using AccumType = float;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  x += tm * K;

  for (int k = 0; k < K; k += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    loader_w.load_unsafe();
    threadgroup_barrier(mem_flags::mem_threadgroup);

    STEEL_PRAGMA_NO_UNROLL
    for (int kk1 = 0; kk1 < BK; kk1 += SK) {
      NAXTile<T, TM, TK> Atile;
      NAXTile<Wtype, TK, TN> Btile;

      volatile int compiler_barrier;

      Atile.load(x + kk1, K);
      Btile.template load<T, BN_padded, 1>(Ws + tn + kk1 * ldb_tgp);

      tile_matmad_nax(
          Dtile,
          Atile,
          metal::bool_constant<transpose_a>{},
          Btile,
          metal::bool_constant<transpose_b>{});

      (void)compiler_barrier;
    }

    x += BK;
    loader_w.next();
  }

  // Store results to device memory
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if constexpr (has_global_scale) {
    const float inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < Dtile.kElemsPerTile; i++) {
      Dtile.elems()[i] *= inv_scale_enc;
    }
  }

  Dtile.store(y + tm * N + tn, N);
}

template <typename T, typename S>
METAL_FUNC void adjust_matrix_offsets(
    const device T*& x,
    const device uint32_t*& w,
    const device S*& scales,
    device T*& y,
    int64_t output_stride,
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
  y += static_cast<int64_t>(tid.z) * output_stride;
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
    int64_t output_stride,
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
  y += static_cast<int64_t>(tid.z) * output_stride;
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool aligned_N,
    bool batched,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2,
    typename Wtype = bfloat>
[[kernel]] void fp_qmm_t_nax(
    const device uint32_t* w,
    const device uint8_t* scales,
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

  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));

  // WN == 1 selects the staged impl
  threadgroup Wtype Ws[(WN == 1 ? 2 : 1) * BN * BK_padded];

  if (batched) {
    adjust_matrix_offsets(
        x,
        w,
        scales,
        y,
        int64_t(M) * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }
  if constexpr (WN == 1) {
    static_assert(aligned_N, "Staged impl");
    fp_qmm_t_nax_staged_impl<
        T,
        group_size,
        bits,
        has_global_scale,
        Wtype,
        T,
        BM,
        BK,
        BN,
        BM / WM>(
        w, scales, global_scale, x, y, Ws, K, N, M, K, tid, simd_gid, simd_lid);
  } else {
    fp_qmm_t_impl<
        T,
        group_size,
        bits,
        has_global_scale,
        aligned_N,
        BM,
        BK,
        BN,
        WM,
        WN,
        Wtype>(
        w,
        scales,
        global_scale,
        x,
        y,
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
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool aligned_N,
    bool batched, // unused
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2,
    typename Wtype = bfloat>
[[kernel]] void fp_qmm_t_nax_splitk(
    const device uint32_t* w [[buffer(0)]],
    const device uint8_t* scales [[buffer(1)]],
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
  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));
  constexpr int pack_factor = get_pack_factor<8, bits>();
  constexpr int bytes_per_pack = get_bytes_per_pack();

  threadgroup Wtype Ws[(WN == 1 ? 2 : 1) * BN * BK_padded];

  const int k_start = tid.z * k_partition_size;
  x += k_start;
  auto wl = (const device uint8_t*)w;
  wl += k_start * bytes_per_pack / pack_factor;
  scales += k_start / group_size;
  y += tid.z * static_cast<int64_t>(split_k_partition_stride);

  if constexpr (WN == 1) {
    static_assert(aligned_N, "Staged impl");
    fp_qmm_t_nax_staged_impl<
        T,
        group_size,
        bits,
        has_global_scale,
        Wtype,
        float,
        BM,
        BK,
        BN,
        BM / WM>(
        (const device uint32_t*)wl,
        scales,
        global_scale,
        x,
        y,
        Ws,
        K,
        N,
        M,
        k_partition_size,
        tid,
        simd_gid,
        simd_lid);
  } else {
    fp_qmm_t_impl<
        T,
        group_size,
        bits,
        has_global_scale,
        aligned_N,
        BM,
        BK,
        BN,
        WM,
        WN,
        Wtype,
        float>(
        (const device uint32_t*)wl,
        scales,
        global_scale,
        x,
        y,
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
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unimplemented
    bool aligned_N, // unused
    bool batched,
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2,
    typename Wtype = bfloat>
[[kernel]] void fp_qmm_n_nax(
    const device uint32_t* w,
    const device uint8_t* scales,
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
        int64_t(M) * N,
        x_batch_ndims,
        x_shape,
        x_strides,
        w_batch_ndims,
        w_shape,
        w_strides,
        s_strides,
        tid);
  }

  fp_qmm_n_impl<T, group_size, bits, false, BM, BK, BN, WM, WN, Wtype>(
      w, scales, nullptr, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    bool aligned_N,
    bool batched, // unused
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2,
    typename Wtype = bfloat>
[[kernel]] void fp_gather_qmm_t_nax(
    const device uint32_t* w,
    const device uint8_t* scales,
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

  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));

  threadgroup Wtype Ws[BN * BK_padded];

  adjust_matrix_offsets<has_global_scale>(
      x,
      w,
      scales,
      global_scale,
      lhs_indices,
      rhs_indices,
      y,
      int64_t(M) * N,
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
      BM,
      BK,
      BN,
      WM,
      WN,
      Wtype>(
      w,
      scales,
      global_scale,
      x,
      y,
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
    bool has_global_scale, // unimplemented
    bool aligned_N, // unused
    bool batched, // unused
    int BM = 64,
    int BK = 64,
    int BN = 64,
    int WM = 2,
    int WN = 2,
    typename Wtype = bfloat>
[[kernel]] void fp_gather_qmm_n_nax(
    const device uint32_t* w,
    const device uint8_t* scales,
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
      int64_t(M) * N,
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
  fp_qmm_n_impl<T, group_size, bits, false, BM, BK, BN, WM, WN, Wtype>(
      w, scales, nullptr, x, y, Xs, Ws, K, N, M, tid, lid, simd_gid, simd_lid);
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale, // unimplemented
    bool transpose,
    int BM,
    int BN,
    int BK,
    int WM,
    int WN,
    typename Wtype = bfloat>
[[kernel]] void fp_gather_qmm_rhs_nax(
    const device T* x,
    const device uint32_t* w,
    const device uint8_t* scales,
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
  constexpr int BK_padded = (BK + 16 / sizeof(Wtype));
  constexpr int BN_padded = (BN + 16 / sizeof(Wtype));

  using loader_w_t = QuantizedBlockLoader<
      Wtype,
      transpose ? BN : BK,
      transpose ? BK : BN,
      transpose ? BK_padded : BN_padded,
      transpose,
      WM * WN * SIMD_SIZE,
      group_size,
      bits>;

  threadgroup Wtype Ws[transpose ? BN * BK_padded : BK * BN_padded];

  // Compute the block
  const int K_w = K * bytes_per_pack / pack_factor;
  const int K_g = K / group_size;
  const int N_w = N * bytes_per_pack / pack_factor;
  const int N_g = N / group_size;
  const int K_it = K / BK;
  const size_t stride_w = transpose ? N * K_w : K * N_w;
  const size_t stride_s = transpose ? N * K_g : K * N_g;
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
  const short2 tile_w =
      transpose ? short2(k_remain, tgp_bn) : short2(tgp_bn, k_remain);

  // Move x and output to the correct block
  auto wl = (const device uint8_t*)w;
  x += y_row_long * K;
  y += y_row_long * N + y_col_long;
  wl += transpose ? y_col_long * K_w : y_col * bytes_per_pack / pack_factor;
  scales += transpose ? y_col_long * K_g : y_col / group_size;

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  const short tm = SM * (simd_group_id / WN);
  const short tn = SN * (simd_group_id % WN);

  const short sgp_sm = short(clamp(int(tgp_bm) - tm, 0, int(SM)));
  const short sgp_sn = align_N ? SN : min(int(SN), max(0, (N - (y_col + tn))));

  const bool rows_in_bounds = y_row + tm + SM <= M;
  const bool is_unaligned_bn = align_N ? false : (tgp_bn != BN);

  constexpr short BR = transpose ? TN : TK;
  constexpr short BC = transpose ? TK : TN;

  using AccumType = float;

  const bool sg_active = sgp_sm > 0;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  const device T* xn = x + tm * K;

  // Prepare threadgroup loading operations
  thread loader_w_t loader_w(
      wl + group * stride_w,
      scales + group * stride_s,
      transpose ? K : N,
      Ws,
      simd_group_id,
      simd_lane_id);

  dispatch_bool(rows_in_bounds, [&](auto kAlignedM) {
    dispatch_bool(align_N || !is_unaligned_bn, [&](auto kAlignedN) {
      for (int k = 0; k < K_it; k++) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (kAlignedN.value) {
          loader_w.load_unsafe();
        } else {
          loader_w.load_safe(
              transpose ? short2(BK, tgp_bn) : short2(tgp_bn, BK));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < BK; kk1 += SK) {
          if (sg_active) {
            NAXTile<T, TM, TK> Atile;
            NAXTile<Wtype, BR, BC> Btile;

            volatile int compiler_barrier;

            if constexpr (kAlignedM.value) {
              Atile.load(xn + kk1, K);
            } else {
              Atile.load_safe(xn + kk1, K, short2(SK, sgp_sm));
            }

            if constexpr (transpose) {
              Btile.template load<Wtype, BK_padded, 1>(
                  Ws + tn * BK_padded + kk1);
            } else {
              Btile.template load<Wtype, BN_padded, 1>(
                  Ws + tn + kk1 * BN_padded);
            }

            tile_matmad_nax(
                Dtile,
                Atile,
                metal::bool_constant<false>{},
                Btile,
                metal::bool_constant<transpose>{});

            (void)compiler_barrier;
          }
        }

        xn += BK;
        loader_w.next();
      }

      if (!align_K) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        loader_w.load_safe(tile_w);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < BK; kk1 += SK) {
          if (sg_active) {
            NAXTile<T, TM, TK> Atile;
            NAXTile<Wtype, BR, BC> Btile;

            volatile int compiler_barrier;

            const short psk = min(int(SK), max(0, (k_remain - kk1)));
            Atile.load_safe(xn + kk1, K, short2(psk, sgp_sm));

            if constexpr (transpose) {
              Btile.template load<Wtype, BK_padded, 1>(
                  Ws + tn * BK_padded + kk1);
            } else {
              Btile.template load<Wtype, BN_padded, 1>(
                  Ws + tn + kk1 * BN_padded);
            }

            tile_matmad_nax(
                Dtile,
                Atile,
                metal::bool_constant<false>{},
                Btile,
                metal::bool_constant<transpose>{});

            (void)compiler_barrier;
          }
        }
      }

      if constexpr (has_global_scale) {
        if (sg_active) {
          const float inv_scale_enc =
              global_scale[group] / (F8E4M3_MAX * F4E2M1_MAX);
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < Dtile.kElemsPerTile; i++) {
            Dtile.elems()[i] *= inv_scale_enc;
          }
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Store results to device memory
      if constexpr (kAlignedN.value) {
        if (sgp_sm == SM) {
          Dtile.store(y + tm * N + tn, N);
        } else {
          Dtile.store_slice(
              y + tm * N + tn, N, short2(0, 0), short2(SN, sgp_sm));
        }
      } else {
        Dtile.store_slice(
            y + tm * N + tn, N, short2(0, 0), short2(sgp_sn, sgp_sm));
      }
    });
  });
}

template <
    typename T,
    int group_size,
    int bits,
    bool has_global_scale,
    int WK = 8,
    int BN = 32,
    typename Wtype = bfloat>
[[kernel]] void fp_qmv_nax(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device float* global_scale,
    const device T* x,
    device T* y,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
  static_assert(BN % 32 == 0, "BN should be divisible by 32");
  static_assert(
      (group_size == 16 && bits == 4) ||
          (group_size == 32 && (bits == 4 || bits == 8)),
      "qmv_nax reads nvfp4, mxfp4 and mxfp8");

  using Frag = BaseNAXFrag;
  using scale_bits_t = metal::conditional_t<group_size == 16, ushort, uint8_t>;
  constexpr int BK = 128;
  constexpr short TK = BK / 16;
  constexpr short TN = BN / 16;
  constexpr int pack_factor = 8 / bits;
  constexpr short loads = bits / 4;

  const short2 coord = Frag::get_coord();
  const short fm = coord.y;
  const int k_lane = 8 * coord.x;
  const int row_bytes = K / pack_factor;
  const int row_scales = K / group_size;

  const int y_col = tid.x * BN;
  auto wl = (const device uint8_t*)w +
      (y_col + fm) * static_cast<int64_t>(row_bytes) + k_lane / pack_factor;
  scales +=
      (y_col + fm) * static_cast<int64_t>(row_scales) + k_lane / group_size;
  x += fm * static_cast<int64_t>(K) + k_lane;
  y += y_col;
  const bool x_rows[2] = {fm < M, fm + 8 < M};

  NAXTile<float, 1, TN> Dtile;
  Dtile.clear();

  for (int k = simd_gid * BK; k < K; k += WK * BK) {
    vec<T, 8> xs[2][4];
    STEEL_PRAGMA_UNROLL
    for (short r = 0; r < 2; r++) {
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < 4; i++) {
        xs[r][i] = x_rows[r]
            ? *(const device vec<T, 8>*)(x + r * 8 * static_cast<int64_t>(K) +
                                         k + 8 * i)
            : vec<T, 8>(0);
      }
    }
    uint4 ws[TN][2][loads];
    scale_bits_t ss[TN][2];
    STEEL_PRAGMA_UNROLL
    for (short t = 0; t < TN; t++) {
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; r++) {
        const int row = 16 * t + 8 * r;
        const device uint8_t* wt =
            wl + row * static_cast<int64_t>(row_bytes) + k / pack_factor;
        const device uint8_t* st =
            scales + row * static_cast<int64_t>(row_scales) + k / group_size;
        STEEL_PRAGMA_UNROLL
        for (short l = 0; l < loads; l++) {
          ws[t][r][l] = *(const device uint4*)(wt + 16 * l);
        }
        ss[t][r] = *(const device scale_bits_t*)st;
      }
    }

    STEEL_PRAGMA_UNROLL
    for (short f = 0; f < TK; f++) {
      typename Frag::template dtype_frag_t<T> a;
      STEEL_PRAGMA_UNROLL
      for (short r = 0; r < 2; r++) {
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < 4; j++) {
          a[4 * r + j] = xs[r][f / 2][4 * (f % 2) + j];
        }
      }
      typename Frag::template dtype_frag_t<Wtype> b[TN];
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; t++) {
        STEEL_PRAGMA_UNROLL
        for (short r = 0; r < 2; r++) {
          uint q;
          if constexpr (bits == 4) {
            q = ws[t][r][0][f / 2] >> (16 * (f % 2));
          } else {
            q = ws[t][r][f / 4][f % 4];
          }
          uint8_t s = ss[t][r];
          if constexpr (group_size == 16) {
            s = ss[t][r] >> (8 * (f / 4));
          }
          const vec<Wtype, 4> v =
              dequantize_fp_x4<Wtype, group_size, bits>(q, s);
          STEEL_PRAGMA_UNROLL
          for (short j = 0; j < 4; j++) {
            b[t][4 * r + j] = v[j];
          }
        }
      }
      STEEL_PRAGMA_UNROLL
      for (short t = 0; t < TN; t += 2) {
        Frag::mma(
            Dtile.frag_at(0, t),
            Dtile.frag_at(0, t + 1),
            a,
            metal::bool_constant<false>{},
            b[t],
            b[t + 1],
            metal::bool_constant<true>{});
      }
    }
  }

  threadgroup float Ps[(WK - 1) * 16 * BN];
  if (simd_gid > 0) {
    Dtile.template store<float, BN, 1>(Ps + (simd_gid - 1) * 16 * BN);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_gid == 0) {
    for (int i = 0; i < WK - 1; i++) {
      NAXTile<float, 1, TN> Ptile;
      Ptile.template load<float, BN, 1>(Ps + i * 16 * BN);
      STEEL_PRAGMA_UNROLL
      for (short j = 0; j < Dtile.kNumFrags; j++) {
        Dtile.val_frags[j] += Ptile.val_frags[j];
      }
    }
    if constexpr (has_global_scale) {
      const float inv_scale_enc = *global_scale / (F8E4M3_MAX * F4E2M1_MAX);
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < Dtile.kElemsPerTile; i++) {
        Dtile.elems()[i] *= inv_scale_enc;
      }
    }
    Dtile.store_rows(y, N, M);
  }
}
