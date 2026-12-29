// Copyright © 2023-2024 Apple Inc.

#define MLX_MTL_CONST static constant constexpr const
#define MLX_MTL_LOOP_UNROLL _Pragma("clang loop unroll(full)")

using namespace metal;

// Based on GPU merge sort algorithm at
// https://github.com/NVIDIA/cccl/tree/main/cub/cub

///////////////////////////////////////////////////////////////////////////////
// Thread-level sort & comparators
///////////////////////////////////////////////////////////////////////////////

template <typename T>
METAL_FUNC void thread_swap(thread T& a, thread T& b) {
  T w = a;
  a = b;
  b = w;
}

template <typename T, typename = void>
struct Init {
  static constexpr constant T v = Limits<T>::max;
};

template <typename T>
struct Init<T, metal::enable_if_t<metal::is_floating_point_v<T>>> {
  static constexpr constant T v = metal::numeric_limits<T>::quiet_NaN();
};

template <>
struct Init<complex64_t> {
  static constexpr constant complex64_t v = complex64_t(
      metal::numeric_limits<float>::quiet_NaN(),
      metal::numeric_limits<float>::quiet_NaN());
};

template <typename T>
struct LessThan {
  static constexpr constant T init = Init<T>::v;
  METAL_FUNC bool operator()(T a, T b) const thread {
    if constexpr (metal::is_floating_point_v<T>) {
      bool an = metal::isnan(a);
      bool bn = metal::isnan(b);
      if (an | bn) {
        return (!an) & bn;
      }
    } else if constexpr (metal::is_same_v<T, complex64_t>) {
      bool an = metal::isnan(a.real) || metal::isnan(a.imag);
      bool bn = metal::isnan(b.real) || metal::isnan(b.imag);
      if (an | bn) {
        return (!an) & bn;
      }
    }
    return a < b;
  }
};

template <
    typename ValT,
    typename IdxT,
    bool ARG_SORT,
    short N_PER_THREAD,
    typename CompareOp>
struct ThreadSort {
  static METAL_FUNC void sort(
      thread ValT (&vals)[N_PER_THREAD],
      thread IdxT (&idxs)[N_PER_THREAD]) {
    CompareOp op;
    MLX_MTL_LOOP_UNROLL
    for (short i = 0; i < N_PER_THREAD; ++i) {
      MLX_MTL_LOOP_UNROLL
      for (short j = i & 1; j < N_PER_THREAD - 1; j += 2) {
        if (op(vals[j + 1], vals[j])) {
          thread_swap(vals[j + 1], vals[j]);
          if (ARG_SORT) {
            thread_swap(idxs[j + 1], idxs[j]);
          }
        }
      }
    }
  }
};

///////////////////////////////////////////////////////////////////////////////
// Order-preserving integer keys for scalar floating-point & narrow types
///////////////////////////////////////////////////////////////////////////////

template <typename T>
struct IsScalarFloat {
  static constexpr constant bool value = metal::is_same_v<T, float> ||
      metal::is_same_v<T, half> || metal::is_same_v<T, bfloat16_t>;
};

template <typename T>
struct FloatKeyTraits {
  using KeyT = T;
};

template <>
struct FloatKeyTraits<float> {
  using KeyT = uint32_t;
  static constexpr constant uint32_t sign_bit = 0x80000000u;
  static constexpr constant uint32_t abs_mask = 0x7FFFFFFFu;
  static constexpr constant uint32_t inf_bits = 0x7F800000u;
};

template <>
struct FloatKeyTraits<half> {
  using KeyT = uint16_t;
  static constexpr constant uint16_t sign_bit = 0x8000u;
  static constexpr constant uint16_t abs_mask = 0x7FFFu;
  static constexpr constant uint16_t inf_bits = 0x7C00u;
};

template <>
struct FloatKeyTraits<bfloat16_t> {
  using KeyT = uint16_t;
  static constexpr constant uint16_t sign_bit = 0x8000u;
  static constexpr constant uint16_t abs_mask = 0x7FFFu;
  static constexpr constant uint16_t inf_bits = 0x7F80u;
};

// Order-preserving bijection for value-only float sort (NaNs map to ~0 so they
// sort last; -0.0 maps to 0x7FFF... and +0.0 to 0x8000... preserving sign bit).
template <typename T>
METAL_FUNC typename FloatKeyTraits<T>::KeyT to_float_key(T val) {
  using Traits = FloatKeyTraits<T>;
  using U = typename Traits::KeyT;
  U bits = as_type<U>(val);
  if ((bits & Traits::abs_mask) > Traits::inf_bits) {
    return U(~U(0));
  }
  U mask = (bits & Traits::sign_bit) ? U(~U(0)) : Traits::sign_bit;
  return U(bits ^ mask);
}

template <typename T>
METAL_FUNC T from_float_key(typename FloatKeyTraits<T>::KeyT key) {
  using Traits = FloatKeyTraits<T>;
  using U = typename Traits::KeyT;
  U mask = (key & Traits::sign_bit) ? Traits::sign_bit : U(~U(0));
  return as_type<T>(U(key ^ mask));
}

// Canonicalized order-preserving key for stable float argsort / multi-block
// sort: maps -0.0 to +0.0's key so -0.0 and +0.0 compare equal (preserving
// input relative order) and records whether the original value was -0.0.
template <typename T>
METAL_FUNC typename FloatKeyTraits<T>::KeyT to_stable_float_key(
    T val,
    thread bool& is_neg_zero) {
  using Traits = FloatKeyTraits<T>;
  using U = typename Traits::KeyT;
  U bits = as_type<U>(val);
  if ((bits & Traits::abs_mask) > Traits::inf_bits) {
    is_neg_zero = false;
    return U(~U(0));
  }
  is_neg_zero = (bits == Traits::sign_bit);
  if (is_neg_zero) {
    bits = 0;
  }
  U mask = (bits & Traits::sign_bit) ? U(~U(0)) : Traits::sign_bit;
  return U(bits ^ mask);
}

template <typename T>
METAL_FUNC T
from_stable_float_key(typename FloatKeyTraits<T>::KeyT key, bool is_neg_zero) {
  using Traits = FloatKeyTraits<T>;
  if (is_neg_zero) {
    return as_type<T>(Traits::sign_bit);
  }
  return from_float_key<T>(key);
}

// Order-preserving bijection between <= 2-byte non-float types and uint16_t.
template <
    typename T,
    metal::enable_if_t<metal::is_same_v<T, bool>, bool> = true>
METAL_FUNC uint16_t to_order_key16(T v) {
  return uint16_t(v);
}

template <
    typename T,
    metal::enable_if_t<metal::is_same_v<T, bool>, bool> = true>
METAL_FUNC T from_order_key16(uint16_t k) {
  return bool(k);
}

template <
    typename T,
    metal::enable_if_t<
        !metal::is_floating_point_v<T> && !metal::is_same_v<T, bool> &&
            sizeof(T) <= 2,
        bool> = true>
METAL_FUNC uint16_t to_order_key16(T v) {
  using U = metal::conditional_t<sizeof(T) == 1, uint8_t, uint16_t>;
  constexpr U sign_bit = U(1u << (sizeof(T) * 8 - 1));
  U u = as_type<U>(v);
  if constexpr (metal::is_signed_v<T>) {
    u ^= sign_bit;
  }
  return uint16_t(u);
}

template <
    typename T,
    metal::enable_if_t<
        !metal::is_floating_point_v<T> && !metal::is_same_v<T, bool> &&
            sizeof(T) <= 2,
        bool> = true>
METAL_FUNC T from_order_key16(uint16_t k) {
  using U = metal::conditional_t<sizeof(T) == 1, uint8_t, uint16_t>;
  constexpr U sign_bit = U(1u << (sizeof(T) * 8 - 1));
  U u = U(k);
  if constexpr (metal::is_signed_v<T>) {
    u ^= sign_bit;
  }
  return as_type<T>(u);
}

///////////////////////////////////////////////////////////////////////////////
// SIMD-group Symmetric XOR (SymXOR) bitonic sort (128 elements = 32 lanes x 4)
///////////////////////////////////////////////////////////////////////////////

// --- Path 1: Value-only <= 2-byte keys packed as two ushort2 pairs ---

METAL_FUNC void cas_u16_local(thread uint16_t& a, thread uint16_t& b) {
  uint16_t lo = metal::min(a, b);
  uint16_t hi = metal::max(a, b);
  a = lo;
  b = hi;
}

template <ushort LANE_MASK>
METAL_FUNC void cas_u16x4_lane(thread uint16_t (&k)[4], bool is_low) {
  uint p01 = uint(k[0]) | (uint(k[1]) << 16);
  uint p23 = uint(k[2]) | (uint(k[3]) << 16);
  uint q01 = simd_shuffle_xor(p01, LANE_MASK);
  uint q23 = simd_shuffle_xor(p23, LANE_MASK);
  ushort2 a01 = as_type<ushort2>(p01);
  ushort2 b01 = as_type<ushort2>(q01);
  ushort2 a23 = as_type<ushort2>(p23);
  ushort2 b23 = as_type<ushort2>(q23);
  ushort2 r01 = is_low ? metal::min(a01, b01) : metal::max(a01, b01);
  ushort2 r23 = is_low ? metal::min(a23, b23) : metal::max(a23, b23);
  k[0] = r01.x;
  k[1] = r01.y;
  k[2] = r23.x;
  k[3] = r23.y;
}

METAL_FUNC void cond_reverse4_u16(thread uint16_t (&k)[4], bool rev) {
  if (rev) {
    uint16_t t = k[0];
    k[0] = k[3];
    k[3] = t;
    t = k[1];
    k[1] = k[2];
    k[2] = t;
  }
}

METAL_FUNC void local_merge4_u16(thread uint16_t (&k)[4]) {
  cas_u16_local(k[0], k[2]);
  cas_u16_local(k[1], k[3]);
  cas_u16_local(k[0], k[1]);
  cas_u16_local(k[2], k[3]);
}

template <ushort LANE_OFF, metal::enable_if_t<(LANE_OFF == 0), bool> = true>
METAL_FUNC void symxor_u16_submerge(
    thread uint16_t (& /*k*/)[4],
    uint /*lane*/) {}

template <ushort LANE_OFF, metal::enable_if_t<(LANE_OFF > 0), bool> = true>
METAL_FUNC void symxor_u16_submerge(thread uint16_t (&k)[4], uint lane) {
  cas_u16x4_lane<LANE_OFF>(k, (lane & uint(LANE_OFF)) == 0);
  symxor_u16_submerge<LANE_OFF / 2>(k, lane);
}

template <ushort LANE_K>
METAL_FUNC void symxor_u16_stage(thread uint16_t (&k)[4], uint lane) {
  constexpr ushort HALF_K = LANE_K / 2;
  const bool is_low = (lane & uint(HALF_K)) == 0;
  cond_reverse4_u16(k, !is_low);
  cas_u16x4_lane<ushort(LANE_K - 1)>(k, is_low);
  cond_reverse4_u16(k, !is_low);
  symxor_u16_submerge<HALF_K / 2>(k, lane);
  local_merge4_u16(k);
}

// --- Paths 2 & 3: 32-bit hardware min/max SymXOR (val-only 32b or packed
//     (order_key16 << 16) | idx16) ---

template <typename T>
METAL_FUNC void cas_hw_local(thread T& a, thread T& b) {
  T lo = metal::min(a, b);
  T hi = metal::max(a, b);
  a = lo;
  b = hi;
}

template <typename T, ushort LANE_MASK>
METAL_FUNC void cas_hw_lane(thread T (&v)[4], bool is_low) {
  MLX_MTL_LOOP_UNROLL
  for (short i = 0; i < 4; ++i) {
    T a = v[i];
    T b = simd_shuffle_xor(a, LANE_MASK);
    v[i] = is_low ? metal::min(a, b) : metal::max(a, b);
  }
}

template <typename T>
METAL_FUNC void cond_reverse4_val(thread T (&v)[4], bool rev) {
  if (rev) {
    T t = v[0];
    v[0] = v[3];
    v[3] = t;
    t = v[1];
    v[1] = v[2];
    v[2] = t;
  }
}

template <typename T>
METAL_FUNC void local_merge4_hw(thread T (&v)[4]) {
  cas_hw_local(v[0], v[2]);
  cas_hw_local(v[1], v[3]);
  cas_hw_local(v[0], v[1]);
  cas_hw_local(v[2], v[3]);
}

template <
    typename T,
    ushort LANE_OFF,
    metal::enable_if_t<(LANE_OFF == 0), bool> = true>
METAL_FUNC void symxor_hw_submerge(thread T (& /*v*/)[4], uint /*lane*/) {}

template <
    typename T,
    ushort LANE_OFF,
    metal::enable_if_t<(LANE_OFF > 0), bool> = true>
METAL_FUNC void symxor_hw_submerge(thread T (&v)[4], uint lane) {
  cas_hw_lane<T, LANE_OFF>(v, (lane & uint(LANE_OFF)) == 0);
  symxor_hw_submerge<T, LANE_OFF / 2>(v, lane);
}

template <typename T, ushort LANE_K>
METAL_FUNC void symxor_hw_stage(thread T (&v)[4], uint lane) {
  constexpr ushort HALF_K = LANE_K / 2;
  const bool is_low = (lane & uint(HALF_K)) == 0;
  cond_reverse4_val(v, !is_low);
  cas_hw_lane<T, ushort(LANE_K - 1)>(v, is_low);
  cond_reverse4_val(v, !is_low);
  symxor_hw_submerge<T, HALF_K / 2>(v, lane);
  local_merge4_hw(v);
}

template <typename T>
METAL_FUNC void simd_bitonic_sort4_hw_unrolled(thread T (&v)[4], uint lane) {
  // Optimal 5-comparator in-register ascending sort.
  cas_hw_local(v[0], v[1]);
  cas_hw_local(v[2], v[3]);
  cas_hw_local(v[0], v[2]);
  cas_hw_local(v[1], v[3]);
  cas_hw_local(v[1], v[2]);

  symxor_hw_stage<T, 2>(v, lane);
  symxor_hw_stage<T, 4>(v, lane);
  symxor_hw_stage<T, 8>(v, lane);
  symxor_hw_stage<T, 16>(v, lane);
  symxor_hw_stage<T, 32>(v, lane);
}

// --- Path 4: Stable argsort on 4-byte integer keys with uint16_t indices ---

template <typename T>
METAL_FUNC bool symxor_kv_swap(T lo_v, uint16_t lo_i, T hi_v, uint16_t hi_i) {
  return (hi_v == lo_v) ? (hi_i < lo_i) : (hi_v < lo_v);
}

template <typename T>
METAL_FUNC void symxor_kv_cas_local(
    thread T& lo_v,
    thread uint16_t& lo_i,
    thread T& hi_v,
    thread uint16_t& hi_i) {
  const bool do_swap = symxor_kv_swap(lo_v, lo_i, hi_v, hi_i);
  const T tv = lo_v;
  const uint16_t ti = lo_i;
  lo_v = do_swap ? hi_v : lo_v;
  hi_v = do_swap ? tv : hi_v;
  lo_i = do_swap ? hi_i : lo_i;
  hi_i = do_swap ? ti : hi_i;
}

template <typename T>
METAL_FUNC void symxor_kv_local_sort4(
    thread T (&v)[4],
    thread uint16_t (&idx)[4]) {
  symxor_kv_cas_local(v[0], idx[0], v[1], idx[1]);
  symxor_kv_cas_local(v[2], idx[2], v[3], idx[3]);
  symxor_kv_cas_local(v[0], idx[0], v[2], idx[2]);
  symxor_kv_cas_local(v[1], idx[1], v[3], idx[3]);
  symxor_kv_cas_local(v[1], idx[1], v[2], idx[2]);
}

template <typename T>
METAL_FUNC void symxor_kv_local_merge4(
    thread T (&v)[4],
    thread uint16_t (&idx)[4]) {
  symxor_kv_cas_local(v[0], idx[0], v[2], idx[2]);
  symxor_kv_cas_local(v[1], idx[1], v[3], idx[3]);
  symxor_kv_cas_local(v[0], idx[0], v[1], idx[1]);
  symxor_kv_cas_local(v[2], idx[2], v[3], idx[3]);
}

template <typename T>
METAL_FUNC void
cond_reverse4_kv(thread T (&v)[4], thread uint16_t (&idx)[4], bool rev) {
  if (rev) {
    T tv = v[0];
    v[0] = v[3];
    v[3] = tv;
    tv = v[1];
    v[1] = v[2];
    v[2] = tv;
    uint16_t ti = idx[0];
    idx[0] = idx[3];
    idx[3] = ti;
    ti = idx[1];
    idx[1] = idx[2];
    idx[2] = ti;
  }
}

// Pack 4 uint16_t indices into 2 uint32 shuffles per lane compare-exchange.
template <typename T, ushort LANE_MASK>
METAL_FUNC void
symxor_kv_cas_lane(thread T (&v)[4], thread uint16_t (&idx)[4], bool is_low) {
  const uint ip01 =
      simd_shuffle_xor(uint(idx[0]) | (uint(idx[1]) << 16), LANE_MASK);
  const uint ip23 =
      simd_shuffle_xor(uint(idx[2]) | (uint(idx[3]) << 16), LANE_MASK);
  const uint16_t ip[4] = {
      uint16_t(ip01),
      uint16_t(ip01 >> 16),
      uint16_t(ip23),
      uint16_t(ip23 >> 16)};
  MLX_MTL_LOOP_UNROLL
  for (short i = 0; i < 4; ++i) {
    const T vi = v[i];
    const uint16_t ii = idx[i];
    const T vp = simd_shuffle_xor(vi, LANE_MASK);
    const bool take = is_low ? symxor_kv_swap(vi, ii, vp, ip[i])
                             : symxor_kv_swap(vp, ip[i], vi, ii);
    v[i] = take ? vp : vi;
    idx[i] = take ? ip[i] : ii;
  }
}

template <
    typename T,
    ushort LANE_OFF,
    metal::enable_if_t<(LANE_OFF == 0), bool> = true>
METAL_FUNC void symxor_kv_submerge(
    thread T (& /*v*/)[4],
    thread uint16_t (& /*idx*/)[4],
    uint /*lane*/) {}

template <
    typename T,
    ushort LANE_OFF,
    metal::enable_if_t<(LANE_OFF > 0), bool> = true>
METAL_FUNC void
symxor_kv_submerge(thread T (&v)[4], thread uint16_t (&idx)[4], uint lane) {
  symxor_kv_cas_lane<T, LANE_OFF>(v, idx, (lane & uint(LANE_OFF)) == 0);
  symxor_kv_submerge<T, LANE_OFF / 2>(v, idx, lane);
}

template <typename T, ushort LANE_K>
METAL_FUNC void
symxor_kv_stage(thread T (&v)[4], thread uint16_t (&idx)[4], uint lane) {
  constexpr ushort HALF_K = LANE_K / 2;
  const bool is_low = (lane & uint(HALF_K)) == 0;
  cond_reverse4_kv(v, idx, !is_low);
  symxor_kv_cas_lane<T, ushort(LANE_K - 1)>(v, idx, is_low);
  cond_reverse4_kv(v, idx, !is_low);
  symxor_kv_submerge<T, HALF_K / 2>(v, idx, lane);
  symxor_kv_local_merge4(v, idx);
}

// --- Dispatch overloads for simd_bitonic_sort4 ---

// 1. Value-only <= 2-byte integer/bool keys (including keyed half/bfloat16):
//    pack 2x uint16_t keys per uint32 shuffle + ushort2 hardware min/max.
template <
    typename T,
    typename IdxT,
    bool ARG_SORT,
    metal::enable_if_t<!ARG_SORT && sizeof(T) <= 2, bool> = true>
METAL_FUNC void
simd_bitonic_sort4(thread T (&v)[4], thread IdxT (& /*idx*/)[4], uint lane) {
  uint16_t k[4];
  MLX_MTL_LOOP_UNROLL
  for (short i = 0; i < 4; ++i) {
    k[i] = to_order_key16(v[i]);
  }
  cas_u16_local(k[0], k[1]);
  cas_u16_local(k[2], k[3]);
  cas_u16_local(k[0], k[2]);
  cas_u16_local(k[1], k[3]);
  cas_u16_local(k[1], k[2]);

  symxor_u16_stage<2>(k, lane);
  symxor_u16_stage<4>(k, lane);
  symxor_u16_stage<8>(k, lane);
  symxor_u16_stage<16>(k, lane);
  symxor_u16_stage<32>(k, lane);

  MLX_MTL_LOOP_UNROLL
  for (short i = 0; i < 4; ++i) {
    v[i] = from_order_key16<T>(k[i]);
  }
}

// 2. Value-only 4-byte integer keys (int32, uint32, keyed float32):
//    unrolled hardware min/max SymXOR.
template <
    typename T,
    typename IdxT,
    bool ARG_SORT,
    metal::enable_if_t<!ARG_SORT && sizeof(T) == 4, bool> = true>
METAL_FUNC void
simd_bitonic_sort4(thread T (&v)[4], thread IdxT (& /*idx*/)[4], uint lane) {
  simd_bitonic_sort4_hw_unrolled(v, lane);
}

// 3. Stable argsort on <= 2-byte integer/bool keys with uint16_t indices:
//    pack (order_key16(v) << 16) | idx into a single uint32.
template <
    typename T,
    typename IdxT,
    bool ARG_SORT,
    metal::enable_if_t<ARG_SORT && sizeof(T) <= 2, bool> = true>
METAL_FUNC void
simd_bitonic_sort4(thread T (&v)[4], thread IdxT (&idx)[4], uint lane) {
  static_assert(
      metal::is_same_v<IdxT, uint16_t>, "Packed argsort requires uint16_t");
  uint kv[4];
  MLX_MTL_LOOP_UNROLL
  for (short i = 0; i < 4; ++i) {
    kv[i] = (uint(to_order_key16(v[i])) << 16) | uint(idx[i]);
  }
  simd_bitonic_sort4_hw_unrolled(kv, lane);
  MLX_MTL_LOOP_UNROLL
  for (short i = 0; i < 4; ++i) {
    v[i] = from_order_key16<T>(uint16_t(kv[i] >> 16));
    idx[i] = uint16_t(kv[i] & 0xFFFFu);
  }
}

// 4. Stable argsort on 4-byte integer keys with uint16_t indices:
//    unrolled SymXOR with packed uint16_t index-pair shuffles.
template <
    typename T,
    typename IdxT,
    bool ARG_SORT,
    metal::enable_if_t<ARG_SORT && sizeof(T) == 4, bool> = true>
METAL_FUNC void
simd_bitonic_sort4(thread T (&v)[4], thread IdxT (&idx)[4], uint lane) {
  static_assert(
      metal::is_same_v<IdxT, uint16_t>, "Index-pair shuffle requires uint16_t");
  symxor_kv_local_sort4(v, idx);
  symxor_kv_stage<T, 2>(v, idx, lane);
  symxor_kv_stage<T, 4>(v, idx, lane);
  symxor_kv_stage<T, 8>(v, idx, lane);
  symxor_kv_stage<T, 16>(v, idx, lane);
  symxor_kv_stage<T, 32>(v, idx, lane);
}

///////////////////////////////////////////////////////////////////////////////
// Threadgroup-level sort
///////////////////////////////////////////////////////////////////////////////

template <
    typename ValT,
    typename IdxT,
    bool ARG_SORT,
    short BLOCK_THREADS,
    short N_PER_THREAD,
    typename CompareOp>
struct BlockMergeSort {
  using thread_sort_t =
      ThreadSort<ValT, IdxT, ARG_SORT, N_PER_THREAD, CompareOp>;
  static METAL_FUNC int merge_partition(
      const threadgroup ValT* As,
      const threadgroup ValT* Bs,
      short A_sz,
      short B_sz,
      short sort_md) {
    CompareOp op;

    short A_st = max(0, sort_md - B_sz);
    short A_ed = min(sort_md, A_sz);

    while (A_st < A_ed) {
      short md = A_st + (A_ed - A_st) / 2;
      auto a = As[md];
      auto b = Bs[sort_md - 1 - md];

      if (op(b, a)) {
        A_ed = md;
      } else {
        A_st = md + 1;
      }
    }

    return A_ed;
  }

  static METAL_FUNC void merge_step(
      const threadgroup ValT* As,
      const threadgroup ValT* Bs,
      const threadgroup IdxT* As_idx,
      const threadgroup IdxT* Bs_idx,
      short A_sz,
      short B_sz,
      thread ValT (&vals)[N_PER_THREAD],
      thread IdxT (&idxs)[N_PER_THREAD]) {
    CompareOp op;
    short a_idx = 0;
    short b_idx = 0;

    for (int i = 0; i < N_PER_THREAD; ++i) {
      auto a = (a_idx < A_sz) ? As[a_idx] : ValT(CompareOp::init);
      auto b = (b_idx < B_sz) ? Bs[b_idx] : ValT(CompareOp::init);
      bool pred = (b_idx < B_sz) && (a_idx >= A_sz || op(b, a));

      vals[i] = pred ? b : a;
      if (ARG_SORT) {
        if (pred) {
          idxs[i] = Bs_idx[b_idx];
        } else {
          idxs[i] = (a_idx < A_sz) ? As_idx[a_idx] : IdxT(0);
        }
      }

      b_idx += short(pred);
      a_idx += short(!pred);
    }
  }

  static METAL_FUNC void merge_round(
      threadgroup ValT* tgp_vals,
      threadgroup IdxT* tgp_idxs,
      thread ValT (&thread_vals)[N_PER_THREAD],
      thread IdxT (&thread_idxs)[N_PER_THREAD],
      int merge_threads,
      uint lid_x) {
    int merge_group = int(lid_x) / merge_threads;
    int merge_lane = int(lid_x) % merge_threads;

    int sort_sz = N_PER_THREAD * merge_threads;
    int sort_st = sort_sz * merge_group;

    int A_st = sort_st;
    int A_ed = sort_st + sort_sz / 2;
    int B_st = A_ed;
    int B_ed = sort_st + sort_sz;

    const threadgroup ValT* As = tgp_vals + A_st;
    const threadgroup ValT* Bs = tgp_vals + B_st;
    int A_sz = A_ed - A_st;
    int B_sz = B_ed - B_st;

    int sort_md = N_PER_THREAD * merge_lane;
    int partition = merge_partition(As, Bs, A_sz, B_sz, sort_md);

    As += partition;
    Bs += sort_md - partition;

    A_sz -= partition;
    B_sz -= sort_md - partition;

    const threadgroup IdxT* As_idx =
        ARG_SORT ? tgp_idxs + A_st + partition : nullptr;
    const threadgroup IdxT* Bs_idx =
        ARG_SORT ? tgp_idxs + B_st + sort_md - partition : nullptr;

    merge_step(As, Bs, As_idx, Bs_idx, A_sz, B_sz, thread_vals, thread_idxs);
  }

  static METAL_FUNC void sort(
      threadgroup ValT* tgp_vals [[threadgroup(0)]],
      threadgroup IdxT* tgp_idxs [[threadgroup(1)]],
      int size_sorted_axis,
      uint3 lid [[thread_position_in_threadgroup]]) {
    int idx = int(lid.x) * N_PER_THREAD;

    thread ValT thread_vals[N_PER_THREAD];
    thread IdxT thread_idxs[N_PER_THREAD];
    MLX_MTL_LOOP_UNROLL
    for (int i = 0; i < N_PER_THREAD; ++i) {
      thread_vals[i] = tgp_vals[idx + i];
      if (ARG_SORT) {
        thread_idxs[i] = tgp_idxs[idx + i];
      }
    }

    constexpr bool USE_SIMD_SORT = N_PER_THREAD == 4 && BLOCK_THREADS >= 32 &&
        sizeof(ValT) <= 4 && metal::is_same_v<CompareOp, LessThan<ValT>> &&
        !metal::is_floating_point_v<ValT> && !is_complex_v<ValT> &&
        (!ARG_SORT || metal::is_same_v<IdxT, uint16_t>);

    if constexpr (USE_SIMD_SORT) {
      // Sort each 128-element SIMD group in registers via SymXOR bitonic sort,
      // skipping the first 5 threadgroup-memory merge rounds (10 barriers).
      simd_bitonic_sort4<ValT, IdxT, ARG_SORT>(
          thread_vals, thread_idxs, lid.x & 31u);

      if constexpr (BLOCK_THREADS >= 64) {
        // First threadgroup merge round (merge_threads = 64): no leading
        // barrier needed because each thread only read its own 4 elements.
        MLX_MTL_LOOP_UNROLL
        for (int i = 0; i < N_PER_THREAD; ++i) {
          tgp_vals[idx + i] = thread_vals[i];
          if (ARG_SORT) {
            tgp_idxs[idx + i] = thread_idxs[i];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        merge_round(tgp_vals, tgp_idxs, thread_vals, thread_idxs, 64, lid.x);
      }

      for (int merge_threads = 128; merge_threads <= BLOCK_THREADS;
           merge_threads *= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        MLX_MTL_LOOP_UNROLL
        for (int i = 0; i < N_PER_THREAD; ++i) {
          tgp_vals[idx + i] = thread_vals[i];
          if (ARG_SORT) {
            tgp_idxs[idx + i] = thread_idxs[i];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        merge_round(
            tgp_vals, tgp_idxs, thread_vals, thread_idxs, merge_threads, lid.x);
      }

      if constexpr (BLOCK_THREADS >= 64) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      MLX_MTL_LOOP_UNROLL
      for (int i = 0; i < N_PER_THREAD; ++i) {
        tgp_vals[idx + i] = thread_vals[i];
        if (ARG_SORT) {
          tgp_idxs[idx + i] = thread_idxs[i];
        }
      }
    } else {
      // Fallback for 8-byte types (int64, uint64, complex64_t) and
      // non-standard N_PER_THREAD / BLOCK_THREADS instantiations.
      if (idx < size_sorted_axis) {
        thread_sort_t::sort(thread_vals, thread_idxs);
      }
      for (int merge_threads = 2; merge_threads <= BLOCK_THREADS;
           merge_threads *= 2) {
        if (merge_threads > 2) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (int i = 0; i < N_PER_THREAD; ++i) {
          tgp_vals[idx + i] = thread_vals[i];
          if (ARG_SORT) {
            tgp_idxs[idx + i] = thread_idxs[i];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        merge_round(
            tgp_vals, tgp_idxs, thread_vals, thread_idxs, merge_threads, lid.x);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int i = 0; i < N_PER_THREAD; ++i) {
        tgp_vals[idx + i] = thread_vals[i];
        if (ARG_SORT) {
          tgp_idxs[idx + i] = thread_idxs[i];
        }
      }
    }
  }
};

///////////////////////////////////////////////////////////////////////////////
// Kernel sort
///////////////////////////////////////////////////////////////////////////////

template <
    typename T,
    typename U,
    bool ARG_SORT,
    short BLOCK_THREADS,
    short N_PER_THREAD,
    typename CompareOp = LessThan<T>>
struct KernelMergeSort {
  static constexpr constant bool USE_FLOAT_KEY =
      IsScalarFloat<T>::value && metal::is_same_v<CompareOp, LessThan<T>>;
  using ValT =
      metal::conditional_t<USE_FLOAT_KEY, typename FloatKeyTraits<T>::KeyT, T>;
  using IdxT = uint16_t;
  using KeyCompareOp =
      metal::conditional_t<USE_FLOAT_KEY, LessThan<ValT>, CompareOp>;
  using block_merge_sort_t = BlockMergeSort<
      ValT,
      IdxT,
      ARG_SORT,
      BLOCK_THREADS,
      N_PER_THREAD,
      KeyCompareOp>;

  MLX_MTL_CONST short N_PER_BLOCK = BLOCK_THREADS * N_PER_THREAD;
  static_assert(
      N_PER_BLOCK <= 32767,
      "uint16_t threadgroup index requires N_PER_BLOCK <= 32767");

  static METAL_FUNC void block_sort(
      const device T* inp,
      device U* out,
      const constant int& size_sorted_axis,
      const constant int& in_stride_sorted_axis,
      const constant int& out_stride_sorted_axis,
      const constant int& in_stride_segment_axis,
      const constant int& out_stride_segment_axis,
      threadgroup ValT* tgp_vals,
      threadgroup IdxT* tgp_idxs,
      uint3 tid [[threadgroup_position_in_grid]],
      uint3 lid [[thread_position_in_threadgroup]]) {
    // tid.y tells us the segment index
    inp += int64_t(tid.y) * in_stride_segment_axis;
    out += int64_t(tid.y) * out_stride_segment_axis;

    // Copy into threadgroup memory
    for (short i = lid.x; i < N_PER_BLOCK; i += BLOCK_THREADS) {
      if (i < size_sorted_axis) {
        T val = inp[i * in_stride_sorted_axis];
        if constexpr (USE_FLOAT_KEY) {
          if constexpr (ARG_SORT) {
            bool neg_zero = false;
            tgp_vals[i] = to_stable_float_key(val, neg_zero);
          } else {
            tgp_vals[i] = to_float_key(val);
          }
        } else {
          tgp_vals[i] = val;
        }
        if (ARG_SORT) {
          tgp_idxs[i] = IdxT(i);
        }
      } else {
        tgp_vals[i] = ValT(KeyCompareOp::init);
        if (ARG_SORT) {
          tgp_idxs[i] = ~IdxT(0);
        }
      }
    }

    // Sort elements within the block
    threadgroup_barrier(mem_flags::mem_threadgroup);

    block_merge_sort_t::sort(tgp_vals, tgp_idxs, size_sorted_axis, lid);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Write output
    for (int i = lid.x; i < size_sorted_axis; i += BLOCK_THREADS) {
      if constexpr (ARG_SORT) {
        out[i * out_stride_sorted_axis] = static_cast<U>(tgp_idxs[i]);
      } else if constexpr (USE_FLOAT_KEY) {
        out[i * out_stride_sorted_axis] =
            static_cast<U>(from_float_key<T>(tgp_vals[i]));
      } else {
        out[i * out_stride_sorted_axis] = static_cast<U>(tgp_vals[i]);
      }
    }
  }
};

template <
    typename T,
    typename U,
    bool ARG_SORT,
    short BLOCK_THREADS,
    short N_PER_THREAD>
[[kernel, max_total_threads_per_threadgroup(BLOCK_THREADS)]] void block_sort(
    const device T* inp [[buffer(0)]],
    device U* out [[buffer(1)]],
    const constant int& size_sorted_axis [[buffer(2)]],
    const constant int& in_stride_sorted_axis [[buffer(3)]],
    const constant int& out_stride_sorted_axis [[buffer(4)]],
    const constant int& in_stride_segment_axis [[buffer(5)]],
    const constant int& out_stride_segment_axis [[buffer(6)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  using sort_kernel =
      KernelMergeSort<T, U, ARG_SORT, BLOCK_THREADS, N_PER_THREAD>;
  using ValT = typename sort_kernel::ValT;
  using IdxT = typename sort_kernel::IdxT;

  if (ARG_SORT) {
    threadgroup ValT tgp_vals[sort_kernel::N_PER_BLOCK];
    threadgroup IdxT tgp_idxs[sort_kernel::N_PER_BLOCK];
    sort_kernel::block_sort(
        inp,
        out,
        size_sorted_axis,
        in_stride_sorted_axis,
        out_stride_sorted_axis,
        in_stride_segment_axis,
        out_stride_segment_axis,
        tgp_vals,
        tgp_idxs,
        tid,
        lid);
  } else {
    threadgroup ValT tgp_vals[sort_kernel::N_PER_BLOCK];
    sort_kernel::block_sort(
        inp,
        out,
        size_sorted_axis,
        in_stride_sorted_axis,
        out_stride_sorted_axis,
        in_stride_segment_axis,
        out_stride_segment_axis,
        tgp_vals,
        nullptr,
        tid,
        lid);
  }
}

constant constexpr const int zero_helper = 0;

template <
    typename T,
    typename U,
    bool ARG_SORT,
    short BLOCK_THREADS,
    short N_PER_THREAD>
[[kernel, max_total_threads_per_threadgroup(BLOCK_THREADS)]] void block_sort_nc(
    const device T* inp [[buffer(0)]],
    device U* out [[buffer(1)]],
    const constant int& size_sorted_axis [[buffer(2)]],
    const constant int& in_stride_sorted_axis [[buffer(3)]],
    const constant int& out_stride_sorted_axis [[buffer(4)]],
    const constant int& nc_dim [[buffer(5)]],
    const constant int* nc_shape [[buffer(6)]],
    const constant int64_t* in_nc_strides [[buffer(7)]],
    const constant int64_t* out_nc_strides [[buffer(8)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  using sort_kernel =
      KernelMergeSort<T, U, ARG_SORT, BLOCK_THREADS, N_PER_THREAD>;
  using ValT = typename sort_kernel::ValT;
  using IdxT = typename sort_kernel::IdxT;

  // Signed offsets: a non-sorted axis may have a negative stride.
  auto in_block_idx =
      elem_to_loc<int64_t>(tid.y, nc_shape, in_nc_strides, nc_dim);
  auto out_block_idx =
      elem_to_loc<int64_t>(tid.y, nc_shape, out_nc_strides, nc_dim);
  inp += in_block_idx;
  out += out_block_idx;

  if (ARG_SORT) {
    threadgroup ValT tgp_vals[sort_kernel::N_PER_BLOCK];
    threadgroup IdxT tgp_idxs[sort_kernel::N_PER_BLOCK];
    sort_kernel::block_sort(
        inp,
        out,
        size_sorted_axis,
        in_stride_sorted_axis,
        out_stride_sorted_axis,
        zero_helper,
        zero_helper,
        tgp_vals,
        tgp_idxs,
        tid,
        lid);
  } else {
    threadgroup ValT tgp_vals[sort_kernel::N_PER_BLOCK];
    sort_kernel::block_sort(
        inp,
        out,
        size_sorted_axis,
        in_stride_sorted_axis,
        out_stride_sorted_axis,
        zero_helper,
        zero_helper,
        tgp_vals,
        nullptr,
        tid,
        lid);
  }
}

template <
    typename ValT,
    typename IdxT,
    bool ARG_SORT,
    short BLOCK_THREADS,
    short N_PER_THREAD,
    typename CompareOp = LessThan<ValT>>
struct KernelMultiBlockMergeSort {
  static constexpr constant bool USE_FLOAT_KEY =
      IsScalarFloat<ValT>::value && metal::is_same_v<CompareOp, LessThan<ValT>>;
  static constexpr constant bool USE_KEYED_MERGE =
      USE_FLOAT_KEY && ARG_SORT && sizeof(IdxT) == 4;
  using KeyT = metal::
      conditional_t<USE_FLOAT_KEY, typename FloatKeyTraits<ValT>::KeyT, ValT>;
  using MergeKeyT = metal::
      conditional_t<USE_KEYED_MERGE, typename FloatKeyTraits<ValT>::KeyT, ValT>;
  using LocalIdxT = uint16_t;
  using KeyCompareOp =
      metal::conditional_t<USE_FLOAT_KEY, LessThan<KeyT>, CompareOp>;
  using MergeCompareOp =
      metal::conditional_t<USE_KEYED_MERGE, LessThan<MergeKeyT>, CompareOp>;

  using block_sort_t = BlockMergeSort<
      KeyT,
      LocalIdxT,
      ARG_SORT,
      BLOCK_THREADS,
      N_PER_THREAD,
      KeyCompareOp>;

  using block_merge_sort_t = BlockMergeSort<
      MergeKeyT,
      IdxT,
      ARG_SORT,
      BLOCK_THREADS,
      N_PER_THREAD,
      MergeCompareOp>;

  MLX_MTL_CONST short N_PER_BLOCK = BLOCK_THREADS * N_PER_THREAD;
  static_assert(
      N_PER_BLOCK <= 32767,
      "uint16_t local index and packed neg_zero bit require N_PER_BLOCK <= 32767");

  static METAL_FUNC void block_sort(
      const device ValT* inp,
      device ValT* out_vals,
      device IdxT* out_idxs,
      const constant int& size_sorted_axis,
      const constant int& stride_sorted_axis,
      threadgroup KeyT* tgp_vals,
      threadgroup LocalIdxT* tgp_idxs,
      uint3 tid [[threadgroup_position_in_grid]],
      uint3 lid [[thread_position_in_threadgroup]]) {
    // tid.y tells us the segment index
    int base_idx = int(tid.x) * N_PER_BLOCK;

    // Copy into threadgroup memory using local uint16_t indices (ordering by
    // local index i is identical to ordering by base_idx + i within a block).
    for (short i = lid.x; i < N_PER_BLOCK; i += BLOCK_THREADS) {
      int idx = base_idx + i;
      if (idx < size_sorted_axis) {
        ValT val = inp[idx * stride_sorted_axis];
        if constexpr (USE_FLOAT_KEY) {
          if constexpr (ARG_SORT) {
            bool neg_zero = false;
            tgp_vals[i] = to_stable_float_key(val, neg_zero);
            tgp_idxs[i] = LocalIdxT((uint(i) << 1) | uint(neg_zero));
          } else {
            tgp_vals[i] = to_float_key(val);
          }
        } else {
          tgp_vals[i] = val;
          if (ARG_SORT) {
            tgp_idxs[i] = LocalIdxT(i);
          }
        }
      } else {
        tgp_vals[i] = KeyT(KeyCompareOp::init);
        if (ARG_SORT) {
          tgp_idxs[i] = ~LocalIdxT(0);
        }
      }
    }

    // Sort elements within the block
    threadgroup_barrier(mem_flags::mem_threadgroup);

    block_sort_t::sort(tgp_vals, tgp_idxs, size_sorted_axis, lid);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Write output
    for (int i = lid.x; i < N_PER_BLOCK; i += BLOCK_THREADS) {
      int idx = base_idx + i;
      if (idx < size_sorted_axis) {
        if constexpr (USE_FLOAT_KEY) {
          if constexpr (ARG_SORT) {
            LocalIdxT packed_i = tgp_idxs[i];
            out_vals[idx] =
                from_stable_float_key<ValT>(tgp_vals[i], (packed_i & 1u) != 0);
            out_idxs[idx] = IdxT(base_idx + int(packed_i >> 1));
          } else {
            out_vals[idx] = from_float_key<ValT>(tgp_vals[i]);
          }
        } else {
          out_vals[idx] = tgp_vals[i];
          if (ARG_SORT) {
            out_idxs[idx] = IdxT(base_idx + int(tgp_idxs[i]));
          }
        }
      }
    }
  }

  static METAL_FUNC int merge_partition(
      const device ValT* As,
      const device ValT* Bs,
      int A_sz,
      int B_sz,
      int sort_md) {
    CompareOp op;

    int A_st = max(0, sort_md - B_sz);
    int A_ed = min(sort_md, A_sz);

    while (A_st < A_ed) {
      int md = A_st + (A_ed - A_st) / 2;
      auto a = As[md];
      auto b = Bs[sort_md - 1 - md];

      bool b_less_a;
      if constexpr (USE_FLOAT_KEY) {
        bool nz_a = false, nz_b = false;
        b_less_a = to_stable_float_key(b, nz_b) < to_stable_float_key(a, nz_a);
      } else {
        b_less_a = op(b, a);
      }
      if (b_less_a) {
        A_ed = md;
      } else {
        A_st = md + 1;
      }
    }

    return A_ed;
  }
};

template <
    typename ValT,
    typename IdxT,
    bool ARG_SORT,
    short BLOCK_THREADS,
    short N_PER_THREAD>
[[kernel, max_total_threads_per_threadgroup(BLOCK_THREADS)]] void mb_block_sort(
    const device ValT* inp [[buffer(0)]],
    device ValT* out_vals [[buffer(1)]],
    device IdxT* out_idxs [[buffer(2)]],
    const constant int& size_sorted_axis [[buffer(3)]],
    const constant int& stride_sorted_axis [[buffer(4)]],
    const constant int& nc_dim [[buffer(5)]],
    const constant int* nc_shape [[buffer(6)]],
    const constant int64_t* nc_strides [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  using sort_kernel = KernelMultiBlockMergeSort<
      ValT,
      IdxT,
      ARG_SORT,
      BLOCK_THREADS,
      N_PER_THREAD>;
  using KeyT = typename sort_kernel::KeyT;
  using LocalIdxT = typename sort_kernel::LocalIdxT;

  // Signed offset: a non-sorted axis may have a negative stride.
  auto block_idx = elem_to_loc<int64_t>(tid.y, nc_shape, nc_strides, nc_dim);
  inp += block_idx;
  out_vals += int64_t(tid.y) * size_sorted_axis;
  out_idxs += int64_t(tid.y) * size_sorted_axis;

  threadgroup KeyT tgp_vals[sort_kernel::N_PER_BLOCK];
  threadgroup LocalIdxT tgp_idxs[sort_kernel::N_PER_BLOCK];

  sort_kernel::block_sort(
      inp,
      out_vals,
      out_idxs,
      size_sorted_axis,
      stride_sorted_axis,
      tgp_vals,
      tgp_idxs,
      tid,
      lid);
}

template <
    typename ValT,
    typename IdxT,
    bool ARG_SORT,
    short BLOCK_THREADS,
    short N_PER_THREAD>
[[kernel]] void mb_block_partition(
    device IdxT* block_partitions [[buffer(0)]],
    const device ValT* dev_vals [[buffer(1)]],
    const device IdxT* dev_idxs [[buffer(2)]],
    const constant int& size_sorted_axis [[buffer(3)]],
    const constant int& merge_tiles [[buffer(4)]],
    const constant int& n_blocks [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint3 tgp_dims [[threads_per_threadgroup]]) {
  using sort_kernel = KernelMultiBlockMergeSort<
      ValT,
      IdxT,
      ARG_SORT,
      BLOCK_THREADS,
      N_PER_THREAD>;

  block_partitions += tid.y * (n_blocks + 1);
  dev_vals += int64_t(tid.y) * size_sorted_axis;
  dev_idxs += int64_t(tid.y) * size_sorted_axis;

  for (int i = lid.x; i <= n_blocks; i += tgp_dims.x) {
    // Find location in merge step
    int merge_group = i / merge_tiles;
    int merge_lane = i % merge_tiles;

    int sort_sz = sort_kernel::N_PER_BLOCK * merge_tiles;
    int sort_st = sort_kernel::N_PER_BLOCK * merge_tiles * merge_group;

    int A_st = min(size_sorted_axis, sort_st);
    int A_ed = min(size_sorted_axis, sort_st + sort_sz / 2);
    int B_st = A_ed;
    int B_ed = min(size_sorted_axis, B_st + sort_sz / 2);

    int partition_at = min(B_ed - A_st, sort_kernel::N_PER_BLOCK * merge_lane);
    int partition = sort_kernel::merge_partition(
        dev_vals + A_st,
        dev_vals + B_st,
        A_ed - A_st,
        B_ed - B_st,
        partition_at);

    block_partitions[i] = A_st + partition;
  }
}

template <
    typename ValT,
    typename IdxT,
    bool ARG_SORT,
    short BLOCK_THREADS,
    short N_PER_THREAD,
    typename CompareOp = LessThan<ValT>>
[[kernel, max_total_threads_per_threadgroup(BLOCK_THREADS)]] void
mb_block_merge(
    const device IdxT* block_partitions [[buffer(0)]],
    const device ValT* dev_vals_in [[buffer(1)]],
    const device IdxT* dev_idxs_in [[buffer(2)]],
    device ValT* dev_vals_out [[buffer(3)]],
    device IdxT* dev_idxs_out [[buffer(4)]],
    const constant int& size_sorted_axis [[buffer(5)]],
    const constant int& merge_tiles [[buffer(6)]],
    const constant int& num_tiles [[buffer(7)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]]) {
  using sort_kernel = KernelMultiBlockMergeSort<
      ValT,
      IdxT,
      ARG_SORT,
      BLOCK_THREADS,
      N_PER_THREAD,
      CompareOp>;

  using MergeKeyT = typename sort_kernel::MergeKeyT;
  using MergeCompareOp = typename sort_kernel::MergeCompareOp;
  constexpr bool USE_KEYED_MERGE = sort_kernel::USE_KEYED_MERGE;
  using block_sort_t = typename sort_kernel::block_merge_sort_t;

  block_partitions += tid.y * (num_tiles + 1);
  dev_vals_in += int64_t(tid.y) * size_sorted_axis;
  dev_idxs_in += int64_t(tid.y) * size_sorted_axis;
  dev_vals_out += int64_t(tid.y) * size_sorted_axis;
  dev_idxs_out += int64_t(tid.y) * size_sorted_axis;

  int block_idx = tid.x;
  int merge_group = block_idx / merge_tiles;
  int sort_st = sort_kernel::N_PER_BLOCK * merge_tiles * merge_group;
  int sort_sz = sort_kernel::N_PER_BLOCK * merge_tiles;
  int sort_md = sort_kernel::N_PER_BLOCK * block_idx - sort_st;

  int A_st = block_partitions[block_idx + 0];
  int A_ed = block_partitions[block_idx + 1];
  int B_st = min(size_sorted_axis, 2 * sort_st + sort_sz / 2 + sort_md - A_st);
  int B_ed = min(
      size_sorted_axis,
      2 * sort_st + sort_sz / 2 + sort_md + sort_kernel::N_PER_BLOCK - A_ed);

  if ((block_idx % merge_tiles) == merge_tiles - 1) {
    A_ed = min(size_sorted_axis, sort_st + sort_sz / 2);
    B_ed = min(size_sorted_axis, sort_st + sort_sz);
  }

  int A_sz = A_ed - A_st;
  int B_sz = B_ed - B_st;

  // Stage global loads into registers first to overlap DRAM latency, converting
  // scalar floats to canonicalized integer keys (storing -0.0 sign in bit 31 of
  // IdxT, which is guaranteed 0 since size_sorted_axis is signed 32-bit int).
  thread MergeKeyT thread_vals[N_PER_THREAD];
  thread IdxT thread_idxs[N_PER_THREAD];
  MLX_MTL_LOOP_UNROLL
  for (int i = 0; i < N_PER_THREAD; i++) {
    int idx = BLOCK_THREADS * i + lid.x;
    if (idx < (A_sz + B_sz)) {
      ValT v = (idx < A_sz) ? dev_vals_in[A_st + idx]
                            : dev_vals_in[B_st + idx - A_sz];
      IdxT orig_i = (idx < A_sz) ? dev_idxs_in[A_st + idx]
                                 : dev_idxs_in[B_st + idx - A_sz];
      if constexpr (USE_KEYED_MERGE) {
        bool neg_zero = false;
        thread_vals[i] = to_stable_float_key(v, neg_zero);
        thread_idxs[i] = orig_i | (IdxT(neg_zero) << 31);
      } else {
        thread_vals[i] = v;
        thread_idxs[i] = orig_i;
      }
    } else {
      thread_vals[i] = MergeKeyT(MergeCompareOp::init);
      thread_idxs[i] = 0;
    }
  }

  // Write to shared memory
  threadgroup MergeKeyT tgp_vals[sort_kernel::N_PER_BLOCK];
  threadgroup IdxT tgp_idxs[sort_kernel::N_PER_BLOCK];
  MLX_MTL_LOOP_UNROLL
  for (int i = 0; i < N_PER_THREAD; i++) {
    int idx = BLOCK_THREADS * i + lid.x;
    tgp_vals[idx] = thread_vals[i];
    tgp_idxs[idx] = thread_idxs[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Merge
  int sort_md_local = min(A_sz + B_sz, N_PER_THREAD * int(lid.x));

  int A_st_local = block_sort_t::merge_partition(
      tgp_vals, tgp_vals + A_sz, A_sz, B_sz, sort_md_local);
  int A_ed_local = A_sz;

  int B_st_local = sort_md_local - A_st_local;
  int B_ed_local = B_sz;

  int A_sz_local = A_ed_local - A_st_local;
  int B_sz_local = B_ed_local - B_st_local;

  // Do merge
  block_sort_t::merge_step(
      tgp_vals + A_st_local,
      tgp_vals + A_ed_local + B_st_local,
      tgp_idxs + A_st_local,
      tgp_idxs + A_ed_local + B_st_local,
      A_sz_local,
      B_sz_local,
      thread_vals,
      thread_idxs);

  threadgroup_barrier(mem_flags::mem_threadgroup);
  MLX_MTL_LOOP_UNROLL
  for (int i = 0; i < N_PER_THREAD; ++i) {
    int idx = lid.x * N_PER_THREAD;
    tgp_vals[idx + i] = thread_vals[i];
    tgp_idxs[idx + i] = thread_idxs[i];
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  // Write output
  int base_idx = tid.x * sort_kernel::N_PER_BLOCK;
  for (int i = lid.x; i < sort_kernel::N_PER_BLOCK; i += BLOCK_THREADS) {
    int idx = base_idx + i;
    if (idx < size_sorted_axis) {
      if constexpr (USE_KEYED_MERGE) {
        IdxT packed_i = tgp_idxs[i];
        dev_vals_out[idx] =
            from_stable_float_key<ValT>(tgp_vals[i], (packed_i >> 31) != 0);
        dev_idxs_out[idx] = packed_i & IdxT(0x7FFFFFFFu);
      } else {
        dev_vals_out[idx] = tgp_vals[i];
        dev_idxs_out[idx] = tgp_idxs[i];
      }
    }
  }
}
