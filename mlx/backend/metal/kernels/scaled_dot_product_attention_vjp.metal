// Copyright © 2026 Apple Inc.

#include "mlx/backend/metal/kernels/utils.h"

using namespace metal;

template <typename InT, int Dv>
[[kernel]] void sdpa_vjp_odo(
    const device InT* o [[buffer(0)]], // [B, H, qL, Dv]
    const device InT* cot_o [[buffer(1)]], // [B, H, qL, Dv]
    device float* odo [[buffer(2)]], // [B, H, qL]
    constant int& qL [[buffer(3)]],
    uint3 tpg [[thread_position_in_grid]],
    uint simd_lane_id [[thread_index_in_simdgroup]]) {
  const uint bh = tpg.z;
  const int i = int(tpg.y);

  if (i >= qL) {
    return;
  }

  const size_t row = (size_t)bh * qL + i;
  auto o_i = o + row * Dv;
  auto co_i = cot_o + row * Dv;

  float acc = 0.0f;
  for (int d = int(simd_lane_id); d < Dv; d += 32) {
    acc += float(o_i[d]) * float(co_i[d]);
  }
  acc = simd_sum(acc);

  if (simd_lane_id == 0) {
    odo[row] = acc;
  }
}

struct SDPAVJPTileParams {
  int bq;
  int bk;
  int qL;
  int i0;
  int j0;
  float scale;
  int diag_off;
  int causal;
  int window;
  int H;
  int64_t m_strides[3];
};

// MaskKind: 0 no mask, 1 bool mask, 2 additive mask
template <typename T, typename DsT, typename MaskT, int MaskKind>
METAL_FUNC void sdpa_vjp_ds_impl(
    const device float* S,
    const device T* dP,
    const device float* lse,
    const device float* odo,
    device DsT* dS,
    device T* P,
    const device MaskT* mask,
    const constant SDPAVJPTileParams& p,
    uint3 gid) {
  int col = int(gid.x);
  int row = int(gid.y);
  int bh = int(gid.z);
  if (row >= p.bq || col >= p.bk) {
    return;
  }

  size_t sbase = (size_t(bh) * size_t(p.bq) + size_t(row)) * size_t(p.bk);
  size_t qi = size_t(bh) * size_t(p.qL) + size_t(p.i0 + row);

  float l = lse[qi];
  float dlt = odo[qi];
  // Fully masked rows carry lse == -inf; exp(-inf - -inf) would be NaN.
  bool dead = (l < 0.0f) && metal::isinf(l);
  // Query and key positions, with the query aligned to the end of the keys
  int r = p.i0 + row + p.diag_off;
  int c = p.j0 + col;
  bool masked = dead || (p.causal != 0 && c > r) ||
      (p.window > 0 &&
       ((r - c) >= p.window || (p.causal == 0 && (c - r) >= p.window)));

  float bias = 0.0f;
  if constexpr (MaskKind != 0) {
    if (!masked) {
      int64_t mi = (bh / p.H) * p.m_strides[0] + (bh % p.H) * p.m_strides[1] +
          int64_t(p.i0 + row) * p.m_strides[2] + c;
      if constexpr (MaskKind == 1) {
        masked = !mask[mi];
      } else {
        bias = static_cast<float>(mask[mi]);
      }
    }
  }

  float pv = 0.0f;
  if (!masked) {
    pv = metal::fast::exp(S[sbase + col] * p.scale + bias - l);
  }
  float dsv = pv * (static_cast<float>(dP[sbase + col]) - dlt) * p.scale;

  dS[sbase + col] = static_cast<DsT>(dsv);
  P[sbase + col] = static_cast<T>(pv);
}

template <typename T, typename DsT>
[[kernel]] void sdpa_vjp_ds(
    const device float* S [[buffer(0)]], // [BH, bq, bk]
    const device T* dP [[buffer(1)]], // [BH, bq, bk]
    const device float* lse [[buffer(2)]], // [B, H, qL]
    const device float* odo [[buffer(3)]], // [B, H, qL]
    device DsT* dS [[buffer(4)]], // [BH, bq, bk]
    device T* P [[buffer(5)]], // [BH, bk, bq]
    const constant SDPAVJPTileParams& p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]) {
  sdpa_vjp_ds_impl<T, DsT, bool, 0>(S, dP, lse, odo, dS, P, nullptr, p, gid);
}

template <typename T, typename DsT, typename MaskT>
[[kernel]] void sdpa_vjp_ds_mask(
    const device float* S [[buffer(0)]], // [BH, bq, bk]
    const device T* dP [[buffer(1)]], // [BH, bq, bk]
    const device float* lse [[buffer(2)]], // [B, H, qL]
    const device float* odo [[buffer(3)]], // [B, H, qL]
    device DsT* dS [[buffer(4)]], // [BH, bq, bk]
    device T* P [[buffer(5)]], // [BH, bk, bq]
    const constant SDPAVJPTileParams& p [[buffer(6)]],
    const device MaskT* mask [[buffer(7)]], // [B, H, qL, kL]
    uint3 gid [[thread_position_in_grid]]) {
  constexpr int kind = is_same_v<MaskT, bool> ? 1 : 2;
  sdpa_vjp_ds_impl<T, DsT, MaskT, kind>(S, dP, lse, odo, dS, P, mask, p, gid);
}

template <typename SrcT, typename T, bool Accum>
[[kernel]] void sdpa_vjp_reduce(
    const device SrcT* src [[buffer(0)]],
    device float* acc [[buffer(1)]],
    device T* out [[buffer(2)]],
    const constant int& rows [[buffer(3)]],
    const constant int& dim [[buffer(4)]],
    const constant int& group [[buffer(5)]],
    const constant int& acc_rows [[buffer(6)]],
    const constant int& row_off [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]) {
  int c = int(gid.x);
  int row = int(gid.y);
  int bh = int(gid.z);
  if (c >= dim || row >= rows) {
    return;
  }

  size_t sbase = size_t(bh) * size_t(group) * size_t(rows) * size_t(dim);
  float sum = 0.0f;
  for (int g = 0; g < group; ++g) {
    size_t si = sbase +
        (size_t(g) * size_t(rows) + size_t(row)) * size_t(dim) + size_t(c);
    sum += static_cast<float>(src[si]);
  }

  size_t ai =
      (size_t(bh) * size_t(acc_rows) + size_t(row_off + row)) * size_t(dim) +
      size_t(c);
  float total = Accum ? acc[ai] + sum : sum;
  acc[ai] = total;
  out[ai] = static_cast<T>(total);
}

// Instantiations
#define instantiate_odo(in_type, dv) \
  instantiate_kernel(                \
      "sdpa_vjp_odo_" #in_type "_" #dv, sdpa_vjp_odo, in_type, dv)

#define instantiate_odo_shapes(in_type) \
  instantiate_odo(in_type, 64);         \
  instantiate_odo(in_type, 72);         \
  instantiate_odo(in_type, 80);         \
  instantiate_odo(in_type, 96);         \
  instantiate_odo(in_type, 128);        \
  instantiate_odo(in_type, 192);        \
  instantiate_odo(in_type, 256);        \
  instantiate_odo(in_type, 512);        \

instantiate_odo_shapes(bfloat16_t);
instantiate_odo_shapes(float16_t);
instantiate_odo_shapes(float);

// float16 writes dS in float32, because small dS values underflow in float16
#define instantiate_sdpa_vjp_ds(type, ds_type)                           \
  instantiate_kernel("sdpa_vjp_ds_" #type, sdpa_vjp_ds, type, ds_type)   \
  instantiate_kernel(                                                    \
      "sdpa_vjp_ds_bmask_" #type, sdpa_vjp_ds_mask, type, ds_type, bool) \
  instantiate_kernel(                                                    \
      "sdpa_vjp_ds_amask_" #type, sdpa_vjp_ds_mask, type, ds_type, type)

instantiate_sdpa_vjp_ds(float, float);
instantiate_sdpa_vjp_ds(float16_t, float);
instantiate_sdpa_vjp_ds(bfloat16_t, bfloat16_t);

#define instantiate_sdpa_vjp_reduce(stype, type) \
  instantiate_kernel(                                          \
      "sdpa_vjp_reduce_add_" #stype "_" #type,                \
      sdpa_vjp_reduce,                                         \
      stype,                                                   \
      type,                                                    \
      true)                                                    \
  instantiate_kernel(                                          \
      "sdpa_vjp_reduce_set_" #stype "_" #type,                \
      sdpa_vjp_reduce,                                         \
      stype,                                                   \
      type,                                                    \
      false)

instantiate_sdpa_vjp_reduce(float, float);
instantiate_sdpa_vjp_reduce(float16_t, float16_t);
instantiate_sdpa_vjp_reduce(bfloat16_t, bfloat16_t);
instantiate_sdpa_vjp_reduce(float, float16_t);
