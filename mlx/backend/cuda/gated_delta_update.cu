// Copyright © 2026 Apple Inc.

#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/device/cast_op.cuh"
#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/backend/gpu/copy.h"
#include "mlx/dtype_utils.h"
#include "mlx/fast_primitives.h"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda/pipeline>
#include <nvtx3/nvtx3.hpp>

namespace mlx::core {

namespace cu {

namespace cg = cooperative_groups;

constexpr int K_DIM = 128;
constexpr int V_DIM = 128;

template <
    typename DataType,
    bool vectorized_g,
    int N_V = 16,
    int V_PER_WARP = 8,
    int V_TILE = 8,
    int K_LOCAL = 4,
    uint32_t BLOCK_THREADS = 32>
__global__ __launch_bounds__(BLOCK_THREADS, 12) void gated_delta_seq(
    const DataType* q_ptr,
    const DataType* k_ptr,
    const DataType* v_ptr,
    const float* g_ptr,
    const float* beta_ptr,
    const float* h0_ptr,
    DataType* out,
    float* new_state,
    int Hk,
    int Hv,
    int seq_len) {
  auto grid = cg::this_grid();
  auto block = cg::this_thread_block();
  auto warp = cg::tiled_partition<WARP_SIZE>(block);

  const int pid = grid.block_rank();
  const int warp_id = warp.meta_group_rank();
  const int lane = warp.thread_rank();

  const int bh = pid / N_V;
  const int v_tile_idx = pid - bh * N_V;
  const int b_idx = bh / Hv;
  const int h_idx = bh - b_idx * Hv;
  const int qh = h_idx / (Hv / Hk);
  const int v_base = v_tile_idx * V_TILE;

  const int k_lo = lane * K_LOCAL;
  const int v_warp = v_base + warp_id * V_PER_WARP;

  const int state_off = (b_idx * Hv + h_idx) * V_DIM * K_DIM;
  const float* s_bh = h0_ptr + state_off;
  float S[V_PER_WARP][K_LOCAL];
#pragma unroll
  for (int jt = 0; jt < V_PER_WARP; ++jt) {
    const int row_off = (v_warp + jt) * K_DIM + k_lo;
    const float4& v4 = *reinterpret_cast<const float4*>(s_bh + row_off);
    S[jt][0] = v4.x;
    S[jt][1] = v4.y;
    S[jt][2] = v4.z;
    S[jt][3] = v4.w;
  }

  for (int t = 0; t < seq_len; ++t) {
    const float beta = beta_ptr[(b_idx * seq_len + t) * Hv + h_idx];

    const int qk_base = ((b_idx * seq_len + t) * Hk + qh) * K_DIM + k_lo;
    float q_arr[K_LOCAL], k_arr[K_LOCAL];
#pragma unroll
    for (int i = 0; i < K_LOCAL; ++i) {
      q_arr[i] = cast_to<float>(q_ptr[qk_base + i]);
      k_arr[i] = cast_to<float>(k_ptr[qk_base + i]);
    }

    const int v_base_t = ((b_idx * seq_len + t) * Hv + h_idx) * V_DIM + v_warp;
    float v_mine = 0.f;
    if (lane < V_PER_WARP) {
      v_mine = cast_to<float>(v_ptr[v_base_t + lane]);
    }

    // Decay the state: g is [B, T, Hv] or [B, T, Hv, Dk]
    if constexpr (vectorized_g) {
      const float4 g4 = *reinterpret_cast<const float4*>(
          g_ptr + ((b_idx * seq_len + t) * Hv + h_idx) * K_DIM + k_lo);
      const float g_arr[K_LOCAL] = {g4.x, g4.y, g4.z, g4.w};
#pragma unroll
      for (int jt = 0; jt < V_PER_WARP; ++jt) {
#pragma unroll
        for (int s = 0; s < K_LOCAL; ++s) {
          S[jt][s] *= g_arr[s];
        }
      }
    } else {
      const float g = g_ptr[(b_idx * seq_len + t) * Hv + h_idx];
#pragma unroll
      for (int jt = 0; jt < V_PER_WARP; ++jt) {
#pragma unroll
        for (int s = 0; s < K_LOCAL; ++s) {
          S[jt][s] *= g;
        }
      }
    }

    // kS[jt] = sum_k k[k] * S[jt,k]
    float kS[V_PER_WARP];
#pragma unroll
    for (int jt = 0; jt < V_PER_WARP; ++jt) {
      float local = 0.f;
#pragma unroll
      for (int s = 0; s < K_LOCAL; ++s) {
        local += k_arr[s] * S[jt][s];
      }
      kS[jt] = cg::reduce(warp, local, cg::plus<float>{});
    }

#pragma unroll
    for (int jt = 0; jt < V_PER_WARP; ++jt) {
      const float v_jt = warp.shfl(v_mine, jt);
      const float r = v_jt - kS[jt];
#pragma unroll
      for (int s = 0; s < K_LOCAL; ++s) {
        S[jt][s] += beta * k_arr[s] * r;
      }
    }

    // out[jt] = sum_k q[k] * S_new[jt,k]
#pragma unroll
    for (int jt = 0; jt < V_PER_WARP; ++jt) {
      float local = 0.f;
#pragma unroll
      for (int s = 0; s < K_LOCAL; ++s) {
        local += q_arr[s] * S[jt][s];
      }
      const float o = cg::reduce(warp, local, cg::plus<float>{});
      if (lane == jt) {
        out[v_base_t + jt] = cast_to<DataType>(o);
      }
    }
  }

  float* ns_bh = new_state + state_off;
#pragma unroll
  for (int jt = 0; jt < V_PER_WARP; ++jt) {
    const float4 nv = make_float4(S[jt][0], S[jt][1], S[jt][2], S[jt][3]);
    *reinterpret_cast<float4*>(ns_bh + (v_warp + jt) * K_DIM + k_lo) = nv;
  }
}

__device__ __forceinline__ uint32_t to_tf32(float x) {
  uint32_t r = __float_as_uint(x);
#if __CUDA_ARCH__ >= 800
  asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
#endif
  return r;
}

// c += a * b with a: 16x8 (row), b: 8x8 (col), in tf32.
__device__ __forceinline__ void mma_tf32(
    float (&c)[4],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

template <typename T, int C, int V_TILE>
struct SharedStorage {
  // Padding gives conflict-free fragment loads and keeps rows 16B aligned.
  static constexpr int PAD = 16 / sizeof(T);
  static constexpr int KP = K_DIM + PAD;
  static constexpr int VP = V_TILE + PAD;

  struct Stage {
    T q[C * KP];
    T k[C * KP];
    T v[C * VP];
    float g[C];
    float beta[C];
  };

  Stage stage[2];
  cuda::pipeline_shared_state<cuda::thread_scope_block, 2> pipeline_state;
  // Partial k.k^T and q.k^T of each warp, summed over the head dim.
  float part[V_TILE / 16][2][C * C];
  float a[C][C + 1];
  float m[C][C + 1];
  float L[C];
};

template <typename DataType, int C, int V_WARPS = 4>
__global__ __launch_bounds__(V_WARPS* WARP_SIZE) void gated_delta_chunk(
    const DataType* q_ptr,
    const DataType* k_ptr,
    const DataType* v_ptr,
    const float* g_ptr,
    const float* beta_ptr,
    const float* h0_ptr,
    DataType* out,
    float* new_state,
    int Hk,
    int Hv,
    int seq_len) {
  constexpr int V_TILE = V_WARPS * 16;
  constexpr int N_V = V_DIM / V_TILE;
  constexpr int NTHREADS = V_WARPS * WARP_SIZE;
  constexpr int K_STEPS = K_DIM / V_WARPS / 8;
  constexpr int EL = 16 / sizeof(DataType);

  using SharedStorage = SharedStorage<DataType, C, V_TILE>;
  constexpr int KP = SharedStorage::KP;
  constexpr int VP = SharedStorage::VP;

  extern __shared__ __align__(16) char smem_raw[];
  SharedStorage& sm = *reinterpret_cast<SharedStorage*>(smem_raw);

  auto grid = cg::this_grid();
  auto block = cg::this_thread_block();
  auto warp = cg::tiled_partition<WARP_SIZE>(block);
  auto pipeline = cuda::make_pipeline(block, &sm.pipeline_state);

  const int pid = grid.block_rank();
  const int warp_id = warp.meta_group_rank();
  const int lane = warp.thread_rank();
  const int tid = block.thread_rank();
  const int row = lane >> 2;
  const int col = lane & 3;

  const int bh = pid / N_V;
  const int v_tile_idx = pid - bh * N_V;
  const int b_idx = bh / Hv;
  const int h_idx = bh - b_idx * Hv;
  const int qh = h_idx / (Hv / Hk);
  const int v_base = v_tile_idx * V_TILE;
  const int v0 = v_base + warp_id * 16;
  const int vw = warp_id * 16;

  const int state_off = (b_idx * Hv + h_idx) * V_DIM * K_DIM;
  float S[K_DIM / 8][4];
#pragma unroll
  for (int x = 0; x < K_DIM / 8; ++x) {
    const float* p = h0_ptr + state_off + (v0 + row) * K_DIM + 8 * x + 2 * col;
    const float2 lo = *reinterpret_cast<const float2*>(p);
    const float2 hi = *reinterpret_cast<const float2*>(p + 8 * K_DIM);
    S[x][0] = lo.x;
    S[x][1] = lo.y;
    S[x][2] = hi.x;
    S[x][3] = hi.y;
  }

  const int n_chunks = cuda::ceil_div(seq_len, C);

  auto load_chunk = [&](int stage_idx, int c) {
    auto& st = sm.stage[stage_idx];
    const int t0 = c * C;
    const int rows = min(C, seq_len - t0);
    constexpr int QK_VEC = K_DIM / EL;
    for (int i = tid; i < C * QK_VEC; i += NTHREADS) {
      const int r = i / QK_VEC;
      const int e = (i % QK_VEC) * EL;
      if (r < rows) {
        const int off = ((b_idx * seq_len + t0 + r) * Hk + qh) * K_DIM + e;
        cuda::memcpy_async(&st.q[r * KP + e], q_ptr + off, 16, pipeline);
        cuda::memcpy_async(&st.k[r * KP + e], k_ptr + off, 16, pipeline);
      } else {
        *reinterpret_cast<uint4*>(&st.q[r * KP + e]) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&st.k[r * KP + e]) = make_uint4(0, 0, 0, 0);
      }
    }
    constexpr int V_VEC = V_TILE / EL;
    for (int i = tid; i < C * V_VEC; i += NTHREADS) {
      const int r = i / V_VEC;
      const int e = (i % V_VEC) * EL;
      if (r < rows) {
        const int off =
            ((b_idx * seq_len + t0 + r) * Hv + h_idx) * V_DIM + v_base + e;
        cuda::memcpy_async(&st.v[r * VP + e], v_ptr + off, 16, pipeline);
      } else {
        *reinterpret_cast<uint4*>(&st.v[r * VP + e]) = make_uint4(0, 0, 0, 0);
      }
    }
    if (tid < C) {
      if (tid < rows) {
        const int off = (b_idx * seq_len + t0 + tid) * Hv + h_idx;
        cuda::memcpy_async(&st.g[tid], g_ptr + off, 4, pipeline);
        cuda::memcpy_async(&st.beta[tid], beta_ptr + off, 4, pipeline);
      } else {
        st.g[tid] = 1.f;
        st.beta[tid] = 0.f;
      }
    }
  };

  pipeline.producer_acquire();
  load_chunk(0, 0);
  pipeline.producer_commit();

  for (int c = 0; c < n_chunks; ++c) {
    if (c + 1 < n_chunks) {
      pipeline.producer_acquire();
      load_chunk((c + 1) & 1, c + 1);
      pipeline.producer_commit();
    }
    pipeline.consumer_wait();
    block.sync();

    auto& st = sm.stage[c & 1];
    const int t0 = c * C;

    // Cumulative log of the decay inside the chunk.
    if (warp_id == 0) {
      float lg = lane < C ? logf(fmaxf(st.g[lane], 1e-30f)) : 0.f;
#pragma unroll
      for (int o = 1; o < C; o <<= 1) {
        const float n = warp.shfl_up(lg, o);
        if (lane >= o) {
          lg += n;
        }
      }
      if (lane < C) {
        sm.L[lane] = lg;
      }
    }

    // Each warp reduces its slice of the head dim for k.k^T and q.k^T.
    {
      float kk[2][4] = {};
      float qk[2][4] = {};
#pragma unroll
      for (int s = 0; s < K_STEPS; ++s) {
        const int kc = warp_id * (K_DIM / V_WARPS) + s * 8 + col;
        uint32_t ka[4], qa[4];
        ka[0] = to_tf32(cast_to<float>(st.k[row * KP + kc]));
        ka[1] = to_tf32(cast_to<float>(st.k[(row + 8) * KP + kc]));
        ka[2] = to_tf32(cast_to<float>(st.k[row * KP + kc + 4]));
        ka[3] = to_tf32(cast_to<float>(st.k[(row + 8) * KP + kc + 4]));
        qa[0] = to_tf32(cast_to<float>(st.q[row * KP + kc]));
        qa[1] = to_tf32(cast_to<float>(st.q[(row + 8) * KP + kc]));
        qa[2] = to_tf32(cast_to<float>(st.q[row * KP + kc + 4]));
        qa[3] = to_tf32(cast_to<float>(st.q[(row + 8) * KP + kc + 4]));
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const uint32_t b0 =
              to_tf32(cast_to<float>(st.k[(8 * nt + row) * KP + kc]));
          const uint32_t b1 =
              to_tf32(cast_to<float>(st.k[(8 * nt + row) * KP + kc + 4]));
          mma_tf32(kk[nt], ka[0], ka[1], ka[2], ka[3], b0, b1);
          mma_tf32(qk[nt], qa[0], qa[1], qa[2], qa[3], b0, b1);
        }
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int j = 8 * nt + 2 * col;
        *reinterpret_cast<float2*>(&sm.part[warp_id][0][row * C + j]) =
            make_float2(kk[nt][0], kk[nt][1]);
        *reinterpret_cast<float2*>(&sm.part[warp_id][0][(row + 8) * C + j]) =
            make_float2(kk[nt][2], kk[nt][3]);
        *reinterpret_cast<float2*>(&sm.part[warp_id][1][row * C + j]) =
            make_float2(qk[nt][0], qk[nt][1]);
        *reinterpret_cast<float2*>(&sm.part[warp_id][1][(row + 8) * C + j]) =
            make_float2(qk[nt][2], qk[nt][3]);
      }
    }
    block.sync();

    for (int e = tid; e < C * C; e += NTHREADS) {
      const int i = e / C;
      const int j = e % C;
      float kk = 0.f, qk = 0.f;
#pragma unroll
      for (int w = 0; w < V_WARPS; ++w) {
        kk += sm.part[w][0][e];
        qk += sm.part[w][1][e];
      }
      const float d = __expf(sm.L[i] - sm.L[j]);
      sm.a[i][j] = j < i ? st.beta[i] * d * kk : 0.f;
      sm.m[i][j] = j <= i ? d * qk : 0.f;
    }
    block.sync();

    // p = S k^T and pq = S q^T, both [16 v, 16 t].
    float p[2][4] = {};
    float pq[2][4] = {};
#pragma unroll
    for (int x = 0; x < K_DIM / 8; ++x) {
      const uint32_t a0 = to_tf32(S[x][0]);
      const uint32_t a1 = to_tf32(S[x][2]);
      const uint32_t a2 = to_tf32(S[x][1]);
      const uint32_t a3 = to_tf32(S[x][3]);
      const int kc = 8 * x + 2 * col;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int idx = (8 * nt + row) * KP + kc;
        mma_tf32(
            p[nt],
            a0,
            a1,
            a2,
            a3,
            to_tf32(cast_to<float>(st.k[idx])),
            to_tf32(cast_to<float>(st.k[idx + 1])));
        mma_tf32(
            pq[nt],
            a0,
            a1,
            a2,
            a3,
            to_tf32(cast_to<float>(st.q[idx])),
            to_tf32(cast_to<float>(st.q[idx + 1])));
      }
    }

    // w = beta * (v - gamma * p)
    float w[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int ci = 8 * nt + 2 * col + e;
        const float gam = __expf(sm.L[ci]);
        const float bt = st.beta[ci];
        const float v_lo = cast_to<float>(st.v[ci * VP + vw + row]);
        const float v_hi = cast_to<float>(st.v[ci * VP + vw + row + 8]);
        w[nt][e] = bt * (v_lo - gam * p[nt][e]);
        w[nt][2 + e] = bt * (v_hi - gam * p[nt][2 + e]);
      }
    }

    // Forward substitution: w becomes u.
#pragma unroll
    for (int t = 0; t < C - 1; ++t) {
      const int src = (lane & ~3) | ((t % 8) / 2);
      const float u_lo = warp.shfl(w[t / 8][t % 2], src);
      const float u_hi = warp.shfl(w[t / 8][2 + t % 2], src);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        if (8 * nt + 7 > t) {
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float coef = sm.a[8 * nt + 2 * col + e][t];
            w[nt][e] -= coef * u_lo;
            w[nt][2 + e] -= coef * u_hi;
          }
        }
      }
    }

    // o = gamma * pq + u (D * q k^T)^T
    float o[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        o[mt][i] = pq[mt][i] * __expf(sm.L[8 * mt + 2 * col + (i & 1)]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const uint32_t a0 = to_tf32(w[nt][0]);
      const uint32_t a1 = to_tf32(w[nt][2]);
      const uint32_t a2 = to_tf32(w[nt][1]);
      const uint32_t a3 = to_tf32(w[nt][3]);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int j = 8 * nt + 2 * col;
        mma_tf32(
            o[mt],
            a0,
            a1,
            a2,
            a3,
            to_tf32(sm.m[8 * mt + row][j]),
            to_tf32(sm.m[8 * mt + row][j + 1]));
      }
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int t = 8 * mt + 2 * col + e;
        if (t0 + t < seq_len) {
          DataType* dst =
              out + ((b_idx * seq_len + t0 + t) * Hv + h_idx) * V_DIM + v0 + row;
          dst[0] = cast_to<DataType>(o[mt][e]);
          dst[8] = cast_to<DataType>(o[mt][2 + e]);
        }
      }
    }

    // S = gamma_C * S + u^T (gamma_C / gamma * k)
    const float L_end = sm.L[C - 1];
    const float gam_end = __expf(L_end);
    uint32_t us[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const float s0 = __expf(L_end - sm.L[8 * nt + 2 * col]);
      const float s1 = __expf(L_end - sm.L[8 * nt + 2 * col + 1]);
      us[nt][0] = to_tf32(w[nt][0] * s0);
      us[nt][1] = to_tf32(w[nt][2] * s0);
      us[nt][2] = to_tf32(w[nt][1] * s1);
      us[nt][3] = to_tf32(w[nt][3] * s1);
    }
#pragma unroll
    for (int x = 0; x < K_DIM / 8; ++x) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        S[x][i] *= gam_end;
      }
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int j = 8 * nt + 2 * col;
        mma_tf32(
            S[x],
            us[nt][0],
            us[nt][1],
            us[nt][2],
            us[nt][3],
            to_tf32(cast_to<float>(st.k[j * KP + 8 * x + row])),
            to_tf32(cast_to<float>(st.k[(j + 1) * KP + 8 * x + row])));
      }
    }
    block.sync();
    pipeline.consumer_release();
  }

#pragma unroll
  for (int x = 0; x < K_DIM / 8; ++x) {
    float* p = new_state + state_off + (v0 + row) * K_DIM + 8 * x + 2 * col;
    *reinterpret_cast<float2*>(p) = make_float2(S[x][0], S[x][1]);
    *reinterpret_cast<float2*>(p + 8 * K_DIM) = make_float2(S[x][2], S[x][3]);
  }
}

} // namespace cu

namespace {

array ensure_row_contiguous(
    const array& x,
    cu::CommandEncoder& encoder,
    Stream s) {
  if (!x.flags().row_contiguous) {
    array x_copy = contiguous_copy_gpu(x, s);
    encoder.add_temporary(x_copy);
    return x_copy;
  } else {
    return x;
  }
}

} // namespace

namespace fast {

bool GatedDeltaUpdate::use_fallback(
    int Hk,
    int Dk,
    int Hv,
    int Dv,
    bool has_mask,
    Stream s) {
  if (s.device == Device::cpu) {
    return true;
  }
  if (has_mask) {
    return true;
  }
  if (Dk != 128 || Dv != 128) {
    return true;
  }
  return Hv % Hk;
}

void GatedDeltaUpdate::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  nvtx3::scoped_range r("GatedDeltaUpdate::eval_gpu");

  if (state_step_ != 0) {
    throw std::runtime_error(
        "[gated_delta_update] Intermediate states output not implemented in "
        "CUDA bakckend");
  }

  auto& s = stream();
  auto& encoder = cu::get_command_encoder(s);

  // With no steps the final state is the initial state
  if (outputs[0].size() == 0) {
    outputs[0].set_data(cu::malloc_async(0, encoder));
    copy_gpu(inputs[5], outputs[1], CopyType::General, s);
    return;
  }

  auto q = ensure_row_contiguous(inputs[0], encoder, s);
  auto k = ensure_row_contiguous(inputs[1], encoder, s);
  auto v = ensure_row_contiguous(inputs[2], encoder, s);
  auto g = ensure_row_contiguous(inputs[3], encoder, s);
  auto beta = ensure_row_contiguous(inputs[4], encoder, s);
  auto h0 = ensure_row_contiguous(inputs[5], encoder, s);

  auto& out = outputs[0];
  auto& hf = outputs[1];

  out.set_data(cu::malloc_async(out.nbytes(), encoder));
  hf.set_data(cu::malloc_async(hf.nbytes(), encoder));

  int B = q.shape(0);
  int T = q.shape(1);
  int Hk = k.shape(2);
  int Dk = k.shape(3);
  int Hv = v.shape(2);
  int Dv = v.shape(3);

  int C = config::get("MLX_GATED_DELTA_CHUNK", 16);
  bool vectorized_g = (g.ndim() == 4);

  encoder.set_input_array(q);
  encoder.set_input_array(k);
  encoder.set_input_array(v);
  encoder.set_input_array(g);
  encoder.set_input_array(beta);
  encoder.set_input_array(h0);
  encoder.set_output_array(out);
  encoder.set_output_array(hf);

  dispatch_float_types(out.dtype(), "gated_delta_update", [&](auto type_tag) {
    using DataType = cuda_type_t<MLX_GET_TYPE(type_tag)>;
    if (!vectorized_g && C > 1 && T >= C &&
        encoder.device().compute_capability_major() >= 8) {
      constexpr int C = 16; // no need to make it configurable
      constexpr int V_WARPS = 4;
      using SharedStorage = cu::SharedStorage<DataType, C, V_WARPS * C>;
      auto* kernel = &cu::gated_delta_chunk<DataType, C, V_WARPS>;
      CHECK_CUDA_ERROR(cudaFuncSetAttribute(
          kernel,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          sizeof(SharedStorage)));
      encoder.add_kernel_node_ex(
          kernel,
          dim3{uint32_t(B * Hv * (cu::V_DIM / (V_WARPS * C)))},
          dim3{V_WARPS * WARP_SIZE},
          {},
          sizeof(SharedStorage),
          gpu_ptr<DataType>(q),
          gpu_ptr<DataType>(k),
          gpu_ptr<DataType>(v),
          gpu_ptr<float>(g),
          gpu_ptr<float>(beta),
          gpu_ptr<float>(h0),
          gpu_ptr<DataType>(out),
          gpu_ptr<float>(hf),
          Hk,
          Hv,
          T);
    } else {
      dispatch_bool(vectorized_g, [&](auto vectorized_g) {
        constexpr int N_V = 16;
        constexpr int V_PER_WARP = 8;
        constexpr int V_TILE = 8;
        constexpr int K_LOCAL = 4;
        constexpr uint32_t BLOCK_THREADS = 32;
        encoder.add_kernel_node(
            &cu::gated_delta_seq<
                DataType,
                vectorized_g.value,
                N_V,
                V_PER_WARP,
                V_TILE,
                K_LOCAL,
                BLOCK_THREADS>,
            dim3{uint32_t(B * Hv * N_V)},
            dim3{BLOCK_THREADS},
            gpu_ptr<DataType>(q),
            gpu_ptr<DataType>(k),
            gpu_ptr<DataType>(v),
            gpu_ptr<float>(g),
            gpu_ptr<float>(beta),
            gpu_ptr<float>(h0),
            gpu_ptr<DataType>(out),
            gpu_ptr<float>(hf),
            Hk,
            Hv,
            T);
      });
    }
  });
}

} // namespace fast

} // namespace mlx::core
