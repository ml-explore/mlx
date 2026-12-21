// Copyright © 2024 Apple Inc.

#include <metal_simdgroup>

using namespace metal;

constant bool has_mask [[function_constant(20)]];
constant bool query_transposed [[function_constant(21)]];
constant bool do_causal [[function_constant(22)]];
constant bool bool_mask [[function_constant(23)]];
constant bool float_mask [[function_constant(24)]];
constant bool has_sinks [[function_constant(25)]];
constant int blocks [[function_constant(26)]];
constant int window_size [[function_constant(27)]];
constant bool has_window = window_size > 0;

// Visible keys [lo, hi) of the query at position pos
METAL_FUNC int2 window_range(int pos, int N) {
  int lo = max(0, pos - window_size + 1);
  int64_t hi = do_causal ? (int64_t(pos) + 1) : (int64_t(pos) + window_size);
  return int2(lo, min(int64_t(N), hi));
}

template <typename T, int D, int V = D>
[[kernel]] void sdpa_vector(
    const device T* queries [[buffer(0)]],
    const device T* keys [[buffer(1)]],
    const device T* values [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& gqa_factor [[buffer(4)]],
    const constant int& N [[buffer(5)]],
    const constant size_t& k_head_stride [[buffer(6)]],
    const constant size_t& k_seq_stride [[buffer(7)]],
    const constant size_t& v_head_stride [[buffer(8)]],
    const constant size_t& v_seq_stride [[buffer(9)]],
    const constant float& scale [[buffer(10)]],
    const device bool* bmask [[buffer(11), function_constant(bool_mask)]],
    const device T* fmask [[buffer(12), function_constant(float_mask)]],
    const constant int& mask_kv_seq_stride
    [[buffer(13), function_constant(has_mask)]],
    const constant int& mask_q_seq_stride
    [[buffer(14), function_constant(has_mask)]],
    const constant int& mask_head_stride
    [[buffer(15), function_constant(has_mask)]],
    const device T* sinks [[buffer(16), function_constant(has_sinks)]],
    const constant int& num_q_heads
    [[buffer(17), function_constant(has_sinks)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = V / BD;
  int inner_k_stride = BN * int(k_seq_stride);
  int inner_v_stride = BN * int(v_seq_stride);

  typedef float U;

  thread U q[qk_per_thread];
  thread U k[qk_per_thread];
  thread U o[v_per_thread];

  threadgroup U outputs[BN * BD];
  threadgroup U max_scores[BN];
  threadgroup U sum_exp_scores[BN];

  // Adjust positions
  const int q_batch_head_idx = tid.x;
  const int q_seq_idx = tid.y;
  const int kv_head_idx = q_batch_head_idx / gqa_factor;
  const int kv_seq_idx = simd_gid;
  const int o_offset = q_batch_head_idx * tpg.y + q_seq_idx;
  const int q_offset =
      query_transposed ? tpg.x * q_seq_idx + q_batch_head_idx : o_offset;
  queries += q_offset * D + simd_lid * qk_per_thread;
  keys += kv_head_idx * k_head_stride + simd_gid * k_seq_stride +
      simd_lid * qk_per_thread;
  values += kv_head_idx * v_head_stride + simd_gid * v_seq_stride +
      simd_lid * v_per_thread;
  if (bool_mask) {
    bmask += q_batch_head_idx * mask_head_stride +
        kv_seq_idx * mask_kv_seq_stride + q_seq_idx * mask_q_seq_stride;
  }
  if (float_mask) {
    fmask += q_batch_head_idx * mask_head_stride +
        kv_seq_idx * mask_kv_seq_stride + q_seq_idx * mask_q_seq_stride;
  }

  out += o_offset * V + simd_gid * v_per_thread;

  // Restrict the keys to the window
  int lo = 0;
  int hi = N;
  if (has_window) {
    // Offset = kL - qL = N - tpg.y
    auto range = window_range(N - int(tpg.y) + int(q_seq_idx), N);
    lo = range.x;
    hi = range.y;

    // Move all arrays ahead by lo
    keys += lo * k_seq_stride;
    values += lo * v_seq_stride;
    if (bool_mask) {
      bmask += lo * mask_kv_seq_stride;
    }
    if (float_mask) {
      fmask += lo * mask_kv_seq_stride;
    }
  }

  // Read the query and 0 the output accumulator
  for (int i = 0; i < qk_per_thread; i++) {
    q[i] = static_cast<U>(scale) * queries[i];
  }
  for (int i = 0; i < v_per_thread; i++) {
    o[i] = 0;
  }

  U max_score = Limits<U>::finite_min;
  U sum_exp_score = 0;
  if (has_sinks && simd_gid == 0) {
    max_score = static_cast<U>(sinks[q_batch_head_idx % num_q_heads]);
    sum_exp_score = 1;
  }

  // For each key in valid range
  for (int i = lo + simd_gid; i < hi; i += BN) {
    bool use_key = true;
    if (do_causal) {
      use_key = i <= (N - int(tpg.y) + int(q_seq_idx));
    }

    // Allow causal and array masking at the same time
    if (bool_mask) {
      use_key = use_key && bmask[0];
    } else if (float_mask) {
      use_key = use_key && (fmask[0] >= Limits<T>::finite_min);
    }
    if (use_key) {
      // Read the key
      for (int j = 0; j < qk_per_thread; j++) {
        k[j] = keys[j];
      }

      // Compute the i-th score
      U score = 0;
      for (int j = 0; j < qk_per_thread; j++) {
        score += q[j] * k[j];
      }
      score = simd_sum(score);
      if (float_mask) {
        score += static_cast<U>(fmask[0]);
      }

      // Update the accumulators
      U new_max = max(max_score, score);
      U factor = fast::exp(max_score - new_max);
      U exp_score = fast::exp(score - new_max);

      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;

      // Update the output accumulator
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor + exp_score * values[j];
      }
    }

    // Move the pointers to the next kv
    keys += inner_k_stride;
    values += inner_v_stride;
    if (bool_mask) {
      bmask += BN * mask_kv_seq_stride;
    }
    if (float_mask) {
      fmask += BN * mask_kv_seq_stride;
    }
  }

  // Each thread has a partial part of the output so we need to combine them.

  // First let's communicate the max and sum_exp
  if (simd_lid == 0) {
    max_scores[simd_gid] = max_score;
    sum_exp_scores[simd_gid] = sum_exp_score;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  max_score = max_scores[simd_lid];
  U new_max = simd_max(max_score);
  U factor = fast::exp(max_score - new_max);
  sum_exp_score = simd_sum(sum_exp_scores[simd_lid] * factor);

  // Now we need to aggregate all the outputs
  for (int i = 0; i < v_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid] * factor);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // And write the output
  if (simd_lid == 0) {
    for (int i = 0; i < v_per_thread; i++) {
      out[i] = static_cast<T>(o[i]);
    }
  }
}

// Larger TK spills registers for head dim 512 (up to 3.6x slower on M5 Max).
template <typename T, int D, int V = D, int TK = (D + V > 512 ? 2 : 4)>
[[kernel]] void sdpa_vector_2pass_1(
    const device T* queries [[buffer(0)]],
    const device T* keys [[buffer(1)]],
    const device T* values [[buffer(2)]],
    device T* out [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    const constant int& N [[buffer(7)]],
    const constant size_t& k_head_stride [[buffer(8)]],
    const constant size_t& k_seq_stride [[buffer(9)]],
    const constant size_t& v_head_stride [[buffer(10)]],
    const constant size_t& v_seq_stride [[buffer(11)]],
    const constant float& scale [[buffer(12)]],
    const device bool* bmask [[buffer(13), function_constant(bool_mask)]],
    const device T* fmask [[buffer(14), function_constant(float_mask)]],
    const constant int& mask_kv_seq_stride
    [[buffer(15), function_constant(has_mask)]],
    const constant int& mask_q_seq_stride
    [[buffer(16), function_constant(has_mask)]],
    const constant int& mask_head_stride
    [[buffer(17), function_constant(has_mask)]],
    const device T* sinks [[buffer(18), function_constant(has_sinks)]],
    uint3 tptg [[threads_per_threadgroup]],
    uint3 tidtg [[thread_position_in_threadgroup]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = V / BD;

  // For low-end GPUs with head dim 512 read from global memory directly to
  // save registers.
  constexpr bool prefetch = !(TK == 1 && D >= 512);

  typedef float U;

  thread U q[prefetch ? qk_per_thread : 1];
  thread U o[v_per_thread] = {0};

  // Adjust positions
  const int kv_head_idx = tid.x;
  const int batch_idx = tid.y;
  const int block_idx = tid.z;
  const int gqa_factor = tptg.y;
  const int q_seq_len = tptg.z;
  const int q_seq_idx = tidtg.z;
  const int q_head_idx = gqa_factor * kv_head_idx + tidtg.y;
  const int num_kv_heads = tpg.x;
  const int num_q_heads = num_kv_heads * gqa_factor;
  const int q_batch_head_idx = (batch_idx * num_q_heads + q_head_idx);
  const int o_offset = q_batch_head_idx * q_seq_len + q_seq_idx;
  const int q_offset = query_transposed
      ? tpg.y * num_q_heads * q_seq_idx + q_batch_head_idx
      : o_offset;

  queries += q_offset * D + simd_lid * qk_per_thread;

  const int kv_batch_head_idx = batch_idx * num_kv_heads + kv_head_idx;
  keys += kv_batch_head_idx * k_head_stride + block_idx * k_seq_stride +
      simd_lid * qk_per_thread;
  values += kv_batch_head_idx * v_head_stride + block_idx * v_seq_stride +
      simd_lid * v_per_thread;
  out +=
      int64_t(o_offset) * blocks * V + block_idx * V + simd_lid * v_per_thread;
  if (bool_mask) {
    bmask += q_batch_head_idx * mask_head_stride +
        block_idx * mask_kv_seq_stride + q_seq_idx * mask_q_seq_stride;
  }
  if (float_mask) {
    fmask += q_batch_head_idx * mask_head_stride +
        block_idx * mask_kv_seq_stride + q_seq_idx * mask_q_seq_stride;
  }
  sums += int64_t(o_offset) * blocks + block_idx;
  maxs += int64_t(o_offset) * blocks + block_idx;

  // Read the query
  if constexpr (prefetch) {
    for (int i = 0; i < qk_per_thread; i++) {
      q[i] = static_cast<U>(scale) * queries[i];
    }
  }

  U max_score = Limits<U>::finite_min;
  U sum_exp_score = 0;
  if (has_sinks && block_idx == 0) {
    max_score = static_cast<U>(sinks[q_head_idx]);
    sum_exp_score = 1;
  }

  const int stride_k_tok = blocks * int(k_seq_stride);
  const int stride_v_tok = blocks * int(v_seq_stride);
  const int stride_mask_tok =
      (bool_mask || float_mask) ? blocks * mask_kv_seq_stride : 0;

  // For each key
  int i = block_idx;

  // Prepare for windows
  int lo = 0;
  int hi = N;

  if (has_window) {
    // The earliest valid key falls in the valid window for
    // q_seq_idx = 0 -> pos = N - q_seq_len
    // This is uniform across block ids
    const int min_valid_key = max(0, N - q_seq_len - window_size + 1);

    // We find if we can uniformly skip over some iterations of
    // the loop over keys for all blocks
    const int itr_sz = blocks * TK;

    if (min_valid_key > itr_sz) {
      const int min_valid_off = (min_valid_key / itr_sz) * itr_sz;

      // Move the loop index up
      i += min_valid_off;

      // Move the buffer offsets up
      keys += min_valid_off * k_seq_stride;
      values += min_valid_off * v_seq_stride;
      if (bool_mask) {
        bmask += min_valid_off * mask_kv_seq_stride;
      }
      if (float_mask) {
        fmask += min_valid_off * mask_kv_seq_stride;
      }
    }

    // We set lo and hi for the specific q_seq_idx
    auto range = window_range(N - q_seq_len + int(q_seq_idx), N);
    lo = range.x;
    hi = range.y;
  }

  // For each key
  if constexpr (prefetch) {
    for (; i + (TK - 1) * blocks < N; i += blocks * TK) {
      // Prefetch: issue all TK K/V loads first so the HW can overlap them.
      T k_reg[TK][qk_per_thread];
      T v_reg[TK][v_per_thread];
      for (int t = 0; t < TK; t++) {
        const device T* kp = keys + t * stride_k_tok;
        for (int j = 0; j < qk_per_thread; j++) {
          k_reg[t][j] = kp[j];
        }
      }
      for (int t = 0; t < TK; t++) {
        const device T* vp = values + t * stride_v_tok;
        for (int j = 0; j < v_per_thread; j++) {
          v_reg[t][j] = vp[j];
        }
      }

      for (int t = 0; t < TK; t++) {
        int ii = i + t * blocks;
        bool use_key = true;
        if (has_window) {
          use_key = (ii >= lo) && (ii < hi);
        } else if (do_causal) {
          use_key = ii <= (N - q_seq_len + int(q_seq_idx));
        }

        if (bool_mask) {
          use_key = use_key && bmask[t * stride_mask_tok];
        } else if (float_mask) {
          use_key =
              use_key && (fmask[t * stride_mask_tok] >= Limits<T>::finite_min);
        }

        if (use_key) {
          U score = 0;
          for (int j = 0; j < qk_per_thread; j++) {
            score += q[j] * static_cast<U>(k_reg[t][j]);
          }
          score = simd_sum(score);
          if (float_mask) {
            score += static_cast<U>(fmask[t * stride_mask_tok]);
          }

          U new_max = max(max_score, score);
          U factor = fast::exp(max_score - new_max);
          U exp_score = fast::exp(score - new_max);
          max_score = new_max;
          sum_exp_score = sum_exp_score * factor + exp_score;
          for (int j = 0; j < v_per_thread; j++) {
            o[j] = o[j] * factor + exp_score * static_cast<U>(v_reg[t][j]);
          }
        }
      }

      keys += TK * stride_k_tok;
      values += TK * stride_v_tok;
      if (bool_mask) {
        bmask += TK * stride_mask_tok;
      }
      if (float_mask) {
        fmask += TK * stride_mask_tok;
      }
    }
  }

  // Process remaining keys one at a time (all keys when !prefetch)
  for (; i < N; i += blocks) {
    bool use_key = true;
    if (has_window) {
      use_key = (i >= lo) && (i < hi);
    } else if (do_causal) {
      use_key = i <= (N - q_seq_len + int(q_seq_idx));
    }

    if (bool_mask) {
      use_key = use_key && bmask[0];
    } else if (float_mask) {
      use_key = use_key && (fmask[0] >= Limits<T>::finite_min);
    }
    if (use_key) {
      // Compute the i-th score
      U score = 0;
      if constexpr (prefetch) {
        for (int j = 0; j < qk_per_thread; j++) {
          score += q[j] * keys[j];
        }
      } else {
#pragma clang loop unroll_count(4)
        for (int j = 0; j < qk_per_thread; j++) {
          score += (static_cast<U>(scale) * static_cast<U>(queries[j])) *
              static_cast<U>(keys[j]);
        }
      }
      score = simd_sum(score);

      if (float_mask) {
        score += fmask[0];
      }

      // Update the accumulators
      U new_max = max(max_score, score);
      U factor = fast::exp(max_score - new_max);
      U exp_score = fast::exp(score - new_max);

      max_score = new_max;
      sum_exp_score = sum_exp_score * factor + exp_score;

      // Update the output accumulator
      for (int j = 0; j < v_per_thread; j++) {
        o[j] = o[j] * factor + exp_score * values[j];
      }
    }

    // Move the pointers to the next kv
    keys += stride_k_tok;
    values += stride_v_tok;
    if (bool_mask) {
      bmask += stride_mask_tok;
    }
    if (float_mask) {
      fmask += stride_mask_tok;
    }
  }

  // Write the sum and max and outputs
  if (simd_lid == 0) {
    sums[0] = sum_exp_score;
    maxs[0] = max_score;
  }

  // Store half partials as block means to keep them in range.
  if constexpr (metal::is_same_v<T, half>) {
    U inv = sum_exp_score > 0 ? 1.0f / sum_exp_score : 0.0f;
    for (int i = 0; i < v_per_thread; i++) {
      o[i] *= inv;
    }
  }
  for (int i = 0; i < v_per_thread; i++) {
    out[i] = static_cast<T>(o[i]);
  }
}

// Duplication-free variant for high gqa_factor decode: each simdgroup owns a
// contiguous token sub-chunk and computes HPT of its group's query heads, so
// each K/V byte is read G / HPT times instead of G times. Single-token
// queries without mask or sinks only; the partials layout matches
// sdpa_vector_2pass_2.
template <typename T, int D, int V, int G, int HPT>
[[kernel]] void sdpa_vector_2pass_1_gqa(
    const device T* queries [[buffer(0)]],
    const device T* keys [[buffer(1)]],
    const device T* values [[buffer(2)]],
    device T* out [[buffer(3)]],
    device float* sums [[buffer(4)]],
    device float* maxs [[buffer(5)]],
    const constant int& N [[buffer(7)]],
    const constant size_t& k_head_stride [[buffer(8)]],
    const constant size_t& k_seq_stride [[buffer(9)]],
    const constant size_t& v_head_stride [[buffer(10)]],
    const constant size_t& v_seq_stride [[buffer(11)]],
    const constant float& scale [[buffer(12)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tidtg [[thread_position_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BD = 32;
  constexpr int qk_per_thread = D / BD;
  constexpr int v_per_thread = V / BD;
  constexpr int NT = G / HPT;

  typedef float U;

  const int kv_head_idx = tid.x;
  const int batch_idx = tid.y;
  const int block_idx = tid.z;
  const int blocks = tpg.z;
  const int g = tidtg.y;
  const int cchunk = g / NT;
  const int h0 = (g % NT) * HPT;
  const int num_kv_heads = tpg.x;
  const int num_q_heads = num_kv_heads * G;
  const int base_head = batch_idx * num_q_heads + kv_head_idx * G;
  const int kv_batch_head_idx = batch_idx * num_kv_heads + kv_head_idx;

  const int chunk = (N + blocks - 1) / blocks;
  const int kstart = block_idx * chunk;
  const int kend = min(N, kstart + chunk);
  const int sub = (chunk + HPT - 1) / HPT;
  const int s0 = kstart + cchunk * sub;
  const int s1 = min(kend, s0 + sub);

  const device T* kp = keys + kv_batch_head_idx * k_head_stride +
      s0 * k_seq_stride + simd_lid * qk_per_thread;
  const device T* vp = values + kv_batch_head_idx * v_head_stride +
      s0 * v_seq_stride + simd_lid * v_per_thread;

  U q[HPT][qk_per_thread];
  for (int j = 0; j < HPT; j++) {
    const device T* qp =
        queries + (base_head + h0 + j) * D + simd_lid * qk_per_thread;
    for (int i = 0; i < qk_per_thread; i++) {
      q[j][i] = static_cast<U>(scale) * qp[i];
    }
  }

  U max_score[HPT];
  U sum_exp_score[HPT];
  U o[HPT][v_per_thread];
  for (int j = 0; j < HPT; j++) {
    max_score[j] = Limits<U>::finite_min;
    sum_exp_score[j] = 0;
    for (int i = 0; i < v_per_thread; i++) {
      o[j][i] = 0;
    }
  }

  for (int t = s0; t < s1; t++) {
    U kr[qk_per_thread];
    U vr[v_per_thread];
    for (int i = 0; i < qk_per_thread; i++) {
      kr[i] = kp[i];
    }
    for (int i = 0; i < v_per_thread; i++) {
      vr[i] = vp[i];
    }
    kp += k_seq_stride;
    vp += v_seq_stride;
    for (int j = 0; j < HPT; j++) {
      U score = 0;
      for (int i = 0; i < qk_per_thread; i++) {
        score += q[j][i] * kr[i];
      }
      score = simd_sum(score);
      U new_max = max(max_score[j], score);
      U factor = fast::exp(max_score[j] - new_max);
      U exp_score = fast::exp(score - new_max);
      max_score[j] = new_max;
      sum_exp_score[j] = sum_exp_score[j] * factor + exp_score;
      for (int i = 0; i < v_per_thread; i++) {
        o[j][i] = o[j][i] * factor + exp_score * vr[i];
      }
    }
  }

  threadgroup U o_sh[G * HPT * V];
  threadgroup U se_sh[G * HPT];
  threadgroup U mx_sh[G * HPT];
  for (int j = 0; j < HPT; j++) {
    int slot = (h0 + j) * HPT + cchunk;
    U inv = sum_exp_score[j] > 0 ? 1 / sum_exp_score[j] : 0;
    for (int i = 0; i < v_per_thread; i++) {
      o_sh[slot * V + simd_lid * v_per_thread + i] = o[j][i] * inv;
    }
    if (simd_lid == 0) {
      se_sh[slot] = sum_exp_score[j];
      mx_sh[slot] = max_score[j];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  U gmax = Limits<U>::finite_min;
  for (int s = 0; s < HPT; s++) {
    gmax = max(gmax, mx_sh[g * HPT + s]);
  }
  U denom = 0;
  U acc[v_per_thread] = {0};
  for (int s = 0; s < HPT; s++) {
    U w = se_sh[g * HPT + s] * fast::exp(mx_sh[g * HPT + s] - gmax);
    denom += w;
    for (int i = 0; i < v_per_thread; i++) {
      acc[i] += w * o_sh[(g * HPT + s) * V + simd_lid * v_per_thread + i];
    }
  }

  const int o_offset = base_head + g;
  device T* op =
      out + o_offset * blocks * V + block_idx * V + simd_lid * v_per_thread;
  if constexpr (metal::is_same_v<T, half>) {
    U inv = denom > 0 ? 1.0f / denom : 0.0f;
    for (int i = 0; i < v_per_thread; i++) {
      acc[i] *= inv;
    }
  }
  for (int i = 0; i < v_per_thread; i++) {
    op[i] = static_cast<T>(acc[i]);
  }
  if (simd_lid == 0) {
    sums[o_offset * blocks + block_idx] = denom;
    maxs[o_offset * blocks + block_idx] = gmax;
  }
}

template <typename T, int D>
[[kernel]] void sdpa_vector_2pass_2(
    const device T* partials [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device float* maxs [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& blocks [[buffer(4)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BN = 32;
  constexpr int BD = 32;
  constexpr int elem_per_thread = D / BD;

  typedef float U;

  thread U o[elem_per_thread] = {0};
  threadgroup U outputs[BN * BD];

  // Adjust positions
  const int head_idx = tid.x;
  const int q_seq_idx = tid.y;
  const int q_offset = head_idx * tpg.y + q_seq_idx;
  partials += int64_t(q_offset) * blocks * D + simd_gid * D +
      simd_lid * elem_per_thread;
  sums += int64_t(q_offset) * blocks;
  maxs += int64_t(q_offset) * blocks;
  out += q_offset * D + simd_gid * elem_per_thread;

  // Set defaults
  U sum_exp_score = 0.0;
  U max_score = Limits<U>::finite_min;

  // Reduce the max
  for (int b = 0; b < blocks / BN; ++b) {
    max_score = max(max_score, maxs[simd_lid + BN * b]);
  }
  max_score = simd_max(max_score);

  // Reduce the d
  for (int b = 0; b < blocks / BN; ++b) {
    U factor = fast::exp(maxs[simd_lid + BN * b] - max_score);
    sum_exp_score += factor * sums[simd_lid + BN * b];
  }
  sum_exp_score = simd_sum(sum_exp_score);

  // Reduce the sum exp and partials
  for (int b = 0; b < blocks / BN; ++b) {
    U factor = fast::exp(maxs[simd_gid] - max_score);
    if constexpr (metal::is_same_v<T, half>) {
      factor *= sums[simd_gid];
    }

    // Update the output accumulator
    for (int i = 0; i < elem_per_thread; i++) {
      o[i] += factor * static_cast<U>(partials[i]);
    }
    maxs += BN;
    sums += BN;
    partials += BN * D;
  }

  // Use shared memory to transpose and reduce the final block
  for (int i = 0; i < elem_per_thread; i++) {
    outputs[simd_lid * BD + simd_gid] = o[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[i] = simd_sum(outputs[simd_gid * BD + simd_lid]);
    o[i] = sum_exp_score == 0 ? o[i] : (o[i] / sum_exp_score);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // And write the output
  if (simd_lid == 0) {
    for (int i = 0; i < elem_per_thread; i++) {
      out[i] = static_cast<T>(o[i]);
    }
  }
}

template <typename T, int D>
[[kernel]] void sdpa_split_reduce(
    const device float* partials [[buffer(0)]],
    const device float* sums [[buffer(1)]],
    const device float* maxs [[buffer(2)]],
    device T* out [[buffer(3)]],
    const constant int& blocks [[buffer(4)]],
    const constant int64_t* out_strides [[buffer(5)]],
    uint3 tid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  constexpr int BN = 32;
  constexpr int elem_per_thread = (D + BN - 1) / BN;
  constexpr bool full_lanes = D % BN == 0;
  const int lane_elems = full_lanes
      ? elem_per_thread
      : clamp(D - int(simd_lid) * elem_per_thread, 0, elem_per_thread);

  typedef float U;

  const int q_seq_idx = tid.x;
  const int head_idx = tid.y;
  const int batch_idx = tid.z;
  const int64_t row =
      (int64_t(batch_idx) * tpg.y + head_idx) * tpg.x + q_seq_idx;
  partials += row * blocks * D + simd_lid * elem_per_thread;
  sums += row * blocks;
  maxs += row * blocks;
  out += batch_idx * out_strides[0] + head_idx * out_strides[1] +
      q_seq_idx * out_strides[2] + simd_lid * elem_per_thread;

  U max_score = Limits<U>::finite_min;
  for (int b = simd_lid; b < blocks; b += BN) {
    max_score = max(max_score, maxs[b]);
  }
  max_score = simd_max(max_score);

  U sum_exp_score = 0;
  for (int b = simd_lid; b < blocks; b += BN) {
    sum_exp_score += fast::exp(maxs[b] - max_score) * sums[b];
  }
  sum_exp_score = simd_sum(sum_exp_score);

  U o[elem_per_thread] = {0};
  for (int b = 0; b < blocks; b++) {
    U factor = fast::exp(maxs[b] - max_score);
    for (int i = 0; i < elem_per_thread; i++) {
      if (full_lanes || i < lane_elems) {
        o[i] += factor * static_cast<U>(partials[i]);
      }
    }
    partials += D;
  }

  U scale = sum_exp_score == 0 ? 0 : 1 / sum_exp_score;
  for (int i = 0; i < elem_per_thread; i++) {
    if (full_lanes || i < lane_elems) {
      out[i] = static_cast<T>(o[i] * scale);
    }
  }
}
