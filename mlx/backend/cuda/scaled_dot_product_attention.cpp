// Copyright © 2025-2026 Apple Inc.

#include "mlx/backend/cuda/cudnn_utils.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/lru_cache.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/gpu/slicing.h"
#include "mlx/fast_primitives.h"

#include <nvtx3/nvtx3.hpp>

namespace mlx::core {

namespace {

array prepare_sdpa_input(const array& x, Stream s) {
  // SDPA kernel's requirements on inputs:
  // 1. last dim's stride be 1;
  // 2. pointer be aligned.
  if (x.strides(-1) != 1 || get_alignment(x) < 16) {
    array x_copy = contiguous_copy_gpu(x, s);
    auto& encoder = cu::get_command_encoder(s);
    encoder.add_temporary(x_copy);
    return x_copy;
  }
  return x;
}

array prepare_sdpa_sinks(const array& sinks, Stream s) {
  // cuDNN requires a packed float32 sink for each head.
  bool packed = sinks.flags().row_contiguous;
  if (packed && sinks.dtype() == float32) {
    return sinks;
  }
  array sinks_f32(sinks.shape(), float32, nullptr, {});
  copy_gpu(sinks, sinks_f32, packed ? CopyType::Vector : CopyType::General, s);
  auto& encoder = cu::get_command_encoder(s);
  encoder.add_temporary(sinks_f32);
  return sinks_f32;
}

void malloc_with_same_layout(
    cu::CommandEncoder& encoder,
    array& o,
    const array& q) {
  if (q.flags().row_contiguous) {
    o.set_data(cu::malloc_async(o.nbytes(), encoder));
    return;
  }
  // Keep the embedding axis contiguous, even when q has broadcast strides.
  Shape fill_order(q.ndim() - 1);
  std::iota(fill_order.begin(), fill_order.end(), 0);
  std::stable_sort(
      fill_order.begin(), fill_order.end(), [&q](int idx1, int idx2) {
        auto s1 = q.strides(idx1) > 0 ? q.strides(idx1) : 1;
        auto s2 = q.strides(idx2) > 0 ? q.strides(idx2) : 1;
        return s1 < s2;
      });
  // Generate o_strides with fill_order
  Strides o_strides(q.ndim(), 1);
  int64_t stride = o.shape(-1);
  for (int i : fill_order) {
    o_strides[i] = stride;
    stride *= o.shape(i);
  }
  // o is a transposed contiguous array
  o.set_data(
      cu::malloc_async(o.nbytes(), encoder),
      o.size(),
      o_strides,
      {true, false, false});
}

constexpr int kv_cache_step = 256; // number is from mlx-lm

// If |kv| is kv_cache[..., :offset, :] of a contiguous kv cache, return the
// capacity of the cache, otherwise 0.
int64_t kv_cache_capacity(const array& kv) {
  if (kv.offset() != 0 || kv.shape(2) == 0 || kv.strides(2) == 0 ||
      kv.strides(2) != kv.shape(3)) {
    return 0;
  }
  int64_t T_kv = kv.strides(1) / kv.strides(2);
  // A whole array is not a slice: its length cannot change between calls, so
  // a graph for its exact shape is as reusable and needs no padding.
  if (T_kv <= kv.shape(2) || kv.strides(1) != T_kv * kv.strides(2) ||
      (kv.shape(0) > 1 && kv.strides(0) != kv.shape(1) * kv.strides(1))) {
    return 0;
  }
  // The allocator rounds buffers up, so only require the cache to fit. The
  // capacity is not always a multiple of the cache step: mlx-lm grows the
  // cache by concatenating steps to keys[..., :offset, :].
  if (kv.size() / kv.shape(2) * T_kv > kv.buffer_size() / kv.itemsize()) {
    return 0;
  }
  return T_kv;
}

// Whether to run attention over the whole kv cache with a padding mask, so the
// cuDNN graph is built for the cache capacity and reused as the cache grows,
// instead of being rebuilt for every new sequence length.
bool use_padded_kv(const array& k, const array& v, bool has_arr_mask) {
  // cuDNN does not support the bottom right causal mask with a bias, and the
  // mask would need padding too.
  if (has_arr_mask) {
    return false;
  }
  // Before cuDNN 9.0 the padding mask needs sequence lengths that are
  // multiples of 64.
  if (cudnnGetVersion() < 90000) {
    return false;
  }
  int64_t T_kv = kv_cache_capacity(k);
  return T_kv > 0 && T_kv == kv_cache_capacity(v);
}

bool use_cudnn_for_decoding(
    const array& q,
    const array& k,
    const array& v,
    bool has_arr_mask) {
  if (q.shape(2) != 1) {
    return false;
  }
  // The cuDNN SDPA is faster than vector kernel but for small sequence the
  // overhead would kill the advantage.
  if (k.shape(2) < kv_cache_step) {
    return false;
  }
  // When called during graph building the strides is not available, and we
  // rely on |supports_sdpa_vector| to decide whether to use fast sdpa since
  // we can fallback to |sdpa_vector|.
  if ((k.status() != array::evaluated) || (v.status() != array::evaluated)) {
    return false;
  }
  return use_padded_kv(k, v, has_arr_mask);
}

// Get original kv from slices, i.e. undo keys[..., :offset, :]. The slice
// must start at the beginning of the buffer, see |kv_cache_capacity|.
array unslice_kv(const array& kv) {
  Shape shape = kv.shape();
  shape[2] = /* T_kv */ kv.strides(1) / kv.strides(2);
  array copy(shape, kv.dtype(), nullptr, {});
  copy.copy_shared_buffer(
      kv,
      make_contiguous_strides(shape),
      {true, true, false},
      /* data_size */ kv.size() / kv.shape(2) * shape[2]);
  return copy;
}

// Get the last n keys or values, i.e. kv[..., -n:, :]
array slice_last_kv(const array& kv, int n, Stream s) {
  Shape start(kv.ndim(), 0);
  start[2] = kv.shape(2) - n;
  Shape shape = kv.shape();
  shape[2] = n;
  array out(std::move(shape), kv.dtype(), nullptr, {});
  slice_gpu(kv, out, start, Shape(kv.ndim(), 1), s);
  return out;
}

constexpr int QKV_NDIM = 4;

struct SDPACacheKey {
  int device_id;
  fe::DataType_t cudnn_dtype;
  std::array<int, QKV_NDIM> q_shape;
  std::array<int, QKV_NDIM> k_shape;
  std::array<int, QKV_NDIM> v_shape;
  std::array<int64_t, QKV_NDIM> q_strides;
  std::array<int64_t, QKV_NDIM> k_strides;
  std::array<int64_t, QKV_NDIM> v_strides;
  bool do_causal;
  int window_size;
  std::array<int, QKV_NDIM> mask_shape;
  std::array<int64_t, QKV_NDIM> mask_strides;
  bool has_sinks;
  bool output_logsumexp;
  bool padding_mask;
};

inline BytesKey<SDPACacheKey> build_sdpa_cache_key(
    cu::CommandEncoder& encoder,
    const array& q,
    const array& k,
    const array& v,
    bool do_causal,
    int window_size,
    const std::optional<array>& mask_arr,
    const std::optional<array>& sinks,
    bool padding_mask = false,
    bool output_logsumexp = false) {
  BytesKey<SDPACacheKey> cache_key;
  cache_key.pod.device_id = encoder.device().cuda_device();
  cache_key.pod.cudnn_dtype = dtype_to_cudnn_type(q.dtype());
  cache_key.pod.q_shape = vector_key<QKV_NDIM>(q.shape());
  cache_key.pod.k_shape = vector_key<QKV_NDIM>(k.shape());
  cache_key.pod.v_shape = vector_key<QKV_NDIM>(v.shape());
  cache_key.pod.q_strides = vector_key<QKV_NDIM>(q.strides());
  cache_key.pod.k_strides = vector_key<QKV_NDIM>(k.strides());
  cache_key.pod.v_strides = vector_key<QKV_NDIM>(v.strides());
  cache_key.pod.do_causal = do_causal;
  cache_key.pod.window_size = window_size;
  cache_key.pod.has_sinks = sinks.has_value();
  cache_key.pod.output_logsumexp = output_logsumexp;
  cache_key.pod.padding_mask = padding_mask;
  if (mask_arr) {
    cache_key.pod.mask_shape = vector_key<QKV_NDIM>(mask_arr->shape());
    cache_key.pod.mask_strides = vector_key<QKV_NDIM>(mask_arr->strides());
  }
  return cache_key;
}

auto& sdpa_cache() {
  static thread_local LRUBytesKeyCache<SDPACacheKey, DnnGraph> cache(
      "MLX_CUDA_SDPA_CACHE_SIZE", /* default_capacity */ 256);
  return cache;
}

auto& sdpa_backward_cache() {
  static thread_local LRUBytesKeyCache<SDPACacheKey, DnnGraph> cache(
      "MLX_CUDA_SDPA_BACKWARD_CACHE_SIZE", /* default_capacity */ 64);
  return cache;
}

enum UIDS {
  Q,
  K,
  V,
  SCALE,
  BIAS,
  SINKS,
  SEQ_LEN_Q,
  SEQ_LEN_KV,
  O,
  STATS,
  // Backward graph:
  D_Q,
  D_K,
  D_V,
  D_O,
};

// Keep the keys less than window_size away from the query. If T_q == T_kv we
// align to the top left (the same mask) since cuDNN <= 9.9 on Hopper needs it.
template <typename Attributes>
void set_window(
    Attributes& options,
    const array& q,
    const array& k,
    bool do_causal,
    int window_size) {
  options
      .set_diagonal_alignment(
          q.shape(2) == k.shape(2) ? fe::DiagonalAlignment_t::TOP_LEFT
                                   : fe::DiagonalAlignment_t::BOTTOM_RIGHT)
      .set_diagonal_band_left_bound(window_size)
      .set_diagonal_band_right_bound(do_causal ? 0 : window_size - 1);
}

DnnGraph build_sdpa_graph(
    cudnnHandle_t handle,
    const array& q,
    const array& k,
    const array& v,
    bool do_causal,
    int window_size,
    const std::optional<array>& mask_arr,
    const std::optional<array>& sinks,
    const std::optional<array>& seq_len_q,
    const std::optional<array>& seq_len_kv,
    bool output_logsumexp,
    const array& o,
    const std::optional<array>& stats) {
  DnnGraph graph(handle, q.dtype());

  auto q_ = graph.tensor("Q", Q, q);
  auto k_ = graph.tensor("K", K, k);
  auto v_ = graph.tensor("V", V, v);

  auto options = fe::graph::SDPA_attributes()
                     .set_name("sdpa_cudnn")
                     .set_attn_scale(graph.scalar("Scale", SCALE, float32))
                     .set_generate_stats(output_logsumexp);
  if (window_size > 0) {
    set_window(options, q, k, do_causal, window_size);
  } else if (do_causal) {
    options.set_causal_mask_bottom_right(do_causal);
  }
  if (mask_arr) {
    options.set_bias(graph.tensor("BIAS", BIAS, *mask_arr));
  }
  if (sinks) {
    options.set_sink_token(graph.tensor_4d("SINKS", SINKS, *sinks, 1));
  }
  if (seq_len_q && seq_len_kv) {
    options.set_padding_mask(true);
    options.set_seq_len_q(graph.tensor("SEQ_LEN_Q", SEQ_LEN_Q, *seq_len_q));
    options.set_seq_len_kv(graph.tensor("SEQ_LEN_KV", SEQ_LEN_KV, *seq_len_kv));
  }

  auto [o_, stats_] = graph.sdpa(q_, k_, v_, options);
  graph.tensor(o_, O, o)->set_output(true);
  if (output_logsumexp) {
    graph.tensor(stats_, STATS, *stats)->set_output(true);
  }

  CHECK_CUDNN_ERROR(graph.prepare());
  graph.select_behavior_notes(
      {fe::BehaviorNote_t::SUPPORTS_CUDA_GRAPH_NATIVE_API});
  CHECK_CUDNN_ERROR(graph.build());
  return graph;
}

DnnGraph build_sdpa_backward_graph(
    cudnnHandle_t handle,
    const array& q,
    const array& k,
    const array& v,
    bool do_causal,
    int window_size,
    const std::optional<array>& mask_arr,
    const std::optional<array>& sinks,
    const array& o,
    const array& d_o,
    const array& stats,
    array& d_q,
    array& d_k,
    array& d_v) {
  DnnGraph graph(handle, q.dtype());

  auto q_ = graph.tensor("Q", Q, q);
  auto k_ = graph.tensor("K", K, k);
  auto v_ = graph.tensor("V", V, v);
  auto o_ = graph.tensor("O", O, o);
  auto d_o_ = graph.tensor("D_O", D_O, d_o);
  auto stats_ = graph.tensor("STATS", STATS, stats);

  auto options = fe::graph::SDPA_backward_attributes()
                     .set_name("sdpa_backward_cudnn")
                     .set_attn_scale(graph.scalar("Scale", SCALE, float32));
  if (window_size > 0) {
    set_window(options, q, k, do_causal, window_size);
  } else if (do_causal) {
    // For pretraining, set_causal_mask (top-left mask) is ~1.8x faster than
    // the bottom-right mask for a ~4B model (it depends on the model size: for
    // bigger models the difference is smaller since the FFNs take more FLOPs)
    if (q.shape(2) == k.shape(2)) {
      options.set_causal_mask(do_causal);
    } else {
      options.set_causal_mask_bottom_right(do_causal);
    }
  }
  if (mask_arr) {
    options.set_bias(graph.tensor("BIAS", BIAS, *mask_arr));
  }
  if (sinks) {
    options.set_sink_token(graph.tensor_4d("SINKS", SINKS, *sinks, 1));
  }

  auto [d_q_, d_k_, d_v_] =
      graph.sdpa_backward(q_, k_, v_, o_, d_o_, stats_, options);
  graph.tensor(d_q_, D_Q, d_q)->set_output(true);
  graph.tensor(d_k_, D_K, d_k)->set_output(true);
  graph.tensor(d_v_, D_V, d_v)->set_output(true);

  CHECK_CUDNN_ERROR(graph.prepare());
  graph.select_behavior_notes(
      {fe::BehaviorNote_t::SUPPORTS_CUDA_GRAPH_NATIVE_API});
  CHECK_CUDNN_ERROR(graph.build());
  return graph;
}

} // namespace

void init_cudnn_sdpa_cache() {
  sdpa_cache();
  sdpa_backward_cache();
}

void clear_cudnn_sdpa_cache() {
  sdpa_cache().clear();
  sdpa_backward_cache().clear();
}

bool supports_sdpa_cudnn(
    const array& q,
    const array& k,
    const array& v,
    bool has_arr_mask,
    bool do_causal,
    int window_size,
    bool output_logsumexp,
    Stream s) {
  bool enabled = config::get("MLX_CUDA_USE_CUDNN_SDPA", 1);

  // cuDNN SDPA requires Ampere and later.
  if (cu::device(s.device).compute_capability_major() < 8) {
    return false;
  }

  // Only use cuDNN for decoding when k/v are slices from fixed-size kv cache.
  if ((q.shape(2) == 1) && !use_cudnn_for_decoding(q, k, v, has_arr_mask)) {
    return false;
  }

  // cuDNN does not support bottom right mask when T_q > T_kv.
  if (do_causal && (q.shape(2) > k.shape(2))) {
    return false;
  }

  if (window_size > 0) {
    // Older cuDNN does not support sinks (before 9.13) and gives wrong
    // gradients when T_kv % 128 != 0 (before 9.15.1).
    if (cudnnGetVersion() < 91501) {
      return false;
    }
    // cuDNN does not support a window with an array mask, or when T_q > T_kv.
    if (has_arr_mask || q.shape(2) > k.shape(2)) {
      return false;
    }
    // The vector kernel reads only the keys in the window.
    if (q.shape(2) == 1) {
      return false;
    }
  }

  // Without a window, few query rows over many keys can favor the fallback.
  int64_t rows_per_batch = int64_t(q.shape(1)) * q.shape(2);
  int max_head_dim = 128;
  if (q.shape(-1) == 256 && v.shape(-1) == 256 && q.shape(2) >= 128 &&
      !has_arr_mask && !output_logsumexp &&
      (window_size > 0 || q.size() / 256 >= 3072 ||
       k.shape(2) <= 2 * rows_per_batch) &&
      cudnnGetVersion() >= 91800) {
    max_head_dim = 256;
  }
  if ((q.shape(-1) % 8 != 0) || (q.shape(-1) > max_head_dim) ||
      (v.shape(-1) % 8 != 0) || (v.shape(-1) > max_head_dim)) {
    return false;
  }

  Dtype dtype = q.dtype();
  return dtype == float16 || dtype == bfloat16;
}

void sdpa_cudnn(
    const array& q,
    array k,
    array v,
    float scale,
    array& o,
    std::optional<array>& stats,
    bool do_causal,
    int window_size,
    const std::optional<array>& mask_arr,
    const std::optional<array>& sinks,
    bool output_logsumexp,
    Stream s) {
  auto& encoder = cu::get_command_encoder(s);
  auto handle = get_cudnn_handle(encoder.device());

  malloc_with_same_layout(encoder, o, q);

  // For slices of a kv cache, unslice k/v and apply padding mask.
  std::optional<array> seq_len_q;
  std::optional<array> seq_len_kv;
  bool padding_mask = use_padded_kv(k, v, mask_arr.has_value());
  if (padding_mask) {
    int B = q.shape(0);
    std::vector<int> seq_len_q_vec(B, q.shape(2));
    std::vector<int> seq_len_kv_vec(B, k.shape(2));
    seq_len_q = array(seq_len_q_vec.begin(), {B, 1, 1, 1});
    seq_len_kv = array(seq_len_kv_vec.begin(), {B, 1, 1, 1});
    encoder.add_temporary(*seq_len_q);
    encoder.add_temporary(*seq_len_kv);
    k = unslice_kv(k);
    v = unslice_kv(v);
    encoder.add_temporary(k);
    encoder.add_temporary(v);
  }

  encoder.set_input_array(q);
  encoder.set_input_array(k);
  encoder.set_input_array(v);
  encoder.set_output_array(o);
  if (mask_arr) {
    encoder.set_input_array(*mask_arr);
  }
  if (sinks) {
    encoder.set_input_array(*sinks);
  }
  if (seq_len_q && seq_len_kv) {
    encoder.set_input_array(*seq_len_q);
    encoder.set_input_array(*seq_len_kv);
  }
  if (output_logsumexp) {
    stats->set_data(cu::malloc_async(stats->nbytes(), encoder));
    encoder.set_output_array(*stats);
  }

  // Search cache.
  auto cache_key = build_sdpa_cache_key(
      encoder,
      q,
      k,
      v,
      do_causal,
      window_size,
      mask_arr,
      sinks,
      padding_mask,
      output_logsumexp);
  auto it = sdpa_cache().find(cache_key);
  if (it == sdpa_cache().end()) {
    auto graph = build_sdpa_graph(
        handle,
        q,
        k,
        v,
        do_causal,
        window_size,
        mask_arr,
        sinks,
        seq_len_q,
        seq_len_kv,
        output_logsumexp,
        o,
        stats);
    it = sdpa_cache().emplace(cache_key, std::move(graph)).first;
  }
  auto& graph = it->second;

  std::unordered_map<int64_t, void*> variant_pack{
      {Q, gpu_ptr<void>(q)},
      {K, gpu_ptr<void>(k)},
      {V, gpu_ptr<void>(v)},
      {SCALE, &scale},
      {O, gpu_ptr<void>(o)}};
  if (mask_arr) {
    variant_pack[BIAS] = gpu_ptr<void>(*mask_arr);
  }
  if (sinks) {
    variant_pack[SINKS] = gpu_ptr<void>(*sinks);
  }
  if (seq_len_q && seq_len_kv) {
    variant_pack[SEQ_LEN_Q] = gpu_ptr<void>(*seq_len_q);
    variant_pack[SEQ_LEN_KV] = gpu_ptr<void>(*seq_len_kv);
  }
  if (output_logsumexp) {
    variant_pack[STATS] = gpu_ptr<void>(*stats);
  }

  CHECK_CUDNN_ERROR(graph.encode_graph(encoder, std::move(variant_pack)));
}

void sdpa_backward_cudnn(
    const array& q,
    const array& k,
    const array& v,
    float scale,
    const array& o,
    const array& stats,
    bool do_causal,
    int window_size,
    const std::optional<array>& mask_arr,
    const std::optional<array>& sinks,
    const array& d_o,
    array& d_q,
    array& d_k,
    array& d_v,
    Stream s) {
  auto& encoder = cu::get_command_encoder(s);
  auto handle = get_cudnn_handle(encoder.device());

  malloc_with_same_layout(encoder, d_q, q);
  malloc_with_same_layout(encoder, d_k, k);
  malloc_with_same_layout(encoder, d_v, v);

  encoder.set_input_array(q);
  encoder.set_input_array(k);
  encoder.set_input_array(v);
  encoder.set_input_array(o);
  encoder.set_input_array(stats);
  encoder.set_input_array(d_o);
  encoder.set_output_array(d_q);
  encoder.set_output_array(d_k);
  encoder.set_output_array(d_v);
  if (mask_arr) {
    encoder.set_input_array(*mask_arr);
  }
  if (sinks) {
    encoder.set_input_array(*sinks);
  }

  // Search cache.
  auto cache_key = build_sdpa_cache_key(
      encoder, q, k, v, do_causal, window_size, mask_arr, sinks);
  auto it = sdpa_backward_cache().find(cache_key);
  if (it == sdpa_backward_cache().end()) {
    auto graph = build_sdpa_backward_graph(
        handle,
        q,
        k,
        v,
        do_causal,
        window_size,
        mask_arr,
        sinks,
        o,
        d_o,
        stats,
        d_q,
        d_k,
        d_v);
    it = sdpa_backward_cache().emplace(cache_key, std::move(graph)).first;
  }
  auto& graph = it->second;

  std::unordered_map<int64_t, void*> variant_pack{
      {Q, gpu_ptr<void>(q)},
      {K, gpu_ptr<void>(k)},
      {V, gpu_ptr<void>(v)},
      {SCALE, &scale},
      {O, gpu_ptr<void>(o)},
      {STATS, gpu_ptr<void>(stats)},
      {D_O, gpu_ptr<void>(d_o)},
      {D_Q, gpu_ptr<void>(d_q)},
      {D_K, gpu_ptr<void>(d_k)},
      {D_V, gpu_ptr<void>(d_v)}};
  if (mask_arr) {
    variant_pack[BIAS] = gpu_ptr<void>(*mask_arr);
  }
  if (sinks) {
    variant_pack[SINKS] = gpu_ptr<void>(*sinks);
  }

  CHECK_CUDNN_ERROR(graph.encode_graph(encoder, std::move(variant_pack)));
}

// Defined in scaled_dot_product_attention.cu file.
bool supports_sdpa_vector(
    const array& q,
    const array& k,
    const array& v,
    bool has_arr_mask,
    bool output_logsumexp);
void sdpa_vector(
    const array& q,
    const array& k,
    const array& v,
    float scale,
    array& o,
    bool do_causal,
    const std::optional<array>& sinks,
    Stream s);

namespace fast {

namespace {

// Remove the window when it keeps all the keys.
int clip_window(const array& q, const array& k, int window_size) {
  return window_size < std::max(q.shape(2), k.shape(2)) ? window_size : -1;
}

std::tuple<bool, std::string> has_fused_kernel(
    const array& q,
    const array& k,
    const array& v,
    bool has_arr_mask,
    bool do_causal,
    int window_size,
    bool output_logsumexp,
    Stream s) {
  if (s.device != Device::gpu) {
    return {false, "the fused kernels require a GPU stream."};
  }
  if (k.shape(2) == 0) {
    return {false, "the fused kernels require at least one key."};
  }
  window_size = clip_window(q, k, window_size);
  // The vector kernel supports a window only for one query.
  bool vector_ok =
      supports_sdpa_vector(q, k, v, has_arr_mask, output_logsumexp) &&
      (window_size <= 0 || q.shape(2) == 1);
  if (!supports_sdpa_cudnn(
          q, k, v, has_arr_mask, do_causal, window_size, output_logsumexp, s) &&
      !vector_ok) {
    std::ostringstream msg;
    msg << "neither the cuDNN attention nor the vector attention kernel "
        << "supports this configuration; got query shape " << q.shape()
        << ", key shape " << k.shape() << ", value shape " << v.shape()
        << " with dtype " << q.dtype() << ".";
    return {false, msg.str()};
  }
  return {true, ""};
}

} // namespace

bool ScaledDotProductAttention::use_fallback(
    const array& q,
    const array& k,
    const array& v,
    bool has_mask,
    bool has_arr_mask,
    bool do_causal,
    bool has_sinks,
    int window_size,
    bool is_training,
    bool output_logsumexp,
    bool force_fused,
    Stream s) {
  // cuDNN keeps the input dtype for the output. A returned lse with half
  // inputs needs float32 output, so it uses the unfused path.
  if (output_logsumexp && !is_training && q.dtype() != float32) {
    if (force_fused) {
      throw std::invalid_argument(
          "[scaled_dot_product_attention] force_fused=True but no fused "
          "kernel is available: float32 output for half-precision inputs is "
          "not supported by the CUDA fused attention kernels.");
    }
    return true;
  }
  // An array mask can hide all keys of a row. Only the unfused path gives
  // that row lse = -inf and a zero output.
  if (output_logsumexp && !is_training && has_arr_mask) {
    if (force_fused) {
      throw std::invalid_argument(
          "[scaled_dot_product_attention] force_fused=True but no fused "
          "kernel is available: the CUDA fused attention kernels do not "
          "return the logsumexp with an array mask.");
    }
    return true;
  }
  auto [has_fused, reason] = has_fused_kernel(
      q, k, v, has_arr_mask, do_causal, window_size, output_logsumexp, s);
  if (force_fused) {
    if (!has_fused) {
      std::ostringstream msg;
      msg << "[scaled_dot_product_attention] force_fused=True but no fused "
             "kernel is available: "
          << reason;
      throw std::invalid_argument(msg.str());
    }
    return false;
  }
  return !has_fused;
}

bool ScaledDotProductAttention::supports_bool_mask() {
  return false;
}

void ScaledDotProductAttention::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  nvtx3::scoped_range r("ScaledDotProductAttention::eval_gpu");

  auto& s = stream();

  if (outputs[0].size() == 0) {
    auto& encoder = cu::get_command_encoder(s);
    for (auto& out : outputs) {
      out.set_data(cu::malloc_async(out.nbytes(), encoder));
    }
    return;
  }

  array q = prepare_sdpa_input(inputs[0], s);
  array k = prepare_sdpa_input(inputs[1], s);
  array v = prepare_sdpa_input(inputs[2], s);
  array& out = outputs[0];
  bool has_mask = inputs.size() - has_sinks_ > 3;
  bool has_arr_mask = has_mask && !do_causal_;

  std::optional<array> mask_arr;
  if (has_arr_mask) {
    mask_arr = prepare_sdpa_input(inputs[3], s);
  }
  std::optional<array> sinks;
  if (has_sinks_) {
    sinks = inputs.back();
  }
  std::optional<array> stats;
  if (output_logsumexp_) {
    stats = outputs[1];
  }
  int window_size = clip_window(q, k, window_size_);

  // A graph made on another backend can ask for float32 output from half
  // inputs. cuDNN writes the input dtype, so the output is cast after.
  bool cast_out = out.dtype() != q.dtype();
  if (supports_sdpa_cudnn(
          q,
          k,
          v,
          has_arr_mask,
          do_causal_,
          window_size,
          output_logsumexp_,
          s)) {
    if (sinks) {
      sinks = prepare_sdpa_sinks(*sinks, s);
    }
    array o = cast_out ? array(out.shape(), q.dtype(), nullptr, {}) : out;
    sdpa_cudnn(
        q,
        k,
        v,
        scale_,
        o,
        stats,
        do_causal_,
        window_size,
        mask_arr,
        sinks,
        output_logsumexp_,
        s);
    if (cast_out) {
      copy_gpu(o, out, CopyType::General, s);
      cu::get_command_encoder(s).add_temporary(o);
    }
  } else if (output_logsumexp_ || cast_out) {
    throw std::runtime_error(
        "[ScaledDotProductAttention] The CUDA vector attention kernel does "
        "not return the logsumexp or a float32 output for half inputs.");
  } else {
    // With one query, the window keeps the last window_size keys.
    if (window_size > 0) {
      k = slice_last_kv(k, window_size, s);
      v = slice_last_kv(v, window_size, s);
    }
    sdpa_vector(q, k, v, scale_, out, do_causal_, sinks, s);
  }
}

bool ScaledDotProductAttentionVJP::use_fallback(const array& q, Stream s) {
  // The frontend adds a padding mask when sequence length is not a multiple of
  // tile size.
  if (q.shape(2) % 128 != 0) {
    return true;
  }
  return s.device == Device::cpu;
}

void ScaledDotProductAttentionVJP::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  nvtx3::scoped_range r("ScaledDotProductAttentionVJP::eval_gpu");

  auto& s = stream();

  // Return 0s if q or k is empty
  if (inputs[0].size() == 0 || inputs[1].size() == 0) {
    array zero(0, outputs[0].dtype());
    for (auto& out : outputs) {
      fill_gpu(zero, out, s);
    }
    cu::get_command_encoder(s).add_temporary(std::move(zero));
    return;
  }

  assert(inputs.size() >= 6);
  int primals_size = inputs.size() - 3;
  bool has_arr_mask = primals_size > 3 + has_sinks_;

  array q = prepare_sdpa_input(inputs[0], s);
  array k = prepare_sdpa_input(inputs[1], s);
  array v = prepare_sdpa_input(inputs[2], s);
  array o = prepare_sdpa_input(inputs[primals_size], s);
  array stats = prepare_sdpa_input(inputs[primals_size + 1], s);
  array d_o = prepare_sdpa_input(inputs[primals_size + 2], s);

  std::optional<array> mask_arr;
  if (has_arr_mask) {
    mask_arr = prepare_sdpa_input(inputs[3], s);
  }
  std::optional<array> sinks;
  if (has_sinks_) {
    sinks = prepare_sdpa_sinks(inputs[primals_size - 1], s);
  }

  assert(outputs.size() == 3);
  auto& d_q = outputs[0];
  auto& d_k = outputs[1];
  auto& d_v = outputs[2];

  sdpa_backward_cudnn(
      q,
      k,
      v,
      scale_,
      o,
      stats,
      do_causal_,
      clip_window(q, k, window_size_),
      mask_arr,
      sinks,
      d_o,
      d_q,
      d_k,
      d_v,
      s);
}

} // namespace fast

} // namespace mlx::core
