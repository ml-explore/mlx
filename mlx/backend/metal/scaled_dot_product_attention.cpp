// Copyright © 2024-26 Apple Inc.
#include <algorithm>
#include <optional>
#include <sstream>

#include "mlx/backend/common/compiled.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/kernels.h"
#include "mlx/backend/metal/kernels/defines.h"
#include "mlx/backend/metal/kernels/steel/attn/params.h"
#include "mlx/backend/metal/matmul.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/fast_primitives.h"
#include "mlx/utils.h"

namespace mlx::core::fast {

namespace {

bool use_blocked_d512(
    const array& q,
    const array& k,
    const array& v,
    bool has_arr_mask,
    bool do_causal,
    bool has_sinks,
    int window_size,
    bool output_logsumexp,
    Stream s) {
  return s.device == Device::gpu && !metal::is_nax_available() &&
      window_size <= 0 && (q.dtype() == float16 || q.dtype() == bfloat16) &&
      q.shape(-1) == 512 && v.shape(-1) == 512 && q.shape(2) >= 1024 &&
      q.shape(2) <= k.shape(2) && do_causal && !has_arr_mask && !has_sinks &&
      !output_logsumexp;
}

bool use_nax_split(const array& q) {
  return metal::is_nax_available() && q.shape(-1) % 32 == 0 &&
      (env::enable_tf32() || q.dtype() != float32);
}

// Short queries (qL <= 8) routed to sdpa_split: above max_vector_rows, or
// multi-token queries with 16-32 rows and at least 1024 total KV tokens.
bool use_split(
    const array& q,
    const array& k,
    const array& v,
    bool has_arr_mask,
    bool has_sinks,
    int window_size,
    bool output_logsumexp,
    Stream s) {
  if (s.device != Device::gpu) {
    return false;
  }
  const int D = q.shape(-1);
  const bool supported_head_dim = v.shape(-1) == D &&
      (D == 64 || D == 72 || D == 80 || D == 96 || D == 128 || D == 192 ||
       D == 256);
  const int qL = q.shape(2);
  const int rows = qL * (q.shape(1) / k.shape(1));
  const int max_vector_rows =
      (metal::device(s.device).get_architecture_gen() < 15) ? 8 : 32;
  const int64_t kv_tokens = int64_t(k.shape(0)) * k.shape(1) * k.shape(2);
  const bool enough_rows =
      rows > max_vector_rows || (rows >= 16 && qL > 1 && kv_tokens >= 1024);
  return supported_head_dim && qL <= 8 && enough_rows && rows <= 128 &&
      (use_nax_split(q) || k.shape(1) > 1) && k.shape(2) >= 128 &&
      !has_arr_mask && !has_sinks && window_size <= 0 && !output_logsumexp;
}

void sdpa_blocked_softmax(const Stream& s, metal::Device& d, array& scores) {
  constexpr int looped_limit = 4096;
  constexpr int simd_size = 32;

  int axis_size = scores.shape().back();
  int n_rows = scores.size() / axis_size;
  std::string kernel_name;
  kernel_name.reserve(32);
  concatenate(
      kernel_name,
      axis_size > looped_limit ? "looped_softmax_" : "block_softmax_",
      scores.dtype() != float32 ? "precise_" : "",
      type_to_name(scores));

  auto kernel = get_softmax_kernel(d, kernel_name, true, scores);
  auto& compute_encoder = metal::get_command_encoder(s);

  size_t threadgroup_size;
  if (axis_size <= looped_limit) {
    size_t reads = (axis_size + SOFTMAX_N_READS - 1) / SOFTMAX_N_READS;
    size_t simds = (reads + simd_size - 1) / simd_size;
    threadgroup_size = simd_size * simds;
    assert(threadgroup_size <= kernel->maxTotalThreadsPerThreadgroup());
  } else {
    threadgroup_size = kernel->maxTotalThreadsPerThreadgroup();
  }

  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.set_input_array(scores, 0);
  compute_encoder.set_output_array(scores, 1);
  compute_encoder.set_bytes(axis_size, 2);
  compute_encoder.set_bytes(/* zero_if_all_neg_inf = */ true, 3);
  compute_encoder.dispatch_threads(
      MTL::Size(n_rows * threadgroup_size, 1, 1),
      MTL::Size(threadgroup_size, 1, 1));
}

void sdpa_full_self_attention_blocked(
    const Stream& s,
    metal::Device& d,
    const array& q,
    const array& k,
    const array& v,
    float scale,
    array& o) {
  // This block size balances score-buffer memory and GEMM efficiency.
  constexpr int block_rows = 256;

  int B = q.shape(0);
  int H = q.shape(1);
  int qL = q.shape(2);
  int kL = k.shape(2);
  int D = q.shape(3);
  int kvH = k.shape(1);
  int gqa = H / kvH;

  auto& compute_encoder = metal::get_command_encoder(s);
  array score_buffer({B, H, block_rows, kL}, q.dtype(), nullptr, {});
  score_buffer.set_data(compute_encoder.malloc(score_buffer.nbytes()));
  array q_buffer({B, H, block_rows, D}, q.dtype(), nullptr, {});
  q_buffer.set_data(compute_encoder.malloc(q_buffer.nbytes()));
  array out_buffer({B, H, block_rows, D}, o.dtype(), nullptr, {});
  out_buffer.set_data(compute_encoder.malloc(out_buffer.nbytes()));

  auto scale_kernel =
      d.get_kernel("sdpa_blocked_scale_copy_" + type_to_name(q));
  auto mask_kernel =
      d.get_kernel("sdpa_blocked_causal_mask_" + type_to_name(q));
  Shape batch_shape = {B, kvH};
  Strides k_batch_strides = {k.strides(0), k.strides(1)};
  Strides v_batch_strides = {v.strides(0), v.strides(1)};

  std::vector<array> copies;
  for (int q_offset = 0; q_offset < qL; q_offset += block_rows) {
    int rows = std::min(block_rows, qL - q_offset);
    // Skip columns that are masked for every row in this query block.
    int columns = std::min(kL, kL - qL + q_offset + rows);

    array q_block({B, H, rows, D}, q.dtype(), nullptr, {});
    q_block.copy_shared_buffer(
        q_buffer, q_block.strides(), q_block.flags(), q_block.size());
    compute_encoder.set_compute_pipeline_state(scale_kernel);
    compute_encoder.set_input_array(q, 0);
    compute_encoder.set_output_array(q_block, 1);
    compute_encoder.set_bytes(scale, 2);
    compute_encoder.set_vector_bytes(q.strides(), 3);
    compute_encoder.set_bytes(H, 4);
    compute_encoder.set_bytes(rows, 5);
    compute_encoder.set_bytes(D, 6);
    compute_encoder.set_bytes(q_offset, 7);
    auto scale_group_dims = get_block_dims(D, rows, B * H);
    compute_encoder.dispatch_threads(
        MTL::Size(D, rows, B * H), scale_group_dims);

    array scores({B, H, rows, columns}, q.dtype(), nullptr, {});
    scores.copy_shared_buffer(
        score_buffer, scores.strides(), scores.flags(), scores.size());

    Strides q_batch_strides = {int64_t(H) * rows * D, int64_t(gqa) * rows * D};
    steel_matmul(
        /* const Stream& s = */ s,
        /* metal::Device& d = */ d,
        /* const array& a = */ q_block,
        /* const array& b = */ k,
        /* array& out = */ scores,
        /* int M = */ gqa * rows,
        /* int N = */ columns,
        /* int K = */ D,
        /* int batch_size_out = */ B * kvH,
        /* int lda = */ D,
        /* int ldb = */ k.strides(2),
        /* bool transpose_a = */ false,
        /* bool transpose_b = */ true,
        /* std::vector<array>& copies = */ copies,
        /* Shape batch_shape = */ batch_shape,
        /* Strides A_batch_stride = */ q_batch_strides,
        /* Strides B_batch_stride = */ k_batch_strides);

    int total_rows = B * H * rows;
    compute_encoder.set_compute_pipeline_state(mask_kernel);
    compute_encoder.set_output_array(scores, 0);
    compute_encoder.set_bytes(rows, 1);
    compute_encoder.set_bytes(columns, 2);
    auto mask_group_dims = get_block_dims(rows, total_rows, 1);
    compute_encoder.dispatch_threads(
        MTL::Size(rows, total_rows, 1), mask_group_dims);

    sdpa_blocked_softmax(s, d, scores);

    array out_block({B, H, rows, D}, o.dtype(), nullptr, {});
    out_block.copy_shared_buffer(
        out_buffer, out_block.strides(), out_block.flags(), out_block.size());

    Strides scores_batch_strides = {
        int64_t(H) * rows * columns, int64_t(gqa) * rows * columns};
    steel_matmul(
        /* const Stream& s = */ s,
        /* metal::Device& d = */ d,
        /* const array& a = */ scores,
        /* const array& b = */ v,
        /* array& out = */ out_block,
        /* int M = */ gqa * rows,
        /* int N = */ D,
        /* int K = */ columns,
        /* int batch_size_out = */ B * kvH,
        /* int lda = */ columns,
        /* int ldb = */ v.strides(2),
        /* bool transpose_a = */ false,
        /* bool transpose_b = */ false,
        /* std::vector<array>& copies = */ copies,
        /* Shape batch_shape = */ batch_shape,
        /* Strides A_batch_stride = */ scores_batch_strides,
        /* Strides B_batch_stride = */ v_batch_strides);
    copy_gpu_inplace(
        /* const array& in = */ out_block,
        /* array& out = */ o,
        /* const Shape& data_shape = */ out_block.shape(),
        /* const Strides& i_strides = */ out_block.strides(),
        /* const Strides& o_strides = */ o.strides(),
        /* int64_t i_offset = */ 0,
        /* int64_t o_offset = */ int64_t(q_offset) * o.strides(2),
        /* CopyType ctype = */ CopyType::GeneralGeneral,
        /* const Stream& s = */ s);
  }

  compute_encoder.add_temporaries(std::move(copies));
  compute_encoder.add_temporary(std::move(score_buffer));
  compute_encoder.add_temporary(std::move(q_buffer));
  compute_encoder.add_temporary(std::move(out_buffer));
}

void sdpa_full_self_attention_nax(
    const Stream& s,
    metal::Device& d,
    const array& q,
    const array& k,
    const array& v,
    const float scale,
    array& o,
    bool do_causal_,
    int window_size_,
    const std::optional<array>& mask,
    const std::optional<array>& sinks,
    array* lse) {
  using namespace mlx::steel;

  int bd = q.shape(-1);
  int bv = v.shape(-1);
  int bq = bd == 512 ? 32 : 64;
  int bk = 32;

  bool split_d = (bd == 256 || bd == 512);
  int wm = bd == 512 ? 2 : 4;
  int wn = split_d ? bd / 128 : 1;
  int B = q.shape(0);
  int H = q.shape(1);
  int D = q.shape(3);
  int gqa_factor = q.shape(1) / k.shape(1);

  int qL = q.shape(2);
  int kL = k.shape(2);

  // The causal offset describes the true diagonal even if kL is widened
  // below.
  int qL_off = kL - qL;

  // Check if K/V are from chunked KV cache, and assume aligned K/V if so.
  auto has_backing_rows = [](const array& kv, int rows) {
    auto& st = kv.strides();
    if ((st[0] < 0) || (st[1] <= 0) || (st[2] <= 0) || (st[1] % st[2] != 0)) {
      return false;
    }
    int64_t itemsize = kv.itemsize();
    // The rows must stay inside the head's row pitch (so they belong to the
    // cache the slice was taken from) ...
    int64_t pitch = st[1] / st[2];
    int64_t row0 = ((kv.offset() / itemsize) % st[1]) / st[2];
    if (row0 + rows > pitch) {
      return false;
    }
    // ... and inside the buffer.
    int64_t end = (kv.shape(0) - 1) * st[0] + (kv.shape(1) - 1) * st[1] +
        (rows - 1) * st[2] + kv.shape(3);
    return kv.offset() + end * itemsize <= int64_t(kv.buffer_size());
  };
  if (split_d && do_causal_ && !mask.has_value() && (kL % bk)) {
    int kLp = bk * ((kL + bk - 1) / bk);
    if (has_backing_rows(k, kLp) && has_backing_rows(v, kLp)) {
      kL = kLp;
    }
  }

  const bool align_Q = (qL % bq) == 0;
  const bool align_K = (kL % bk) == 0;
  const bool has_mask = mask.has_value();
  const bool do_causal = do_causal_;
  const bool has_sinks = sinks.has_value();
  const bool save_lse = (lse != nullptr);
  const int window_size = window_size_;

  metal::MTLFCList func_consts = {
      {&align_Q, MTL::DataType::DataTypeBool, 200},
      {&align_K, MTL::DataType::DataTypeBool, 201},
      {&has_mask, MTL::DataType::DataTypeBool, 300},
      {&do_causal, MTL::DataType::DataTypeBool, 301},
      {&has_sinks, MTL::DataType::DataTypeBool, 302},
      {&save_lse, MTL::DataType::DataTypeBool, 303},
      {&window_size, MTL::DataType::DataTypeInt, 304}};

  std::string base_name;
  base_name.reserve(128);
  concatenate(
      base_name,
      split_d ? "steel_attention_dsplit_" : "steel_attention_",
      type_to_name(q),
      "_bq",
      bq,
      "_bk",
      bk,
      "_bd",
      bd,
      "_bv",
      bv,
      "_wm",
      wm,
      "_wn",
      wn,
      "_mask",
      type_to_name(has_mask ? *mask : q));

  std::string hash_name;
  hash_name.reserve(192);
  concatenate(
      hash_name,
      base_name,
      "_align_Q_",
      (align_Q ? 't' : 'n'),
      "_align_K_",
      (align_K ? 't' : 'n'),
      "_has_mask_",
      (has_mask ? 't' : 'n'),
      "_do_causal_",
      (do_causal ? 't' : 'n'),
      "_has_sinks_",
      (has_sinks ? 't' : 'n'),
      "_save_lse_",
      (save_lse ? 't' : 'n'),
      "_window_");
  if (window_size > 0) {
    concatenate(hash_name, window_size);
  } else {
    hash_name += 'n';
  }

  auto& compute_encoder = metal::get_command_encoder(s);

  auto kernel = get_steel_attention_nax_kernel(
      d,
      base_name,
      hash_name,
      func_consts,
      q,
      bq,
      bk,
      bd,
      bv,
      wm,
      wn,
      (has_mask ? *mask : q),
      split_d);

  compute_encoder.set_compute_pipeline_state(kernel);

  const int NQ = (qL + bq - 1) / bq;
  const int NK = (kL + bk - 1) / bk;

  const int NQ_aligned = qL / bq;
  const int NK_aligned = kL / bk;

  AttnParams params{
      /* int B = */ B,
      /* int H = */ H,
      /* int D = */ D,

      /* int qL = */ qL,
      /* int kL = */ kL,

      /* int gqa_factor = */ gqa_factor,
      /* float scale = */ scale,

      /* int NQ = */ NQ,
      /* int NK = */ NK,

      /* int NQ_aligned = */ NQ_aligned,
      /* int NK_aligned = */ NK_aligned,

      /* int qL_rem = */ (qL - NQ_aligned * bq),
      /* int kL_rem = */ (kL - NK_aligned * bk),
      /* int qL_off = */ qL_off,

      /* int64_t Q_strides[3] = */ {q.strides(0), q.strides(1), q.strides(2)},
      /* int64_t K_strides[3] = */ {k.strides(0), k.strides(1), k.strides(2)},
      /* int64_t V_strides[3] = */ {v.strides(0), v.strides(1), v.strides(2)},
      /* int64_t O_strides[3] = */ {o.strides(0), o.strides(1), o.strides(2)}};

  compute_encoder.set_input_array(q, 0);
  compute_encoder.set_input_array(k, 1);
  compute_encoder.set_input_array(v, 2);
  compute_encoder.set_output_array(o, 3);
  compute_encoder.set_bytes(params, 4);

  if (has_mask) {
    auto& m = *mask;

    AttnMaskParams mask_params{/* int64_t M_strides[3] = */ {
        m.strides(0), m.strides(1), m.strides(2)}};

    compute_encoder.set_bytes(mask_params, 5);
    compute_encoder.set_input_array(m, 6);
  }
  if (has_sinks) {
    compute_encoder.set_input_array(*sinks, 7);
  }
  if (save_lse) {
    compute_encoder.set_output_array(*lse, 8);
  }

  MTL::Size grid_dims = MTL::Size(NQ, H, B);
  MTL::Size group_dims = MTL::Size(32, wm, wn);

  check_kernel_threadgroup_size(kernel, group_dims, hash_name);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void sdpa_full_self_attention_metal(
    const Stream& s,
    metal::Device& d,
    const array& q,
    const array& k,
    const array& v,
    const float scale,
    array& o,
    bool do_causal_,
    int window_size_,
    const std::optional<array>& mask,
    const std::optional<array>& sinks,
    array* lse /* = nullptr */) {
  int D = q.shape(3);

  int qL = q.shape(2);
  int kL = k.shape(2);
  if (metal::is_nax_available() &&
      (D == 64 || D == 96 || D == 128 || D == 256 || D == 512) &&
      (env::enable_tf32() || q.dtype() != float32)) {
    return sdpa_full_self_attention_nax(
        /* const Stream& s = */ s,
        /* metal::Device& d = */ d,
        /* const array& q = */ q,
        /* const array& k = */ k,
        /* const array& v = */ v,
        /* const float scale = */ scale,
        /* array& o = */ o,
        /* bool do_causal_ = */ do_causal_,
        /* int window_size_ = */ window_size_,
        /* const std::optional<array>& mask = */ mask,
        /* const std::optional<array>& sinks = */ sinks,
        /* array* lse = */ lse);
  }

  auto& compute_encoder = metal::get_command_encoder(s);

  // Pad head dims 72 and 80 to 96 to reach the NAX kernel. The added lanes
  // are zero and the caller's scale is retained. Enable by default only for
  // long, unmasked half-precision attention, where the attention work can
  // amortize the padding and output copy. The override is read per call.
  //
  // Skipped when the logsumexp is needed
  int pad_head_dim = config::get("MLX_SDPA_PAD_HEAD_DIM", -1);
  if (pad_head_dim < 0) {
    pad_head_dim = qL >= 512 && kL >= 512 && !do_causal_ && !mask && !sinks;
  }
  if ((D == 72 || D == 80) && lse == nullptr && metal::is_nax_available() &&
      (q.dtype() == float16 || q.dtype() == bfloat16) && pad_head_dim == 1) {
    constexpr int pad_to = 96;
    array zero = array(0, q.dtype());

    auto pad_head_dim = [&](const array& x) {
      Shape padded_shape = x.shape();
      padded_shape.back() = pad_to;
      array xp(std::move(padded_shape), x.dtype(), nullptr, {});
      fill_gpu(zero, xp, s);
      // Explicit output strides: a [.., D] view over xp would be
      // non-contiguous with span > size, so it cannot carry xp's flags.
      copy_gpu_inplace(
          /* const array& in = */ x,
          /* array& out = */ xp,
          /* const Shape& data_shape = */ x.shape(),
          /* const Strides& i_strides = */ x.strides(),
          /* const Strides& o_strides = */ xp.strides(),
          /* int64_t i_offset = */ 0,
          /* int64_t o_offset = */ 0,
          /* CopyType ctype = */ CopyType::GeneralGeneral,
          /* const Stream& s = */ s);
      compute_encoder.add_temporary(xp);
      return xp;
    };

    array qp = pad_head_dim(q);
    array kp = pad_head_dim(k);
    array vp = pad_head_dim(v);

    Shape padded_out = o.shape();
    padded_out.back() = pad_to;
    array op(std::move(padded_out), o.dtype(), nullptr, {});
    op.set_data(compute_encoder.malloc(op.nbytes()));

    sdpa_full_self_attention_nax(
        /* const Stream& s = */ s,
        /* metal::Device& d = */ d,
        /* const array& q = */ qp,
        /* const array& k = */ kp,
        /* const array& v = */ vp,
        /* const float scale = */ scale,
        /* array& o = */ op,
        /* bool do_causal_ = */ do_causal_,
        /* int window_size_ = */ window_size_,
        /* const std::optional<array>& mask = */ mask,
        /* const std::optional<array>& sinks = */ sinks,
        /* array* lse = */ nullptr);

    // Slice the padded lanes back out into o's caller-chosen strides.
    copy_gpu_inplace(
        /* const array& in = */ op,
        /* array& out = */ o,
        /* const Shape& data_shape = */ o.shape(),
        /* const Strides& i_strides = */ op.strides(),
        /* const Strides& o_strides = */ o.strides(),
        /* int64_t i_offset = */ 0,
        /* int64_t o_offset = */ 0,
        /* CopyType ctype = */ CopyType::GeneralGeneral,
        /* const Stream& s = */ s);
    compute_encoder.add_temporary(op);
    compute_encoder.add_temporary(zero);
    return;
  }

  using namespace mlx::steel;

  int B = q.shape(0);
  int H = q.shape(1);
  int gqa_factor = q.shape(1) / k.shape(1);
  char devc = d.get_architecture().back();
  int bd = q.shape(-1);
  int bv = v.shape(-1);
  int bq = 32;
  int bk = (bd == 256) && (q.dtype() != float32) && (devc == 'd')
      ? 32
      : (bd < 128 ? 32 : 16);

  int wm = 4;
  int wn = (bd == 256) ? 2 : 1;

  const bool align_Q = (qL % bq) == 0;
  const bool align_K = (kL % bk) == 0;
  const bool has_mask = mask.has_value();
  const bool do_causal = do_causal_;
  const bool has_sinks = sinks.has_value();
  const bool save_lse = (lse != nullptr);
  const int window_size = window_size_;

  metal::MTLFCList func_consts = {
      {&align_Q, MTL::DataType::DataTypeBool, 200},
      {&align_K, MTL::DataType::DataTypeBool, 201},
      {&has_mask, MTL::DataType::DataTypeBool, 300},
      {&do_causal, MTL::DataType::DataTypeBool, 301},
      {&has_sinks, MTL::DataType::DataTypeBool, 302},
      {&save_lse, MTL::DataType::DataTypeBool, 303},
      {&window_size, MTL::DataType::DataTypeInt, 304}};

  std::string base_name;
  base_name.reserve(128);
  concatenate(
      base_name,
      "steel_attention_",
      type_to_name(q),
      "_bq",
      bq,
      "_bk",
      bk,
      "_bd",
      bd,
      "_bv",
      bv,
      "_wm",
      wm,
      "_wn",
      wn,
      "_mask",
      type_to_name(has_mask ? *mask : q));

  std::string hash_name;
  hash_name.reserve(192);
  concatenate(
      hash_name,
      base_name,
      "_align_Q_",
      (align_Q ? 't' : 'n'),
      "_align_K_",
      (align_K ? 't' : 'n'),
      "_has_mask_",
      (has_mask ? 't' : 'n'),
      "_do_causal_",
      (do_causal ? 't' : 'n'),
      "_has_sinks_",
      (has_sinks ? 't' : 'n'),
      "_save_lse_",
      (save_lse ? 't' : 'n'),
      "_window_");
  if (window_size > 0) {
    concatenate(hash_name, window_size);
  } else {
    hash_name += 'n';
  }

  auto kernel = get_steel_attention_kernel(
      d,
      base_name,
      hash_name,
      func_consts,
      q,
      bq,
      bk,
      bd,
      bv,
      wm,
      wn,
      (has_mask ? *mask : q));

  compute_encoder.set_compute_pipeline_state(kernel);

  const int NQ = (qL + bq - 1) / bq;
  const int NK = (kL + bk - 1) / bk;

  const int NQ_aligned = qL / bq;
  const int NK_aligned = kL / bk;

  AttnParams params{
      /* int B = */ B,
      /* int H = */ H,
      /* int D = */ D,

      /* int qL = */ qL,
      /* int kL = */ kL,

      /* int gqa_factor = */ gqa_factor,
      /* float scale = */ scale,

      /* int NQ = */ NQ,
      /* int NK = */ NK,

      /* int NQ_aligned = */ NQ_aligned,
      /* int NK_aligned = */ NK_aligned,

      /* int qL_rem = */ (qL - NQ_aligned * bq),
      /* int kL_rem = */ (kL - NK_aligned * bk),
      /* int qL_off = */ (kL - qL),

      /* int64_t Q_strides[3] = */ {q.strides(0), q.strides(1), q.strides(2)},
      /* int64_t K_strides[3] = */ {k.strides(0), k.strides(1), k.strides(2)},
      /* int64_t V_strides[3] = */ {v.strides(0), v.strides(1), v.strides(2)},
      /* int64_t O_strides[3] = */ {o.strides(0), o.strides(1), o.strides(2)}};

  compute_encoder.set_input_array(q, 0);
  compute_encoder.set_input_array(k, 1);
  compute_encoder.set_input_array(v, 2);
  compute_encoder.set_output_array(o, 3);
  compute_encoder.set_bytes(params, 4);

  if (has_mask) {
    auto& m = *mask;

    AttnMaskParams mask_params{/* int64_t M_strides[3] = */ {
        m.strides(0), m.strides(1), m.strides(2)}};

    compute_encoder.set_bytes(mask_params, 5);
    compute_encoder.set_input_array(m, 6);
  }
  if (has_sinks) {
    compute_encoder.set_input_array(*sinks, 7);
  }
  if (save_lse) {
    compute_encoder.set_output_array(*lse, 8);
  }

  MTL::Size grid_dims = MTL::Size(NQ, H, B);
  MTL::Size group_dims = MTL::Size(32, wm, wn);

  check_kernel_threadgroup_size(kernel, group_dims, hash_name);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

// Upper bound on the number of keys one query reads
int visible_keys(int N, int qL, int window_size, bool do_causal) {
  if (window_size <= 0) {
    return N;
  }
  int64_t span = do_causal ? int64_t(window_size) : 2 * int64_t(window_size);
  return std::min<int64_t>(N, span + qL - 1);
}

bool sdpa_vector(
    const Stream& s,
    metal::Device& d,
    const array& q,
    const array& k,
    const array& v,
    array& out,
    float scale,
    bool do_causal,
    int window_size,
    const std::optional<array>& mask,
    const std::optional<array>& sinks) {
  // Set the kernel name
  std::string kname;
  kname.reserve(64);
  concatenate(
      kname,
      "sdpa_vector_",
      get_type_string(q.dtype()),
      '_',
      q.shape(-1),
      '_',
      v.shape(-1));

  // Compute the necessary sizes
  int gqa_factor = q.shape(1) / k.shape(1);
  int N = k.shape(2);
  size_t k_head_stride = k.shape(1) == 1 ? k.strides(0) : k.strides(1);
  size_t k_seq_stride = k.strides()[2];
  size_t v_head_stride = v.shape(1) == 1 ? v.strides(0) : v.strides(1);
  size_t v_seq_stride = v.strides()[2];

  MTL::Size group_dims(1024, 1, 1);
  MTL::Size grid_dims(q.shape(0) * q.shape(1), q.shape(2), 1);

  bool has_mask = mask.has_value();
  bool bool_mask = has_mask && (*mask).dtype() == bool_;
  bool float_mask = has_mask && !bool_mask;
  bool query_transposed = !q.flags().row_contiguous;
  bool has_sinks = sinks.has_value();
  metal::MTLFCList func_consts = {
      {&has_mask, MTL::DataType::DataTypeBool, 20},
      {&query_transposed, MTL::DataType::DataTypeBool, 21},
      {&do_causal, MTL::DataType::DataTypeBool, 22},
      {&bool_mask, MTL::DataType::DataTypeBool, 23},
      {&float_mask, MTL::DataType::DataTypeBool, 24},
      {&has_sinks, MTL::DataType::DataTypeBool, 25},
      {&window_size, MTL::DataType::DataTypeInt, 27},
  };
  std::string hash_name;
  hash_name.reserve(128);
  concatenate(
      hash_name,
      kname,
      has_mask ? (bool_mask ? "_boolmask" : "_floatmask") : "_nomask",
      query_transposed ? "_qt" : "_qnt",
      do_causal ? "_c" : "_nc",
      has_sinks ? "_sinks" : "_nosinks");
  if (window_size > 0) {
    concatenate(hash_name, "_w", window_size);
  } else {
    hash_name += "_nw";
  }

  // Get the kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = d.get_kernel(kname, hash_name, func_consts);
  if (kernel->maxTotalThreadsPerThreadgroup() < group_dims.width) {
    return false;
  }
  check_kernel_threadgroup_size(kernel, group_dims, hash_name);
  compute_encoder.set_compute_pipeline_state(kernel);

  // Set its arguments
  compute_encoder.set_input_array(q, 0);
  compute_encoder.set_input_array(k, 1);
  compute_encoder.set_input_array(v, 2);
  compute_encoder.set_output_array(out, 3);
  compute_encoder.set_bytes(gqa_factor, 4);
  compute_encoder.set_bytes(N, 5);
  compute_encoder.set_bytes(k_head_stride, 6);
  compute_encoder.set_bytes(k_seq_stride, 7);
  compute_encoder.set_bytes(v_head_stride, 8);
  compute_encoder.set_bytes(v_seq_stride, 9);

  compute_encoder.set_bytes(scale, 10);
  if (has_mask) {
    auto& m = *mask;
    compute_encoder.set_input_array(m, 11 + float_mask);
    int32_t kv_seq_stride = m.shape(3) > 1 ? m.strides(3) : 0;
    int32_t q_seq_stride = m.shape(2) > 1 ? m.strides(2) : 0;
    int32_t head_stride =
        m.shape(1) > 1 ? m.strides(1) : (m.shape(0) > 1 ? m.strides(0) : 0);
    compute_encoder.set_bytes(kv_seq_stride, 13);
    compute_encoder.set_bytes(q_seq_stride, 14);
    compute_encoder.set_bytes(head_stride, 15);
  }
  if (has_sinks) {
    compute_encoder.set_input_array(*sinks, 16);
    compute_encoder.set_bytes(q.shape(1), 17);
  }

  // Launch
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
  return true;
}

void sdpa_vector_2pass(
    const Stream& s,
    metal::Device& d,
    const array& q,
    const array& k,
    const array& v,
    array& out,
    float scale,
    bool do_causal,
    int window_size,
    const std::optional<array>& mask,
    const std::optional<array>& sinks) {
  // Set the kernel name
  std::string kname;
  kname.reserve(64);
  kname += "sdpa_vector_2pass_1";
  int gqa_factor = q.shape(1) / k.shape(1);
  bool gqa_dims =
      (gqa_factor == 8 && (q.shape(-1) == 64 || q.shape(-1) == 128)) ||
      ((gqa_factor == 12 || gqa_factor == 16) && q.shape(-1) == 128);
  if (!mask && !sinks && window_size <= 0 && q.shape(2) == 1 &&
      q.shape(1) == gqa_factor * k.shape(1) && q.shape(-1) == v.shape(-1) &&
      gqa_dims && k.shape(2) >= 8192) {
    concatenate(kname, "_gqa_", gqa_factor);
  }
  concatenate(
      kname,
      '_',
      get_type_string(q.dtype()),
      '_',
      q.shape(-1),
      '_',
      v.shape(-1));

  // Compute the necessary sizes
  int n_simds = gqa_factor * q.shape(2);

  char devc = d.get_architecture().back();
  int N = k.shape(2);
  // Choose the blocks from the keys inside the window
  int n_keys = visible_keys(N, q.shape(2), window_size, do_causal);
  int blocks;
  if (devc == 's') {
    blocks = 64;
    if (n_keys > 1024 && n_simds > 4) {
      if (n_keys <= 8192) {
        blocks = 128;
      } else if (n_keys <= 32768) {
        blocks = 256;
      } else if (n_keys <= 65536) {
        blocks = 512;
      } else {
        blocks = 1024;
      }
    }
  } else if (devc == 'd') {
    blocks = 128;
    if (n_simds <= 2 && n_keys > 8192) {
      blocks = 256;
    } else if (n_simds >= 6) {
      if (n_keys >= 16384 && n_keys < 65536) {
        blocks = 512;
      } else if (n_keys >= 65536) {
        blocks = 1024;
      }
    }
  } else {
    if (n_simds >= 4) {
      blocks = 64;
    } else {
      blocks = 32;
    }
  }
  if (v.shape(-1) == 512) {
    while (blocks > 32 && blocks * n_simds > n_keys) {
      blocks /= 2;
    }
  }
  if (int blocks_env = config::get("MLX_SDPA_BLOCKS", 0); blocks_env > 0) {
    // The 2-pass reduction consumes the partials in simd-width (32) chunks
    // and silently drops the tail otherwise, so round up to a multiple of 32.
    blocks = ((blocks_env + 31) / 32) * 32;
  }
  size_t k_head_stride = k.shape(1) == 1 ? k.strides(0) : k.strides(1);
  size_t k_seq_stride = k.strides()[2];
  size_t v_head_stride = v.shape(1) == 1 ? v.strides(0) : v.strides(1);
  size_t v_seq_stride = v.strides()[2];
  MTL::Size group_dims(32, gqa_factor, q.shape(2));
  MTL::Size grid_dims(k.shape(1), q.shape(0), blocks);

  // Allocate the intermediates
  Shape intermediate_shape;
  intermediate_shape.reserve(out.ndim() + 1);
  intermediate_shape.insert(
      intermediate_shape.end(), out.shape().begin(), out.shape().end() - 1);
  intermediate_shape.push_back(blocks);
  intermediate_shape.push_back(out.shape().back());
  array intermediate(intermediate_shape, q.dtype(), nullptr, {});
  intermediate_shape.pop_back();
  array sums(intermediate_shape, float32, nullptr, {});
  array maxs(std::move(intermediate_shape), float32, nullptr, {});
  auto& compute_encoder = metal::get_command_encoder(s);
  intermediate.set_data(compute_encoder.malloc(intermediate.nbytes()));
  sums.set_data(compute_encoder.malloc(sums.nbytes()));
  maxs.set_data(compute_encoder.malloc(maxs.nbytes()));
  compute_encoder.add_temporary(intermediate);
  compute_encoder.add_temporary(sums);
  compute_encoder.add_temporary(maxs);

  bool has_mask = mask.has_value();
  bool bool_mask = has_mask && (*mask).dtype() == bool_;
  bool float_mask = has_mask && !bool_mask;
  bool query_transposed = !q.flags().row_contiguous;
  bool has_sinks = sinks.has_value();
  metal::MTLFCList func_consts = {
      {&has_mask, MTL::DataType::DataTypeBool, 20},
      {&query_transposed, MTL::DataType::DataTypeBool, 21},
      {&do_causal, MTL::DataType::DataTypeBool, 22},
      {&bool_mask, MTL::DataType::DataTypeBool, 23},
      {&float_mask, MTL::DataType::DataTypeBool, 24},
      {&has_sinks, MTL::DataType::DataTypeBool, 25},
      {&blocks, MTL::DataType::DataTypeInt, 26},
      {&window_size, MTL::DataType::DataTypeInt, 27},
  };
  std::string hash_name;
  hash_name.reserve(128);
  concatenate(
      hash_name,
      kname,
      has_mask ? (bool_mask ? "_boolmask" : "_floatmask") : "_nomask",
      query_transposed ? "_qt" : "_qnt",
      do_causal ? "_c" : "_nc",
      has_sinks ? "_sinks_" : "_nosinks_",
      blocks);
  if (window_size > 0) {
    concatenate(hash_name, "_w", window_size);
  } else {
    hash_name += "_nw";
  }

  // Get the kernel
  auto kernel = d.get_kernel(kname, hash_name, func_consts);
  // M1/M2 do not have enough threads per threadgroup for default TK=2/4 kernel
  bool has_tk1_variant = q.shape(-1) == v.shape(-1) &&
      (q.shape(-1) == 256 || q.shape(-1) == 512 ||
       (q.dtype() == float32 && q.shape(-1) == 192));
  if (has_tk1_variant &&
      group_dims.width * group_dims.height * group_dims.depth >
          kernel->maxTotalThreadsPerThreadgroup()) {
    kname += "_tk1";
    hash_name += "_tk1";
    kernel = d.get_kernel(kname, hash_name, func_consts);
  }
  check_kernel_threadgroup_size(kernel, group_dims, hash_name);

  compute_encoder.set_compute_pipeline_state(kernel);

  // Set its arguments
  compute_encoder.set_input_array(q, 0);
  compute_encoder.set_input_array(k, 1);
  compute_encoder.set_input_array(v, 2);
  compute_encoder.set_output_array(intermediate, 3);
  compute_encoder.set_output_array(sums, 4);
  compute_encoder.set_output_array(maxs, 5);
  compute_encoder.set_bytes(N, 7);
  compute_encoder.set_bytes(k_head_stride, 8);
  compute_encoder.set_bytes(k_seq_stride, 9);
  compute_encoder.set_bytes(v_head_stride, 10);
  compute_encoder.set_bytes(v_seq_stride, 11);
  compute_encoder.set_bytes(scale, 12);
  if (has_mask) {
    auto& m = *mask;
    compute_encoder.set_input_array(m, 13 + float_mask);
    int32_t kv_seq_stride = m.shape(3) > 1 ? m.strides(3) : 0;
    int32_t q_seq_stride = m.shape(2) > 1 ? m.strides(2) : 0;
    int32_t head_stride =
        m.shape(1) > 1 ? m.strides(1) : (m.shape(0) > 1 ? m.strides(0) : 0);
    compute_encoder.set_bytes(kv_seq_stride, 15);
    compute_encoder.set_bytes(q_seq_stride, 16);
    compute_encoder.set_bytes(head_stride, 17);
  }
  if (has_sinks) {
    compute_encoder.set_input_array(*sinks, 18);
  }

  // Launch
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  // Final pass
  kname.clear();
  concatenate(
      kname,
      "sdpa_vector_2pass_2_",
      get_type_string(q.dtype()),
      '_',
      v.shape(-1));

  // Get the kernel
  kernel = d.get_kernel(kname);
  compute_encoder.set_compute_pipeline_state(kernel);

  // Set its arguments
  compute_encoder.set_input_array(intermediate, 0);
  compute_encoder.set_input_array(sums, 1);
  compute_encoder.set_input_array(maxs, 2);
  compute_encoder.set_output_array(out, 3);
  compute_encoder.set_bytes(blocks, 4);

  // Launch
  group_dims = MTL::Size(1024, 1, 1);
  grid_dims = MTL::Size(q.shape(0) * q.shape(1), q.shape(2), 1);
  check_kernel_threadgroup_size(kernel, group_dims, kname);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void sdpa_split(
    const Stream& s,
    metal::Device& d,
    const array& q,
    const array& k,
    const array& v,
    const float scale,
    array& o,
    bool do_causal) {
  using namespace mlx::steel;

  int B = q.shape(0);
  int H = q.shape(1);
  int kvH = k.shape(1);
  int gqa_factor = H / kvH;
  int qL = q.shape(2);
  int kL = k.shape(2);

  const char devc = d.get_architecture().back();
  int bk = 32;
  int bd = q.shape(-1);
  const bool nax = use_nax_split(q);
  int bq = nax ? 16 : 32;
  int wm = nax ? 1 : 4;
  int wn = nax ? (bd == 256 ? 2 : 1) : (bd >= 128 ? 2 : 1);
  int target_tgs = nax ? 320 : 160;

  if (!nax && bd == 256) {
    const bool before_m3 = d.get_architecture_gen() < 15;
    const bool ultra = devc == 'd';
    if (q.dtype() == float32) {
      bk = 16;
    } else if (gqa_factor * qL > 32 && gqa_factor * qL <= 48 && kL >= 8192) {
      bq = 48;
      wm = 6;
      wn = (before_m3 && q.dtype() == bfloat16) ? 2 : 1;
      target_tgs = (before_m3 && ultra) ? 320 : 160;
    } else if (kL >= 1024 && !(before_m3 && ultra)) {
      bk = 16;
    }
  }
  // Base GPUs fill with half as many threadgroups.
  if (devc == 'g' || devc == 'p') {
    target_tgs /= 2;
  }

  int row_groups = (gqa_factor * qL + bq - 1) / bq;

  const int NK = (kL + bk - 1) / bk;
  const int NK_aligned = kL / bk;

  int current_tgs = B * kvH * row_groups;
  int blocks = std::max(1, target_tgs / current_tgs);
  int split_blocks = (NK + blocks - 1) / blocks;
  blocks = (NK + split_blocks - 1) / split_blocks;

  array partials({B, H, qL, blocks, bd}, float32, nullptr, {});
  array sums({B, H, qL, blocks}, float32, nullptr, {});
  array maxs({B, H, qL, blocks}, float32, nullptr, {});
  auto& compute_encoder = metal::get_command_encoder(s);
  partials.set_data(compute_encoder.malloc(partials.nbytes()));
  sums.set_data(compute_encoder.malloc(sums.nbytes()));
  maxs.set_data(compute_encoder.malloc(maxs.nbytes()));
  compute_encoder.add_temporary(partials);
  compute_encoder.add_temporary(sums);
  compute_encoder.add_temporary(maxs);

  const bool align_K = (kL % bk) == 0;
  metal::MTLFCList func_consts = {
      {&align_K, MTL::DataType::DataTypeBool, 201},
      {&do_causal, MTL::DataType::DataTypeBool, 301}};

  std::string base_name;
  base_name.reserve(128);
  if (nax) {
    concatenate(
        base_name,
        "steel_attention_split_",
        type_to_name(q),
        "_bk",
        bk,
        "_bd",
        bd,
        "_wn",
        wn);
  } else {
    concatenate(
        base_name,
        "steel_attention_split_",
        type_to_name(q),
        "_bq",
        bq,
        "_bk",
        bk,
        "_bd",
        bd,
        "_wm",
        wm,
        "_wn",
        wn);
  }
  std::string hash_name;
  hash_name.reserve(192);
  concatenate(
      hash_name,
      base_name,
      "_align_K_",
      (align_K ? 't' : 'n'),
      "_do_causal_",
      (do_causal ? 't' : 'n'));

  auto kernel = nax
      ? get_steel_attention_split_nax_kernel(
            d, base_name, hash_name, func_consts, q, bk, bd, wn)
      : get_steel_attention_split_kernel(
            d, base_name, hash_name, func_consts, q, bq, bk, bd, wm, wn);
  compute_encoder.set_compute_pipeline_state(kernel);

  AttnParams params{
      /* int B = */ B,
      /* int H = */ H,
      /* int D = */ bd,

      /* int qL = */ qL,
      /* int kL = */ kL,

      /* int gqa_factor = */ gqa_factor,
      /* float scale = */ scale,

      /* int NQ = */ 1,
      /* int NK = */ NK,

      /* int NQ_aligned = */ 0,
      /* int NK_aligned = */ NK_aligned,

      /* int qL_rem = */ qL,
      /* int kL_rem = */ (kL - NK_aligned * bk),
      /* int qL_off = */ (kL - qL),

      /* int64_t Q_strides[3] = */ {q.strides(0), q.strides(1), q.strides(2)},
      /* int64_t K_strides[3] = */ {k.strides(0), k.strides(1), k.strides(2)},
      /* int64_t V_strides[3] = */ {v.strides(0), v.strides(1), v.strides(2)},
      /* int64_t O_strides[3] = */ {o.strides(0), o.strides(1), o.strides(2)}};

  compute_encoder.set_input_array(q, 0);
  compute_encoder.set_input_array(k, 1);
  compute_encoder.set_input_array(v, 2);
  compute_encoder.set_output_array(partials, 3);
  compute_encoder.set_output_array(sums, 4);
  compute_encoder.set_output_array(maxs, 5);
  compute_encoder.set_bytes(params, 6);
  compute_encoder.set_bytes(split_blocks, 7);

  MTL::Size grid_dims = MTL::Size(blocks * row_groups, kvH, B);
  MTL::Size group_dims = MTL::Size(32, wm * wn, 1);
  check_kernel_threadgroup_size(kernel, group_dims, hash_name);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  std::string kname;
  kname.reserve(32);
  concatenate(kname, "sdpa_split_reduce_", get_type_string(q.dtype()), "_", bd);
  kernel = d.get_kernel(kname);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(partials, 0);
  compute_encoder.set_input_array(sums, 1);
  compute_encoder.set_input_array(maxs, 2);
  compute_encoder.set_output_array(o, 3);
  compute_encoder.set_bytes(blocks, 4);
  compute_encoder.set_vector_bytes(o.strides(), 3, 5);

  grid_dims = MTL::Size(qL, H, B);
  group_dims = MTL::Size(32, 1, 1);
  check_kernel_threadgroup_size(kernel, group_dims, kname);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

std::tuple<bool, std::string> has_fused_kernel(
    const array& q,
    const array& k,
    const array& v,
    bool has_mask,
    bool has_arr_mask,
    bool do_causal,
    bool has_sinks,
    int window_size,
    bool output_logsumexp,
    Stream s) {
  if (s.device != Device::gpu) {
    return {false, "the fused kernels require a GPU (Metal) stream."};
  }

  if (window_size > 0 && q.shape(2) > 8 && q.shape(2) > k.shape(2)) {
    return {
        false,
        "the full attention kernel with a window requires the query sequence "
        "to be no longer than the key sequence."};
  }
  if (output_logsumexp && (window_size > 0 || has_arr_mask) &&
      metal::is_nax_available()) {
    return {
        false,
        "the backward pass with a window or an array mask is NYI on NAX GPUs."};
  }

  const int value_head_dim = v.shape(-1);
  const int query_head_dim = q.shape(-1);
  const int query_sequence_length = q.shape(2);
  const int key_sequence_length = k.shape(2);
  const int num_query_heads = q.shape(1);
  const int num_kv_heads = k.shape(1);
  const int gqa_factor = num_query_heads / num_kv_heads;

  std::ostringstream msg;
  if (query_sequence_length > 8) {
    const bool supports_d512 = metal::is_nax_available() &&
        (env::enable_tf32() || q.dtype() != float32);
    const bool asymmetric = query_head_dim == 96 && value_head_dim == 64;
    const bool supported_head_dim = asymmetric ||
        (query_head_dim == value_head_dim &&
         (query_head_dim == 64 || query_head_dim == 72 ||
          query_head_dim == 80 || query_head_dim == 96 ||
          query_head_dim == 128 || query_head_dim == 192 ||
          query_head_dim == 256 || (query_head_dim == 512 && supports_d512)));
    if (!supported_head_dim) {
      msg << "the full attention kernel supports head dims "
          << "{64, 72, 80, 96, 128, 192, 256} with matching query/value dims, "
          << "or (query, value) head dims (96, 64), "
          << "plus head dim 512 on NAX GPUs (float32 also requires TF32); got "
          << "query head dim " << query_head_dim << " and value head dim "
          << value_head_dim << ".";
      return {false, msg.str()};
    }
    if (has_mask && !has_arr_mask &&
        !(query_sequence_length <= key_sequence_length && do_causal)) {
      msg << "the full attention kernel with a causal mask requires the "
          << "query sequence to be no longer than the key sequence; got "
          << "query length " << query_sequence_length << " and key length "
          << key_sequence_length << ".";
      return {false, msg.str()};
    }
  } else {
    if (output_logsumexp) {
      return {
          false, "the vector attention kernel does not produce a logsumexp."};
    }
    const bool supported_head_dim =
        (query_head_dim == value_head_dim &&
         (query_head_dim == 64 || query_head_dim == 96 ||
          query_head_dim == 128 || query_head_dim == 192 ||
          query_head_dim == 256 || query_head_dim == 512)) ||
        (query_head_dim == 192 && value_head_dim == 128) ||
        (query_head_dim == 96 && value_head_dim == 64);
    if (!supported_head_dim) {
      msg << "the vector attention kernel supports head dims "
          << "{64, 96, 128, 192, 256, 512} with matching query/value head "
          << "dims, or (query, value) head dims (96, 64) or (192, 128); got "
          << "query head dim " << query_head_dim << " and value head dim "
          << value_head_dim << ".";
      return {false, msg.str()};
    }
    if (query_sequence_length > key_sequence_length) {
      msg << "the vector attention kernel requires the query sequence to be "
          << "no longer than the key sequence; got query length "
          << query_sequence_length << " and key length " << key_sequence_length
          << ".";
      return {false, msg.str()};
    }
    bool has_split_kernel = use_split(
        q, k, v, has_arr_mask, has_sinks, window_size, output_logsumexp, s);
    if (!has_split_kernel && query_sequence_length * gqa_factor > 32) {
      msg << "the vector attention kernel requires the query length times "
          << "the GQA factor to be at most 32; got query length "
          << query_sequence_length << " and GQA factor " << gqa_factor << ".";
      return {false, msg.str()};
    }
  }
  return {true, ""};
}

///////////////////////////////////////////////////////////////////////////////
// Backward pass
///////////////////////////////////////////////////////////////////////////////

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

array ensure_row_contiguous(const array& x, metal::Device& d, const Stream& s) {
  if (!x.flags().row_contiguous) {
    array x_copy = contiguous_copy_gpu(x, s);
    metal::get_command_encoder(s).add_temporary(x_copy);
    return x_copy;
  } else {
    return x;
  }
}

// Takes a view of the buffer
array vjp_view(const array& base, Shape shape) {
  array v(shape, base.dtype(), nullptr, {});
  Strides st(shape.size());
  int64_t acc = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    st[i] = acc;
    acc *= shape[i];
  }
  array::Flags f{1, 1, shape.size() <= 1};
  v.copy_shared_buffer(base, st, f, static_cast<size_t>(acc), 0);
  return v;
}

// A [B, H, len, D] window of a row-contiguous [B, H, T, D] input, starting at
// sequence position t0.
array vjp_row_slice(const array& x, int t0, int len) {
  const auto& shp = x.shape();
  int64_t Dx = shp[3];
  int64_t Tx = shp[2];
  Shape ns = {shp[0], shp[1], len, static_cast<int>(Dx)};
  Strides st = {shp[1] * Tx * Dx, Tx * Dx, Dx, 1};
  array v(ns, x.dtype(), nullptr, {});
  array::Flags f{1, len == shp[2], false};
  v.copy_shared_buffer(x, st, f, x.data_size(), static_cast<int64_t>(t0) * Dx);
  return v;
}

// Block sizes for the score tile. The best results are usually for 1024x1024 so
// I set those as default. This probably depends on the hardware so it may need
// to be tuned in the future.
std::pair<int, int> sdpa_vjp_blocks(
    int B,
    int H,
    int qL,
    int kL,
    Dtype ctype,
    bool causal,
    int window) {
  int default_block = 1024;
  // With a window, tiles of about half the window let more tiles be skipped.
  if (window > 0) {
    default_block = 256;
    while (default_block < 1024 && default_block * 2 <= window / 2) {
      default_block *= 2;
    }
  }
  // With a causal mask, tiles of about a quarter of the length let more tiles
  // be skipped, as long as every tile is enough work for all the GPU cores.
  if (causal && qL == kL) {
    int cores = metal::gpu_core_count();
    int64_t min_size = int64_t(cores > 0 ? cores : 16) << 15;
    int block = 256;
    while (block * 8 <= qL || int64_t(B) * H * block * block < min_size) {
      block *= 2;
    }
    if (block * 2 <= qL) {
      default_block = std::min(default_block, block);
    }
  }

  // The first lookup caches its default, so the default must not vary.
  int blk = config::get("MLX_SDPA_VJP_BLOCK", 0);
  if (blk <= 0) {
    blk = default_block;
  }

  int bq = std::min(blk, qL);
  int bk = std::min(blk, kL);
  if (int e = config::get("MLX_SDPA_VJP_BQ", 0); e > 0) {
    bq = std::min(e, qL);
  }
  if (int e = config::get("MLX_SDPA_VJP_BK", 0); e > 0) {
    bk = std::min(e, kL);
  }
  return {bq, bk};
}

void sdpa_vjp_blocked(
    const Stream& s,
    metal::Device& d,
    const array& q,
    const array& k,
    const array& v,
    const array& odo,
    const array& lse,
    const array& cot_o,
    array& dq,
    array& dk,
    array& dv,
    float scale,
    bool causal,
    int window,
    const std::optional<array>& mask) {
  auto& compute_encoder = metal::get_command_encoder(s);

  const int B = q.shape(0);
  const int H = q.shape(1);
  const int qL = q.shape(2);
  const int D = q.shape(3);
  const int Hk = k.shape(1);
  const int kL = k.shape(2);
  const int Dv = v.shape(3);
  const int G = H / Hk;
  const int BH = B * H;
  const int BHk = B * Hk;
  // Under a causal mask the diagonal sits at j == i + (kL - qL), which is
  // nonzero whenever the queries are a suffix of the keys.
  const int diag_off = kL - qL;

  auto [BQ, BK] = sdpa_vjp_blocks(B, H, qL, kL, q.dtype(), causal, window);

  Dtype ctype = q.dtype();
  Dtype gtype = ctype;
  std::string tname = get_type_string(ctype);

  std::string ds_name = "sdpa_vjp_ds_";
  int64_t m_strides[3] = {0, 0, 0};
  if (mask) {
    ds_name += (mask->dtype() == bool_) ? "bmask_" : "amask_";
    for (int i = 0; i < 3; ++i) {
      m_strides[i] = mask->strides(i);
    }
  }
  auto ds_kernel = d.get_kernel(ds_name + tname);
  auto red_add = d.get_kernel("sdpa_vjp_reduce_add_" + tname + "_" + tname);
  auto red_set = d.get_kernel("sdpa_vjp_reduce_set_" + tname + "_" + tname);
  auto red_add_g = red_add;
  auto red_set_g = red_set;

  // In float16, small dS values underflow. So for float16, dS and the dQ and
  // dK tiles made from it stay in float32.
  bool ds32 = (ctype == float16);
  if (ds32) {
    gtype = float32;
    std::string gname = get_type_string(gtype) + "_" + tname;
    red_add_g = d.get_kernel("sdpa_vjp_reduce_add_" + gname);
    red_set_g = d.get_kernel("sdpa_vjp_reduce_set_" + gname);
  }

  // Temporary tiles. The scores S stay in float32 to keep precision.
  array s_buf = scratch_alloc({BH, BQ, BK}, float32, compute_encoder);
  array dp_buf = scratch_alloc({BH, BQ, BK}, ctype, compute_encoder);
  array p_buf = scratch_alloc({BH, BQ, BK}, ctype, compute_encoder);

  // For half precision inputs Q and K operands stay in float32 too.
  const bool upcast = (ctype != float32);
  std::optional<array> q32_buf;
  std::optional<array> k32_buf;
  if (upcast) {
    q32_buf = scratch_alloc({B, H, BQ, D}, float32, compute_encoder);
    k32_buf = scratch_alloc({B, Hk, BK, D}, float32, compute_encoder);
  }

  // Output of the gemms
  array dq_tile = scratch_alloc({BH, BQ, D}, gtype, compute_encoder);
  array dk_tile = scratch_alloc({BH, BK, D}, gtype, compute_encoder);
  array dv_tile = scratch_alloc({BH, BK, Dv}, ctype, compute_encoder);

  // Accumulators for the result
  array dq_acc = scratch_alloc({B, H, qL, D}, float32, compute_encoder);
  array dk_acc = scratch_alloc({B, Hk, kL, D}, float32, compute_encoder);
  array dv_acc = scratch_alloc({B, Hk, kL, Dv}, float32, compute_encoder);

  std::vector<array> copies;

  auto run_reduce = [&](const array& src,
                        array& acc,
                        array& out,
                        int rows,
                        int dim,
                        int group,
                        int acc_rows,
                        int row_off,
                        int nbh,
                        MTL::ComputePipelineState* reduce_kernel) {
    compute_encoder.set_compute_pipeline_state(reduce_kernel);
    compute_encoder.set_input_array(src, 0);
    compute_encoder.set_input_array(acc, 1);
    compute_encoder.set_output_array(acc, 1);
    compute_encoder.set_output_array(out, 2);
    compute_encoder.set_bytes(rows, 3);
    compute_encoder.set_bytes(dim, 4);
    compute_encoder.set_bytes(group, 5);
    compute_encoder.set_bytes(acc_rows, 6);
    compute_encoder.set_bytes(row_off, 7);
    compute_encoder.dispatch_threads(
        MTL::Size(dim, rows, nbh), MTL::Size(std::min(dim, 32), 8, 1));
  };

  const int n_i = (qL + BQ - 1) / BQ;
  // With a window, the first tile of a query block is not always at j0 == 0.
  std::vector<char> dq_set(n_i, 0);

  const Strides q_bs = {
      H * int64_t(qL) * D, G * int64_t(qL) * D, int64_t(qL) * D};
  const Strides o_bs = {
      H * int64_t(qL) * Dv, G * int64_t(qL) * Dv, int64_t(qL) * Dv};
  // A zero innermost batch stride broadcasts one kv head over its query group.
  const Strides k_bs = {Hk * int64_t(kL) * D, int64_t(kL) * D, 0};
  const Strides v_bs = {Hk * int64_t(kL) * Dv, int64_t(kL) * Dv, 0};
  const Shape bshape = {B, Hk, G};

  for (int j0 = 0; j0 < kL; j0 += BK) {
    const int bk_len = std::min(BK, kL - j0);

    array k_sl = vjp_row_slice(k, j0, bk_len);
    array v_sl = vjp_row_slice(v, j0, bk_len);

    // The K operand of S = Q @ K.T
    array k_op = k_sl;
    Strides k_op_bs = k_bs;
    if (upcast) {
      k_op = vjp_view(*k32_buf, {B, Hk, bk_len, D});
      copy_gpu_inplace(k_sl, k_op, CopyType::General, s);
      k_op_bs = {Hk * int64_t(bk_len) * D, int64_t(bk_len) * D, 0};
    }

    bool kv_accum = false;

    for (int ii = 0; ii < n_i; ++ii) {
      const int i0 = ii * BQ;
      const int bq_len = std::min(BQ, qL - i0);
      // Skip tiles that lie entirely above the causal diagonal.
      if (causal && j0 > i0 + bq_len - 1 + diag_off) {
        continue;
      }
      // Skip tiles that lie entirely outside the window.
      if (window > 0 &&
          (i0 + diag_off - (j0 + bk_len - 1) >= window ||
           (!causal && j0 - (i0 + bq_len - 1 + diag_off) >= window))) {
        continue;
      }

      array q_sl = vjp_row_slice(q, i0, bq_len);
      array o_sl = vjp_row_slice(cot_o, i0, bq_len);

      // The Q operand of S = Q @ K.T
      array q_op = q_sl;
      Strides q_op_bs = q_bs;
      if (upcast) {
        q_op = vjp_view(*q32_buf, {B, H, bq_len, D});
        copy_gpu_inplace(q_sl, q_op, CopyType::General, s);
        q_op_bs = {
            H * int64_t(bq_len) * D,
            G * int64_t(bq_len) * D,
            int64_t(bq_len) * D};
      }

      array s_v = vjp_view(s_buf, {BH, bq_len, bk_len});
      // S = Q @ K.T
      steel_matmul(
          s,
          d,
          q_op,
          k_op,
          s_v,
          bq_len,
          bk_len,
          D,
          BH,
          D,
          D,
          false,
          true,
          copies,
          bshape,
          q_op_bs,
          k_op_bs);

      array dp_v = vjp_view(dp_buf, {BH, bq_len, bk_len});
      // dP = dO @ V.T
      steel_matmul(
          s,
          d,
          o_sl,
          v_sl,
          dp_v,
          bq_len,
          bk_len,
          Dv,
          BH,
          Dv,
          Dv,
          false,
          true,
          copies,
          bshape,
          o_bs,
          v_bs);

      // dS overwrites S (float16) or dP (other types). Each element is read
      // once and written once.
      array ds_v = vjp_view(ds32 ? s_buf : dp_buf, {BH, bq_len, bk_len});
      // The dQ and dK gemms need operands in the dtype of dS.
      array p_v = vjp_view(p_buf, {BH, bq_len, bk_len});

      SDPAVJPTileParams params{
          bq_len,
          bk_len,
          qL,
          i0,
          j0,
          scale,
          diag_off,
          causal ? 1 : 0,
          window,
          H,
          {m_strides[0], m_strides[1], m_strides[2]}};

      // P = exp(scale * S - lse), dS = P * (dP - delta) * scale
      compute_encoder.set_compute_pipeline_state(ds_kernel);
      compute_encoder.set_input_array(s_v, 0);
      compute_encoder.set_input_array(dp_v, 1);
      compute_encoder.set_input_array(lse, 2);
      compute_encoder.set_input_array(odo, 3);
      compute_encoder.set_output_array(ds_v, 4);
      compute_encoder.set_output_array(p_v, 5);
      compute_encoder.set_bytes(params, 6);
      if (mask) {
        compute_encoder.set_input_array(*mask, 7);
      }
      compute_encoder.dispatch_threads(
          MTL::Size(bk_len, bq_len, BH), MTL::Size(32, 8, 1));

      int64_t ss2 = static_cast<int64_t>(bq_len) * bk_len;
      Strides sc_bs = {H * ss2, G * ss2, ss2};

      array dq_v = vjp_view(dq_tile, {BH, bq_len, D});
      // dQ = dS @ K
      steel_matmul(
          s,
          d,
          ds_v,
          (ds32 ? k_op : k_sl),
          dq_v,
          bq_len,
          D,
          bk_len,
          BH,
          bk_len,
          D,
          false,
          false,
          copies,
          bshape,
          sc_bs,
          (ds32 ? k_op_bs : k_bs));

      array dk_v = vjp_view(dk_tile, {BH, bk_len, D});
      // dK = dS.T @ Q
      steel_matmul(
          s,
          d,
          ds_v,
          (ds32 ? q_op : q_sl),
          dk_v,
          bk_len,
          D,
          bq_len,
          BH,
          bk_len,
          D,
          true,
          false,
          copies,
          bshape,
          sc_bs,
          (ds32 ? q_op_bs : q_bs));

      array dv_v = vjp_view(dv_tile, {BH, bk_len, Dv});
      // dV = P.T @ dO
      steel_matmul(
          s,
          d,
          p_v,
          o_sl,
          dv_v,
          bk_len,
          Dv,
          bq_len,
          BH,
          bk_len,
          Dv,
          true,
          false,
          copies,
          bshape,
          sc_bs,
          o_bs);

      // dQ[i0] += dQ_tile, dK[j0] += sum_G dK_tile, dV[j0] += sum_G dV_tile
      run_reduce(
          dq_v,
          dq_acc,
          dq,
          bq_len,
          D,
          1,
          qL,
          i0,
          BH,
          (dq_set[ii] ? red_add_g : red_set_g));
      dq_set[ii] = 1;
      run_reduce(
          dk_v,
          dk_acc,
          dk,
          bk_len,
          D,
          G,
          kL,
          j0,
          BHk,
          (kv_accum ? red_add_g : red_set_g));
      run_reduce(
          dv_v,
          dv_acc,
          dv,
          bk_len,
          Dv,
          G,
          kL,
          j0,
          BHk,
          (kv_accum ? red_add : red_set));

      kv_accum = true;
    }
  }

  for (auto& c : copies) {
    compute_encoder.add_temporary(c);
  }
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
  auto [has_fused, reason] = has_fused_kernel(
      q,
      k,
      v,
      has_mask,
      has_arr_mask,
      do_causal,
      has_sinks,
      window_size,
      output_logsumexp,
      s);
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
  if (!has_fused) {
    // On GPUs without NAX, use blocked attention to limit peak memory.
    return !use_blocked_d512(
        q,
        k,
        v,
        has_arr_mask,
        do_causal,
        has_sinks,
        window_size,
        output_logsumexp,
        s);
  }

  // The logsumexp only comes out of the fused forward
  if (output_logsumexp) {
    return false;
  }

  const bool nax = metal::is_nax_available();
  const int query_sequence_length = q.shape(2);
  const int key_sequence_length = k.shape(2);
  const int query_head_dim = q.shape(-1);
  const int value_head_dim = v.shape(-1);
  const int num_query_heads = q.shape(1);
  const int num_kv_heads = k.shape(1);
  const int gqa_factor = num_query_heads / num_kv_heads;
  const bool is_half = (q.dtype() == float16 || q.dtype() == bfloat16);

  // Use headdim-split kernel when NAX is enabled and there are enough query
  // blocks to fill the machine.
  if (nax && (env::enable_tf32() || is_half) &&
      (query_head_dim == 256 || query_head_dim == 512) &&
      (do_causal || has_arr_mask)) {
    if (query_head_dim == 256 && query_sequence_length >= 1024) {
      return false;
    }

    if (query_head_dim == 256 && is_half && query_sequence_length >= 512 &&
        int64_t(q.shape(0)) * q.shape(1) >= 8) {
      return false;
    }

    int64_t query_blocks =
        int64_t(q.shape(0)) * q.shape(1) * ceildiv(query_sequence_length, 32);
    if (query_head_dim == 512 && query_sequence_length >= 1024 &&
        query_blocks >= 1024) {
      return false;
    }
  }

  // Head dim 256 with long prompt.
  if (query_head_dim == 256 && query_sequence_length == key_sequence_length &&
      query_sequence_length >= 2048) {
    if (!nax && is_half && do_causal) {
      return false;
    }
  }

  // Head dim 512 with vector attention.
  if (query_head_dim == 512 && query_sequence_length <= 8) {
    int min_key_sequence_length = config::get("MLX_SDPA_D512_MIN_KL", -1);
    if (min_key_sequence_length == 0) { // passing 0 to always use fused
      return false;
    }
    if (min_key_sequence_length < 0) {
      min_key_sequence_length = is_half ? 512 : 1024;
    }
    if (query_sequence_length != 1 ||
        key_sequence_length < min_key_sequence_length) {
      return true;
    }
    if (!is_half) {
      if (gqa_factor == 8 && !has_arr_mask) {
        return false;
      } else {
        return true;
      }
    }
    if (gqa_factor >= 4 && gqa_factor <= 8) {
      return false;
    } else if (gqa_factor >= 9 && gqa_factor <= 20) {
      if (has_arr_mask && key_sequence_length < 1536) {
        // Masked decode benefits from fusion at short context lengths.
        return false;
      }
      if (int64_t(q.shape(0)) * num_kv_heads > 1) {
        // Multiple batch/KV heads keep two-pass vector attention busy.
        return false;
      }
      return true;
    } else {
      return true;
    }
  }

  // Unfused path is faster for following shapes.
  // Full attention:
  if (query_sequence_length > 8) {
    return query_head_dim == 192 || query_head_dim == 256 ||
        query_head_dim == 512;
  }
  // Split attention:
  if (use_split(
          q, k, v, has_arr_mask, has_sinks, window_size, output_logsumexp, s)) {
    return false;
  }
  // Vector attention:
  return query_head_dim == value_head_dim && query_head_dim == 192;
}

bool ScaledDotProductAttention::supports_bool_mask() {
  return true;
}

void ScaledDotProductAttention::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& compute_encoder = metal::get_command_encoder(s);

  auto& q_pre = inputs[0];
  auto& k_pre = inputs[1];
  auto& v_pre = inputs[2];
  auto& o = outputs[0];

  if (o.size() == 0) {
    for (auto& out : outputs) {
      out.set_data(compute_encoder.malloc(out.nbytes()));
    }
    return;
  }

  std::vector<array> copies;
  // Define some copy functions to ensure the layout of the inputs is as
  // expected.
  copies.reserve(inputs.size());
  auto copy_unless = [&copies, &s](
                         auto predicate, const array& arr) -> const array& {
    if (!predicate(arr)) {
      array arr_copy = contiguous_copy_gpu(arr, s);
      copies.push_back(std::move(arr_copy));
      return copies.back();
    } else {
      return arr;
    }
  };

  // Checks that the headdim dimension has stride 1.
  auto is_matrix_contiguous = [](const array& arr) {
    return arr.strides(-1) == 1;
  };

  std::optional<array> sinks = std::nullopt;
  if (has_sinks_) {
    sinks = copy_unless(is_matrix_contiguous, inputs.back());
  }
  bool has_arr_mask = inputs.size() > (3 + has_sinks_);

  auto set_transposed_output = [&o, &compute_encoder]() {
    int64_t str_oD = 1;
    int64_t str_oH = o.shape(3);
    int64_t str_oL = o.shape(1) * str_oH;
    int64_t str_oB = o.shape(2) * str_oL;
    size_t data_size = o.shape(0) * str_oB;

    array::Flags flags{
        /* bool contiguous = */ 1,
        /* bool row_contiguous = */ 0,
        /* bool col_contiguous = */ 0,
    };

    o.set_data(
        compute_encoder.malloc(o.nbytes()),
        data_size,
        {str_oB, str_oH, str_oL, str_oD},
        flags);
  };

  if (use_split(
          q_pre,
          k_pre,
          v_pre,
          has_arr_mask,
          has_sinks_,
          window_size_,
          outputs.size() > 1,
          s)) {
    const auto& q = copy_unless(is_matrix_contiguous, q_pre);
    const auto& k = copy_unless(is_matrix_contiguous, k_pre);
    const auto& v = copy_unless(is_matrix_contiguous, v_pre);
    set_transposed_output();
    sdpa_split(s, d, q, k, v, scale_, o, do_causal_);
  }

  // We are in vector mode ie single query
  else if (q_pre.shape(2) <= 8) {
    if (outputs.size() > 1) {
      throw std::runtime_error(
          "[scaled_dot_product_attention] the vector kernels do not produce a "
          "logsumexp; the VJP path requires the full-attention kernel.");
    }

    auto q_copy_unless = [](const array& arr) {
      if (arr.flags().row_contiguous) {
        return true;
      }
      auto& strides = arr.strides();
      auto& shape = arr.shape();
      if (shape[0] == 1 || shape[1] == 1) {
        // If either the batch or head dimension is a singleton, the other can
        // be transposed with the sequence dimension
        auto bidx = shape[0] == 1 ? 1 : 0;
        return (strides[3] == 1) && (strides[2] == shape[3] * shape[bidx]) &&
            (strides[bidx] == shape[3]);
      }
      return false;
    };

    auto kv_copy_unless = [](const array& arr) {
      // keys and values should be copied if:
      // - the last dimension is not contiguous
      // - the batch and head dim are not contiguous
      auto& strides = arr.strides();
      auto& shape = arr.shape();
      if (strides.back() != 1) {
        return false;
      }
      if (shape[0] == 1 || shape[1] == 1) {
        return true;
      }
      return (strides[0] == strides[1] * shape[1]);
    };

    bool q_copied = !q_copy_unless(q_pre);
    array q = (q_copied) ? contiguous_copy_gpu(q_pre, s) : q_pre;
    const auto& k = copy_unless(kv_copy_unless, k_pre);
    const auto& v = copy_unless(kv_copy_unless, v_pre);

    // Donate the query if possible
    if (q.is_donatable() && q.flags().row_contiguous && q.size() == o.size()) {
      o.copy_shared_buffer(q);
    } else {
      if (q_copied) {
        copies.push_back(q);
      }
      o.set_data(compute_encoder.malloc(o.nbytes()));
    }

    auto mask_copy_unless = [&q](const array& arr) {
      auto& strides = arr.strides();
      auto& shape = arr.shape();
      return arr.flags().row_contiguous || q.shape(0) == 1 || q.shape(1) == 1 ||
          (strides[0] == strides[1] * shape[1]);
    };

    auto mask = has_arr_mask
        ? std::optional<array>{copy_unless(mask_copy_unless, inputs[3])}
        : std::nullopt;

    // We route to the 2 pass fused attention if
    // - The device is large and the sequence length long
    // - The sequence length is even longer and we have gqa
    // - Head dim is 512 with GQA >= 4
    bool csl = do_causal_ && q.shape(2) > 1;
    int ws = window_size_;
    int n_keys = visible_keys(k.shape(2), q.shape(2), ws, csl);
    char devc = d.get_architecture().back();
    bool use_2pass = ((devc == 'd' || devc == 's') && n_keys >= 1024) ||
        (k.shape(1) < q.shape(1) && n_keys >= 4096) ||
        (q.shape(-1) == 512 && q.shape(1) / k.shape(1) >= 4);
    if (use_2pass ||
        !sdpa_vector(s, d, q, k, v, o, scale_, csl, ws, mask, sinks)) {
      sdpa_vector_2pass(s, d, q, k, v, o, scale_, csl, ws, mask, sinks);
    }
  }

  // Full attention mode
  else {
    const auto& q = copy_unless(is_matrix_contiguous, q_pre);
    const auto& k = copy_unless(is_matrix_contiguous, k_pre);
    const auto& v = copy_unless(is_matrix_contiguous, v_pre);

    set_transposed_output();

    auto mask = has_arr_mask
        ? std::optional<array>{copy_unless(is_matrix_contiguous, inputs[3])}
        : std::nullopt;

    array* lse = nullptr;
    if (outputs.size() > 1) {
      outputs[1].set_data(compute_encoder.malloc(outputs[1].nbytes()));
      lse = &outputs[1];
    }

    if (use_blocked_d512(
            q,
            k,
            v,
            has_arr_mask,
            do_causal_,
            sinks.has_value(),
            window_size_,
            lse != nullptr,
            s)) {
      sdpa_full_self_attention_blocked(s, d, q, k, v, scale_, o);
    } else {
      sdpa_full_self_attention_metal(
          s, d, q, k, v, scale_, o, do_causal_, window_size_, mask, sinks, lse);
    }
  }

  compute_encoder.add_temporaries(std::move(copies));
}

// The vjp uses matmuls directly so it should be fine to call it every time as
// it uses a lot less memory. It can be overriden by setting
// MLX_SDPA_VJP_FALLBACK=1
bool ScaledDotProductAttentionVJP::use_fallback(const array& q, Stream s) {
  if (s.device != Device::gpu) {
    return true;
  }
  if (config::get("MLX_SDPA_VJP_FALLBACK", 0) != 0) {
    return true;
  }
  auto dt = q.dtype();
  return !(dt == float32 || dt == float16 || dt == bfloat16);
}

void ScaledDotProductAttentionVJP::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& compute_encoder = metal::get_command_encoder(s);

  // Return 0s if q or k is empty
  if (inputs[0].size() == 0 || inputs[1].size() == 0) {
    array zero(0, outputs[0].dtype());
    for (auto& out : outputs) {
      fill_gpu(zero, out, s);
    }
    compute_encoder.add_temporary(std::move(zero));
    return;
  }

  auto q = ensure_row_contiguous(inputs[0], d, s);
  auto k = ensure_row_contiguous(inputs[1], d, s);
  auto v = ensure_row_contiguous(inputs[2], d, s);
  const int n_in = static_cast<int>(inputs.size());
  auto o = ensure_row_contiguous(inputs[n_in - 3], d, s);
  auto lse = ensure_row_contiguous(inputs[n_in - 2], d, s);
  auto cot_o = ensure_row_contiguous(inputs[n_in - 1], d, s);

  const int B = q.shape(0);
  const int H = q.shape(1);
  const int qL = q.shape(2);
  const int Dv = v.shape(3);

  auto& dq = outputs[0];
  auto& dk = outputs[1];
  auto& dv = outputs[2];

  // The inputs are q, k, v, the mask, the sinks, o, lse and cot_o.
  std::optional<array> mask;
  if (n_in - 3 > 3 + (has_sinks_ ? 1 : 0)) {
    mask = inputs[3];
    if (mask->strides(-1) != 1) {
      array mask_copy = contiguous_copy_gpu(*mask, s);
      compute_encoder.add_temporary(mask_copy);
      mask = mask_copy;
    }
  }

  dq.set_data(compute_encoder.malloc(dq.nbytes()));
  if (window_size_ > 0) {
    // A window can skip all tiles of a key block, so start dK and dV at zero.
    array zero(0, dk.dtype());
    fill_gpu(zero, dk, s);
    fill_gpu(zero, dv, s);
    compute_encoder.add_temporary(std::move(zero));
  } else {
    dk.set_data(compute_encoder.malloc(dk.nbytes()));
    dv.set_data(compute_encoder.malloc(dv.nbytes()));
  }

  array odo = scratch_alloc({B, H, qL}, float32, compute_encoder);

  std::string odo_name;
  odo_name.reserve(32);
  concatenate(odo_name, "sdpa_vjp_odo_", get_type_string(q.dtype()), "_", Dv);

  auto odo_kernel = d.get_kernel(odo_name);

  compute_encoder.set_compute_pipeline_state(odo_kernel);
  compute_encoder.set_input_array(o, 0);
  compute_encoder.set_input_array(cot_o, 1);
  compute_encoder.set_output_array(odo, 2);
  compute_encoder.set_bytes(qL, 3);
  compute_encoder.dispatch_threads(
      MTL::Size(32, qL, B * H), MTL::Size(32, 1, 1));

  sdpa_vjp_blocked(
      s,
      d,
      q,
      k,
      v,
      odo,
      lse,
      cot_o,
      dq,
      dk,
      dv,
      scale_,
      do_causal_,
      window_size_,
      mask);
}

} // namespace mlx::core::fast
