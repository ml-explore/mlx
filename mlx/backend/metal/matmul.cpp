// Copyright © 2023-2024 Apple Inc.

#include <algorithm>
#include <cassert>
#include <numeric>
#include <optional>
#include <sstream>

#include "mlx/backend/common/broadcasting.h"
#include "mlx/backend/common/compiled.h"
#include "mlx/backend/common/matmul.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/binary.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/kernels.h"
#include "mlx/backend/metal/kernels/defines.h"
#include "mlx/backend/metal/kernels/steel/gemm/params.h"
#include "mlx/backend/metal/matmul.h"
#include "mlx/backend/metal/reduce.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/primitives.h"
#include "mlx/utils.h"

namespace mlx::core {

namespace {

std::tuple<bool, int64_t, array> check_transpose(
    std::vector<array>& copies,
    const Stream& s,
    const array& arr,
    bool is_vector) {
  auto stx = arr.strides()[arr.ndim() - 2];
  auto sty = arr.strides()[arr.ndim() - 1];
  if (sty == 1 && (!is_vector || stx == arr.shape(-1))) {
    return std::make_tuple(false, stx, arr);
  } else if (stx == 1 && (!is_vector || sty == arr.shape(-2))) {
    return std::make_tuple(true, sty, arr);
  } else {
    array arr_copy = contiguous_copy_gpu(arr, s);
    copies.push_back(arr_copy);
    return std::make_tuple(false, arr.shape(-1), arr_copy);
  }
};

inline array
ensure_row_contiguous(const array& x, metal::Device& d, const Stream& s) {
  if (!x.flags().row_contiguous) {
    array x_copy = contiguous_copy_gpu(x, s);
    metal::get_command_encoder(s).add_temporary(x_copy);
    return x_copy;
  } else {
    return x;
  }
}

inline std::tuple<bool, int64_t, array>
ensure_batch_contiguous(const array& x, metal::Device& d, const Stream& s) {
  if (x.flags().row_contiguous) {
    return std::make_tuple(false, x.strides()[x.ndim() - 2], x);
  }

  bool rc = true;
  for (int i = 0; i < x.ndim() - 3; i++) {
    rc &= x.strides()[i + 1] * x.shape(i + 1) == x.strides()[i];
  }
  if (rc) {
    auto stx = x.strides()[x.ndim() - 2];
    auto sty = x.strides()[x.ndim() - 1];
    auto K = x.shape(-2);
    auto N = x.shape(-1);
    if (sty == 1 && (N != 1 || stx == N)) {
      return std::make_tuple(false, stx, x);
    }
    if (stx == 1 && (N != 1 || sty == K)) {
      return std::make_tuple(true, sty, x);
    }
  }

  array x_copy = contiguous_copy_gpu(x, s);
  metal::get_command_encoder(s).add_temporary(x_copy);
  return std::make_tuple(false, x_copy.strides()[x_copy.ndim() - 2], x_copy);
}

} // namespace

///////////////////////////////////////////////////////////////////////////////
// Steel matmul fallback
///////////////////////////////////////////////////////////////////////////////

#define GEMM_TPARAM_MACRO(devc)                                           \
  if (devc == 'g' || devc == 'p') { /* Small device */                    \
    if (out.dtype() == complex64) {                                       \
      bm = 64;                                                            \
      bn = 32;                                                            \
      bk = 8;                                                             \
      wm = 4;                                                             \
      wn = 1;                                                             \
    } else if (!transpose_a && transpose_b) { /* nt */                    \
      bm = 64;                                                            \
      bn = 32;                                                            \
      bk = 32;                                                            \
      wm = 2;                                                             \
      wn = 2;                                                             \
    } else if (out.dtype() != float32) { /* half and bfloat */            \
      bm = 64;                                                            \
      bn = 64;                                                            \
      bk = 16;                                                            \
      wm = 1;                                                             \
      wn = 2;                                                             \
    }                                                                     \
  } else if (devc == 'd') { /* Large device */                            \
    if ((size_t)batch_size_out * M * N >= 1ul << 20) { /* large matmul */ \
      if (out.dtype() != float32) { /* half and bfloat */                 \
        if (2 * std::max(M, N) > K) { /* Reasonable K */                  \
          bm = 64;                                                        \
          bn = 64;                                                        \
          bk = 16;                                                        \
          wm = 1;                                                         \
          wn = 2;                                                         \
        } else if (!transpose_a && transpose_b) { /* nt with large k */   \
          bm = 64;                                                        \
          bn = 32;                                                        \
          bk = 32;                                                        \
          wm = 2;                                                         \
          wn = 2;                                                         \
        } else { /* nn with large K */                                    \
          bm = 32;                                                        \
          bn = 64;                                                        \
          bk = 16;                                                        \
          wm = 1;                                                         \
          wn = 2;                                                         \
        }                                                                 \
      } /* float takes default */                                         \
    } else { /* smaller matmul */                                         \
      if (out.dtype() != float32) { /* half and bfloat */                 \
        if (!transpose_a && transpose_b) { /* nt */                       \
          bm = 64;                                                        \
          bn = 32;                                                        \
          bk = 32;                                                        \
          wm = 2;                                                         \
          wn = 2;                                                         \
        } else { /* nn */                                                 \
          bm = 64;                                                        \
          bn = 64;                                                        \
          bk = 16;                                                        \
          wm = 1;                                                         \
          wn = 2;                                                         \
        }                                                                 \
      } else { /* floats */                                               \
        if (!transpose_a && transpose_b) { /* nt */                       \
          bm = 32;                                                        \
          bn = 64;                                                        \
          bk = 16;                                                        \
          wm = 1;                                                         \
          wn = 2;                                                         \
        } else { /* nn */                                                 \
          bm = 64;                                                        \
          bn = 32;                                                        \
          bk = 32;                                                        \
          wm = 2;                                                         \
          wn = 2;                                                         \
        }                                                                 \
      }                                                                   \
    }                                                                     \
  } else { /* Medium device */                                            \
    bm = 64;                                                              \
    bn = 64;                                                              \
    bk = 16;                                                              \
    wm = 2;                                                               \
    wn = 2;                                                               \
  }

///////////////////////////////////////////////////////////////////////////////
// Regular steel matmul dispatch
///////////////////////////////////////////////////////////////////////////////

template <bool CHECK_AB>
void steel_matmul_regular_axpby_nax(
    const Stream& s,
    metal::Device& d,
    const array& a,
    const array& b,
    const array& c,
    array& out,
    int M,
    int N,
    int K,
    int batch_size_out,
    int lda,
    int ldb,
    int ldd,
    bool transpose_a,
    bool transpose_b,
    std::vector<array>& copies,
    Shape batch_shape,
    Strides batch_strides,
    int64_t A_batch_stride,
    int64_t B_batch_stride,
    int64_t matrix_stride_out,
    int64_t C_batch_stride /* = 0*/,
    float alpha /* = 1.0f */,
    float beta /* = 0.0f */) {
  using namespace mlx::steel;

  // Determine dispatch kernel
  int bm = 128, bn = 128, bk = 512;
  int wm = 4, wn = 4;

  // Temp routing for larger devices
  char devc = d.get_architecture().back();
  if (devc == 's' || devc == 'c') {
    bk = (K >= 8192 && K > (M + N)) ? 64 : 256;

    bm = 64;
    wm = 2;
  } else if (devc == 'd') {
    if (N > M) {
      bm = 128;
      bn = 64;

      wm = 4;
      wn = 2;
    } else {
      bm = 64;
      bn = 128;

      wm = 2;
      wn = 4;
    }
  }

  // Prepare kernel name
  std::string base_name;
  base_name.reserve(80);

  // clang-format off
  concatenate(
      base_name,
      "steel_gemm_fused_nax_",
      (transpose_a ? 't' : 'n'),
      (transpose_b ? 't' : 'n'),
      '_', type_to_name(a),
      '_', type_to_name(out),
      "_bm", bm, "_bn", bn, "_bk", bk,
      "_wm", wm, "_wn", wn); // clang-format on

  const bool has_batch = (batch_shape.size() > 1);
  const bool use_out_source = CHECK_AB && (alpha != 0.0f || beta != 1.0f);
  const bool do_axpby = use_out_source && (alpha != 1.0f || beta != 1.0f);
  const bool align_M = (M % bm) == 0;
  const bool align_N = (N % bn) == 0;
  const bool align_K = (K % bk) == 0;

  metal::MTLFCList func_consts = {
      {&has_batch, MTL::DataType::DataTypeBool, 10},
      {&use_out_source, MTL::DataType::DataTypeBool, 100},
      {&do_axpby, MTL::DataType::DataTypeBool, 110},
      {&align_M, MTL::DataType::DataTypeBool, 200},
      {&align_N, MTL::DataType::DataTypeBool, 201},
      {&align_K, MTL::DataType::DataTypeBool, 202},
  };

  std::string hash_name;
  hash_name.reserve(192);

  // clang-format off
  concatenate(
      hash_name,
      base_name,
      "_has_batch_", (has_batch ? 't' : 'n'),
      "_use_out_source_", (use_out_source ? 't' : 'n'),
      "_do_axpby_", (do_axpby ? 't' : 'n'),
      "_align_M_", (align_M ? 't' : 'n'),
      "_align_N_", (align_N ? 't' : 'n'),
      "_align_K_", (align_K ? 't' : 'n')); // clang-format on

  // Encode and dispatch kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_steel_gemm_fused_nax_kernel(
      /* metal::Device& d = */ d,
      /* const std::string& kernel_name = */ base_name,
      /* const std::string& hash_name = */ hash_name,
      /* const metal::MTLFCList& func_consts = */ func_consts,
      /* const array& out = */ out,
      /* bool transpose_a = */ transpose_a,
      /* bool transpose_b = */ transpose_b,
      /* int bm = */ bm,
      /* int bn = */ bn,
      /* int bk = */ bk,
      /* int wm = */ wm,
      /* int wn = */ wn);

  compute_encoder.set_compute_pipeline_state(kernel);

  // Use problem size to determine threadblock swizzle
  int tn = (N + bn - 1) / bn;
  int tm = (M + bm - 1) / bm;

  // TODO: Explore device-based tuning for swizzle
  int swizzle_log = tm <= 3 ? 0 : 1;
  if (devc == 's' || devc == 'c') {
    swizzle_log = 2;
  } else if (devc == 'd') {
    swizzle_log = (M > N) ? 0 : 2;
  }

  // Prepare steel matmul params
  GEMMParams params{/* const int M = */ M,
                    /* const int N = */ N,
                    /* const int K = */ K,
                    /* const int lda = */ lda,
                    /* const int ldb = */ ldb,
                    /* const int ldd = */ ldd,
                    /* const int tiles_n = */ tn,
                    /* const int tiles_m = */ tm,
                    /* const int64_t batch_stride_a = */ A_batch_stride,
                    /* const int64_t batch_stride_b = */ B_batch_stride,
                    /* const int64_t batch_stride_d = */ matrix_stride_out,
                    /* const int swizzle_log = */ swizzle_log,
                    /* const int gemm_k_iterations_aligned = */ (K / bk),
                    /* const int batch_ndim = */ int(batch_shape.size())};

  // Prepare launch grid params
  int tile = 1 << swizzle_log;
  tm = (tm + tile - 1) / tile;
  tn = tn * tile;

  MTL::Size group_dims = MTL::Size(32, wn, wm);
  MTL::Size grid_dims = MTL::Size(tn, tm, batch_size_out);

  // Launch kernel
  compute_encoder.set_input_array(a, 0);
  compute_encoder.set_input_array(b, 1);
  compute_encoder.set_output_array(out, 3);

  compute_encoder.set_bytes(params, 4);

  if (has_batch) {
    compute_encoder.set_vector_bytes(batch_shape, 6);
    compute_encoder.set_vector_bytes(batch_strides, 7);
  }

  if (use_out_source) {
    int ldc = c.strides()[c.ndim() - 2];
    int fdc = c.strides()[c.ndim() - 1];

    GEMMAddMMParams params{/* const int ldc = */ ldc,
                           /* const int fdc = */ fdc,
                           /* const int64_t batch_stride_c = */ C_batch_stride,
                           /* const float alpha = */ alpha,
                           /* const float beta = */ beta};

    compute_encoder.set_input_array(c, 2);
    compute_encoder.set_bytes(params, 5);
  }

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  // Record copies
  compute_encoder.add_temporaries(std::move(copies));
}

template <bool CHECK_AB>
void steel_matmul_regular_axpby(
    const Stream& s,
    metal::Device& d,
    const array& a,
    const array& b,
    const array& c,
    array& out,
    int M,
    int N,
    int K,
    int batch_size_out,
    int lda,
    int ldb,
    int ldd,
    bool transpose_a,
    bool transpose_b,
    std::vector<array>& copies,
    Shape batch_shape,
    Strides batch_strides,
    int64_t A_batch_stride,
    int64_t B_batch_stride,
    int64_t matrix_stride_out,
    int64_t C_batch_stride /* = 0*/,
    float alpha /* = 1.0f */,
    float beta /* = 0.0f */) {
  using namespace mlx::steel;

  // Determine dispatch kernel
  int bm = 64, bn = 64, bk = 16;
  int wm = 2, wn = 2;

  char devc = d.get_architecture().back();
  GEMM_TPARAM_MACRO(devc)
  // Few rows: a 32x32 tile holds all rows and gives more threadgroups.
  if (M <= 32 && static_cast<int64_t>(batch_size_out) * K * N >= (1 << 18)) {
    bm = 32;
    bn = 32;
    bk = 16;
    wm = 2;
    wn = 2;
  }

  // Prepare kernel name
  std::string base_name;
  base_name.reserve(80);

  // clang-format off
  concatenate(
      base_name,
      "steel_gemm_fused_",
      (transpose_a ? 't' : 'n'),
      (transpose_b ? 't' : 'n'),
      '_', type_to_name(a),
      '_', type_to_name(out),
      "_bm", bm, "_bn", bn, "_bk", bk,
      "_wm", wm, "_wn", wn); // clang-format on

  const bool has_batch = (batch_shape.size() > 1);
  const bool use_out_source = CHECK_AB && (alpha != 0.0f || beta != 1.0f);
  const bool do_axpby = use_out_source && (alpha != 1.0f || beta != 1.0f);
  const bool align_M = (M % bm) == 0;
  const bool align_N = (N % bn) == 0;
  const bool align_K = (K % bk) == 0;

  metal::MTLFCList func_consts = {
      {&has_batch, MTL::DataType::DataTypeBool, 10},
      {&use_out_source, MTL::DataType::DataTypeBool, 100},
      {&do_axpby, MTL::DataType::DataTypeBool, 110},
      {&align_M, MTL::DataType::DataTypeBool, 200},
      {&align_N, MTL::DataType::DataTypeBool, 201},
      {&align_K, MTL::DataType::DataTypeBool, 202},
  };

  std::string hash_name;
  hash_name.reserve(192);

  // clang-format off
  concatenate(
      hash_name,
      base_name,
      "_has_batch_", (has_batch ? 't' : 'n'),
      "_use_out_source_", (use_out_source ? 't' : 'n'),
      "_do_axpby_", (do_axpby ? 't' : 'n'),
      "_align_M_", (align_M ? 't' : 'n'),
      "_align_N_", (align_N ? 't' : 'n'),
      "_align_K_", (align_K ? 't' : 'n')); // clang-format on

  // Encode and dispatch kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_steel_gemm_fused_kernel(
      /* metal::Device& d = */ d,
      /* const std::string& kernel_name = */ base_name,
      /* const std::string& hash_name = */ hash_name,
      /* const metal::MTLFCList& func_consts = */ func_consts,
      /* const array& out = */ out,
      /* bool transpose_a = */ transpose_a,
      /* bool transpose_b = */ transpose_b,
      /* int bm = */ bm,
      /* int bn = */ bn,
      /* int bk = */ bk,
      /* int wm = */ wm,
      /* int wn = */ wn);

  compute_encoder.set_compute_pipeline_state(kernel);

  // Use problem size to determine threadblock swizzle
  int tn = (N + bn - 1) / bn;
  int tm = (M + bm - 1) / bm;

  // TODO: Explore device-based tuning for swizzle
  int swizzle_log = 0; // tm >= 6 ? 3 : (tm <= 3 ? 0 : 2);

  // Prepare steel matmul params
  GEMMParams params{/* const int M = */ M,
                    /* const int N = */ N,
                    /* const int K = */ K,
                    /* const int lda = */ lda,
                    /* const int ldb = */ ldb,
                    /* const int ldd = */ ldd,
                    /* const int tiles_n = */ tn,
                    /* const int tiles_m = */ tm,
                    /* const int64_t batch_stride_a = */ A_batch_stride,
                    /* const int64_t batch_stride_b = */ B_batch_stride,
                    /* const int64_t batch_stride_d = */ matrix_stride_out,
                    /* const int swizzle_log = */ swizzle_log,
                    /* const int gemm_k_iterations_aligned = */ (K / bk),
                    /* const int batch_ndim = */ int(batch_shape.size())};

  // Prepare launch grid params
  int tile = 1 << swizzle_log;
  tm = (tm + tile - 1) / tile;
  tn = tn * tile;

  MTL::Size group_dims = MTL::Size(32, wn, wm);
  MTL::Size grid_dims = MTL::Size(tn, tm, batch_size_out);

  // Launch kernel
  compute_encoder.set_input_array(a, 0);
  compute_encoder.set_input_array(b, 1);
  compute_encoder.set_output_array(out, 3);

  compute_encoder.set_bytes(params, 4);

  if (has_batch) {
    compute_encoder.set_vector_bytes(batch_shape, 6);
    compute_encoder.set_vector_bytes(batch_strides, 7);
  }

  if (use_out_source) {
    int ldc = c.strides()[c.ndim() - 2];
    int fdc = c.strides()[c.ndim() - 1];

    GEMMAddMMParams params{/* const int ldc = */ ldc,
                           /* const int fdc = */ fdc,
                           /* const int64_t batch_stride_c = */ C_batch_stride,
                           /* const float alpha = */ alpha,
                           /* const float beta = */ beta};

    compute_encoder.set_input_array(c, 2);
    compute_encoder.set_bytes(params, 5);
  }

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  // Record copies
  compute_encoder.add_temporaries(std::move(copies));
}

///////////////////////////////////////////////////////////////////////////////
// Split k steel matmul
///////////////////////////////////////////////////////////////////////////////

template <bool CHECK_AB = true>
void steel_gemm_splitk_axpby(
    const Stream& s,
    metal::Device& d,
    const array& a,
    const array& b,
    const array& c,
    array& out,
    int M,
    int N,
    int K,
    int batch_size_out,
    int lda,
    int ldb,
    bool transpose_a,
    bool transpose_b,
    std::vector<array>& copies,
    float alpha = 1.0f,
    float beta = 0.0f) {
  using namespace mlx::steel;

  int _tm = (M + 32 - 1) / 32;
  int _tn = (N + 32 - 1) / 32;
  int _tk = K / 16;

  int bm = M < 40 ? 16 : 32;
  int bn = N < 40 ? 16 : 32;
  int bk = 16;
  int wm = 2, wn = 2;

  // As _tk grows use more partitions, as _tm * _tn grow use fewer partitions
  int split_k_partitions =
      std::min(std::max(2, next_power_of_2(_tk / (_tm * _tn))), 32);
  int split_k_partition_stride = M * N;
  int gemm_k_iterations = (K / bk) / split_k_partitions;
  int split_k_partition_size = gemm_k_iterations * bk;

  array C_split(
      {split_k_partitions, M, N},
      issubdtype(out.dtype(), complexfloating) ? complex64 : float32,
      nullptr,
      {});
  C_split.set_data(allocator::malloc(C_split.nbytes()));
  copies.push_back(C_split);

  bool mn_aligned = M % bm == 0 && N % bn == 0;
  bool k_aligned = K % bk == 0;
  std::string kname;
  kname.reserve(128);

  // clang-format off
  concatenate(
      kname,
      "steel_gemm_splitk_",
      (transpose_a ? 't' : 'n'),
      (transpose_b ? 't' : 'n'),
      '_', type_to_name(a),
      '_', type_to_name(C_split),
      "_bm", bm, "_bn", bn, "_bk", bk,
      "_wm", wm, "_wn", wn,
      "_MN_", (mn_aligned ? 't' : 'n'), "aligned",
      "_K_", (k_aligned ? 't' : 'n'), "aligned"); // clang-format on

  // Encode and dispatch gemm kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_steel_gemm_splitk_kernel(
      /* metal::Device& d = */ d,
      /* const std::string& kernel_name = */ kname,
      /* const array& in = */ a,
      /* const array& out = */ C_split,
      /* bool transpose_a = */ transpose_a,
      /* bool transpose_b = */ transpose_b,
      /* int bm = */ bm,
      /* int bn = */ bn,
      /* int bk = */ bk,
      /* int wm = */ wm,
      /* int wn = */ wn,
      /* bool mn_aligned = */ mn_aligned,
      /* bool k_aligned = */ k_aligned);

  compute_encoder.set_compute_pipeline_state(kernel);

  int tn = (N + bn - 1) / bn;
  int tm = (M + bm - 1) / bm;

  GEMMSpiltKParams params{
      /* const int M = */ M,
      /* const int N = */ N,
      /* const int K = */ K,
      /* const int lda = */ lda,
      /* const int ldb = */ ldb,
      /* const int ldc = */ N,
      /* const int tiles_n = */ tn,
      /* const int tiles_m = */ tm,
      /* const int split_k_partitions = */ split_k_partitions,
      /* const int split_k_partition_stride = */ split_k_partition_stride,
      /* const int split_k_partition_size = */ split_k_partition_size,
      /* const int swizzle_log = */ 0, // no swizzle
      /* const int gemm_k_iterations_aligned = */ gemm_k_iterations};

  MTL::Size group_dims = MTL::Size(32, wn, wm);
  MTL::Size grid_dims = MTL::Size(tn, tm, split_k_partitions);

  compute_encoder.set_input_array(a, 0);
  compute_encoder.set_input_array(b, 1);
  compute_encoder.set_output_array(C_split, 2);

  compute_encoder.set_bytes(params, 3);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  // Do accum kernel
  {
    const bool do_axpby = CHECK_AB && (alpha != 1.0f || beta != 0.0f);

    std::string kernel_name;
    kernel_name.reserve(64);
    concatenate(
        kernel_name,
        "steel_gemm_splitk_accum_",
        type_to_name(out),
        '_',
        type_to_name(C_split));

    if (do_axpby) {
      concatenate(kernel_name, "_axbpy");
    }

    auto kernel = get_steel_gemm_splitk_accum_kernel(
        /* metal::Device& d = */ d,
        /* const std::string& kernel_name = */ kernel_name,
        /* const array& in = */ C_split,
        /* const array& out = */ out,
        /* bool axbpy = */ do_axpby);
    compute_encoder.set_compute_pipeline_state(kernel);

    // Set the arguments for the kernel
    compute_encoder.set_input_array(C_split, 0);
    compute_encoder.set_output_array(out, 1);
    compute_encoder.set_bytes(split_k_partitions, 2);
    compute_encoder.set_bytes(split_k_partition_stride, 3);
    compute_encoder.set_bytes(N, 4);

    if (do_axpby) {
      int ldc = c.strides()[c.ndim() - 2];
      int fdc = c.strides()[c.ndim() - 1];

      compute_encoder.set_input_array(c, 5);
      compute_encoder.set_bytes(ldc, 6);
      compute_encoder.set_bytes(fdc, 7);
      compute_encoder.set_bytes(alpha, 8);
      compute_encoder.set_bytes(beta, 9);
    }

    // Launch enough thread groups for each output
    MTL::Size grid_dims = MTL::Size(N, M, 1);
    auto group_dims = get_block_dims(N, M, 1);
    compute_encoder.dispatch_threads(grid_dims, group_dims);
  }

  compute_encoder.add_temporaries(std::move(copies));
}

///////////////////////////////////////////////////////////////////////////////
// NAX Split k steel matmul
///////////////////////////////////////////////////////////////////////////////

template <bool CHECK_AB = true>
void steel_gemm_splitk_axpby_nax(
    const Stream& s,
    metal::Device& d,
    const array& a,
    const array& b,
    const array& c,
    array& out,
    int M,
    int N,
    int K,
    int batch_size_out,
    int lda,
    int ldb,
    bool transpose_a,
    bool transpose_b,
    std::vector<array>& copies,
    float alpha = 1.0f,
    float beta = 0.0f) {
  using namespace mlx::steel;

  int bm = 128, bn = 128, bk = 512;
  int wm = 4, wn = 4;
  int split_k_partition_size = 4096;

  // Temp routing for larger devices
  char devc = d.get_architecture().back();
  if (devc == 'd') {
    if (M <= 2048 && N <= 2048) {
      bm = 64;
      bn = 64;

      wm = 2;
      wn = 2;

      split_k_partition_size = 2048;
      bk = 256;
    } else if (N > M) {
      bm = 128;
      bn = 64;

      wm = 4;
      wn = 2;
    } else {
      bm = 64;
      bn = 128;

      wm = 2;
      wn = 4;
    }
  }

  if ((M + N) / 2 < 512 || K <= 4096) {
    bm = bn = 64;
    bk = 256;
    wm = wn = 2;
  }
  if (K <= 1024) {
    split_k_partition_size = K / 2;
  } else if (K <= 2048) {
    split_k_partition_size = 1024;
  } else if (K <= 4096) {
    split_k_partition_size = 2048;
  }

  // Determine how many partitions to split K into
  int split_k_partitions =
      (K + split_k_partition_size - 1) / split_k_partition_size;
  const int bk_iters_per_partition = split_k_partition_size / bk;
  const int split_k_partition_stride = M * N;

  array C_split({split_k_partitions, M, N}, float32, nullptr, {});
  C_split.set_data(allocator::malloc(C_split.nbytes()));
  copies.push_back(C_split);

  const bool align_M = (M % bm) == 0;
  const bool align_N = (N % bn) == 0;
  const bool align_K = (K % bk) == 0;

  // Per-tile align_K is checked at runtime; only the last tile can be unaligned
  metal::MTLFCList func_consts = {
      {&align_M, MTL::DataType::DataTypeBool, 200},
      {&align_N, MTL::DataType::DataTypeBool, 201}};

  std::string base_name;
  base_name.reserve(80);

  // clang-format off
  concatenate(
      base_name,
      "steel_gemm_splitk_nax_",
      (transpose_a ? 't' : 'n'),
      (transpose_b ? 't' : 'n'),
      '_', type_to_name(a),
      '_', type_to_name(C_split),
      "_bm", bm, "_bn", bn, "_bk", bk,
      "_wm", wm, "_wn", wn); // clang-format on

  std::string hash_name;
  hash_name.reserve(128);

  // clang-format off
  concatenate(
      hash_name,
      base_name,
      "_align_M_", (align_M ? 't' : 'n'),
      "_align_N_", (align_N ? 't' : 'n'),
      "_align_K_", (align_K ? 't' : 'n')); // clang-format on

  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_steel_gemm_splitk_nax_kernel(
      /* metal::Device& d = */ d,
      /* const std::string& kernel_name = */ base_name,
      /* const std::string& hash_name = */ hash_name,
      /* const metal::MTLFCList& func_consts = */ func_consts,
      /* const array& in = */ a,
      /* bool transpose_a = */ transpose_a,
      /* bool transpose_b = */ transpose_b,
      /* int bm = */ bm,
      /* int bn = */ bn,
      /* int bk = */ bk,
      /* int wm = */ wm,
      /* int wn = */ wn);

  compute_encoder.set_compute_pipeline_state(kernel);

  int tn = (N + bn - 1) / bn;
  int tm = (M + bm - 1) / bm;

  int swizzle_log = tm <= 3 ? 0 : 1;
  if (devc == 'd') {
    swizzle_log = (M > N) ? 0 : 1;
  }

  // Compute swizzled tile counts
  int tile = 1 << swizzle_log;
  int tm_swizzled = (tm + tile - 1) / tile;
  int tn_swizzled = tn * tile;

  GEMMSpiltKParams params{
      /* const int M = */ M,
      /* const int N = */ N,
      /* const int K = */ K,
      /* const int lda = */ lda,
      /* const int ldb = */ ldb,
      /* const int ldc = */ N,
      /* const int tiles_n = */ tn,
      /* const int tiles_m = */ tm,
      /* const int split_k_partitions = */ split_k_partitions,
      /* const int split_k_partition_stride = */ split_k_partition_stride,
      /* const int split_k_partition_size = */ split_k_partition_size,
      /* const int swizzle_log = */ swizzle_log,
      /* const int gemm_k_iterations_aligned = */ bk_iters_per_partition};

  MTL::Size group_dims = MTL::Size(32, wn, wm);
  // Use 1D grid with K-partition-major layout: [Partition0: M×N
  // tiles][Partition1: M×N tiles]... Grid size is 1D to prevent driver/HW from
  // using its own heuristic to exploit 2D locality by launching threadgroups in
  // a non-linear order
  MTL::Size grid_dims =
      MTL::Size(tn_swizzled * tm_swizzled * split_k_partitions, 1, 1);

  compute_encoder.set_input_array(a, 0);
  compute_encoder.set_input_array(b, 1);
  compute_encoder.set_output_array(C_split, 2);

  compute_encoder.set_bytes(params, 3);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  // Do accum kernel
  {
    const bool do_axpby = CHECK_AB && (alpha != 1.0f || beta != 0.0f);

    std::string kernel_name;
    kernel_name.reserve(64);
    concatenate(
        kernel_name,
        "steel_gemm_splitk_accum_",
        type_to_name(out),
        '_',
        type_to_name(C_split));

    if (do_axpby) {
      concatenate(kernel_name, "_axbpy");
    }

    auto kernel = get_steel_gemm_splitk_accum_kernel(
        /* metal::Device& d = */ d,
        /* const std::string& kernel_name = */ kernel_name,
        /* const array& in = */ C_split,
        /* const array& out = */ out,
        /* bool axbpy = */ do_axpby);
    compute_encoder.set_compute_pipeline_state(kernel);

    // Set the arguments for the kernel
    compute_encoder.set_input_array(C_split, 0);
    compute_encoder.set_output_array(out, 1);
    compute_encoder.set_bytes(split_k_partitions, 2);
    compute_encoder.set_bytes(split_k_partition_stride, 3);
    compute_encoder.set_bytes(N, 4);

    if (do_axpby) {
      int ldc = c.strides()[c.ndim() - 2];
      int fdc = c.strides()[c.ndim() - 1];

      compute_encoder.set_input_array(c, 5);
      compute_encoder.set_bytes(ldc, 6);
      compute_encoder.set_bytes(fdc, 7);
      compute_encoder.set_bytes(alpha, 8);
      compute_encoder.set_bytes(beta, 9);
    }

    // Launch enough thread groups for each output
    MTL::Size grid_dims = MTL::Size(N, M, 1);
    auto group_dims = get_block_dims(N, M, 1);
    compute_encoder.dispatch_threads(grid_dims, group_dims);
  }

  compute_encoder.add_temporaries(std::move(copies));
}

///////////////////////////////////////////////////////////////////////////////
// Split matmul routing
///////////////////////////////////////////////////////////////////////////////

template <bool CHECK_AB>
void steel_matmul_axpby(
    const Stream& s,
    metal::Device& d,
    const array& a,
    const array& b,
    const array& c,
    array& out,
    int M,
    int N,
    int K,
    int batch_size_out,
    int lda,
    int ldb,
    bool transpose_a,
    bool transpose_b,
    std::vector<array>& copies,
    Shape batch_shape /* = {} */,
    Strides A_batch_stride /* = {} */,
    Strides B_batch_stride /* = {} */,
    Strides C_batch_stride /* = {} */,
    float alpha /* = 1.0f */,
    float beta /* = 0.0f */) {
  if (batch_shape.empty()) {
    /////////////////////////////////////////////////////////////////////////////
    // Check and collapse batch dimensions
    if constexpr (CHECK_AB) {
      auto [batch_shape_, A_bstride_, B_bstride_, C_bstride_] =
          collapse_batches(a, b, c);

      batch_shape = batch_shape_;
      A_batch_stride = A_bstride_;
      B_batch_stride = B_bstride_;
      C_batch_stride = C_bstride_;
      // Collapse batches into M if needed
      if (batch_size_out > 1 && !transpose_a && batch_shape.size() == 1 &&
          a.strides()[a.ndim() - 2] == K && A_batch_stride.back() == M * K &&
          C_batch_stride.back() == M * c.strides()[c.ndim() - 2] &&
          B_batch_stride.back() == 0) {
        M *= batch_shape.back();
        batch_size_out = 1;

        A_batch_stride = {0};
        B_batch_stride = {0};
        C_batch_stride = {0};
        batch_shape = {1};
      }
    } else {
      auto [batch_shape_, A_bstride_, B_bstride_] = collapse_batches(a, b);

      batch_shape = batch_shape_;
      A_batch_stride = A_bstride_;
      B_batch_stride = B_bstride_;
      // Collapse batches into M if needed
      if (batch_size_out > 1 && !transpose_a && batch_shape.size() == 1 &&
          a.strides()[a.ndim() - 2] == K && A_batch_stride.back() == M * K &&
          B_batch_stride.back() == 0) {
        M *= batch_shape.back();
        batch_size_out = 1;

        A_batch_stride = {0};
        B_batch_stride = {0};
        batch_shape = {1};
      }
    }
  }

  /////////////////////////////////////////////////////////////////////////////
  // Split K specialization

  int _tm = (M + 16 - 1) / 16;
  int _tn = (N + 16 - 1) / 16;
  int _tk = K / 16;
  int64_t matrix_size = static_cast<int64_t>(M) * N;
  bool use_nax = metal::is_nax_available() &&
      !issubdtype(a.dtype(), complexfloating) &&
      (env::enable_tf32() || a.dtype() != float32);
  char devc = d.get_architecture().back();
  int min_tmn_threshold = (devc == 's' || devc == 'd') ? 2048 : 1024;

  // Case 1: Small M×N with large K, use SIMD split-K
  // Max and Ultra dispatch larger sizes to splitk
  if (!use_nax && batch_size_out == 1 && (_tm * _tn) <= min_tmn_threshold &&
      _tk >= 8 && K >= std::max(M, N)) {
    return steel_gemm_splitk_axpby<CHECK_AB>(
        /* const Stream& s = */ s,
        /* metal::Device& d = */ d,
        /* const array& a = */ a,
        /* const array& b = */ b,
        /* const array& c = */ c,
        /* array& out = */ out,
        /* int M = */ M,
        /* int N = */ N,
        /* int K = */ K,
        /* int batch_size_out = */ batch_size_out,
        /* int lda = */ lda,
        /* int ldb = */ ldb,
        /* bool transpose_a = */ transpose_a,
        /* bool transpose_b = */ transpose_b,
        /* std::vector<array>& copies = */ copies,
        /* float alpha = */ alpha,
        /* float beta = */ beta);
  }

  // Case 2: Few output rows or columns, small tiles with A in registers
  if (use_nax && batch_size_out == 1 && !transpose_a &&
      (N <= 64 || (M <= 64 && transpose_b)) && out.dtype() != float32 &&
      (transpose_b || int64_t(K) * ldb <= INT_MAX)) {
    int sn = M < 2048 ? 1 : 2, ks = 4 / sn;
    std::string base_name;
    base_name.reserve(64);
    // clang-format off
    concatenate(
        base_name,
        "steel_gemm_thin_nax_n", (transpose_b ? 't' : 'n'),
        '_', type_to_name(out),
        "_um2_un2_sm1_sn", sn, "_ks", ks); // clang-format on
    bool use_out_source = CHECK_AB && (alpha != 0.0f || beta != 1.0f);
    bool do_axpby = use_out_source && (alpha != 1.0f || beta != 1.0f);
    bool align_M = M % 32 == 0, align_N = N % (32 * sn) == 0;
    bool align_K = K % 64 == 0;
    std::string hash_name;
    hash_name.reserve(64);
    // clang-format off
    concatenate(
        hash_name,
        base_name,
        '_',
        (use_out_source ? '1' : '0'),
        (do_axpby ? '1' : '0'),
        (align_M ? '1' : '0'),
        (align_N ? '1' : '0'),
        (align_K ? '1' : '0')); // clang-format on
    auto kernel = get_steel_gemm_thin_nax_kernel(
        d,
        base_name,
        hash_name,
        {{&use_out_source, MTL::DataType::DataTypeBool, 100},
         {&do_axpby, MTL::DataType::DataTypeBool, 110},
         {&align_M, MTL::DataType::DataTypeBool, 200},
         {&align_N, MTL::DataType::DataTypeBool, 201},
         {&align_K, MTL::DataType::DataTypeBool, 202}},
        get_template_definition(
            base_name,
            "gemm_thin_nax",
            get_type_string(out.dtype()),
            2,
            2,
            1,
            sn,
            ks,
            transpose_b));
    auto& compute_encoder = metal::get_command_encoder(s);
    compute_encoder.set_compute_pipeline_state(kernel);
    int tm = (M + 31) / 32, tn = (N + 32 * sn - 1) / (32 * sn);
    int k_iters = ((K + 63) / 64 + ks - 1) / ks;
    steel::GEMMParams params{
        M, N, K, lda, ldb, N, tn, tm, 0, 0, 0, 0, k_iters, 0};
    compute_encoder.set_input_array(a, 0);
    compute_encoder.set_input_array(b, 1);
    compute_encoder.set_output_array(out, 3);
    compute_encoder.set_bytes(params, 4);
    if (use_out_source) {
      int ldc = c.strides()[c.ndim() - 2], fdc = c.strides()[c.ndim() - 1];
      steel::GEMMAddMMParams addmm_params{ldc, fdc, 0, alpha, beta};
      compute_encoder.set_input_array(c, 2);
      compute_encoder.set_bytes(addmm_params, 5);
    }
    compute_encoder.dispatch_threadgroups(
        MTL::Size(tm * tn, 1, 1), MTL::Size(32 * sn * ks, 1, 1));
    compute_encoder.add_temporaries(std::move(copies));
    return;
  }

  // Case 3: Large K with sufficient M, N, and NAX is available, use NAX split-K
  if (use_nax && batch_size_out == 1 &&
      (K >= 3 * std::max(M, N) ||
       (std::max(M, N) <= 1024 && K > 2 * std::max(M, N)))) {
    return steel_gemm_splitk_axpby_nax<CHECK_AB>(
        /* const Stream& s = */ s,
        /* metal::Device& d = */ d,
        /* const array& a = */ a,
        /* const array& b = */ b,
        /* const array& c = */ c,
        /* array& out = */ out,
        /* int M = */ M,
        /* int N = */ N,
        /* int K = */ K,
        /* int batch_size_out = */ batch_size_out,
        /* int lda = */ lda,
        /* int ldb = */ ldb,
        /* bool transpose_a = */ transpose_a,
        /* bool transpose_b = */ transpose_b,
        /* std::vector<array>& copies = */ copies,
        /* float alpha = */ alpha,
        /* float beta = */ beta);
  }

  /////////////////////////////////////////////////////////////////////////////
  // Regular kernel dispatch
  auto batch_strides = A_batch_stride;
  batch_strides.insert(
      batch_strides.end(), B_batch_stride.begin(), B_batch_stride.end());
  if (CHECK_AB && !C_batch_stride.empty()) {
    batch_strides.insert(
        batch_strides.end(), C_batch_stride.begin(), C_batch_stride.end());
  }

  int64_t A_batch_stride_ = A_batch_stride.empty() ? 0 : A_batch_stride.back();
  int64_t B_batch_stride_ = B_batch_stride.empty() ? 0 : B_batch_stride.back();
  int64_t C_batch_stride_ = C_batch_stride.empty() ? 0 : C_batch_stride.back();

  if (use_nax) {
    return steel_matmul_regular_axpby_nax<CHECK_AB>(
        /* const Stream& s = */ s,
        /* metal::Device& d = */ d,
        /* const array& a = */ a,
        /* const array& b = */ b,
        /* const array& c = */ c,
        /* array& out = */ out,
        /* int M = */ M,
        /* int N = */ N,
        /* int K = */ K,
        /* int batch_size_out = */ batch_size_out,
        /* int lda = */ lda,
        /* int ldb = */ ldb,
        /* int ldd = */ N,
        /* bool transpose_a = */ transpose_a,
        /* bool transpose_b = */ transpose_b,
        /* std::vector<array>& copies = */ copies,
        /* Shape batch_shape = */ std::move(batch_shape),
        /* Strides batch_strides = */ std::move(batch_strides),
        /* int64_t A_batch_stride = */ A_batch_stride_,
        /* int64_t B_batch_stride = */ B_batch_stride_,
        /* int64_t matrix_stride_out = */ int64_t(M) * N,
        /* int64_t C_batch_stride = */ C_batch_stride_,
        /* float alpha = */ alpha,
        /* float beta = */ beta);
  }

  return steel_matmul_regular_axpby<CHECK_AB>(
      /* const Stream& s = */ s,
      /* metal::Device& d = */ d,
      /* const array& a = */ a,
      /* const array& b = */ b,
      /* const array& c = */ c,
      /* array& out = */ out,
      /* int M = */ M,
      /* int N = */ N,
      /* int K = */ K,
      /* int batch_size_out = */ batch_size_out,
      /* int lda = */ lda,
      /* int ldb = */ ldb,
      /* int ldd = */ N,
      /* bool transpose_a = */ transpose_a,
      /* bool transpose_b = */ transpose_b,
      /* std::vector<array>& copies = */ copies,
      /* Shape batch_shape = */ std::move(batch_shape),
      /* Strides batch_strides = */ std::move(batch_strides),
      /* int64_t A_batch_stride = */ A_batch_stride_,
      /* int64_t B_batch_stride = */ B_batch_stride_,
      /* int64_t matrix_stride_out = */ int64_t(M) * N,
      /* int64_t C_batch_stride = */ C_batch_stride_,
      /* float alpha = */ alpha,
      /* float beta = */ beta);
}

///////////////////////////////////////////////////////////////////////////////
// GEMV dispatch
///////////////////////////////////////////////////////////////////////////////

void dot_product(
    const Stream& s,
    metal::Device& d,
    const array& a,
    const array& b,
    array& out,
    int K,
    std::vector<array>& copies) {
  constexpr int thread_group_size = 512;
  constexpr int items_per_thread = 32;
  constexpr int simd_groups = thread_group_size / 32;
  auto& compute_encoder = metal::get_command_encoder(s);
  std::string kname;
  kname.reserve(64);

  // clang-format off
  concatenate(
      kname,
      "dot_product_",
      type_to_name(a),
      "_it", items_per_thread,
      "_tg", thread_group_size,
      "_sg", simd_groups); // clang-format on

  auto kernel = d.get_kernel(kname);

  int n = K;
  int threads = (n + items_per_thread - 1) / items_per_thread;
  int blocks = (threads + thread_group_size - 1) / thread_group_size;

  array partials({blocks}, float32, nullptr, {});
  partials.set_data(allocator::malloc(partials.nbytes()));
  copies.push_back(partials);
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.set_input_array(a, 0);
  compute_encoder.set_input_array(b, 1);
  compute_encoder.set_output_array(partials, 2);
  compute_encoder.set_bytes(n, 3);
  compute_encoder.dispatch_threads(
      MTL::Size(size_t(blocks) * thread_group_size, 1, 1),
      MTL::Size(thread_group_size, 1, 1));

  array tempResult(out.shape(), float32, nullptr, {});
  tempResult.set_data(allocator::malloc(tempResult.nbytes()));
  copies.push_back(tempResult);
  all_reduce_dispatch(partials, tempResult, "sum", compute_encoder, d, s);
  copy_gpu(tempResult, out, CopyType::Scalar, s);

  compute_encoder.add_temporaries(std::move(copies));
}

template <bool CHECK_AB = true>
void gemv_axbpy(
    const Stream& s,
    metal::Device& d,
    const array& a,
    const array& b,
    const array& c,
    array& out,
    int M,
    int N,
    int K,
    int batch_size_out,
    int lda,
    int ldb,
    bool transpose_a,
    bool transpose_b,
    std::vector<array>& copies,
    Shape batch_shape = {},
    Strides A_batch_stride = {},
    Strides B_batch_stride = {},
    Strides C_batch_stride = {},
    float alpha = 1.0f,
    float beta = 0.0f) {
  // Collect problem info
  bool is_b_matrix = N != 1;

  auto& mat = is_b_matrix ? b : a;
  auto& vec = is_b_matrix ? a : b;
  bool transpose_mat = is_b_matrix ? !transpose_b : transpose_a;
  int in_vector_len = K;
  int out_vector_len = is_b_matrix ? N : M;

  int mat_ld = is_b_matrix ? ldb : lda;

  auto batch_strides_mat = is_b_matrix ? B_batch_stride : A_batch_stride;
  auto batch_strides_vec = is_b_matrix ? A_batch_stride : B_batch_stride;

  // Determine if inputs have simple batching / broadcasting
  bool contiguous_kernel = (batch_shape.size() == 1);

  int batch_ndim = batch_shape.size();

  // Determine dispatch kernel
  int tm = 4, tn = 4;
  int sm = 1, sn = 32;
  int bm = 1, bn = 1;
  int n_out_per_tgp;
  std::string kname;
  kname.reserve(64);

  if (transpose_mat) {
    // Specialized kernel for very small outputs
    tn = out_vector_len < tn ? 1 : tn;

    // A long K with few outputs launches too few simdgroups to fill the GPU,
    // so split K or use smaller threadgroups
    bool large_mat = in_vector_len >= 8192 && out_vector_len >= 2048;
    size_t n_simdgroups =
        batch_size_out * ceildiv(out_vector_len, (large_mat ? 8 : 4) * tn);
    bool few_simdgroups = tn == 4 && in_vector_len >= 256 && n_simdgroups < 128;

    if (large_mat && !few_simdgroups) {
      sm = 4;
      sn = 8;
    } else {
      sm = 8;
      sn = 4;
    }

    if (few_simdgroups && out_vector_len < 1024) {
      bm = 4;
      bn = 2;
    } else if (few_simdgroups && large_mat) {
      bn = 8;
    } else if (out_vector_len >= 2048) {
      bn = 16;
    } else if (out_vector_len >= 512) {
      bn = 4;
    } else {
      bn = 2;
    }

    n_out_per_tgp = bn * sn * tn;
    concatenate(kname, "gemv_t_", type_to_name(out));

  } else {
    bm = out_vector_len >= 4096 ? 8 : 4;
    sn = 32;

    if (K <= 64) {
      bm = 1;
      sm = 8;
      sn = 4;
    } else if (K >= 16 * out_vector_len) {
      bm = 1;
      bn = 8;
    }

    // Specialized kernel for very small outputs
    tm = out_vector_len < tm ? 1 : tm;

    n_out_per_tgp = bm * sm * tm;
    concatenate(kname, "gemv_", type_to_name(out));
  }

  const bool do_axpby = CHECK_AB && (alpha != 1.0f || beta != 0.0f);

  // clang-format off
  concatenate(
      kname,
      "_bm", bm, "_bn", bn,
      "_sm", sm, "_sn", sn,
      "_tm", tm, "_tn", tn,
      "_nc", (contiguous_kernel ? '0' : '1'),
      "_axpby", (do_axpby ? '1' : '0')); // clang-format on

  // Encode and dispatch kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_gemv_kernel(
      d,
      kname,
      out,
      transpose_mat,
      bm,
      bn,
      sm,
      sn,
      tm,
      tn,
      !contiguous_kernel,
      do_axpby);
  compute_encoder.set_compute_pipeline_state(kernel);

  int n_tgp = (out_vector_len + n_out_per_tgp - 1) / n_out_per_tgp;
  MTL::Size group_dims = MTL::Size(32, bn, bm);
  MTL::Size grid_dims = MTL::Size(n_tgp, 1, batch_size_out);

  compute_encoder.set_input_array(mat, 0);
  compute_encoder.set_input_array(vec, 1);
  compute_encoder.set_output_array(out, 3);

  compute_encoder.set_bytes(in_vector_len, 4);
  compute_encoder.set_bytes(out_vector_len, 5);
  compute_encoder.set_bytes(mat_ld, 6);

  compute_encoder.set_bytes(batch_ndim, 9);
  compute_encoder.set_vector_bytes(batch_shape, 10);
  compute_encoder.set_vector_bytes(batch_strides_vec, 11);
  compute_encoder.set_vector_bytes(batch_strides_mat, 12);

  if (do_axpby) {
    compute_encoder.set_input_array(c, 2);

    compute_encoder.set_bytes(alpha, 7);
    compute_encoder.set_bytes(beta, 8);

    compute_encoder.set_vector_bytes(C_batch_stride, 13);

    int bias_stride = c.strides()[c.ndim() - 1];
    compute_encoder.set_bytes(bias_stride, 14);
  }

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  compute_encoder.add_temporaries(std::move(copies));
}

inline void gemv(
    const Stream& s,
    metal::Device& d,
    const array& a,
    const array& b,
    array& out,
    int M,
    int N,
    int K,
    int batch_size_out,
    int lda,
    int ldb,
    bool transpose_a,
    bool transpose_b,
    std::vector<array>& copies,
    Shape batch_shape = {},
    Strides A_batch_stride = {},
    Strides B_batch_stride = {}) {
  return gemv_axbpy<false>(
      /* const Stream& s = */ s,
      /* metal::Device& d = */ d,
      /* const array& a = */ a,
      /* const array& b = */ b,
      /* const array& c = */ b,
      /* array& out = */ out,
      /* int M = */ M,
      /* int N = */ N,
      /* int K = */ K,
      /* int batch_size_out = */ batch_size_out,
      /* int lda = */ lda,
      /* int ldb = */ ldb,
      /* bool transpose_a = */ transpose_a,
      /* bool transpose_b = */ transpose_b,
      /* std::vector<array>& copies = */ copies,
      /* Shape batch_shape = */ batch_shape,
      /* Strides A_batch_stride = */ A_batch_stride,
      /* Strides B_batch_stride = */ B_batch_stride);
}

struct GemvWideConfig {
  int vecs_per_tg;
  int k_lanes;
  int grid_x;
};

std::string gemv_wide_kernel_name(
    const char* prefix,
    const array& out,
    const GemvWideConfig& config) {
  std::ostringstream kname; // TODO: move to concat
  kname << prefix << type_to_name(out) << "_nv" << config.vecs_per_tg << "_kl"
        << config.k_lanes;
  return kname.str();
}

inline std::optional<GemvWideConfig> gemv_wide_config(
    metal::Device& d,
    const array& out,
    int M,
    int N,
    int K,
    int mat_ld,
    int vec_ld,
    int64_t mat_offset,
    int64_t vec_offset,
    const Strides& mat_batch_stride,
    const Strides& vec_batch_stride) {
  // Pre-M3 generations are limited by load issue rate rather than
  // bandwidth and do not profit from the amortized stream; they keep the
  // existing kernels.
  if (d.get_architecture_gen() < 15) {
    return std::nullopt;
  }

  if ((out.dtype() != float16) && (out.dtype() != bfloat16) &&
      (out.dtype() != float32)) {
    return std::nullopt;
  }

  auto all_aligned = [](const Strides& strides, int alignment) {
    return std::all_of(
        strides.begin(), strides.end(), [alignment](int64_t stride) {
          return stride % alignment == 0;
        });
  };

  int vec4_bytes = 4 * out.itemsize();
  bool vec4_aligned = (mat_offset % vec4_bytes == 0) &&
      (vec_offset % vec4_bytes == 0) && (mat_ld % 4 == 0) &&
      (vec_ld % 4 == 0) && all_aligned(mat_batch_stride, 4) &&
      all_aligned(vec_batch_stride, 4);

  // Wide amortizes one matrix stream over several vectors; M == 1 has
  // nothing to amortize and stays with gemv.
  if ((M <= 1) || (N <= 1) || (K % 4 != 0) || !vec4_aligned) {
    return std::nullopt;
  }

  // A register tile holds at most 5 vectors for half types, and 4 for float32,
  // wider would collapse occupancy.
  int tile_cap = (out.dtype() == float32) ? 4 : 5;
  int passes = ceildiv(M, tile_cap);
  if (passes > 3) {
    return std::nullopt;
  }

  // Wide enough that the row grid alone saturates the GPU: N/4 threadgroups,
  // orders of magnitude beyond concurrent execution capacity.
  bool vocab_wide = N >= 65536;

  // Full rows double the threads per group and halve each lane's K share
  // — more in flight where the grid is thinnest: one-pass tiles have a
  // single grid column, and tiny outputs starve every column.
  bool full_simd = passes == 1 || N <= 64;
  int grid_x = vocab_wide ? 1 : passes;
  return GemvWideConfig{(M + passes - 1) / passes, full_simd ? 32 : 16, grid_x};
}

bool gemv_wide(
    const Stream& s,
    metal::Device& d,
    const array& mat,
    const array& in_vec,
    const array* bias,
    array& out,
    int M,
    int N,
    int K,
    int mat_ld,
    int vec_ld,
    int batch_size_out,
    const Shape& batch_shape,
    const Strides& mat_batch_stride,
    const Strides& vec_batch_stride,
    std::vector<array>& copies,
    const Strides* bias_batch_stride,
    float alpha,
    float beta) {
  auto plan = gemv_wide_config(
      d,
      out,
      M,
      N,
      K,
      mat_ld,
      vec_ld,
      mat.offset(),
      in_vec.offset(),
      mat_batch_stride,
      vec_batch_stride);
  if (!plan) {
    return false;
  }

  const bool has_batch = batch_shape.size() != 1;
  const bool do_axpby = bias != nullptr;
  int batch_ndim = batch_shape.size();

  MTL::Size group_dims(32, plan->k_lanes / 8, 1);
  MTL::Size grid_dims(plan->grid_x, (N + 3) / 4, batch_size_out);

  std::string base_name = gemv_wide_kernel_name("gemv_wide_", out, *plan);
  std::ostringstream hash_name; // TODO: move to concat
  hash_name << base_name << "_nc" << has_batch << "_axpby" << do_axpby;
  metal::MTLFCList func_consts = {
      {&has_batch, MTL::DataType::DataTypeBool, 0},
      {&do_axpby, MTL::DataType::DataTypeBool, 1},
  };

  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_gemv_wide_kernel(
      d,
      base_name,
      hash_name.str(),
      func_consts,
      out,
      plan->vecs_per_tg,
      plan->k_lanes);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(mat, 0);
  compute_encoder.set_input_array(in_vec, 1);
  compute_encoder.set_output_array(out, 3);
  compute_encoder.set_bytes(K, 4);
  compute_encoder.set_bytes(N, 5);
  compute_encoder.set_bytes(M, 6);
  compute_encoder.set_bytes(mat_ld, 7);
  compute_encoder.set_bytes(vec_ld, 8);
  compute_encoder.set_bytes(batch_ndim, 11);
  compute_encoder.set_vector_bytes(batch_shape, 12);
  compute_encoder.set_vector_bytes(vec_batch_stride, 13);
  compute_encoder.set_vector_bytes(mat_batch_stride, 14);

  if (do_axpby) {
    compute_encoder.set_input_array(*bias, 2);
    compute_encoder.set_bytes(alpha, 9);
    compute_encoder.set_bytes(beta, 10);
    compute_encoder.set_vector_bytes(*bias_batch_stride, 15);
    int bias_ld = bias->strides()[bias->ndim() - 2];
    int bias_fd = bias->strides()[bias->ndim() - 1];
    compute_encoder.set_bytes(bias_ld, 16);
    compute_encoder.set_bytes(bias_fd, 17);
  }

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
  compute_encoder.add_temporaries(std::move(copies));
  return true;
}

// On M5 Ultra parts with NAX, gemv (M == 1) and multi-pass gemv_wide
// (M = 6..15) use only part of the memory bandwidth for large x @ W.T
// projections, while steel_gemm_thin_nax streams the weights once for any
// M <= 64. Route these rows to steel_matmul_axpby so they take the thin NAX
// kernel. One-pass gemv_wide (M = 2..5) is on par with it over a whole MLP
// block and stays. The thin kernel runs one threadgroup per 32 output
// columns, so below N = 4096 it cannot fill the GPU and gemv is faster.
inline bool use_thin_nax_for_small_m(
    metal::Device& d,
    const array& out,
    int M,
    int N,
    int K,
    int64_t batch_size_out,
    bool a_transposed,
    bool b_transposed) {
  return metal::is_nax_available() && d.get_architecture().back() == 'd' &&
      batch_size_out == 1 && !a_transposed && b_transposed &&
      (M == 1 || (M > 5 && M < 16)) && N >= 4096 && K >= 2048 &&
      (out.dtype() == float16 || out.dtype() == bfloat16);
}

///////////////////////////////////////////////////////////////////////////////
// Matmul implementation
///////////////////////////////////////////////////////////////////////////////

void Matmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  assert(inputs.size() == 2);
  if (!issubdtype(out.dtype(), inexact)) {
    throw std::runtime_error("[matmul] dtype must be inexact.");
  }
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& compute_encoder = metal::get_command_encoder(s);

  auto& a_pre = inputs[0];
  auto& b_pre = inputs[1];
  // Return 0s if either input is empty
  if (a_pre.size() == 0 || b_pre.size() == 0) {
    array zero = array(0, a_pre.dtype());
    fill_gpu(zero, out, s);
    compute_encoder.add_temporary(std::move(zero));
    return;
  }

  out.set_data(allocator::malloc(out.nbytes()));

  /////////////////////////////////////////////////////////////////////////////
  // Init checks and prep

  int M = a_pre.shape(-2);
  int N = b_pre.shape(-1);
  int K = a_pre.shape(-1);

  // Keep a vector with copies to be cleared in the completed buffer to release
  // the arrays
  std::vector<array> copies;
  auto [a_transposed, a_cols, a] = check_transpose(copies, s, a_pre, M == 1);
  auto [b_transposed, b_cols, b] = check_transpose(copies, s, b_pre, N == 1);

  /////////////////////////////////////////////////////////////////////////////
  // Check and collapse batch dimensions

  auto [batch_shape, A_batch_stride, B_batch_stride] = collapse_batches(a, b);

  auto batch_size_out = out.size() / (size_t(M) * size_t(N));

  // Collapse batches into M if needed
  if (batch_size_out > 1 && !a_transposed && batch_shape.size() == 1 &&
      a.strides()[a.ndim() - 2] == K && A_batch_stride.back() == M * K &&
      B_batch_stride.back() == 0) {
    M *= batch_shape.back();
    batch_size_out = 1;

    A_batch_stride = {0};
    B_batch_stride = {0};
    batch_shape = {1};
  }

  /////////////////////////////////////////////////////////////////////////////
  // Gemv specialization

  if (M == 1 && N == 1 && batch_size_out == 1 && a.flags().row_contiguous &&
      b.flags().row_contiguous && a.dtype() != complex64) {
    return dot_product(
        /* const Stream& s = */ s,
        /* metal::Device& d = */ d,
        /* const array& a = */ a,
        /* const array& b = */ b,
        /* array& out = */ out,
        /* int K = */ K,
        /* std::vector<array>& copies = */ copies);
  }

  bool thin_nax = use_thin_nax_for_small_m(
      d, out, M, N, K, batch_size_out, a_transposed, b_transposed);

  // The wide gemv route streams the weight matrix once per <= 5 input
  // vectors instead of running a row-padded GEMM tile.
  if (!thin_nax && !a_transposed && b_transposed &&
      gemv_wide(
          /* const Stream& s = */ s,
          /* metal::Device& d = */ d,
          /* const array& mat = */ b,
          /* const array& in_vec = */ a,
          /* const array* bias = */ nullptr,
          /* array& out = */ out,
          /* int M = */ M,
          /* int N = */ N,
          /* int K = */ K,
          /* int mat_ld = */ b_cols,
          /* int vec_ld = */ a_cols,
          /* int batch_size_out = */ static_cast<int>(batch_size_out),
          /* const Shape& batch_shape = */ batch_shape,
          /* const Strides& mat_batch_stride = */ B_batch_stride,
          /* const Strides& vec_batch_stride = */ A_batch_stride,
          /* std::vector<array>& copies = */ copies,
          /* const Strides* bias_batch_stride = */ nullptr,
          /* float alpha = */ 1.0f,
          /* float beta = */ 0.0f)) {
    return;
  }

  // Route to gemv if needed
  if (!thin_nax && std::min(M, N) == 1) {
    return gemv(
        /* const Stream& s = */ s,
        /* metal::Device& d = */ d,
        /* const array& a = */ a,
        /* const array& b = */ b,
        /* array& out = */ out,
        /* int M = */ M,
        /* int N = */ N,
        /* int K = */ K,
        /* int batch_size_out = */ batch_size_out,
        /* int lda = */ a_cols,
        /* int ldb = */ b_cols,
        /* bool transpose_a = */ a_transposed,
        /* bool transpose_b = */ b_transposed,
        /* std::vector<array>& copies = */ copies,
        /* Shape batch_shape = */ std::move(batch_shape),
        /* Strides A_batch_stride = */ std::move(A_batch_stride),
        /* Strides B_batch_stride = */ std::move(B_batch_stride));
  }

  /////////////////////////////////////////////////////////////////////////////
  // Gemm specialization

  return steel_matmul(
      /* const Stream& s = */ s,
      /* metal::Device& d = */ d,
      /* const array& a = */ a,
      /* const array& b = */ b,
      /* array& out = */ out,
      /* int M = */ M,
      /* int N = */ N,
      /* int K = */ K,
      /* int batch_size_out = */ batch_size_out,
      /* int lda = */ a_cols,
      /* int ldb = */ b_cols,
      /* bool transpose_a = */ a_transposed,
      /* bool transpose_b = */ b_transposed,
      /* std::vector<array>& copies = */ copies,
      /* Shape batch_shape = */ std::move(batch_shape),
      /* Strides A_batch_stride = */ std::move(A_batch_stride),
      /* Strides B_batch_stride = */ std::move(B_batch_stride));
}

///////////////////////////////////////////////////////////////////////////////
// AddMM implementation
///////////////////////////////////////////////////////////////////////////////

void AddMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  assert(inputs.size() == 3);
  if (!issubdtype(out.dtype(), floating)) {
    throw std::runtime_error(
        "[matmul] Does not yet support non-floating point types.");
  }

  // Return 0s if either input is empty
  if (out.size() == 0) {
    out.set_data(allocator::malloc(out.nbytes()));
    return;
  }

  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& compute_encoder = metal::get_command_encoder(s);

  // Handle empty matrix case (K=0)
  if (inputs[0].shape(-1) == 0) {
    auto& c = inputs[2];
    if (beta_ == 1.0f) {
      copy_gpu(
          c,
          out,
          c.flags().row_contiguous ? CopyType::Vector : CopyType::General,
          s);
    } else {
      array beta_scalar = array(beta_, c.dtype());
      binary_op_gpu({c, beta_scalar}, out, "Multiply", s);
      compute_encoder.add_temporary(std::move(beta_scalar));
    }
    return;
  }

  out.set_data(allocator::malloc(out.nbytes()));

  auto& a_pre = inputs[0];
  auto& b_pre = inputs[1];
  auto& c_pre = inputs[2];

  /////////////////////////////////////////////////////////////////////////////
  // Init checks and prep

  int M = a_pre.shape(-2);
  int N = b_pre.shape(-1);
  int K = a_pre.shape(-1);

  // Keep a vector with copies to be cleared in the completed buffer to release
  // the arrays
  std::vector<array> copies;
  auto [transpose_a, a_cols, a] = check_transpose(copies, s, a_pre, M == 1);
  auto [transpose_b, b_cols, b] = check_transpose(copies, s, b_pre, N == 1);

  array c = c_pre;

  int lda = a_cols;
  int ldb = b_cols;

  /////////////////////////////////////////////////////////////////////////////
  // Check and collapse batch dimensions
  auto [batch_shape, A_batch_stride, B_batch_stride, C_batch_stride] =
      collapse_batches(a, b, c);

  int64_t matrix_stride_out = M * static_cast<int64_t>(N);
  auto batch_size_out = out.size() / (matrix_stride_out);

  // Collapse batches into M if needed
  if (batch_size_out > 1 && !transpose_a && batch_shape.size() == 1 &&
      a.strides()[a.ndim() - 2] == K && A_batch_stride.back() == M * K &&
      C_batch_stride.back() == M * c.strides()[c.ndim() - 2] &&
      B_batch_stride.back() == 0) {
    M *= batch_shape.back();
    batch_size_out = 1;

    A_batch_stride = {0};
    B_batch_stride = {0};
    C_batch_stride = {0};
    batch_shape = {1};
  }

  /////////////////////////////////////////////////////////////////////////////
  // Gemv specialization

  bool thin_nax = use_thin_nax_for_small_m(
      d, out, M, N, K, batch_size_out, transpose_a, transpose_b);

  // The wide gemv route streams the weight matrix once per <= 5 input
  // vectors instead of running a row-padded GEMM tile.
  if (!thin_nax && !transpose_a && transpose_b &&
      gemv_wide(
          /* const Stream& s = */ s,
          /* metal::Device& d = */ d,
          /* const array& mat = */ b,
          /* const array& in_vec = */ a,
          /* const array* bias = */ &c,
          /* array& out = */ out,
          /* int M = */ M,
          /* int N = */ N,
          /* int K = */ K,
          /* int mat_ld = */ ldb,
          /* int vec_ld = */ lda,
          /* int batch_size_out = */ static_cast<int>(batch_size_out),
          /* const Shape& batch_shape = */ batch_shape,
          /* const Strides& mat_batch_stride = */ B_batch_stride,
          /* const Strides& vec_batch_stride = */ A_batch_stride,
          /* std::vector<array>& copies = */ copies,
          /* const Strides* bias_batch_stride = */ &C_batch_stride,
          /* float alpha = */ alpha_,
          /* float beta = */ beta_)) {
    return;
  }

  // Route to gemv if needed
  if (!thin_nax && std::min(M, N) == 1) {
    return gemv_axbpy(
        /* const Stream& s = */ s,
        /* metal::Device& d = */ d,
        /* const array& a = */ a,
        /* const array& b = */ b,
        /* const array& c = */ c,
        /* array& out = */ out,
        /* int M = */ M,
        /* int N = */ N,
        /* int K = */ K,
        /* int batch_size_out = */ batch_size_out,
        /* int lda = */ lda,
        /* int ldb = */ ldb,
        /* bool transpose_a = */ transpose_a,
        /* bool transpose_b = */ transpose_b,
        /* std::vector<array>& copies = */ copies,
        /* Shape batch_shape = */ batch_shape,
        /* Strides A_batch_stride = */ A_batch_stride,
        /* Strides B_batch_stride = */ B_batch_stride,
        /* Strides C_batch_stride = */ C_batch_stride,
        /* float alpha = */ alpha_,
        /* float beta = */ beta_);
  }

  /////////////////////////////////////////////////////////////////////////////
  // Regular addmm dispatch

  return steel_matmul_axpby(
      /* const Stream& s = */ s,
      /* metal::Device& d = */ d,
      /* const array& a = */ a,
      /* const array& b = */ b,
      /* const array& c = */ c,
      /* array& out = */ out,
      /* int M = */ M,
      /* int N = */ N,
      /* int K = */ K,
      /* int batch_size_out = */ batch_size_out,
      /* int lda = */ lda,
      /* int ldb = */ ldb,
      /* bool transpose_a = */ transpose_a,
      /* bool transpose_b = */ transpose_b,
      /* std::vector<array>& copies = */ copies,
      /* Shape batch_shape = */ batch_shape,
      /* Strides A_batch_stride = */ A_batch_stride,
      /* Strides B_batch_stride = */ B_batch_stride,
      /* Strides B_batch_stride = */ C_batch_stride,
      /* float alpha = */ alpha_,
      /* float beta = */ beta_);
}

///////////////////////////////////////////////////////////////////////////////
// BlockMaskedMM implementation
///////////////////////////////////////////////////////////////////////////////

void BlockMaskedMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  using namespace mlx::steel;
  // assert(inputs.size() == 2);
  if (!issubdtype(out.dtype(), floating)) {
    throw std::runtime_error(
        "[matmul] Does not yet support non-floating point types.");
  }
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& compute_encoder = metal::get_command_encoder(s);

  auto& a_pre = inputs[0];
  auto& b_pre = inputs[1];
  // Return 0s if either input is empty
  if (a_pre.size() == 0 || b_pre.size() == 0) {
    array zero = array(0, a_pre.dtype());
    fill_gpu(zero, out, s);
    compute_encoder.add_temporary(std::move(zero));
    return;
  }

  out.set_data(allocator::malloc(out.nbytes()));

  /////////////////////////////////////////////////////////////////////////////
  // Init checks and prep

  int M = a_pre.shape(-2);
  int N = b_pre.shape(-1);
  int K = a_pre.shape(-1);

  // Keep a vector with copies to be cleared in the completed buffer to release
  // the arrays
  std::vector<array> copies;
  auto [transpose_a, a_cols, a] = check_transpose(copies, s, a_pre, M == 1);
  auto [transpose_b, b_cols, b] = check_transpose(copies, s, b_pre, N == 1);

  int lda = a_cols;
  int ldb = b_cols;

  /////////////////////////////////////////////////////////////////////////////
  // Check and collapse batch dimensions

  bool has_op_mask = inputs.size() > 3;
  bool has_out_mask = inputs.size() == 3 || inputs.size() == 5;

  // Prepare kernel name
  std::string out_mask_nm = has_out_mask ? type_to_name(inputs[2]) : "nomask";
  std::string op_mask_nm = has_op_mask ? type_to_name(inputs.back()) : "nomask";

  Shape batch_shape{1};
  Strides A_batch_stride{0};
  Strides B_batch_stride{0};
  Strides outmask_bstride{0};
  Strides Amask_bstride{0};
  Strides Bmask_bstride{0};
  int64_t A_batch_str = 0;
  int64_t B_batch_str = 0;

  Strides batch_strides;

  if (out.ndim() > 2) {
    Shape bshape{out.shape().begin(), out.shape().end() - 2};
    std::vector<Strides> bstrides;

    for (auto& arr : inputs) {
      bstrides.emplace_back(arr.strides().begin(), arr.strides().end() - 2);
    }

    // auto [bshape_c, bstrides_c] = collapse_contiguous_dims(bshape, bstrides);
    batch_shape = bshape;
    A_batch_str = bstrides[0].back();
    B_batch_str = bstrides[1].back();

    for (auto& bstr : bstrides) {
      batch_strides.insert(batch_strides.end(), bstr.begin(), bstr.end());
    }

    A_batch_stride = bstrides[0];
    B_batch_stride = bstrides[1];

    if (has_out_mask) {
      outmask_bstride = bstrides[2];
    }
    if (has_op_mask) {
      Amask_bstride = bstrides[has_out_mask + 2];
      Bmask_bstride = bstrides[has_out_mask + 3];
    }

  } else {
    batch_strides = Strides(inputs.size(), 0);
  }

  int64_t matrix_stride_out = static_cast<int64_t>(M) * N;
  size_t batch_size_out = out.size() / (matrix_stride_out);

  /////////////////////////////////////////////////////////////////////////////
  // Gemv specialization

  // Route to gemv if needed
  if (std::min(M, N) == 1) {
    // Collect problem info
    bool is_b_matrix = N != 1;

    auto& mat = is_b_matrix ? b : a;
    auto& vec = is_b_matrix ? a : b;
    bool transpose_mat = is_b_matrix ? !transpose_b : transpose_a;
    int in_vector_len = K;
    int out_vector_len = is_b_matrix ? N : M;

    int mat_ld = is_b_matrix ? b_cols : a_cols;

    auto batch_strides_mat = is_b_matrix ? B_batch_stride : A_batch_stride;
    auto batch_strides_vec = is_b_matrix ? A_batch_stride : B_batch_stride;

    auto mask_bstrides_mat = is_b_matrix ? Bmask_bstride : Amask_bstride;
    auto mask_bstrides_vec = is_b_matrix ? Amask_bstride : Bmask_bstride;

    auto mat_mask_idx = int(has_out_mask) + (is_b_matrix ? 3 : 2);
    auto vec_mask_idx = int(has_out_mask) + (is_b_matrix ? 2 : 3);

    // Determine if inputs have simple batching / broadcasting
    bool contiguous_kernel = (batch_shape.size() == 1);

    int batch_ndim = batch_shape.size();

    // Determine dispatch kernel
    int tm = 4, tn = 4;
    int sm = 1, sn = 32;
    int bm = 1, bn = 1;
    int n_out_per_tgp;
    std::string kname;
    kname.reserve(80);

    if (transpose_mat) {
      sm = 8;
      sn = 4;
      bm = 1;
      bn = (block_size_ == 64 && out_vector_len >= 2048) ? 4 : 2;
      tm = block_size_ == 32 ? 4 : 8;
      tn = 4;

      // Specialized kernel for very small outputs
      tn = out_vector_len < tn ? 1 : tn;

      n_out_per_tgp = bn * sn * tn;
      kname += "gemv_t";

    } else {
      if (block_size_ == 32) {
        sm = 4;
        sn = 8;
        bm = 2;
      } else {
        sm = 2;
        sn = 16;
        bm = out_vector_len >= 512 ? 4 : 2;
      }

      // Specialized kernel for very small outputs
      tm = out_vector_len < tm ? 1 : tm;

      n_out_per_tgp = bm * sm * tm;
      kname += "gemv";
    }

    // clang-format off
    concatenate(
        kname,
        "_outmask_", out_mask_nm,
        "_opmask_", op_mask_nm,
        '_', type_to_name(out),
        "_bm", bm, "_bn", bn,
        "_sm", sm, "_sn", sn,
        "_tm", tm, "_tn", tn,
        "_nc", (contiguous_kernel ? '0' : '1')); // clang-format on

    // Encode and dispatch kernel
    auto kernel = get_gemv_masked_kernel(
        d,
        kname,
        out,
        has_out_mask ? std::optional<array>{inputs[2]} : std::nullopt,
        has_op_mask ? std::optional<array>{inputs.back()} : std::nullopt,
        transpose_mat,
        bm,
        bn,
        sm,
        sn,
        tm,
        tn,
        contiguous_kernel);

    auto& compute_encoder = metal::get_command_encoder(s);
    compute_encoder.set_compute_pipeline_state(kernel);

    int n_tgp = (out_vector_len + n_out_per_tgp - 1) / n_out_per_tgp;
    MTL::Size group_dims = MTL::Size(32, bn, bm);
    MTL::Size grid_dims = MTL::Size(n_tgp, 1, batch_size_out);

    // Get mask params
    std::vector<int> mask_strides;
    Strides mask_batch_strides;
    if (has_out_mask) {
      auto& out_mask = inputs[2];

      if (transpose_mat) {
        mask_strides.push_back(out_mask.strides(out.shape(-2) == 1 ? -1 : -2));
        mask_strides.push_back(out_mask.strides(out.shape(-2) == 1 ? -2 : -1));
      } else {
        mask_strides.push_back(out_mask.strides(out.shape(-1) == 1 ? -1 : -2));
        mask_strides.push_back(out_mask.strides(out.shape(-1) == 1 ? -2 : -1));
      }

      mask_batch_strides.insert(
          mask_batch_strides.end(),
          outmask_bstride.begin(),
          outmask_bstride.end());

      compute_encoder.set_input_array(out_mask, 20);
    }

    if (has_op_mask) {
      auto& mat_mask = inputs[mat_mask_idx];

      if (transpose_mat) {
        mask_strides.push_back(mat_mask.strides(!is_b_matrix ? -2 : -1));
        mask_strides.push_back(mat_mask.strides(!is_b_matrix ? -1 : -2));
      } else {
        mask_strides.push_back(mat_mask.strides(is_b_matrix ? -2 : -1));
        mask_strides.push_back(mat_mask.strides(is_b_matrix ? -1 : -2));
      }

      mask_batch_strides.insert(
          mask_batch_strides.end(),
          mask_bstrides_mat.begin(),
          mask_bstrides_mat.end());

      compute_encoder.set_input_array(mat_mask, 21);

      auto& vec_mask = inputs[vec_mask_idx];
      if (transpose_mat) {
        mask_strides.push_back(vec_mask.strides(vec.shape(-2) == 1 ? -1 : -2));
        mask_strides.push_back(vec_mask.strides(vec.shape(-2) == 1 ? -2 : -1));
      } else {
        mask_strides.push_back(vec_mask.strides(vec.shape(-1) == 1 ? -1 : -2));
        mask_strides.push_back(vec_mask.strides(vec.shape(-1) == 1 ? -2 : -1));
      }

      mask_batch_strides.insert(
          mask_batch_strides.end(),
          mask_bstrides_vec.begin(),
          mask_bstrides_vec.end());

      compute_encoder.set_input_array(vec_mask, 22);
    }

    // Get gemv params
    compute_encoder.set_input_array(mat, 0);
    compute_encoder.set_input_array(vec, 1);
    compute_encoder.set_output_array(out, 3);

    compute_encoder.set_bytes(in_vector_len, 4);
    compute_encoder.set_bytes(out_vector_len, 5);
    compute_encoder.set_bytes(mat_ld, 6);
    compute_encoder.set_bytes(batch_ndim, 9);
    compute_encoder.set_vector_bytes(batch_shape, 10);
    compute_encoder.set_vector_bytes(batch_strides_vec, 11);
    compute_encoder.set_vector_bytes(batch_strides_mat, 12);

    compute_encoder.set_vector_bytes(mask_strides, 23);
    compute_encoder.set_vector_bytes(mask_batch_strides, 24);

    compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

    compute_encoder.add_temporaries(std::move(copies));
    return;
  }

  /////////////////////////////////////////////////////////////////////////////
  // Regular kernel dispatch

  // Determine dispatch kernel
  int bm = block_size_, bn = block_size_, bk = 16;
  int wm = 2, wn = 2;
  bool mn_aligned = M % bm == 0 && N % bn == 0;
  bool k_aligned = K % bk == 0;

  std::string kname;
  kname.reserve(128);

  // clang-format off
  concatenate(
      kname,
      "steel_gemm_block_outmask_", out_mask_nm,
      "_opmask_", op_mask_nm,
      '_', (transpose_a ? 't' : 'n'), (transpose_b ? 't' : 'n'),
      '_', type_to_name(a),
      '_', type_to_name(out),
      "_bm", bm, "_bn", bn, "_bk", bk,
      "_wm", wm, "_wn", wn,
      "_MN_", (mn_aligned ? 't' : 'n'), "aligned",
      "_K_", (k_aligned ? 't' : 'n'), "aligned"); // clang-format on

  // Encode and dispatch kernel
  auto kernel = get_steel_gemm_masked_kernel(
      d,
      kname,
      out,
      has_out_mask ? std::optional<array>{inputs[2]} : std::nullopt,
      has_op_mask ? std::optional<array>{inputs.back()} : std::nullopt,
      transpose_a,
      transpose_b,
      bm,
      bn,
      bk,
      wm,
      wn,
      mn_aligned,
      k_aligned);
  compute_encoder.set_compute_pipeline_state(kernel);

  // Use problem size to determine threadblock swizzle
  int tn = (N + bn - 1) / bn;
  int tm = (M + bm - 1) / bm;

  // TODO: Explore device-based tuning for swizzle
  int swizzle_log = 0; // tm >= 6 ? 3 : (tm <= 3 ? 0 : 2);

  // Prepare steel matmul params
  GEMMParams params{/* const int M = */ M,
                    /* const int N = */ N,
                    /* const int K = */ K,
                    /* const int lda = */ lda,
                    /* const int ldb = */ ldb,
                    /* const int ldd = */ N,
                    /* const int tiles_n = */ tn,
                    /* const int tiles_m = */ tm,
                    /* const int64_t batch_stride_a = */ A_batch_str,
                    /* const int64_t batch_stride_b = */ B_batch_str,
                    /* const int64_t batch_stride_d = */ matrix_stride_out,
                    /* const int swizzle_log = */ swizzle_log,
                    /* const int gemm_k_iterations_aligned = */ (K / bk),
                    /* const int batch_ndim = */ int(batch_shape.size())};

  // Prepare launch grid params
  int tile = 1 << swizzle_log;
  tm = (tm + tile - 1) / tile;
  tn = tn * tile;

  MTL::Size group_dims = MTL::Size(32, wn, wm);
  MTL::Size grid_dims = MTL::Size(tn, tm, batch_size_out);

  std::vector<int> mask_strides;

  if (has_out_mask) {
    auto& out_mask = inputs[2];
    mask_strides.push_back(*(out_mask.strides().end() - 1));
    mask_strides.push_back(*(out_mask.strides().end() - 2));

    compute_encoder.set_input_array(out_mask, 10);
  }

  if (has_op_mask) {
    auto& lhs_mask = inputs[2 + has_out_mask];
    mask_strides.push_back(*(lhs_mask.strides().end() - 1));
    mask_strides.push_back(*(lhs_mask.strides().end() - 2));

    compute_encoder.set_input_array(lhs_mask, 11);

    auto& rhs_mask = inputs[3 + has_out_mask];
    mask_strides.push_back(*(rhs_mask.strides().end() - 1));
    mask_strides.push_back(*(rhs_mask.strides().end() - 2));

    compute_encoder.set_input_array(rhs_mask, 12);
  }

  // Launch kernel
  compute_encoder.set_input_array(a, 0);
  compute_encoder.set_input_array(b, 1);
  compute_encoder.set_output_array(out, 3);

  compute_encoder.set_bytes(params, 4);

  compute_encoder.set_vector_bytes(batch_shape, 6);
  compute_encoder.set_vector_bytes(batch_strides, 7);

  compute_encoder.set_vector_bytes(mask_strides, 13);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  compute_encoder.add_temporaries(std::move(copies));
}

///////////////////////////////////////////////////////////////////////////////
// GatherMM implementation
///////////////////////////////////////////////////////////////////////////////

array gather_mm_offsets(
    const array& indices,
    int num_groups,
    int M,
    metal::Device& d,
    const Stream& s) {
  array offsets({num_groups}, int32, nullptr, {});
  offsets.set_data(allocator::malloc(offsets.nbytes()));
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = d.get_kernel("gather_mm_offsets");
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.set_input_array(indices, 0);
  compute_encoder.set_output_array(offsets, 1);
  compute_encoder.set_bytes(M, 2);
  size_t group_size =
      std::min<size_t>(num_groups, kernel->maxTotalThreadsPerThreadgroup());
  compute_encoder.dispatch_threads(
      MTL::Size(num_groups, 1, 1), MTL::Size(group_size, 1, 1));
  compute_encoder.add_temporary(offsets);
  return offsets;
}

void gather_mm_rhs(
    const array& a_,
    const array& b_,
    const array& indices_,
    array& out,
    metal::Device& d,
    const Stream& s) {
  array indices = ensure_row_contiguous(indices_, d, s);
  auto [transpose_b, ldb, b] = ensure_batch_contiguous(b_, d, s);

  // Broadcast a with indices. If we are here that means lhs_indices were not
  // provided so the lhs_indices are implied to be the shape of a broadcasted
  // with rhs_indices. We need only broadcast a and copy it as if applying the
  // lhs_indices.
  auto broadcast_with_indices = [&d, &s, &indices](const array& x) {
    if (x.size() / x.shape(-2) / x.shape(-1) == indices.size()) {
      return ensure_row_contiguous(x, d, s);
    }

    auto x_shape = indices.shape();
    x_shape.push_back(x.shape(-2));
    x_shape.push_back(x.shape(-1));
    array new_x(std::move(x_shape), x.dtype(), nullptr, {});
    broadcast(x, new_x);
    return ensure_row_contiguous(new_x, d, s);
  };
  array a = broadcast_with_indices(a_);

  // Extract the matmul shapes
  int K = a.shape(-1);
  int M = a.size() / K;
  int N = b.shape(-1);
  int lda = K;
  int num_groups = b.size() / (b.shape(-2) * b.shape(-1));

  // Define the dispatch blocks
  int bm = 16, bn = 64, bk = 16;
  int wm = 1, wn = 2;

  const bool align_N = (N % bn) == 0;
  const bool align_K = (K % bk) == 0;

  // Define the kernel name
  std::string base_name;
  base_name.reserve(64);

  // clang-format off
  concatenate(
      base_name,
      "steel_gather_mm_rhs_n",
      transpose_b ? 't' : 'n',
      '_', type_to_name(a), 
      '_', type_to_name(out),
      "_bm", bm, "_bn", bn, "_bk", bk,
      "_wm", wm, "_wn", wn); // clang-format on

  metal::MTLFCList func_consts = {
      {&align_N, MTL::DataType::DataTypeBool, 201},
      {&align_K, MTL::DataType::DataTypeBool, 202},
  };

  // And the kernel hash that includes the function constants
  std::string hash_name;
  hash_name.reserve(128);

  // clang-format off
  concatenate(
      hash_name,
      base_name,
      "_align_N_", align_N ? 't' : 'n',
      "_align_K_", align_K ? 't' : 'n'); // clang-format on

  array offsets = gather_mm_offsets(indices, num_groups, M, d, s);

  // Get and set the kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_steel_gemm_gather_kernel(
      d,
      base_name,
      hash_name,
      func_consts,
      out,
      false,
      transpose_b,
      bm,
      bn,
      bk,
      wm,
      wn,
      true);
  compute_encoder.set_compute_pipeline_state(kernel);

  // Prepare the matmul params
  auto batch_stride_b = b.ndim() > 2 ? b.strides()[b.ndim() - 3] : b.size();
  int tiles_m = std::min(M, (M + bm - 1) / bm + num_groups - 1);
  steel::GEMMParams params{
      /* const int M = */ M,
      /* const int N = */ N,
      /* const int K = */ K,
      /* const int lda = */ lda,
      /* const int ldb = */ static_cast<int>(ldb),
      /* const int ldd = */ N,
      /* const int tiles_n = */ (N + bn - 1) / bn,
      /* const int tiles_m = */ tiles_m,
      /* const int64_t batch_stride_a = */ 0,
      /* const int64_t batch_stride_b = */ static_cast<int64_t>(batch_stride_b),
      /* const int64_t batch_stride_d = */ 0,
      /* const int swizzle_log = */ 0,
      /* const int gemm_k_iterations_aligned = */ (K / bk),
      /* const int batch_ndim = */ 0};

  // Prepare the grid
  MTL::Size group_dims = MTL::Size(32, wn, wm);
  MTL::Size grid_dims = MTL::Size(params.tiles_n, params.tiles_m, 1);

  // Launch kernel
  compute_encoder.set_input_array(a, 0);
  compute_encoder.set_input_array(b, 1);
  compute_encoder.set_input_array(offsets, 2);
  compute_encoder.set_output_array(out, 3);
  compute_encoder.set_bytes(params, 4);
  compute_encoder.set_bytes(num_groups, 5);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_mm_rhs_nax(
    const array& a_,
    const array& b_,
    const array& indices_,
    array& out,
    metal::Device& d,
    const Stream& s) {
  array indices = ensure_row_contiguous(indices_, d, s);
  auto [transpose_b, ldb, b] = ensure_batch_contiguous(b_, d, s);

  // Broadcast a with indices. If we are here that means lhs_indices were not
  // provided so the lhs_indices are implied to be the shape of a broadcasted
  // with rhs_indices. We need only broadcast a and copy it as if applying the
  // lhs_indices.
  auto broadcast_with_indices = [&d, &s, &indices](const array& x) {
    if (x.size() / x.shape(-2) / x.shape(-1) == indices.size()) {
      return ensure_row_contiguous(x, d, s);
    }

    auto x_shape = indices.shape();
    x_shape.push_back(x.shape(-2));
    x_shape.push_back(x.shape(-1));
    array new_x(std::move(x_shape), x.dtype(), nullptr, {});
    broadcast(x, new_x);
    return ensure_row_contiguous(new_x, d, s);
  };
  array a = broadcast_with_indices(a_);

  // Extract the matmul shapes
  int K = a.shape(-1);
  int M = a.size() / K;
  int N = b.shape(-1);
  int lda = K;
  int num_groups = b.size() / (b.shape(-2) * b.shape(-1));

  // Define the dispatch blocks
  int bm, bn = 128, bk = 128, wm, wn = 4;
  if (M / num_groups > 48) {
    bm = 64;
    wm = 2;
  } else if (M / num_groups > 24) {
    bm = 32l;
    wm = 1;
  } else {
    bm = 16;
    wm = 1;
  }

  const bool align_N = (N % bn) == 0;
  const bool align_K = (K % bk) == 0;

  // Define the kernel name
  std::string base_name;
  base_name.reserve(64);

  // clang-format off
  concatenate(
      base_name,
      "steel_gather_mm_rhs_nax_n",
      transpose_b ? 't' : 'n',
      '_', type_to_name(a), 
      '_', type_to_name(out),
      "_bm", bm, "_bn", bn, "_bk", bk,
      "_wm", wm, "_wn", wn); // clang-format on

  metal::MTLFCList func_consts = {
      {&align_N, MTL::DataType::DataTypeBool, 201},
      {&align_K, MTL::DataType::DataTypeBool, 202},
  };

  // And the kernel hash that includes the function constants
  std::string hash_name;
  hash_name.reserve(128);
  // clang-format off
  concatenate(
      hash_name,
      base_name,
      "_align_N_", align_N ? 't' : 'n',
      "_align_K_", align_K ? 't' : 'n'); // clang-format on

  array offsets = gather_mm_offsets(indices, num_groups, M, d, s);

  // Get and set the kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_steel_gemm_gather_nax_kernel(
      d,
      base_name,
      hash_name,
      func_consts,
      out,
      false,
      transpose_b,
      bm,
      bn,
      bk,
      wm,
      wn,
      true);
  compute_encoder.set_compute_pipeline_state(kernel);

  // Prepare the matmul params
  auto batch_stride_b = b.ndim() > 2 ? b.strides()[b.ndim() - 3] : b.size();
  int tiles_m = std::min(M, (M + bm - 1) / bm + num_groups - 1);
  steel::GEMMParams params{
      /* const int M = */ M,
      /* const int N = */ N,
      /* const int K = */ K,
      /* const int lda = */ lda,
      /* const int ldb = */ static_cast<int>(ldb),
      /* const int ldd = */ N,
      /* const int tiles_n = */ (N + bn - 1) / bn,
      /* const int tiles_m = */ tiles_m,
      /* const int64_t batch_stride_a = */ 0,
      /* const int64_t batch_stride_b = */ static_cast<int64_t>(batch_stride_b),
      /* const int64_t batch_stride_d = */ 0,
      /* const int swizzle_log = */ 0,
      /* const int gemm_k_iterations_aligned = */ (K / bk),
      /* const int batch_ndim = */ 0};

  // Prepare the grid
  MTL::Size group_dims = MTL::Size(32, wn, wm);
  MTL::Size grid_dims = MTL::Size(params.tiles_n, params.tiles_m, 1);

  // Launch kernel
  compute_encoder.set_input_array(a, 0);
  compute_encoder.set_input_array(b, 1);
  compute_encoder.set_input_array(offsets, 2);
  compute_encoder.set_output_array(out, 3);
  compute_encoder.set_bytes(params, 4);
  compute_encoder.set_bytes(num_groups, 5);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_mv(
    const array& mat_,
    const array& vec_,
    const array& mat_indices_,
    const array& vec_indices_,
    array& out,
    int N,
    int K,
    bool is_mv,
    metal::Device& d,
    const Stream& s) {
  auto& compute_encoder = metal::get_command_encoder(s);

  // Copy if needed
  std::vector<array> copies;
  auto [transpose_mat, mat_cols, mat] =
      check_transpose(copies, s, mat_, N == 1);
  auto [transpose_vec, vec_cols, vec] = check_transpose(copies, s, vec_, true);
  compute_encoder.add_temporaries(std::move(copies));

  // If we are doing vector matrix instead of matrix vector we need to flip the
  // matrix transposition. Basically m @ v = v @ m.T assuming that v is treated
  // as a one dimensional array.
  transpose_mat = (!is_mv) ^ transpose_mat;

  // Define some shapes
  int in_vector_len = K;
  int out_vector_len = N;
  int mat_ld = mat_cols;

  int batch_size_out = out.size() / N;
  int batch_ndim = out.ndim() - 2;
  int batch_ndim_mat = mat.ndim() - 2;
  int batch_ndim_vec = vec.ndim() - 2;
  Strides index_strides = vec_indices_.strides();
  index_strides.insert(
      index_strides.end(),
      mat_indices_.strides().begin(),
      mat_indices_.strides().end());

  // Determine dispatch kernel
  int tm = 4, tn = 4;
  int sm = 1, sn = 32;
  int bm = 1, bn = 1;
  int n_out_per_tgp;
  std::string kname;
  kname.reserve(64);

  if (transpose_mat) {
    if (in_vector_len >= 8192 && out_vector_len >= 2048) {
      sm = 4;
      sn = 8;
    } else {
      sm = 8;
      sn = 4;
    }

    if (out_vector_len >= 2048) {
      bn = 16;
    } else if (out_vector_len >= 512) {
      bn = 4;
    } else {
      bn = 2;
    }

    // Specialized kernel for very small outputs
    tn = out_vector_len < tn ? 1 : tn;

    n_out_per_tgp = bn * sn * tn;
    concatenate(kname, "gemv_t_gather_", type_to_name(out));

  } else {
    bm = out_vector_len >= 4096 ? 8 : 4;
    sn = 32;

    // Specialized kernel for very small outputs
    tm = out_vector_len < tm ? 1 : tm;

    n_out_per_tgp = bm * sm * tm;
    concatenate(kname, "gemv_gather_", type_to_name(out));
  }

  // clang-format off
  concatenate(
      kname,
      "_bm", bm, "_bn", bn,
      "_sm", sm, "_sn", sn,
      "_tm", tm, "_tn", tn); // clang-format on

  // Encode and dispatch kernel
  auto kernel = get_gemv_gather_kernel(
      d, kname, out, transpose_mat, bm, bn, sm, sn, tm, tn);
  compute_encoder.set_compute_pipeline_state(kernel);

  int n_tgp = (out_vector_len + n_out_per_tgp - 1) / n_out_per_tgp;
  MTL::Size group_dims = MTL::Size(32, bn, bm);
  MTL::Size grid_dims = MTL::Size(n_tgp, 1, batch_size_out);

  compute_encoder.set_input_array(mat, 0);
  compute_encoder.set_input_array(vec, 1);
  compute_encoder.set_output_array(out, 3);

  compute_encoder.set_bytes(in_vector_len, 4);
  compute_encoder.set_bytes(out_vector_len, 5);
  compute_encoder.set_bytes(mat_ld, 6);

  compute_encoder.set_bytes(batch_ndim, 9);
  compute_encoder.set_vector_bytes(out.shape(), 10);
  compute_encoder.set_vector_bytes(index_strides, 11);

  compute_encoder.set_bytes(batch_ndim_vec, 12);
  compute_encoder.set_vector_bytes(vec.shape(), 13);
  compute_encoder.set_vector_bytes(vec.strides(), 14);

  compute_encoder.set_bytes(batch_ndim_mat, 15);
  compute_encoder.set_vector_bytes(mat.shape(), 16);
  compute_encoder.set_vector_bytes(mat.strides(), 17);

  compute_encoder.set_input_array(vec_indices_, 18);
  compute_encoder.set_input_array(mat_indices_, 19);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

// Dispatches gathers whose b is a transposed view (x @ W.T layouts) onto
// gemv_wide_gather; returns false when the layout or shape wants the existing
// routes instead. The route is decided from raw strides so no copy is encoded
// unless it will be dispatched.
bool gather_mm_wide(
    const array& a_,
    const array& b_,
    const array& vec_indices,
    const array& mat_indices,
    array& out,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s) {
  // b must already be a transposed view (second-to-last dim contiguous,
  // inner stride != 1). check_transpose can't decide this: it copies any
  // other layout to row-contiguous and reports it as non-transposed.
  if (b_.strides()[b_.ndim() - 1] == 1 || b_.strides()[b_.ndim() - 2] != 1) {
    return false;
  }
  int ldb = b_.strides()[b_.ndim() - 1];
  // a is served directly when row-contiguous, by a contiguous copy when
  // neither layout matches, and declines when transposed.
  bool a_direct = a_.strides()[a_.ndim() - 1] == 1;
  if (!a_direct && a_.strides()[a_.ndim() - 2] == 1) {
    return false;
  }
  int lda;
  int64_t vec_offset;
  Strides vec_batch_stride;
  if (a_direct) {
    lda = a_.strides()[a_.ndim() - 2];
    vec_offset = a_.offset();
    vec_batch_stride = Strides(a_.strides().begin(), a_.strides().end() - 2);
  } else {
    lda = a_.shape(-1);
    vec_offset = 0;
    vec_batch_stride = Strides(a_.ndim() - 2);
    int64_t stride = int64_t(a_.shape(-2)) * a_.shape(-1);
    for (int i = a_.ndim() - 3; i >= 0; --i) {
      vec_batch_stride[i] = stride;
      stride *= a_.shape(i);
    }
  }
  Strides mat_batch_stride(b_.strides().begin(), b_.strides().end() - 2);

  auto cfg = gemv_wide_config(
      d,
      out,
      M,
      N,
      K,
      ldb,
      lda,
      b_.offset(),
      vec_offset,
      mat_batch_stride,
      vec_batch_stride);
  if (!cfg) {
    return false;
  }

  std::vector<array> copies;
  array a = a_;
  if (!a_direct) {
    a = contiguous_copy_gpu(a_, s);
    copies.push_back(a);
  }
  const array& b = b_;

  int batch_size_out = out.size() / M / N;
  int batch_ndim = out.ndim() - 2;
  int batch_ndim_vec = a.ndim() - 2;
  int batch_ndim_mat = b.ndim() - 2;
  Strides index_strides = vec_indices.strides();
  index_strides.insert(
      index_strides.end(),
      mat_indices.strides().begin(),
      mat_indices.strides().end());
  if (index_strides.empty()) {
    // Scalar indices: the kernel still loads a stride (scaled by tid.z == 0).
    index_strides = {0, 0};
  }

  MTL::Size group_dims(32, cfg->k_lanes / 8, 1);
  MTL::Size grid_dims(cfg->grid_x, (N + 3) / 4, batch_size_out);

  const bool do_axpby = false;
  std::string base_name = gemv_wide_kernel_name("gemv_wide_gather_", out, *cfg);
  std::ostringstream hash_name; // TODO: move to concat
  hash_name << base_name << "_axpby0";
  metal::MTLFCList func_consts = {
      {&do_axpby, MTL::DataType::DataTypeBool, 1},
  };

  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_gemv_wide_gather_kernel(
      d,
      base_name,
      hash_name.str(),
      func_consts,
      out,
      cfg->vecs_per_tg,
      cfg->k_lanes);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(b, 0);
  compute_encoder.set_input_array(a, 1);
  compute_encoder.set_output_array(out, 3);
  compute_encoder.set_bytes(K, 4);
  compute_encoder.set_bytes(N, 5);
  compute_encoder.set_bytes(M, 6);
  compute_encoder.set_bytes(ldb, 7);
  compute_encoder.set_bytes(lda, 8);
  compute_encoder.set_bytes(batch_ndim, 11);
  compute_encoder.set_vector_bytes(out.shape(), 12);
  compute_encoder.set_vector_bytes(index_strides, 13);
  compute_encoder.set_bytes(batch_ndim_vec, 14);
  compute_encoder.set_vector_bytes(a.shape(), 15);
  compute_encoder.set_vector_bytes(a.strides(), 16);
  compute_encoder.set_bytes(batch_ndim_mat, 17);
  compute_encoder.set_vector_bytes(b.shape(), 18);
  compute_encoder.set_vector_bytes(b.strides(), 19);
  compute_encoder.set_input_array(vec_indices, 20);
  compute_encoder.set_input_array(mat_indices, 21);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
  compute_encoder.add_temporaries(std::move(copies));
  return true;
}

void gather_mm(
    const array& a_,
    const array& b_,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s) {
  auto& compute_encoder = metal::get_command_encoder(s);

  // Copy if needed
  std::vector<array> copies;
  auto [transpose_a, lda, a] = check_transpose(copies, s, a_, false);
  auto [transpose_b, ldb, b] = check_transpose(copies, s, b_, false);
  compute_encoder.add_temporaries(std::move(copies));

  // Determine dispatch kernel
  int bm = 64, bn = 64, bk = 16;
  int wm = 2, wn = 2;
  size_t batch_size_out = out.size() / M / N;
  int batch_ndim = out.ndim() - 2;
  int batch_ndim_a = a.ndim() - 2;
  int batch_ndim_b = b.ndim() - 2;

  char devc = d.get_architecture().back();
  GEMM_TPARAM_MACRO(devc)

  const bool has_batch = batch_ndim > 1;
  const bool align_M = (M % bm) == 0;
  const bool align_N = (N % bn) == 0;
  const bool align_K = (K % bk) == 0;

  // Define the kernel name
  std::string base_name;
  base_name.reserve(128);

  // clang-format off
  concatenate(
      base_name,
      "steel_gather_mm_",
      transpose_a ? 't' : 'n',
      transpose_b ? 't' : 'n',
      "_", type_to_name(a),
      "_", type_to_name(out),
      "_bm", bm, "_bn", bn, "_bk", bk,
      "_wm", wm, "_wn", wn); // clang-format on

  metal::MTLFCList func_consts = {
      {&has_batch, MTL::DataType::DataTypeBool, 10},
      {&align_M, MTL::DataType::DataTypeBool, 200},
      {&align_N, MTL::DataType::DataTypeBool, 201},
      {&align_K, MTL::DataType::DataTypeBool, 202},
  };

  // And the kernel hash that includes the function constants
  std::string hash_name;
  hash_name.reserve(128);

  // clang-format off
  concatenate(
      hash_name,
      base_name,
      "_has_batch_", has_batch ? 't' : 'n',
      "_align_M_", align_M ? 't' : 'n',
      "_align_N_", align_N ? 't' : 'n',
      "_align_K_", align_K ? 't' : 'n'); // clang-format on

  // Get and set the kernel
  auto kernel = get_steel_gemm_gather_kernel(
      d,
      base_name,
      hash_name,
      func_consts,
      out,
      transpose_a,
      transpose_b,
      bm,
      bn,
      bk,
      wm,
      wn,
      false);
  compute_encoder.set_compute_pipeline_state(kernel);

  // Prepare the matmul params
  steel::GEMMParams params{/* const int M = */ M,
                           /* const int N = */ N,
                           /* const int K = */ K,
                           /* const int lda = */ static_cast<int>(lda),
                           /* const int ldb = */ static_cast<int>(ldb),
                           /* const int ldd = */ N,
                           /* const int tiles_n = */ (N + bn - 1) / bn,
                           /* const int tiles_m = */ (M + bm - 1) / bm,
                           /* const int64_t batch_stride_a = */
                           (batch_ndim > 0) ? lhs_indices.strides()[0] : 0,
                           /* const int64_t batch_stride_b = */
                           (batch_ndim > 0) ? rhs_indices.strides()[0] : 0,
                           /* const int64_t batch_stride_d = */ int64_t(M) * N,
                           /* const int swizzle_log = */ 0,
                           /* const int gemm_k_iterations_aligned = */ (K / bk),
                           /* const int batch_ndim = */ batch_ndim};

  // Prepare the grid
  MTL::Size group_dims = MTL::Size(32, wn, wm);
  MTL::Size grid_dims =
      MTL::Size(params.tiles_n, params.tiles_m, batch_size_out);

  // Launch kernel
  compute_encoder.set_input_array(a, 0);
  compute_encoder.set_input_array(b, 1);
  compute_encoder.set_input_array(lhs_indices, 2);
  compute_encoder.set_input_array(rhs_indices, 3);
  compute_encoder.set_output_array(out, 4);
  compute_encoder.set_bytes(params, 5);
  compute_encoder.set_vector_bytes(lhs_indices.shape(), 6);
  compute_encoder.set_vector_bytes(lhs_indices.strides(), 7);
  compute_encoder.set_vector_bytes(rhs_indices.strides(), 8);
  compute_encoder.set_bytes(batch_ndim_a, 9);
  compute_encoder.set_vector_bytes(a.shape(), 10);
  compute_encoder.set_vector_bytes(a.strides(), 11);
  compute_encoder.set_bytes(batch_ndim_b, 12);
  compute_encoder.set_vector_bytes(b.shape(), 13);
  compute_encoder.set_vector_bytes(b.strides(), 14);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void GatherMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& compute_encoder = metal::get_command_encoder(s);

  auto& a = inputs[0];
  auto& b = inputs[1];
  auto& lhs_indices = inputs[2];
  auto& rhs_indices = inputs[3];

  if (out.size() == 0) {
    out.set_data(allocator::malloc(0));
    return;
  }

  // Return 0s if either input is empty
  if (a.size() == 0 || b.size() == 0) {
    array zero = array(0, a.dtype());
    fill_gpu(zero, out, s);
    compute_encoder.add_temporary(std::move(zero));
    return;
  }

  out.set_data(allocator::malloc(out.nbytes()));

  // Extract shapes from inputs.
  int M = a.shape(-2);
  int N = b.shape(-1);
  int K = a.shape(-1);

  // We are walking a in order and b is also in order so we can batch up the
  // matmuls and reuse reading a and b.
  if (M == 1 && right_sorted_ == true) {
    if (metal::is_nax_available() &&
        (env::enable_tf32() || a.dtype() != float32)) {
      return gather_mm_rhs_nax(a, b, rhs_indices, out, d, s);
    }
    gather_mm_rhs(a, b, rhs_indices, out, d, s);
    return;
  }

  // Route to gather gemv if any of a or b are vectors
  if (M == 1) {
    gather_mv(b, a, rhs_indices, lhs_indices, out, N, K, false, d, s);
    return;
  }
  if (N == 1) {
    gather_mv(a, b, lhs_indices, rhs_indices, out, M, K, true, d, s);
    return;
  }

  // The wide gather route streams each gathered matrix once per <= 5 rows.
  if (gather_mm_wide(a, b, lhs_indices, rhs_indices, out, M, N, K, d, s)) {
    return;
  }

  // Route to non specialized gather mm
  gather_mm(a, b, lhs_indices, rhs_indices, out, M, N, K, d, s);
}

void segmented_mm(
    const array& a_,
    const array& b_,
    const array& segments_,
    array& out,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s) {
  auto& compute_encoder = metal::get_command_encoder(s);

  auto check_segments_layout = [&](const array& x) {
    // Contiguous so return early
    if (x.flags().row_contiguous) {
      return std::make_tuple(true, x);
    }

    bool rc = true;
    for (int i = 0; i < x.ndim() - 2; i++) {
      rc &=
          (x.strides(i + 1) * x.shape(i) == x.strides(i)) || (x.shape(i) == 1);
    }
    rc &= x.strides(x.ndim() - 1) == 1;
    if (x.ndim() > 1) {
      rc &= x.strides(x.ndim() - 2) == 1;
    }

    if (rc) {
      return std::make_tuple(false, x);
    }

    array x_copy = contiguous_copy_gpu(x, s);
    compute_encoder.add_temporary(x_copy);
    return std::make_tuple(true, x_copy);
  };

  // Copy if needed
  std::vector<array> copies;
  auto [transpose_a, lda, a] = check_transpose(copies, s, a_, false);
  auto [transpose_b, ldb, b] = check_transpose(copies, s, b_, false);
  auto [segments_contiguous, segments] = check_segments_layout(segments_);
  compute_encoder.add_temporaries(std::move(copies));

  // Determine dispatch kernel
  int bm = 64, bn = 64, bk = 16;
  int wm = 2, wn = 2;
  size_t batch_size_out = out.size() / M / N;

  char devc = d.get_architecture().back();
  GEMM_TPARAM_MACRO(devc)

  bool use_nax = metal::is_nax_available() &&
      (env::enable_tf32() || out.dtype() != float32);

  const bool align_M = (M % bm) == 0;
  const bool align_N = (N % bn) == 0;

  metal::MTLFCList func_consts = {
      {&segments_contiguous, MTL::DataType::DataTypeBool, 199},
      {&align_M, MTL::DataType::DataTypeBool, 200},
      {&align_N, MTL::DataType::DataTypeBool, 201},
  };

  std::string base_name;
  base_name.reserve(128);
  base_name += "steel_segmented_mm_";

  // Use NAX kernel if available
  if (use_nax) {
    int average_k = K / batch_size_out;
    bm = 64;
    bn = 64;
    bk = (average_k >= 256) ? 256 : (average_k >= 128) ? 128 : 64;
    wm = 2;
    wn = 2;

    base_name += "nax_";
  }

  // clang-format off
  concatenate(
      base_name,
      transpose_a ? 't' : 'n',
      transpose_b ? 't' : 'n',
      "_", type_to_name(a),
      "_", type_to_name(out),
      "_bm", bm, "_bn", bn, "_bk", bk,
      "_wm", wm, "_wn", wn); // clang-format off

  std::string hash_name;
  hash_name.reserve(128);
  concatenate(
      hash_name,
      base_name,
      "_segments_contiguous_",
      segments_contiguous ? 't' : 'n',
      "_align_M_",
      align_M ? 't' : 'n',
      "_align_N_",
      align_N ? 't' : 'n');

  // Get and set the kernel
  auto kernel = (use_nax) ? get_steel_gemm_segmented_nax_kernel(
                                d,
                                base_name,
                                hash_name,
                                func_consts,
                                out,
                                transpose_a,
                                transpose_b,
                                bm,
                                bn,
                                bk,
                                wm,
                                wn)
                          : get_steel_gemm_segmented_kernel(
                                d,
                                base_name,
                                hash_name,
                                func_consts,
                                out,
                                transpose_a,
                                transpose_b,
                                bm,
                                bn,
                                bk,
                                wm,
                                wn);
  compute_encoder.set_compute_pipeline_state(kernel);

  // Prepare the matmul params
  steel::GEMMParams params{/* const int M = */ M,
                           /* const int N = */ N,
                           /* const int K = */ K,
                           /* const int lda = */ static_cast<int>(lda),
                           /* const int ldb = */ static_cast<int>(ldb),
                           /* const int ldd = */ N,
                           /* const int tiles_n = */ (N + bn - 1) / bn,
                           /* const int tiles_m = */ (M + bm - 1) / bm,
                           /* const int64_t batch_stride_a = */ 0,
                           /* const int64_t batch_stride_b = */ 0,
                           /* const int64_t batch_stride_d = */ int64_t(M) * N,
                           /* const int swizzle_log = */ 0,
                           /* const int gemm_k_iterations_aligned = */ 0,
                           /* const int batch_ndim = */ 0};

  // Prepare the grid
  MTL::Size group_dims = MTL::Size(32, wn, wm);
  MTL::Size grid_dims = (use_nax && bk == 64)
      ? MTL::Size(batch_size_out, params.tiles_n, params.tiles_m)
      : MTL::Size(params.tiles_n, params.tiles_m, batch_size_out);

  // Launch kernel
  compute_encoder.set_input_array(a, 0);
  compute_encoder.set_input_array(b, 1);
  compute_encoder.set_input_array(segments, 2);
  compute_encoder.set_output_array(out, 3);
  compute_encoder.set_bytes(params, 4);
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void SegmentedMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);

  auto& a = inputs[0];
  auto& b = inputs[1];
  auto& segments = inputs[2];

  if (out.size() == 0) {
    out.set_data(allocator::malloc(0));
    return;
  }

  // Return 0s if either input is empty
  if (a.size() == 0 || b.size() == 0) {
    array zero = array(0, a.dtype());
    fill_gpu(zero, out, s);
    metal::get_command_encoder(s).add_temporary(std::move(zero));
    return;
  }

  out.set_data(allocator::malloc(out.nbytes()));

  // Extract shapes from inputs.
  int M = a.shape(-2);
  int N = b.shape(-1);
  int K = a.shape(-1);

  segmented_mm(a, b, segments, out, M, N, K, d, s);
}

void GroupedMM::eval_gpu(const std::vector<array>&, array&) {
  throw std::runtime_error("[GroupedMM::eval_gpu] Metal grouped_mm NYI.");
}

} // namespace mlx::core
