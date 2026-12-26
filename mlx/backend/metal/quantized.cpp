// Copyright © 2023-2026 Apple Inc.

#include "mlx/backend/common/quantized.h"
#include "mlx/backend/common/broadcasting.h"
#include "mlx/backend/common/compiled.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/kernels.h"
#include "mlx/backend/metal/matmul.h"
#include "mlx/backend/metal/reduce.h"
#include "mlx/backend/metal/unary.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"
#include "mlx/utils.h"

namespace mlx::core {

namespace {

template <typename... Args>
auto get_quantized_kernel_wrapped(
    metal::Device& d,
    const std::string& name,
    const std::string& func,
    const std::string& mode,
    const std::string& type,
    int group_size,
    int bits,
    Args... args) {
  std::string template_def;
  std::string fname = ((mode == "affine") ? "affine_" : "fp_") + func;
  template_def = get_template_definition(
      name, fname, type, group_size, bits, std::forward<Args>(args)...);
  return get_quantized_kernel(d, name, template_def, mode);
}

template <typename... Args>
auto get_qmm_nax_kernel_wrapped(
    metal::Device& d,
    const std::string& name,
    const std::string& func,
    const std::string& mode,
    const std::string& type,
    int group_size,
    int bits,
    Args... args) {
  std::string template_def;
  std::string fname = ((mode == "affine") ? "affine_" : "fp_") + func;
  template_def = get_template_definition(
      name, fname, type, group_size, bits, std::forward<Args>(args)...);
  return get_qmm_nax_kernel(d, name, template_def, mode);
}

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

inline array ensure_row_contiguous_matrix(
    const array& x,
    metal::Device& d,
    const Stream& s) {
  if (x.flags().row_contiguous) {
    return x;
  }
  if (x.ndim() < 2) {
    if (x.strides()[0] == 1) {
      return x;
    }
  } else {
    auto stride_0 = x.strides()[x.ndim() - 2];
    auto stride_1 = x.strides()[x.ndim() - 1];
    if (stride_0 == x.shape(-1) && stride_1 == 1) {
      return x;
    }
  }
  array x_copy = contiguous_copy_gpu(x, s);
  metal::get_command_encoder(s).add_temporary(x_copy);
  return x_copy;
}

inline int get_qmv_batch_limit(int D, int O, metal::Device& d) {
  auto arch_size = d.get_architecture().back();
  auto arch_gen = d.get_architecture_gen();
  if (arch_gen >= 17 && arch_size != 'd') {
    if (D <= 2048 && O <= 2048) {
      return 33;
    } else if (D <= 4096 && O <= 4096) {
      return 25;
    } else {
      return 13;
    }
  } else if (arch_gen >= 15 && arch_size != 'd') {
    if (D <= 2048 && O <= 2048) {
      return 13;
    } else if (D <= 4096 && O <= 4096) {
      return 15;
    } else {
      return 13;
    }
  } else if (arch_gen >= 13) {
    switch (arch_size) {
      case 'd':
        if (D <= 2048 && O <= 2048) {
          return 32;
        } else if (D <= 4096 && O <= 4096) {
          return 18;
        } else {
          return 12;
        }
      default:
        if (D <= 2048 && O <= 2048) {
          return 14;
        } else if (D <= 4096 && O <= 4096) {
          return 10;
        } else {
          return (arch_gen == 13 && arch_size == 's') ? 7 : 6;
        }
    }
  } else {
    switch (arch_size) {
      case 'd':
        if (D <= 2048 && O <= 2048) {
          return 32;
        } else if (D <= 4096 && O <= 4096) {
          return 18;
        } else {
          return 12;
        }
      default:
        if (D <= 2048 && O <= 2048) {
          return 18;
        } else if (D <= 4096 && O <= 4096) {
          return 12;
        } else {
          return 10;
        }
    }
  }
}

// Must match the K step in qmv_fast_impl (kernels/quantized.h):
//   pack_factor<bits, 32>() * (bits == 2 ? 1 : 2) * SIMD_SIZE
inline int qmv_fast_k_alignment(int bits) {
  return get_pack_factor(bits, 32) * (bits == 2 ? 1 : 2) * 32;
}

inline int add_strides_and_shapes(
    CommandEncoder& compute_encoder,
    bool skip,
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    int offset) {
  if (skip) {
    return offset;
  }

  // TODO: Collapse batch dimensions

  int x_batch_ndims = x.ndim() - 2;
  int w_batch_ndims = w.ndim() - 2;
  compute_encoder.set_bytes(x_batch_ndims, offset++);
  compute_encoder.set_vector_bytes(x.shape(), offset++);
  compute_encoder.set_vector_bytes(x.strides(), offset++);
  compute_encoder.set_bytes(w_batch_ndims, offset++);
  compute_encoder.set_vector_bytes(w.shape(), offset++);
  compute_encoder.set_vector_bytes(w.strides(), offset++);
  compute_encoder.set_vector_bytes(scales.strides(), offset++);
  if (biases) {
    compute_encoder.set_vector_bytes(biases->strides(), offset++);
  }

  return offset;
}

inline int add_gather_strides_and_shapes(
    CommandEncoder& compute_encoder,
    const array& lhs_indices,
    const array& rhs_indices,
    int offset) {
  auto [shape, strides] = collapse_contiguous_dims(
      lhs_indices.shape(), {lhs_indices.strides(), rhs_indices.strides()});
  int ndims = shape.size();

  compute_encoder.set_bytes(ndims, offset++);
  compute_encoder.set_vector_bytes(shape, offset++);
  compute_encoder.set_vector_bytes(strides[0], offset++);
  compute_encoder.set_vector_bytes(strides[1], offset++);

  return offset;
}

auto get_quantize_kernel_dims(
    MTL::ComputePipelineState* kernel,
    const array& w,
    const array& out,
    int group_size,
    int bits,
    bool dequantize = false) {
  // Treat uint32 as uint8 in kernel
  constexpr int uint8_per_uint32 = 4;
  constexpr int simd_size = 32;
  int packs_per_int = (bits == 3 || bits == 5) ? 8 : bits == 6 ? 4 : 8 / bits;
  int per_thread =
      dequantize ? packs_per_int : std::max(group_size / simd_size, 1);
  size_t nthreads =
      dequantize ? out.size() / packs_per_int : w.size() / per_thread;

  NS::UInteger thread_group_size = kernel->maxTotalThreadsPerThreadgroup();
  if (thread_group_size > nthreads) {
    thread_group_size = nthreads;
  }
  auto group_dims = MTL::Size(thread_group_size, 1, 1);
  bool use_2d = nthreads > UINT_MAX;
  auto grid_shape = w.shape();
  if (dequantize) {
    grid_shape.back() *= uint8_per_uint32;
  } else {
    grid_shape.back() /= per_thread;
  }
  MTL::Size grid_dims = use_2d ? get_2d_grid_dims(grid_shape, w.strides())
                               : MTL::Size(nthreads, 1, 1);
  return std::make_tuple(grid_dims, group_dims);
}

void quantize_impl(
    const std::vector<array>& inputs,
    std::vector<array>& outputs,
    QuantizationMode mode,
    int group_size,
    int bits,
    bool dequantize,
    Stream s) {
  auto& w_pre = inputs[0];
  auto& out = outputs[0];
  if (w_pre.size() == 0) {
    return;
  }

  auto& d = metal::device(s.device);
  auto& compute_encoder = metal::get_command_encoder(s);

  bool has_biases = (mode == QuantizationMode::Affine);
  bool has_global_scale = !has_biases && (inputs.size() > (1 + dequantize));

  auto w = ensure_row_contiguous(w_pre, d, s);
  if (dequantize) {
    auto scales = ensure_row_contiguous(inputs[1], d, s);
    if (has_biases) {
      auto biases = ensure_row_contiguous(inputs[2], d, s);
      compute_encoder.set_input_array(biases, 2);
    } else if (has_global_scale) {
      compute_encoder.set_input_array(inputs[2], 2);
    }
    compute_encoder.set_input_array(w, 0);
    compute_encoder.set_input_array(scales, 1);
    compute_encoder.set_output_array(out, 3);
  } else {
    auto& scales = outputs[1];
    if (has_biases) {
      auto& biases = outputs[2];
      compute_encoder.set_output_array(biases, 3);
    } else if (has_global_scale) {
      compute_encoder.set_input_array(inputs[1], 3);
    }
    compute_encoder.set_input_array(w, 0);
    compute_encoder.set_output_array(out, 1);
    compute_encoder.set_output_array(scales, 2);
  }

  auto type_string = dequantize ? get_type_string(out.dtype())
                                : get_type_string(w_pre.dtype());
  auto mode_string = quantization_mode_to_string(mode);
  std::string kname;
  kname.reserve(64);
  concatenate(
      kname,
      mode_string + (dequantize ? "_dequantize" : "_quantize"),
      "_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      has_global_scale ? "_hgs_1" : "_hgs_0");
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      dequantize ? "dequantize" : "quantize",
      mode_string,
      type_string,
      group_size,
      bits,
      has_global_scale);

  auto [grid_dims, group_dims] =
      get_quantize_kernel_dims(kernel, w, out, group_size, bits, dequantize);
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.dispatch_threads(grid_dims, group_dims);
}

auto quantize_input(
    const array& w,
    const std::optional<array>& global_scale,
    QuantizationMode mode,
    int group_size,
    int bits,
    metal::Device& d,
    Stream s) {
  auto wq_shape = w.shape();
  wq_shape.back() = w.shape(-1) * bits / 32;
  auto scales_shape = w.shape();
  scales_shape.back() = w.shape(-1) / group_size;

  std::vector<array> inputs{w};
  if (global_scale) {
    inputs.push_back(*global_scale);
  }
  std::vector<array> outputs{
      array(wq_shape, uint32, nullptr, {}),
      array(scales_shape, uint8, nullptr, {})};
  auto& compute_encoder = metal::get_command_encoder(s);
  for (auto& out : outputs) {
    out.set_data(compute_encoder.malloc(out.nbytes()));
    compute_encoder.add_temporary(out);
  }
  quantize_impl(inputs, outputs, mode, group_size, bits, false, s);
  return std::make_tuple(outputs[0], outputs[1]);
}

void fp_quantize_dequantize(
    const array& in,
    const std::optional<array>& global_scale,
    array& out,
    const std::string& mode,
    int group_size,
    int bits,
    metal::Device& d,
    const Stream& s) {
  auto& compute_encoder = metal::get_command_encoder(s);

  auto w = ensure_row_contiguous(in, d, s);
  compute_encoder.set_input_array(w, 0);
  if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 1);
  }
  compute_encoder.set_output_array(out, 2);
  auto type_string = get_type_string(in.dtype());
  std::string kname;
  concatenate(
      kname,
      mode + "_quantize_dequantize_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0");
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      "quantize_dequantize",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value());

  auto [grid_dims, group_dims] =
      get_quantize_kernel_dims(kernel, w, out, group_size, bits);
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.dispatch_threads(grid_dims, group_dims);
}

array quantize_dequantize_input(
    const array& x_pre,
    const std::optional<array>& global_scale,
    const std::string& mode,
    int group_size,
    int bits,
    metal::Device& d,
    Stream s) {
  bool donate_x = x_pre.is_donatable();
  array x = ensure_row_contiguous(x_pre, d, s);
  // If x is a copy it should be donatable
  donate_x |= x.is_donatable();
  auto& compute_encoder = metal::get_command_encoder(s);
  auto xhat =
      donate_x ? x : scratch_alloc(x.shape(), x.dtype(), compute_encoder);
  fp_quantize_dequantize(x, global_scale, xhat, mode, group_size, bits, d, s);
  return xhat;
}

} // namespace

void qmv_quad(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  constexpr int quads_per_simd = 8;
  constexpr int results_per_quadgroup = 8;
  int bn = quads_per_simd * results_per_quadgroup;
  int simdgroup_size = 32;
  MTL::Size group_dims(simdgroup_size, 1, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());

  concatenate(
      kname,
      mode + "_qmv_quad_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      "_d_",
      K,
      B > 1 ? "_batch_1" : "_batch_0");
  auto kernel = get_quantized_kernel_wrapped(
      d, kname, "qmv_quad", mode, type_string, group_size, bits, K, B > 1);
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  add_strides_and_shapes(compute_encoder, B <= 1, x, w, scales, biases, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void qmv(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  int bn = 8;
  int bk = 32;

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  bool fast = (K % qmv_fast_k_alignment(bits) == 0);
  bool partial_rows = fast && (N % bn != 0);
  // A narrower output tile reduces register pressure for large
  // floating-point quantized matrix-vector products on M5 Max GPUs.
  bool use_narrow_qmv = fast && N >= 4096 && d.get_architecture_gen() == 17 &&
      d.get_architecture().back() == 's' && mode == "nvfp4";
  int results_per_simdgroup = use_narrow_qmv ? 2 : 4;
  bn = 2 * results_per_simdgroup;
  MTL::Size group_dims(bk, 2, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  concatenate(
      kname,
      mode + (fast ? "_qmv_fast_" : "_qmv_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      B > 1 ? "_batch_1" : "_batch_0",
      partial_rows ? "_pr_1" : "_pr_0",
      "_r_",
      results_per_simdgroup);
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      (fast ? "qmv_fast" : "qmv"),
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value(),
      B > 1,
      partial_rows,
      results_per_simdgroup);

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  add_strides_and_shapes(compute_encoder, B <= 1, x, w, scales, biases, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

// affine qmv_wide only beats qmv on gen-15+; fp benefits on every gen.
inline bool use_qmv_wide(const std::string& mode, metal::Device& d) {
  return mode != "affine" || d.get_architecture_gen() >= 15;
}

// Dispatches qmv_wide (fp modes -> fp_qmv_wide, affine -> affine_qmv_wide):
// vecs_per_tg input vectors streamed and reused per weight group.
void qmv_wide(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  // vecs_per_tg is the per-threadgroup input-vector tile. Each tile re-reads
  // the weights, and the affine kernel keeps every streamed vector in
  // registers, so use one tile up to the widest tile that still fits.
  int tile_cap = mode == "affine" ? 8 : 5;
  int n_tiles = (M + tile_cap - 1) / tile_cap;
  // The narrowest tile takes 2 vectors. The kernel skips the ones past M.
  int vecs_per_tg = std::max(2, (M + n_tiles - 1) / n_tiles);

  // k_lanes: lanes reducing K per output row (32/k_lanes rows per simdgroup).
  // The affine subchunk decode has enough ALU per weight load to favor more
  // rows per simdgroup (kl8); the fp modes' vectorized dot is balanced at 16.
  int k_lanes = mode == "affine" ? 8 : 16;
  constexpr int num_simdgroups = 2;
  int B = out.size() / M / N;
  bool batched = B > 1;
  // Output rows per threadgroup: (32 / k_lanes) per simdgroup x num_simdgroups.
  int rows_per_tg = (32 / k_lanes) * num_simdgroups;

  MTL::Size group_dims(32, num_simdgroups, 1);
  MTL::Size grid_dims(
      (M + vecs_per_tg - 1) / vecs_per_tg,
      (N + rows_per_tg - 1) / rows_per_tg,
      B);

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + "_qmv_wide_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      "_nv_",
      vecs_per_tg,
      "_kl_",
      k_lanes,
      batched ? "_batch_1" : "_batch_0");
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      "qmv_wide",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value(),
      vecs_per_tg,
      k_lanes,
      batched);

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  add_strides_and_shapes(compute_encoder, !batched, x, w, scales, biases, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

// Whether qmv_mma can run the product, even if another kernel is faster.
inline bool supports_qmv_mma(
    const array& x,
    const array& w,
    const array& scales,
    QuantizationMode mode,
    int bits,
    int M,
    int N,
    int K) {
  bool nax = metal::is_nax_available();
  if ((M > 16) || (N % (nax ? 32 : 16) != 0) || (K % 128 != 0)) {
    return false;
  }
  // Require aligned vector load.
  if ((x.offset() % (8 * x.itemsize())) || (w.offset() % 16) ||
      (scales.offset() % 2)) {
    return false;
  }
  if (mode == QuantizationMode::Affine) {
    // qmv_nax reads 3 to 8 bits and qmv_mma reads 2 to 8 bits (not 7).
    return (bits >= (nax ? 3 : 2)) && (bits != 7) &&
        (!nax || x.dtype() == float16 || x.dtype() == bfloat16);
  }
  // There is no qmv_nax for fp8.
  return !nax ||
      (mode != QuantizationMode::Fp8 &&
       (env::enable_tf32() || x.dtype() != float32));
}

inline bool use_qmv_mma(
    const array& x,
    const array& w,
    const array& scales,
    QuantizationMode mode,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d) {
  if (!supports_qmv_mma(x, w, scales, mode, bits, M, N, K)) {
    return false;
  }
  bool nax = metal::is_nax_available();
  bool affine = mode == QuantizationMode::Affine;
  // affine_qmv_mma beats qmv from 3 rows on gen 13 and 14 GPUs (4 on their
  // Ultras) and qmv_wide from 4 rows on gen 15 and above. 4-bit
  // affine_qmv_nax from 4 rows; the other paths from 6.
  bool ultra = d.get_architecture().back() == 'd';
  int min_rows = 6;
  if (affine && !nax) {
    min_rows = (ultra || d.get_architecture_gen() >= 15) ? 4 : 3;
  } else if (affine && bits == 4) {
    min_rows = 4;
  }
  if (M < min_rows) {
    return false;
  }
  // Route for large K/N.
  if (affine) {
    if (nax) {
      return (N >= 512) && (K >= 1024);
    } else { // non-nax
      // On M3 Ultra and newer, as for fp, only for large layers.
      if (ultra && d.get_architecture_gen() >= 15) {
        return (N >= 4096) && (K >= 4096);
      }
      // Affine pays off from a smaller N * K than fp, and from 2^20 on gen 15+
      // (M4).
      int nk_log2 = d.get_architecture_gen() >= 15 ? 20 : 21;
      return (N >= 512) && (K >= 512) &&
          (int64_t(N) * K >= (int64_t(1) << nk_log2));
    }
  } else { // fp quantization
    if (nax) {
      // Below 2048, nvfp4 with few rows is faster on qmv_wide, which runs for
      // M < 8 or M * N < 16384.
      bool nvfp4_wide = (mode == QuantizationMode::Nvfp4) &&
          (M < 8 || (M < 12 && M * N < 16384));
      int min_size = nvfp4_wide ? 2048 : 1024;
      return (N >= min_size) && (K >= min_size);
    } else { // non-nax
      if (d.get_architecture().back() == 'd') {
        return (N >= 4096) && (K >= 4096);
      }
      return (N >= 512) && (K >= 512) && (int64_t(N) * K >= (int64_t(1) << 22));
    }
  }
}

void qmv_mma(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  bool nax = metal::is_nax_available();
  bool affine = (mode == "affine");
  int wk = 4;
  int bn = 16;
  int tm = (M > 8) ? 2 : 1;
  if (nax) {
    wk = 8;
    bn = 32;
  } else { // non-nax
    // Affine stays at wk 4 on gen-15+ too (wk 8 was no faster on M4).
    if (!affine && (d.get_architecture_gen() >= 15)) {
      wk = 8;
    }
    // Below gen 15, affine with one row tile is faster at 32 columns (M2 Pro).
    if (affine && (d.get_architecture_gen() < 15) && (tm == 1) &&
        (N % 32 == 0)) {
      bn = 32;
    }
  }

  std::string type_string = get_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  concatenate(
      kname,
      mode,
      nax ? "_qmv_nax_" : "_qmv_mma_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      "_wk_",
      wk,
      "_bn_",
      bn);
  MTL::ComputePipelineState* kernel;
  if (nax) {
    kernel = get_qmm_nax_kernel_wrapped(
        d,
        kname,
        "qmv_nax",
        mode,
        type_string,
        group_size,
        bits,
        global_scale.has_value(),
        wk,
        bn);
  } else {
    concatenate(kname, "_tm_", tm);
    kernel = get_quantized_kernel_wrapped(
        d,
        kname,
        "qmv_mma",
        mode,
        type_string,
        group_size,
        bits,
        global_scale.has_value(),
        wk,
        bn,
        tm);
  }

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  compute_encoder.dispatch_threadgroups(
      MTL::Size(N / bn, 1, 1), MTL::Size(32, wk, 1));
}

void qvm_splitk(
    array x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  auto& compute_encoder = metal::get_command_encoder(s);

  int split_k = K > 8192 ? 32 : 8;
  int split_D = (K + split_k - 1) / split_k;
  int B = out.size() / M / N;

  // When weights are 2D, collapse leading batch dimensions of x and out into M
  // so the kernel and reduction operate on standard 2D matrices.
  if (B == 1 && x.ndim() != 2) {
    x = reshape_in_eval(x, {M, K}, s);
  }
  if (B == 1 && out.ndim() != 2) {
    out = reshape_in_eval(out, {M, N}, s);
  }

  B *= split_k;

  constexpr int num_simdgroups = 2;
  constexpr int bk = 32;
  int bn = std::min(group_size, 32) * num_simdgroups;
  MTL::Size group_dims = MTL::Size(bk, num_simdgroups, 1);
  MTL::Size grid_dims = MTL::Size(M, (N + bn - 1) / bn, B);

  auto x_shape = x.shape();
  auto x_strides = x.strides();
  if (x_shape.size() == 1) {
    x_shape.insert(x_shape.begin(), 1);
    x_strides.insert(x_strides.begin(), 0);
  }

  int x_ndim = x_shape.size();
  int x_batch_ndims = x_ndim - 2;
  int w_batch_ndims = w.ndim() - 2;
  auto w_shape = w.shape();
  auto w_strides = w.strides();
  auto s_strides = scales.strides();

  // Add split_k dim with reshapes
  x_shape.insert(x_shape.end() - 2, split_k);
  x_shape.back() /= split_k;
  x_strides.insert(x_strides.end() - 2, split_D);
  x_strides[x_ndim - 1] = split_D;
  x_batch_ndims += 1;

  w_shape.insert(w_shape.end() - 2, split_k);
  w_shape[w.ndim() - 1] /= split_k;
  w_strides.insert(w_strides.end() - 2, split_D * w.shape(-1));
  w_batch_ndims += 1;
  s_strides.insert(s_strides.end() - 2, split_D * scales.shape(-1));

  int final_block_size = K - (split_k - 1) * split_D;

  auto temp_shape = out.shape();
  if (temp_shape.size() == 1) {
    temp_shape.insert(temp_shape.begin(), 1);
  }
  temp_shape.insert(temp_shape.end() - 2, split_k);
  array intermediate = scratch_alloc(temp_shape, x.dtype(), compute_encoder);

  std::string type_string = get_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  concatenate(
      kname,
      mode + "_qvm_splitk_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      "_spk_",
      split_k);

  // Encode and dispatch kernel
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      "qvm_splitk",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value(),
      split_k);

  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(intermediate, c++);
  compute_encoder.set_bytes(split_D, c++);
  compute_encoder.set_bytes(N, c++);

  compute_encoder.set_bytes(x_batch_ndims, c++);
  compute_encoder.set_vector_bytes(x_shape, c++);
  compute_encoder.set_vector_bytes(x_strides, c++);
  compute_encoder.set_bytes(w_batch_ndims, c++);
  compute_encoder.set_vector_bytes(w_shape, c++);
  compute_encoder.set_vector_bytes(w_strides, c++);
  compute_encoder.set_vector_bytes(s_strides, c++);
  if (biases) {
    auto b_strides = biases->strides();
    b_strides.insert(b_strides.end() - 2, split_D * biases->shape(-1));
    compute_encoder.set_vector_bytes(b_strides, c++);
  }
  compute_encoder.set_bytes(final_block_size, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  int axis = intermediate.ndim() - 3;
  ReductionPlan plan(
      ReductionOpType::ContiguousStridedReduce,
      {intermediate.shape(axis)},
      {intermediate.strides(axis)});
  strided_reduce_general_dispatch(
      intermediate, out, "sum", plan, {axis}, compute_encoder, d, s);
}

void qvm(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  constexpr int num_simdgroups = 2;
  constexpr int bk = 32;
  int bn = std::min(group_size, 32) * num_simdgroups;
  MTL::Size group_dims(bk, num_simdgroups, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + "_qvm_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      B > 1 ? "_batch_1" : "_batch_0");
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      "qvm",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value(),
      B > 1);
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  add_strides_and_shapes(compute_encoder, B <= 1, x, w, scales, biases, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

bool use_qmm_t_nax_staged(const array& x, bool transpose, bool aligned_n) {
  return transpose && aligned_n &&
      (x.dtype() == float16 || x.dtype() == bfloat16) && (x.offset() % 8 == 0);
}

void qmm_nax(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  int wm = 2;
  int wn = 2;
  MTL::Size group_dims(32, wn, wm);
  // Use smaller bm when one block covers all of M. Only qmm_t_nax has a 32-row
  // instantiation.
  int bm = (transpose && M <= 32) ? 32 : 64;
  int bn = 64;
  int bk = 64;

  bool aligned_n = transpose && (N % bn == 0);
  if (use_qmm_t_nax_staged(x, transpose, aligned_n)) {
    wm = 4;
    wn = 1;
    bm = 64;
    // A flat threadgroup runs the 16-row schedule faster than (32, 1, wm).
    group_dims = MTL::Size(32 * wm, 1, 1);
  }

  std::string kname;
  kname.reserve(64);
  bool batched = B > 1;
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + (transpose ? "_qmm_t_nax_" : "_qmm_n_nax_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      aligned_n ? "_alN_1" : "_alN_0",
      batched ? "_batch_1" : "_batch_0",
      "_bm_",
      bm,
      "_bn_",
      bn,
      "_wm_",
      wm,
      "_wn_",
      wn);
  std::string template_def;
  MTL::ComputePipelineState* kernel = get_qmm_nax_kernel_wrapped(
      d,
      kname,
      transpose ? "qmm_t_nax" : "qmm_n_nax",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value(),
      aligned_n,
      batched,
      bm,
      bk,
      bn,
      wm,
      wn);
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  } else {
    if (global_scale) {
      compute_encoder.set_input_array(*global_scale, c);
    }
    c++;
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  add_strides_and_shapes(compute_encoder, B <= 1, x, w, scales, biases, c);

  compute_encoder.dispatch_threadgroups(
      MTL::Size(ceildiv(N, bn), ceildiv(M, bm), B), group_dims);
}

// qmm_int_nax needs about 1.5 output tiles per GPU core (the K split fills the
// rest), and groups of 64 or more values. Otherwise the fp routes are as fast
// or faster. Restrict to bfloat16 because affine_quantize_rows stores group
// means in T hi/lo parts; float16 has only 5 exponent bits (dividing small
// normal inputs by group_size loses precision in subnormals/zero), while
// bfloat16 covers ~1e-38..3.4e38.
bool use_qmm_int_nax(
    const array& x,
    int M,
    int N,
    int K,
    int group_size,
    int bits) {
  if (!config::get("MLX_ENABLE_INT8_QMM", 0) || !metal::is_nax_available() ||
      (bits != 4 && bits != 6 && bits != 8) || (group_size < 64) ||
      (x.dtype() != bfloat16) || (K % 64 != 0) || (N % 64 != 0) ||
      (x.offset() % 16 != 0)) {
    return false;
  }
  int cores = metal::gpu_core_count();
  int tiles = (N / 64) * ceildiv(M, 64);
  return (M >= 32) && (2 * tiles >= 3 * (cores > 0 ? cores : 16));
}

// Quantizes the groups of x to signed 8 bits for qmm_int_nax. Returns the
// values and, for each group, the scale and the mean of the dequantized values.
// The rows are padded to a multiple of row_align.
std::pair<array, array> quantize_rows_int8(
    const array& x,
    int group_size,
    int bits,
    int M,
    int K,
    int row_align,
    metal::Device& d,
    const Stream& s) {
  auto& compute_encoder = metal::get_command_encoder(s);
  int rows = ceildiv(M, row_align) * row_align;
  array x_q({rows, K}, int8, nullptr, {});
  x_q.set_data(compute_encoder.malloc(x_q.nbytes()));
  array x_s({rows, 2, K / group_size}, float32, nullptr, {});
  x_s.set_data(compute_encoder.malloc(x_s.nbytes()));
  compute_encoder.add_temporaries({x_q, x_s});

  std::string type_string = get_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  concatenate(
      kname,
      "affine_quantize_rows_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits);
  auto kernel = get_qmm_nax_kernel_wrapped(
      d, kname, "quantize_rows", "affine", type_string, group_size, bits);
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.set_input_array(x, 0);
  compute_encoder.set_output_array(x_q, 1);
  compute_encoder.set_output_array(x_s, 2);
  compute_encoder.set_bytes(K, 3);
  // Padded rows are read but their outputs are not stored, so they stay unset
  int tx = (K / 8 + 31) / 32 * 32;
  compute_encoder.dispatch_threads(
      MTL::Size(tx, M, 1), MTL::Size(std::min(tx, 256), 1, 1));
  return {x_q, x_s};
}

// K partitions for qmm_int_nax. Its threadgroups finish faster than the fp
// ones, so it splits only up to about 4 threadgroups per GPU core.
int qmm_int_nax_k_partitions(int M, int N, int K, int group_size) {
  int tiles = (N / 64) * ceildiv(M, 64);
  int k_align = std::max(64, group_size);
  int cores = metal::gpu_core_count();
  int max_tgs = cores > 0 ? 4 * cores : 64;
  int split_k = 1;
  while ((split_k < 8) && (tiles * split_k * 2 <= max_tgs) &&
         (K % (split_k * 2 * k_align) == 0) && (K / (split_k * 2) >= 256)) {
    split_k *= 2;
  }
  return split_k;
}

// x times transposed affine weights with 8-bit integer MMAs. x is quantized
// to signed 8 bits first.
void qmm_int_nax(
    const array& x,
    const array& w,
    const array& scales,
    const array& biases,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s) {
  constexpr int bm = 64;
  int split_k = qmm_int_nax_k_partitions(M, N, K, group_size);
  auto [x_q, x_s] = quantize_rows_int8(x, group_size, bits, M, K, bm, d, s);

  auto& compute_encoder = metal::get_command_encoder(s);
  std::string type_string = get_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  concatenate(
      kname,
      split_k > 1 ? "affine_qmm_t_int_nax_splitk_" : "affine_qmm_t_int_nax_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits);
  auto kernel = get_qmm_nax_kernel_wrapped(
      d,
      kname,
      split_k > 1 ? "qmm_t_int_nax_splitk" : "qmm_t_int_nax",
      "affine",
      type_string,
      group_size,
      bits);
  compute_encoder.set_compute_pipeline_state(kernel);
  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  compute_encoder.set_input_array(biases, 2);
  compute_encoder.set_input_array(x_q, 3);
  compute_encoder.set_input_array(x_s, 4);
  compute_encoder.set_bytes(K, 6);
  compute_encoder.set_bytes(N, 7);
  compute_encoder.set_bytes(M, 8);
  MTL::Size group_dims(128, 1, 1);
  if (split_k == 1) {
    compute_encoder.set_output_array(out, 5);
    compute_encoder.dispatch_threadgroups(
        MTL::Size(N / 64, ceildiv(M, bm), 1), group_dims);
    return;
  }

  int k_partition_size = K / split_k;
  int split_k_partition_stride = M * N;
  array intermediate = scratch_alloc({split_k, M, N}, float32, compute_encoder);
  compute_encoder.set_output_array(intermediate, 5);
  compute_encoder.set_bytes(k_partition_size, 9);
  compute_encoder.set_bytes(split_k_partition_stride, 10);
  compute_encoder.dispatch_threadgroups(
      MTL::Size(N / 64, ceildiv(M, bm), split_k), group_dims);

  std::string accum_kname;
  accum_kname.reserve(64);
  concatenate(
      accum_kname,
      "steel_gemm_splitk_accum_",
      type_to_name(out),
      '_',
      type_to_name(intermediate));
  auto accum_kernel = get_steel_gemm_splitk_accum_kernel(
      d, accum_kname, intermediate, out, false);
  compute_encoder.set_compute_pipeline_state(accum_kernel);
  compute_encoder.set_input_array(intermediate, 0);
  compute_encoder.set_output_array(out, 1);
  compute_encoder.set_bytes(split_k, 2);
  compute_encoder.set_bytes(split_k_partition_stride, 3);
  compute_encoder.set_bytes(N, 4);
  compute_encoder.dispatch_threads(MTL::Size(N, M, 1), get_block_dims(N, M, 1));
}

void gather_qmm_nax(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  int wm = 2;
  int wn = 2;
  int bm = 64;
  int bn = 64;
  // The gather qmm NAX kernels are instantiated with BK = 64 only; any
  // other value here makes the kernel name lookup fail.
  int bk = 64;
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, B);

  std::string kname;
  kname.reserve(64);
  bool aligned_n = transpose && (N % bn == 0);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + (transpose ? "_gather_qmm_t_nax_" : "_gather_qmm_n_nax_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      aligned_n ? "_alN_1" : "_alN_0",
      "_batch_0",
      "_bm_",
      bm,
      "_bn_",
      bn,
      "_wm_",
      wm,
      "_wn_",
      wn);
  MTL::ComputePipelineState* kernel = get_qmm_nax_kernel_wrapped(
      d,
      kname,
      transpose ? "gather_qmm_t_nax" : "gather_qmm_n_nax",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value(),
      aligned_n,
      false, // batch
      bm,
      bk,
      bn,
      wm,
      wn);

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_input_array(lhs_indices, c++);
  compute_encoder.set_input_array(rhs_indices, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  c = add_strides_and_shapes(compute_encoder, false, x, w, scales, biases, c);
  add_gather_strides_and_shapes(compute_encoder, lhs_indices, rhs_indices, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

// Must match use_fp4_half_loader in fp_quantized.h.
inline bool
use_fp4_half_loader(const array& x, const std::string& mode, int bits) {
  return (mode != "affine") && (bits == 4) &&
      (x.dtype() == float16 || (x.dtype() == bfloat16 && mode == "nvfp4"));
}

void qmm(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  assert(
      (!global_scale || !biases) &&
      "qmm cannot have both biases and global scale");

  bool has_nax_kernel = metal::is_nax_available() &&
      (transpose || mode == "affine") && mode != "fp8";
  bool nax_aligned = (K % 64 == 0) && (transpose || N % 64 == 0);
  if (has_nax_kernel && nax_aligned &&
      (env::enable_tf32() || x.dtype() != float32)) {
    return qmm_nax(
        /* const array& x = */ x,
        /* const array& w = */ w,
        /* const array& scales = */ scales,
        /* const std::optional<array>& biases = */ biases,
        /* const std::optional<array>& global_scale = */ global_scale,
        /* array& out = */ out,
        /* bool transpose = */ transpose,
        /* int group_size = */ group_size,
        /* int bits = */ bits,
        /* int M = */ M,
        /* int N = */ N,
        /* int K = */ K,
        /* metal::Device& d = */ d,
        /* const Stream& s = */ s,
        /* const std::string& mode = */ mode);
  }

  int B = out.size() / M / N;

  int wm = 2;
  int wn = 2;
  int bm = 32;
  int bk = 32;
  int bn = 32;

  // Tune for larger tile with Fp4HalfLoader.
  if (use_fp4_half_loader(x, mode, bits) && transpose) {
    bool ultra = d.get_architecture().back() == 'd';
    bool pad_free = (ceildiv(M, 32) % 2) == 0;
    bool pad_ok = M > ((d.get_architecture_gen() < 15 && !ultra) ? 256 : 2048);
    int tgs_64 = ceildiv(N, 64) * ceildiv(M, 64) * B;
    int min_tgs_64 = ultra ? 1024 : 160;
    if ((pad_free || pad_ok) && (tgs_64 >= min_tgs_64)) {
      bm = 64;
      bn = 64;
    }
  }

  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims(ceildiv(N, bn), ceildiv(M, bm), B);

  std::string kname;
  kname.reserve(64);
  bool aligned_n = transpose && (N % bn == 0);
  bool batched = B > 1;
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + (transpose ? "_qmm_t_" : "_qmm_n_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      aligned_n ? "_alN_1" : "_alN_0",
      batched ? "_batch_1" : "_batch_0",
      "_bm_",
      bm,
      "_bn_",
      bm);
  std::string template_def;
  MTL::ComputePipelineState* kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      transpose ? "qmm_t" : "qmm_n",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value(),
      aligned_n,
      batched,
      bm,
      bk,
      bn);
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c++);
  } else {
    if (global_scale) {
      compute_encoder.set_input_array(*global_scale, c);
    }
    c++;
  }
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  add_strides_and_shapes(compute_encoder, B <= 1, x, w, scales, biases, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

bool use_qmm_nax_splitk(
    const array& x,
    int M,
    int N,
    int K,
    const std::string& mode,
    int group_size) {
  if (mode == "fp8") {
    return false;
  }
  // Use split-k for transposed weights with aligned N and K.
  if (!metal::is_nax_available() ||
      (x.dtype() == float32 && !env::enable_tf32() || (N % 64 != 0) ||
       (K % 64 != 0) || (K % group_size != 0))) {
    return false;
  }
  // A two-way K split must fit within 256 threadgroups.
  int bm = (M <= 32) ? 32 : 64;
  int tiles = (N / 64) * ceildiv(M, bm);
  return (tiles * 2 <= 256) && (K % (2 * std::max(64, group_size)) == 0);
}

// K partitions for the NAX split-K launch over 64 x 64 output tiles.
int qmm_nax_k_partitions(int M, int N, int K, int group_size) {
  int tiles = (N / 64) * ceildiv(M, 64);
  int k_align = std::max(64, group_size);
  int max_tgs = 256; // fallback
  if (int cores = metal::gpu_core_count(); cores > 0) {
    // About 6 threadgroups per GPU core, more for long K, at most 256.
    max_tgs = std::min(256, 6 * cores * std::max(K, 2048) / 2048);
  }
  int split_k = 1;
  // Double up to 4 while the grid stays within max_tgs threadgroups and every
  // partition keeps at least 256 columns.
  while ((split_k < 4) && (tiles * split_k * 2 <= max_tgs) &&
         (K % (split_k * 2 * k_align) == 0) && (K / (split_k * 2) >= 256)) {
    split_k *= 2;
  }
  return split_k;
}

// The fewest partitions that split K for qmm_splitk, or 1 if K has no split.
inline int min_k_partitions(int K, int group_size) {
  int k_align = std::max(32, group_size);
  for (int split_k = 2; split_k * k_align <= K; split_k++) {
    if (K % (split_k * k_align) == 0) {
      return split_k;
    }
  }
  return 1;
}

// With min_split_k > 1 the product is always split.
void qmm_splitk_nax(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode,
    int min_split_k = 1) {
  // The staged kernel needs an 8-byte aligned activation offset.
  auto& compute_encoder = metal::get_command_encoder(s);
  if ((x.dtype() != float32) && (x.offset() % 8 != 0)) {
    array x_copy = contiguous_copy_gpu(x, s);
    compute_encoder.add_temporary(x_copy);
    return qmm_splitk_nax(
        x_copy,
        w,
        scales,
        biases,
        global_scale,
        out,
        group_size,
        bits,
        M,
        N,
        K,
        d,
        s,
        mode,
        min_split_k);
  }

  int bm = (M <= 32) ? 32 : 64;
  int bn = 64;
  int bk = 64;
  int wm = 2;
  int wn = 2;
  MTL::Size group_dims(32, wn, wm);

  if (use_qmm_t_nax_staged(x, true, true)) {
    bm = 64;
    wm = 4;
    wn = 1;
    // A flat threadgroup runs the 16-row schedule faster than (32, 1, wm).
    group_dims = MTL::Size(32 * wm, 1, 1);
  }

  int split_k =
      std::max(min_split_k, qmm_nax_k_partitions(M, N, K, group_size));
  if (split_k == 1) {
    return qmm_nax(
        x,
        w,
        scales,
        biases,
        global_scale,
        out,
        true,
        group_size,
        bits,
        M,
        N,
        K,
        d,
        s,
        mode);
  }

  int k_partition_size = K / split_k;
  int split_k_partition_stride = M * N;

  array intermediate = scratch_alloc({split_k, M, N}, float32, compute_encoder);

  std::string type_string = get_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  concatenate(
      kname,
      mode + "_qmm_t_nax_splitk_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      "_alN_1_batch_0",
      "_bm_",
      bm,
      "_bn_",
      bn,
      "_wm_",
      wm,
      "_wn_",
      wn);
  auto kernel = get_qmm_nax_kernel_wrapped(
      d,
      kname,
      "qmm_t_nax_splitk",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value(),
      true, // aligned_n
      false, // batch
      bm,
      bk,
      bn,
      wm,
      wn);
  compute_encoder.set_compute_pipeline_state(kernel);

  int c = 0;
  compute_encoder.set_input_array(w, c++);
  compute_encoder.set_input_array(scales, c++);
  if (biases) {
    compute_encoder.set_input_array(*biases, c);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, c);
  }
  c++;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(intermediate, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  compute_encoder.set_bytes(k_partition_size, c++);
  compute_encoder.set_bytes(split_k_partition_stride, c++);
  compute_encoder.dispatch_threadgroups(
      MTL::Size(N / bn, ceildiv(M, bm), split_k), group_dims);

  // Sum the partitions and cast to the output type.
  std::string accum_kname;
  accum_kname.reserve(64);
  concatenate(
      accum_kname,
      "steel_gemm_splitk_accum_",
      type_to_name(out),
      '_',
      type_to_name(intermediate));
  auto accum_kernel = get_steel_gemm_splitk_accum_kernel(
      d, accum_kname, intermediate, out, false);
  compute_encoder.set_compute_pipeline_state(accum_kernel);
  compute_encoder.set_input_array(intermediate, 0);
  compute_encoder.set_output_array(out, 1);
  compute_encoder.set_bytes(split_k, 2);
  compute_encoder.set_bytes(split_k_partition_stride, 3);
  compute_encoder.set_bytes(N, 4);
  compute_encoder.dispatch_threads(MTL::Size(N, M, 1), get_block_dims(N, M, 1));
}

void qmm_splitk(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode,
    int min_split_k = 1) {
  // The split-K NAX route.
  if (use_qmm_nax_splitk(x, M, N, K, mode, group_size)) {
    return qmm_splitk_nax(
        x,
        w,
        scales,
        biases,
        global_scale,
        out,
        group_size,
        bits,
        M,
        N,
        K,
        d,
        s,
        mode,
        min_split_k);
  }

  // Choose split_k to target ~512 threadgroups
  int bm = 32, bn = 32;
  int n_tiles = (N + bn - 1) / bn;
  int m_tiles = (M + bm - 1) / bm;
  int current_tgs = n_tiles * m_tiles;
  int split_k = std::max(min_split_k, 512 / current_tgs);

  // Each K partition must be a whole number of BK-wide (32) K-tiles as well as
  // whole quantization groups. The qmm_t_splitk kernels tile K by BK=32 and do
  // not bound the K dimension, so a partition smaller than BK (e.g. nvfp4's
  // group_size=16) would over-read into the next group's weights/scales.
  int k_align = group_size > 32 ? group_size : 32;
  split_k = std::min(split_k, K / k_align);

  // Ensure K divides evenly by split_k * k_align
  while (split_k > 1 && (K % (split_k * k_align) != 0)) {
    split_k--;
  }
  if (split_k <= 1) {
    return qmm(
        x,
        w,
        scales,
        biases,
        global_scale,
        out,
        true,
        group_size,
        bits,
        M,
        N,
        K,
        d,
        s,
        mode);
  }

  int k_partition_size = K / split_k;
  int split_k_partition_stride = M * N;

  // Allocate a float32 buffer for the partial sums, so that each partition is
  // rounded to the output type only once, after they're summed, as in
  // steel_matmul_splitk.
  auto& compute_encoder = metal::get_command_encoder(s);
  array intermediate = scratch_alloc({split_k, M, N}, float32, compute_encoder);

  // Grid: (N_tiles, M_tiles, split_k)
  MTL::Size group_dims(32, 2, 2);
  MTL::Size grid_dims(n_tiles, m_tiles, split_k);

  bool aligned = N % 32 == 0;
  std::string type_string = get_type_string(x.dtype());
  std::string kname;
  kname.reserve(64);
  concatenate(
      kname,
      mode + "_qmm_t_splitk_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      aligned ? "_alN_1" : "_alN_0",
      "_batch_0_bm_32_bn_32");
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      "qmm_t_splitk",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value(),
      aligned,
      false, // batched
      bm,
      32, // bk
      bn);

  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_output_array(intermediate, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  compute_encoder.set_bytes(k_partition_size, c++);
  compute_encoder.set_bytes(split_k_partition_stride, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);

  // Sum the partitions and cast to the output type
  std::string accum_kname;
  accum_kname.reserve(64);
  concatenate(
      accum_kname,
      "steel_gemm_splitk_accum_",
      type_to_name(out),
      '_',
      type_to_name(intermediate));
  auto accum_kernel = get_steel_gemm_splitk_accum_kernel(
      d, accum_kname, intermediate, out, false);
  compute_encoder.set_compute_pipeline_state(accum_kernel);
  compute_encoder.set_input_array(intermediate, 0);
  compute_encoder.set_output_array(out, 1);
  compute_encoder.set_bytes(split_k, 2);
  compute_encoder.set_bytes(split_k_partition_stride, 3);
  compute_encoder.set_bytes(N, 4);
  compute_encoder.dispatch_threads(MTL::Size(N, M, 1), get_block_dims(N, M, 1));
}

void gather_qmm(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  if (metal::is_nax_available() && transpose && (K % 64 == 0) &&
      mode != "fp8" && (env::enable_tf32() || x.dtype() != float32)) {
    return gather_qmm_nax(
        /* const array& x = */ x,
        /* const array& w = */ w,
        /* const array& scales = */ scales,
        /* const std::optional<array>& biases = */ biases,
        /* const std::optional<array>& global_scale = */ global_scale,
        /* const array& lhs_indices = */ lhs_indices,
        /* const array& rhs_indices = */ rhs_indices,
        /* array& out = */ out,
        /* bool transpose = */ transpose,
        /* int group_size = */ group_size,
        /* int bits = */ bits,
        /* int M = */ M,
        /* int N = */ N,
        /* int K = */ K,
        /* metal::Device& d = */ d,
        /* const Stream& s = */ s,
        /* const std::string& mode = */ mode);
  }

  int B = out.size() / M / N;

  int wm = 2;
  int wn = 2;
  int bm = 32;
  int bn = 32;
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, B);

  std::string kname;
  kname.reserve(64);
  bool aligned_n = transpose && (N % bn == 0);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + (transpose ? "_gather_qmm_t_" : "_gather_qmm_n_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      aligned_n ? "_alN_1" : "_alN_0",
      "_batch_0",
      "_bm_",
      bm,
      "_bn_",
      bn);
  MTL::ComputePipelineState* kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      transpose ? "gather_qmm_t" : "gather_qmm_n",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value(),
      aligned_n,
      false, // batched
      bm,
      32, // bk
      bn);

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_input_array(lhs_indices, c++);
  compute_encoder.set_input_array(rhs_indices, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(M, c++);
  c = add_strides_and_shapes(compute_encoder, false, x, w, scales, biases, c);
  add_gather_strides_and_shapes(compute_encoder, lhs_indices, rhs_indices, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_qmv(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  int bn = 8;
  int bk = 32;
  MTL::Size group_dims(bk, 2, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  bool fast = N % bn == 0 && K % qmv_fast_k_alignment(bits) == 0;
  concatenate(
      kname,
      mode + (fast ? "_gather_qmv_fast_" : "_gather_qmv_"),
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0");

  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      (fast ? "gather_qmv_fast" : "gather_qmv"),
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value());

  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_input_array(lhs_indices, c++);
  compute_encoder.set_input_array(rhs_indices, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  c = add_strides_and_shapes(compute_encoder, false, x, w, scales, biases, c);
  add_gather_strides_and_shapes(compute_encoder, lhs_indices, rhs_indices, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_qvm(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    const array& lhs_indices,
    const array& rhs_indices,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  int B = out.size() / M / N;

  constexpr int num_simdgroups = 2;
  constexpr int bk = 32;
  int bn = std::min(group_size, 32) * num_simdgroups;
  MTL::Size group_dims(bk, num_simdgroups, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + "_gather_qvm_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0");
  auto kernel = get_quantized_kernel_wrapped(
      d,
      kname,
      "gather_qvm",
      mode,
      type_string,
      group_size,
      bits,
      global_scale.has_value());
  auto& compute_encoder = metal::get_command_encoder(s);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(w, 0);
  compute_encoder.set_input_array(scales, 1);
  if (biases) {
    compute_encoder.set_input_array(*biases, 2);
  } else if (global_scale) {
    compute_encoder.set_input_array(*global_scale, 2);
  }
  int c = 3;
  compute_encoder.set_input_array(x, c++);
  compute_encoder.set_input_array(lhs_indices, c++);
  compute_encoder.set_input_array(rhs_indices, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(N, c++);
  c = add_strides_and_shapes(compute_encoder, false, x, w, scales, biases, c++);
  add_gather_strides_and_shapes(compute_encoder, lhs_indices, rhs_indices, c);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_qmm_rhs_nax(
    const array& x_,
    const array& w_,
    const array& scales_,
    const std::optional<array>& biases_,
    const std::optional<array>& global_scale,
    const array& indices_,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string mode) {
  // Start by normalizing the indices
  array indices = ensure_row_contiguous(indices_, d, s);

  // Broadcast x with indices. If we are here that means lhs_indices were not
  // provided so the lhs_indices are implied to be the shape of x broadcasted
  // with rhs_indices. We need only broadcast x and copy it as if applying the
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

  // Normalize the input arrays
  array x = broadcast_with_indices(x_);
  array w = ensure_row_contiguous(w_, d, s);
  array scales = ensure_row_contiguous(scales_, d, s);
  std::optional<array> biases;
  if (biases_) {
    biases = ensure_row_contiguous(*biases_, d, s);
  }
  std::optional<array> gs;
  if (global_scale) {
    gs = ensure_row_contiguous(*global_scale, d, s);
  }

  // Use smaller bm for many experts and few tokens.
  int E = w.size() / w.shape(-1) / w.shape(-2);
  int bm = (M / E < 64) ? 32 : 64;
  int bn = 64, bk = 64;
  int wm = 2, wn = 2;

  const bool align_N = (N % bn) == 0;
  const bool align_K = (K % bk) == 0;

  // Make the kernel name
  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + "_gather_qmm_rhs_nax_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      transpose ? "_t_1" : "_t_0",
      "_bm_",
      bm,
      "_bn_",
      bn);

  metal::MTLFCList func_consts = {
      {&align_N, MTL::DataType::DataTypeBool, 201},
      {&align_K, MTL::DataType::DataTypeBool, 202},
  };

  // And the kernel hash that includes the function constants
  std::string hash_name;
  hash_name.reserve(128);
  concatenate(
      hash_name,
      kname,
      "_align_N_",
      align_N ? 't' : 'n',
      "_align_K_",
      align_K ? 't' : 'n');

  array offsets = gather_mm_offsets(indices, E, M, d, s);

  // Get and set the kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_gather_qmm_nax_kernel(
      d,
      kname,
      hash_name,
      func_consts,
      x,
      mode,
      group_size,
      bits,
      global_scale.has_value(),
      transpose,
      bm,
      bn,
      bk,
      wm,
      wn);
  compute_encoder.set_compute_pipeline_state(kernel);

  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims(
      (N + bn - 1) / bn, std::min(M, (M + bm - 1) / bm + E - 1), 1);

  compute_encoder.set_input_array(x, 0);
  compute_encoder.set_input_array(w, 1);
  compute_encoder.set_input_array(scales, 2);
  if (biases) {
    compute_encoder.set_input_array(*biases, 3);
  } else if (gs) {
    compute_encoder.set_input_array(*gs, 3);
  }
  int c = 4;
  compute_encoder.set_input_array(offsets, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(M, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(E, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_qmm_rhs(
    const array& x_,
    const array& w_,
    const array& scales_,
    const std::optional<array>& biases_,
    const std::optional<array>& global_scale,
    const array& indices_,
    array& out,
    bool transpose,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  if (metal::is_nax_available() && mode != "fp8" &&
      (env::enable_tf32() || x_.dtype() != float32)) {
    return gather_qmm_rhs_nax(
        /* const array& x_ = */ x_,
        /* const array& w_ = */ w_,
        /* const array& scales_ = */ scales_,
        /* const std::optional<array>& biases_ = */ biases_,
        /* const std::optional<array>& global_scale = */ global_scale,
        /* const array& indices_ = */ indices_,
        /* array& out = */ out,
        /* bool transpose = */ transpose,
        /* int group_size = */ group_size,
        /* int bits = */ bits,
        /* int M = */ M,
        /* int N = */ N,
        /* int K = */ K,
        /* metal::Device& d = */ d,
        /* const Stream& s = */ s,
        /* const std::string mode = */ mode);
  }

  // Start by normalizing the indices
  array indices = ensure_row_contiguous(indices_, d, s);

  // Broadcast x with indices. If we are here that means lhs_indices were not
  // provided so the lhs_indices are implied to be the shape of x broadcasted
  // with rhs_indices. We need only broadcast x and copy it as if applying the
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

  // Normalize the input arrays
  array x = broadcast_with_indices(x_);
  array w = ensure_row_contiguous(w_, d, s);
  array scales = ensure_row_contiguous(scales_, d, s);
  std::optional<array> biases;
  if (biases_) {
    biases = ensure_row_contiguous(*biases_, d, s);
  }
  std::optional<array> gs;
  if (global_scale) {
    gs = ensure_row_contiguous(*global_scale, d, s);
  }

  // TODO: Tune the block sizes
  int E = w.size() / w.shape(-1) / w.shape(-2);
  int bm = 16, bn = 32, bk = 32;
  int wm = 1, wn = 2;

  const bool align_N = (N % bn) == 0;
  const bool align_K = (K % bk) == 0;

  // Make the kernel name
  std::string kname;
  kname.reserve(64);
  std::string type_string = get_type_string(x.dtype());
  concatenate(
      kname,
      mode + "_gather_qmm_rhs_",
      type_string,
      "_gs_",
      group_size,
      "_b_",
      bits,
      global_scale ? "_hgs_1" : "_hgs_0",
      transpose ? "_t_1" : "_t_0");

  metal::MTLFCList func_consts = {
      {&align_N, MTL::DataType::DataTypeBool, 201},
      {&align_K, MTL::DataType::DataTypeBool, 202},
  };

  // And the kernel hash that includes the function constants
  std::string hash_name;
  hash_name.reserve(128);
  concatenate(
      hash_name,
      kname,
      "_align_N_",
      align_N ? 't' : 'n',
      "_align_K_",
      align_K ? 't' : 'n');

  array offsets = gather_mm_offsets(indices, E, M, d, s);

  // Get and set the kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_gather_qmm_kernel(
      d,
      kname,
      hash_name,
      func_consts,
      x,
      mode,
      group_size,
      bits,
      global_scale.has_value(),
      transpose,
      bm,
      bn,
      bk,
      wm,
      wn);
  compute_encoder.set_compute_pipeline_state(kernel);

  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims(
      (N + bn - 1) / bn, std::min(M, (M + bm - 1) / bm + E - 1), 1);

  compute_encoder.set_input_array(x, 0);
  compute_encoder.set_input_array(w, 1);
  compute_encoder.set_input_array(scales, 2);
  if (biases) {
    compute_encoder.set_input_array(*biases, 3);
  } else if (gs) {
    compute_encoder.set_input_array(*gs, 3);
  }
  int c = 4;
  compute_encoder.set_input_array(offsets, c++);
  compute_encoder.set_output_array(out, c++);
  compute_encoder.set_bytes(M, c++);
  compute_encoder.set_bytes(N, c++);
  compute_encoder.set_bytes(K, c++);
  compute_encoder.set_bytes(E, c++);

  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void dispatch_qmv(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    int group_size,
    int bits,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    const std::string& mode) {
  // It is a qmv with a small inner dimension so route to qmv_quad kernel
  if ((K == 128 || (K == 64 && bits >= 2)) && is_power_of_2(bits) &&
      !global_scale) {
    qmv_quad(x, w, scales, biases, out, group_size, bits, M, N, K, d, s, mode);
    return;
  }

  // Small batch so route to qmv_wide, which reuses each weight group across the
  // M vectors.
  if (M >= 2 && use_qmv_wide(mode, d)) {
    qmv_wide(
        x,
        w,
        scales,
        biases,
        global_scale,
        out,
        group_size,
        bits,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }
  qmv(x,
      w,
      scales,
      biases,
      global_scale,
      out,
      group_size,
      bits,
      M,
      N,
      K,
      d,
      s,
      mode);
}

// Routes a product with transposed quantized weights by its number of rows.
void dispatch_qmm_t(
    const array& x,
    const array& w,
    const array& scales,
    const std::optional<array>& biases,
    const std::optional<array>& global_scale,
    array& out,
    int group_size,
    int bits,
    bool non_batched,
    int M,
    int N,
    int K,
    metal::Device& d,
    const Stream& s,
    QuantizationMode qmode,
    QuantizedMatmulKernel selected = QuantizedMatmulKernel::Auto) {
  int vector_limit = get_qmv_batch_limit(K, N, d);
  auto mode = quantization_mode_to_string(qmode);

  // Run the kernel that the caller selected, or throw if it cannot run.
  if (selected != QuantizedMatmulKernel::Auto) {
    int B = out.size() / M / N;
    auto run = [&](auto kernel, auto... args) {
      kernel(
          x,
          w,
          scales,
          biases,
          global_scale,
          out,
          group_size,
          bits,
          M,
          N,
          K,
          d,
          s,
          mode,
          args...);
    };
    switch (selected) {
      case QuantizedMatmulKernel::Qmv:
        return run(qmv);
      case QuantizedMatmulKernel::QmvWide:
        return run(qmv_wide);
      case QuantizedMatmulKernel::QmvMma:
        if (B == 1 && supports_qmv_mma(x, w, scales, qmode, bits, M, N, K)) {
          return run(qmv_mma);
        }
        break;
      case QuantizedMatmulKernel::Qmm:
        return qmm(
            x,
            w,
            scales,
            biases,
            global_scale,
            out,
            true,
            group_size,
            bits,
            M,
            N,
            K,
            d,
            s,
            mode);
      case QuantizedMatmulKernel::QmmSplitk:
        if (int split_k = min_k_partitions(K, group_size);
            B == 1 && split_k > 1) {
          return run(qmm_splitk, split_k);
        }
        break;
      default:
        break;
    }
    std::ostringstream msg;
    msg << "[quantized_matmul] Kernel '"
        << quantized_matmul_kernel_to_string(selected)
        << "' does not support batch size " << B << ", M = " << M
        << ", N = " << N << ", K = " << K << " with " << bits << " bits, "
        << "group size " << group_size << " and type " << x.dtype() << ".";
    throw std::runtime_error(msg.str());
  }

  // For few rows use qmv_mma when N/K is large enough.
  if (non_batched && (M <= 16) &&
      use_qmv_mma(x, w, scales, qmode, group_size, bits, M, N, K, d)) {
    qmv_mma(
        x,
        w,
        scales,
        biases,
        global_scale,
        out,
        group_size,
        bits,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  // For affine weights use int8 MMAs when output is large enough.
  if (non_batched && (qmode == QuantizationMode::Affine) &&
      use_qmm_int_nax(x, M, N, K, group_size, bits)) {
    qmm_int_nax(x, w, scales, *biases, out, group_size, bits, M, N, K, d, s);
    return;
  }

  // For mid rows use NAX qmm when output is large enough.
  if (non_batched && (M >= 8) && (M < vector_limit) && (M * N >= 16384) &&
      use_qmm_nax_splitk(x, M, N, K, mode, group_size)) {
    qmm_splitk_nax(
        x,
        w,
        scales,
        biases,
        global_scale,
        out,
        group_size,
        bits,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  // It is a matrix matrix product.
  if (M >= vector_limit) {
    // Use split-K qmm for small M (non-batched only)
    if (out.size() / M / N == 1) {
      qmm_splitk(
          x,
          w,
          scales,
          biases,
          global_scale,
          out,
          group_size,
          bits,
          M,
          N,
          K,
          d,
          s,
          mode);
      return;
    }
    qmm(x,
        w,
        scales,
        biases,
        global_scale,
        out,
        true,
        group_size,
        bits,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  // Run of the mill qmv
  dispatch_qmv(
      x,
      w,
      scales,
      biases,
      global_scale,
      out,
      group_size,
      bits,
      M,
      N,
      K,
      d,
      s,
      mode);
}

void QuantizedMatmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& compute_encoder = metal::get_command_encoder(s);

  // Return 0s if x is empty
  if (inputs[0].size() == 0) {
    array zero = array(0, out.dtype());
    fill_gpu(zero, out, s);
    compute_encoder.add_temporary(std::move(zero));
    return;
  }

  out.set_data(compute_encoder.malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  // Make sure the last two dims of x and w, s, b are contiguous. This should
  // be relaxed for x.
  // With a selected kernel, M must depend only on the shape of x.
  array x = (kernel_ == QuantizedMatmulKernel::Auto)
      ? ensure_row_contiguous_matrix(inputs[0], d, s)
      : ensure_row_contiguous(inputs[0], d, s);
  array w = ensure_row_contiguous_matrix(inputs[1], d, s);
  array scales = ensure_row_contiguous_matrix(inputs[2], d, s);
  std::optional<array> biases = std::nullopt;
  std::optional<array> global_scale = std::nullopt;
  if (mode_ == QuantizationMode::Affine) {
    biases = ensure_row_contiguous_matrix(inputs[3], d, s);
  } else if (inputs.size() == 4) {
    global_scale = ensure_row_contiguous(inputs[3], d, s);
  }

  // Extract the matmul shapes
  bool non_batched = (w.ndim() == 2) && x.flags().row_contiguous;
  int K = x.shape(-1);
  int M = non_batched ? x.size() / K : x.shape(-2);
  int N = out.shape(-1);

  if (transpose_) {
    dispatch_qmm_t(
        x,
        w,
        scales,
        biases,
        global_scale,
        out,
        group_size_,
        bits_,
        non_batched,
        M,
        N,
        K,
        d,
        s,
        mode_,
        kernel_);
    return;
  }

  auto mode = quantization_mode_to_string(mode_);

  // It is a matrix matrix product.
  if (M >= 4) {
    qmm(x,
        w,
        scales,
        biases,
        global_scale,
        out,
        transpose_,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  // Qvm with large dimension so route to a split K kernel for more parallelism
  // TODO: Fix qvm_splitk for fp8.
  if (K >= 1024 && mode_ != QuantizationMode::Fp8) {
    qvm_splitk(
        x,
        w,
        scales,
        biases,
        global_scale,
        out,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  // Run of the mill qvm
  qvm(x,
      w,
      scales,
      biases,
      global_scale,
      out,
      group_size_,
      bits_,
      M,
      N,
      K,
      d,
      s,
      mode);
}

void GatherQMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& compute_encoder = metal::get_command_encoder(s);

  // Return 0s if x is empty
  if (inputs[0].size() == 0) {
    array zero = array(0, out.dtype());
    fill_gpu(zero, out, s);
    compute_encoder.add_temporary(std::move(zero));
    return;
  }

  out.set_data(compute_encoder.malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  array x = ensure_row_contiguous_matrix(inputs[0], d, s);
  array w = ensure_row_contiguous_matrix(inputs[1], d, s);
  array scales = ensure_row_contiguous_matrix(inputs[2], d, s);
  // Affine gets biases at index 3, nvfp4 an optional global scale.
  std::optional<array> biases = std::nullopt;
  std::optional<array> global_scale = std::nullopt;
  if (mode_ == QuantizationMode::Affine) {
    biases = ensure_row_contiguous_matrix(inputs[3], d, s);
  } else if (inputs.size() == 6) {
    global_scale = ensure_row_contiguous(inputs[3], d, s);
  }
  const array& lhs_indices = inputs[inputs.size() - 2];
  const array& rhs_indices = inputs[inputs.size() - 1];

  int K = x.shape(-1);
  int M = x.shape(-2);
  int N = out.shape(-1);
  int B = out.size() / M / N;
  int E = w.size() / w.shape(-1) / w.shape(-2);
  int vector_limit = transpose_ ? get_qmv_batch_limit(K, N, d) : 4;
  auto mode = quantization_mode_to_string(mode_);

  // We are walking x in order and w is also in order so we can batch up the
  // matmuls and reuse reading x and w.
  //
  // TODO: Tune 16 and 4 here a bit better.
  if (M == 1 && B >= 16 && right_sorted_ == true && B / E >= 4) {
    gather_qmm_rhs(
        x,
        w,
        scales,
        biases,
        global_scale,
        rhs_indices,
        out,
        transpose_,
        group_size_,
        bits_,
        x.size() / K,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  // It is a matrix matrix product
  if (M >= vector_limit) {
    gather_qmm(
        x,
        w,
        scales,
        biases,
        global_scale,
        lhs_indices,
        rhs_indices,
        out,
        transpose_,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  if (transpose_) {
    gather_qmv(
        x,
        w,
        scales,
        biases,
        global_scale,
        lhs_indices,
        rhs_indices,
        out,
        group_size_,
        bits_,
        M,
        N,
        K,
        d,
        s,
        mode);
    return;
  }

  gather_qvm(
      x,
      w,
      scales,
      biases,
      global_scale,
      lhs_indices,
      rhs_indices,
      out,
      group_size_,
      bits_,
      M,
      N,
      K,
      d,
      s,
      mode);
}

void QQMatmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);

  const array& x_pre = inputs[0];
  const array& w_pre = inputs[1];
  auto mode_x = quantization_mode_to_string(mode_x_);
  auto mode_w = quantization_mode_to_string(mode_w_);
  auto [group_size_x, bits_x] = quantization_params_from_mode(mode_x_);
  auto [group_size_w, bits_w] = quantization_params_from_mode(mode_w_);

  out.set_data(metal::get_command_encoder(stream()).malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  bool w_quantized = (inputs[1].dtype() == uint32);
  size_t base_size = w_quantized ? 3 : 2;
  assert(
      inputs.size() == base_size + has_global_scale_x_ + has_global_scale_w_);

  std::optional<array> global_scale_x;
  std::optional<array> global_scale_w;
  size_t idx = base_size;
  if (has_global_scale_x_) {
    global_scale_x = inputs[idx++];
  }
  if (has_global_scale_w_) {
    global_scale_w = inputs[idx++];
  }

  // Quantize weights.
  auto [w_q, scales_w] = !w_quantized
      ? quantize_input(
            w_pre, global_scale_w, mode_w_, group_size_w, bits_w, d, s)
      : std::make_tuple(
            ensure_row_contiguous_matrix(w_pre, d, s),
            ensure_row_contiguous_matrix(inputs[base_size - 1], d, s));

  // Quantize activation.
  array x = quantize_dequantize_input(
      x_pre, global_scale_x, mode_x, group_size_x, bits_x, d, s);

  bool non_batched = (w_q.ndim() == 2);
  int K = x.shape(-1);
  int M = non_batched ? x.size() / K : x.shape(-2);
  int N = out.shape(-1);

  if (!global_scale_w.has_value()) {
    dispatch_qmm_t(
        x,
        w_q,
        scales_w,
        std::nullopt,
        std::nullopt,
        out,
        group_size_w,
        bits_w,
        non_batched,
        M,
        N,
        K,
        d,
        s,
        mode_w_);
    return;
  }
  if (w_quantized && non_batched && (x.dtype() == bfloat16) && (K % 32 == 0) &&
      (M >= get_qmv_batch_limit(K, N, d))) {
    qmm(x,
        w_q,
        scales_w,
        std::nullopt,
        global_scale_w,
        out,
        true,
        group_size_w,
        bits_w,
        M,
        N,
        K,
        d,
        s,
        mode_w);
    return;
  }
  dispatch_qmv(
      x,
      w_q,
      scales_w,
      std::nullopt,
      global_scale_w,
      out,
      group_size_w,
      bits_w,
      M,
      N,
      K,
      d,
      s,
      mode_w);
}

void GatherQQMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);

  const array& x_pre = inputs[0];
  const array& w_pre = inputs[1];
  const array& lhs_indices = ensure_row_contiguous(inputs[2], d, s);
  const array& rhs_indices = ensure_row_contiguous(inputs[3], d, s);
  auto mode_x = quantization_mode_to_string(mode_x_);
  auto mode_w = quantization_mode_to_string(mode_w_);
  auto [group_size_x, bits_x] = quantization_params_from_mode(mode_x_);
  auto [group_size_w, bits_w] = quantization_params_from_mode(mode_w_);

  out.set_data(metal::get_command_encoder(stream()).malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  bool w_quantized = (inputs[1].dtype() == uint32);
  size_t base_size = w_quantized ? 5 : 4;
  assert(
      inputs.size() == base_size + has_global_scale_x_ + has_global_scale_w_);

  std::optional<array> global_scale_x;
  std::optional<array> global_scale_w;
  size_t idx = base_size;
  if (has_global_scale_x_) {
    global_scale_x = inputs[idx++];
  }
  if (has_global_scale_w_) {
    global_scale_w = inputs[idx++];
  }

  // Quantize weights.
  auto [w_q, scales_w] = !w_quantized
      ? quantize_input(
            w_pre, global_scale_w, mode_w_, group_size_w, bits_w, d, s)
      : std::make_tuple(
            ensure_row_contiguous_matrix(w_pre, d, s),
            ensure_row_contiguous_matrix(inputs[base_size - 1], d, s));

  // Quantize activation.
  array x = quantize_dequantize_input(
      x_pre, global_scale_x, mode_x, group_size_x, bits_x, d, s);

  bool non_batched = w_q.ndim() == 2;
  int K = x.shape(-1);
  int M = non_batched ? x.size() / K : x.shape(-2);
  int N = out.shape(-1);

  if (global_scale_w) {
    int E = w_q.size() / w_q.shape(-1) / w_q.shape(-2);
    array gs_e(Shape{E}, float32, nullptr, {});
    broadcast(*global_scale_w, gs_e);
    global_scale_w = ensure_row_contiguous(gs_e, d, s);
  }

  int B = out.size() / M / N;
  bool use_matrix_kernels = global_scale_w.has_value() && w_quantized &&
      x.dtype() == bfloat16 && w_q.ndim() == 3 &&
      K % (metal::is_nax_available() ? 64 : 32) == 0;

  if (use_matrix_kernels && M == 1 && B >= 16 && right_sorted_) {
    int E = w_q.size() / w_q.shape(-1) / w_q.shape(-2);
    if (B / E >= 4) {
      gather_qmm_rhs(
          x,
          w_q,
          scales_w,
          std::nullopt,
          global_scale_w,
          rhs_indices,
          out,
          true,
          group_size_w,
          bits_w,
          x.size() / K,
          N,
          K,
          d,
          s,
          mode_w);
      return;
    }
  }

  if (use_matrix_kernels && M >= get_qmv_batch_limit(K, N, d)) {
    gather_qmm(
        x,
        w_q,
        scales_w,
        std::nullopt,
        global_scale_w,
        lhs_indices,
        rhs_indices,
        out,
        true,
        group_size_w,
        bits_w,
        M,
        N,
        K,
        d,
        s,
        mode_w);
    return;
  }

  gather_qmv(
      x,
      w_q,
      scales_w,
      std::nullopt,
      global_scale_w,
      lhs_indices,
      rhs_indices,
      out,
      group_size_w,
      bits_w,
      M,
      N,
      K,
      d,
      s,
      mode_w);
}

void fast::Quantize::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& compute_encoder = metal::get_command_encoder(stream());
  for (auto& out : outputs) {
    out.set_data(compute_encoder.malloc(out.nbytes()));
  }
  quantize_impl(
      inputs, outputs, mode_, group_size_, bits_, dequantize_, stream());
}

void fast::ConvertFP8::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& in = inputs[0];
  auto& out = outputs[0];
  unary_op_gpu(inputs, out, name(), stream());
}

} // namespace mlx::core
