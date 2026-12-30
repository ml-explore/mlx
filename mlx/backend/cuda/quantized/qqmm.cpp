// Copyright © 2025 Apple Inc.

#include "mlx/backend/common/broadcasting.h"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/quantized/cutlass_qqmm.h"
#include "mlx/backend/cuda/quantized/qmm/qmm.h"
#include "mlx/backend/cuda/quantized/qqmm_impl.h"
#include "mlx/backend/cuda/quantized/qqmm_utils.h"
#include "mlx/backend/cuda/quantized/quantized.h"
#include "mlx/backend/cuda/quantized/quantized_utils.h"
#include "mlx/primitives.h"

#include <nvtx3/nvtx3.hpp>

namespace mlx::core {

namespace {

std::tuple<array, array> quantize_input(
    const array& input,
    cu::CommandEncoder& encoder,
    const Stream& s,
    QuantizationMode mode,
    int bits,
    int group_size,
    std::optional<array> global_scale,
    bool swizzled_scales = false) {
  const array x = ensure_contiguous(input, encoder, s);

  auto xq_shape = x.shape();
  xq_shape.back() = x.shape(-1) * bits / 32;

  const int64_t scales_inner = x.shape(-1) / group_size;
  auto [pad_outer, pad_inner] =
      get_padded_scale_dims(x.shape(-2), scales_inner);

  auto sshape = x.shape();
  if (swizzled_scales) {
    sshape[x.ndim() - 2] = pad_outer;
    sshape[x.ndim() - 1] = pad_inner;
  } else {
    sshape.back() = scales_inner;
  }

  const int64_t xq_bytes = x.size() * bits / 8;
  const int64_t batch = x.size() / (x.shape(-2) * x.shape(-1));
  const int64_t scales_bytes =
      swizzled_scales ? batch * (pad_outer * pad_inner) : x.size() / group_size;

  array x_q(cu::malloc_async(xq_bytes, encoder), std::move(xq_shape), uint32);
  array scales_x(
      cu::malloc_async(scales_bytes, encoder), std::move(sshape), uint8);
  encoder.add_temporary(x_q);
  encoder.add_temporary(scales_x);
  fp_quantize(
      x,
      x_q,
      scales_x,
      group_size,
      bits,
      global_scale,
      encoder,
      s,
      swizzled_scales);
  return {std::move(x_q), std::move(scales_x)};
}

array quantize_dequantize_input(
    const array& x_pre,
    const std::optional<array>& global_scale,
    int bits,
    int group_size,
    cu::CommandEncoder& encoder,
    Stream s) {
  bool donate_x = x_pre.is_donatable();
  array x = ensure_row_contiguous(x_pre, encoder, s);
  // If x is a copy it should be donatable
  donate_x |= x.is_donatable();
  auto xhat = donate_x
      ? x
      : array(cu::malloc_async(x.nbytes(), encoder), x.shape(), x.dtype());
  if (!donate_x) {
    encoder.add_temporary(xhat);
  }
  fp_quantize_dequantize(x, xhat, group_size, bits, global_scale, encoder, s);
  return xhat;
}

GemmScalars create_nvfp4_scalars(
    const std::optional<array>& global_scale_x,
    const std::optional<array>& global_scale_w,
    cu::CommandEncoder& encoder) {
  array alpha(cu::malloc_async(sizeof(float), encoder), {}, float32);
  array beta(cu::malloc_async(sizeof(float), encoder), {}, float32);
  compute_qqmm_pointers(alpha, beta, global_scale_x, global_scale_w, encoder);
  encoder.add_temporary(alpha);
  encoder.add_temporary(beta);
  return {alpha, beta};
}

} // namespace

void QQMatmul::eval_gpu(const std::vector<array>& inputs, array& out) {
  nvtx3::scoped_range r("QQMatmul::eval_gpu");

  auto& s = stream();
  auto& encoder = cu::get_command_encoder(s);
  auto& device = encoder.device();

  const array& x_pre = inputs[0];
  const array& w_pre = inputs[1];
  auto [group_size_x, bits_x] = quantization_params_from_mode(mode_x_);
  auto [group_size_w, bits_w] = quantization_params_from_mode(mode_w_);

  out.set_data(cu::malloc_async(out.nbytes(), encoder));
  if (out.size() == 0) {
    return;
  }

  bool w_quantized = (w_pre.dtype() == uint32);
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

  int M = x_pre.shape(-2);
  int N = w_pre.shape(-2); // transposed
  int K = x_pre.shape(-1);

  // Reroute to qmm when: unaligned, no Tensor Core path, or doing GEMV.
  bool aligned = (K % (128 / bits_x) == 0) && ((N * out.itemsize()) % 16 == 0);
  bool can_use_cublas = aligned && (mode_x_ == mode_w_) &&
      (mode_x_ == QuantizationMode::Nvfp4 ||
       mode_x_ == QuantizationMode::Mxfp8) &&
      (device.compute_capability_major() >= 10);
  bool can_use_cutlass = !can_use_cublas &&
      cutlass_qqmm_supported(device, mode_x_, mode_w_, M, N, K, out.dtype());
  bool use_qmm = (!can_use_cublas && !can_use_cutlass) || (M == 1);

  // Quantize weights.
  auto [w_q, scales_w] = !w_quantized
      ? quantize_input(
            w_pre,
            encoder,
            s,
            mode_w_,
            bits_w,
            group_size_w,
            global_scale_w,
            /*swizzled_scales=*/!use_qmm)
      : std::make_tuple(
            ensure_contiguous(w_pre, encoder, s),
            ensure_contiguous(inputs[base_size - 1], encoder, s));

  if (use_qmm) {
    array x = quantize_dequantize_input(
        x_pre, global_scale_x, bits_x, group_size_x, encoder, s);
    if (M < 8) {
      qmv(x,
          w_q,
          scales_w,
          std::nullopt,
          global_scale_w,
          out,
          bits_w,
          group_size_w,
          mode_w_,
          encoder);
    } else {
      qmm_naive(
          x,
          w_q,
          scales_w,
          std::nullopt,
          global_scale_w,
          std::nullopt,
          std::nullopt,
          out,
          true, // transpose
          bits_w,
          group_size_w,
          mode_w_,
          encoder);
    }
    return;
  }

  // Quantize activation (with fused GEMM scale swizzling).
  auto [x_q, scales_x] = quantize_input(
      x_pre,
      encoder,
      s,
      mode_x_,
      bits_x,
      group_size_x,
      global_scale_x,
      /*swizzled_scales=*/true);

  bool x_transposed = false;
  bool w_transposed = true; // always transposed
  int64_t lda = K;
  int64_t ldb = K;

  // Pre-quantized weights arrive with linear scales.
  if (w_quantized) {
    scales_w = pad_and_swizzle_scales(scales_w, encoder, s);
  }

  if (can_use_cutlass) {
    cutlass_qqmm(
        encoder, M, N, K, out, x_q, w_q, scales_x, scales_w, mode_x_, mode_w_);
    return;
  }

  GemmScalars scalars;
  if (has_global_scale_x_ || has_global_scale_w_) {
    scalars = create_nvfp4_scalars(global_scale_x, global_scale_w, encoder);
  }

  qqmm_impl(
      encoder,
      M,
      N,
      K,
      x_transposed,
      lda,
      w_transposed,
      ldb,
      out,
      x_q,
      w_q,
      scales_x,
      scales_w,
      mode_x_,
      scalars);
}

void GatherQQMM::eval_gpu(const std::vector<array>& inputs, array& out) {
  nvtx3::scoped_range r("GatherQQMM::eval_gpu");

  auto& s = stream();
  auto& encoder = cu::get_command_encoder(s);

  const array& x_pre = inputs[0];
  const array& w_pre = inputs[1];
  const array& lhs_indices = ensure_row_contiguous(inputs[2], encoder, s);
  const array& rhs_indices = ensure_row_contiguous(inputs[3], encoder, s);
  auto [group_size_x, bits_x] = quantization_params_from_mode(mode_x_);
  auto [group_size_w, bits_w] = quantization_params_from_mode(mode_w_);

  out.set_data(cu::malloc_async(out.nbytes(), encoder));
  if (out.size() == 0) {
    return;
  }

  bool w_quantized = (w_pre.dtype() == uint32);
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
            w_pre, encoder, s, mode_w_, bits_w, group_size_w, global_scale_w)
      : std::make_tuple(
            ensure_contiguous(w_pre, encoder, s),
            ensure_contiguous(inputs[base_size - 1], encoder, s));

  // The gather kernels take one global scale per expert.
  if (global_scale_w) {
    int E = w_q.size() / w_q.shape(-1) / w_q.shape(-2);
    array gs_e(Shape{E}, float32, nullptr, {});
    broadcast(*global_scale_w, gs_e);
    global_scale_w = ensure_row_contiguous(gs_e, encoder, s);
  }

  // Quantize activation.
  array x = quantize_dequantize_input(
      x_pre, global_scale_x, bits_x, group_size_x, encoder, s);

  // Reroute to qmm.
  qmm_naive(
      x,
      w_q,
      scales_w,
      std::nullopt,
      global_scale_w,
      lhs_indices,
      rhs_indices,
      out,
      true, // transpose
      bits_w,
      group_size_w,
      mode_w_,
      encoder);
}

} // namespace mlx::core
