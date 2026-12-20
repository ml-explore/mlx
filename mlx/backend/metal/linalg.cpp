// Copyright © 2026 Apple Inc.

#include <algorithm>
#include <array>

#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/kernels/qr.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/primitives.h"

namespace mlx::core {

void QRF::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  using namespace mlx::qr;
  const auto& input = inputs[0];
  auto& q = outputs[0];
  auto& r = outputs[1];
  r.set_data(allocator::malloc(r.nbytes()));
  if (input.size() == 0) {
    q.set_data(allocator::malloc(0));
    return;
  }

  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& enc = metal::get_command_encoder(s);
  const int m = input.shape(-2);
  const int n = input.shape(-1);
  const int k = std::min(m, n);
  const size_t count = input.size() / m / n;
  const bool small = std::max(m, n) <= panel_width;
  const size_t threads = small ? simd_width : panel_threads;
  // Keep the panel grid within Metal's 32-bit thread coordinates.
  const size_t capacity = std::min(count, UINT32_MAX / threads);

  // Store the columns of A and Q contiguously.
  auto a = contiguous_copy_gpu(swapaxes_in_eval(input, -1, -2), s);
  enc.add_temporary(a);
  auto shape = q.shape();
  std::swap(shape[shape.size() - 2], shape.back());
  array qt(allocator::malloc(q.nbytes()), std::move(shape), float32);
  q.copy_shared_buffer(swapaxes_in_eval(qt, -1, -2));

  auto workspace = [&](int cols, int rows) {
    array t({static_cast<int>(capacity), cols, rows}, float32, nullptr, {});
    t.set_data(allocator::malloc(t.nbytes()));
    enc.add_temporary(t);
    return t;
  };
  auto tau = workspace(1, k);
  auto scales = workspace(1, n);
  const int max_width = small ? 0 : std::min(k, panel_width);
  auto v = workspace(max_width, m);
  auto w = workspace(max_width, m);
  auto proj = workspace(n, max_width);

  auto reduction_threads = [](int rows) {
    return std::min<size_t>(
        panel_threads, ceildiv(rows, simd_width) * simd_width);
  };
  for (size_t base = 0; base < count; base += capacity) {
    const size_t batch = std::min(capacity, count - base);
    const size_t a_offset = base * n * m * sizeof(float);
    const size_t q_offset = base * k * m * sizeof(float);
    const size_t r_offset = base * k * n * sizeof(float);
    if (!small) {
      enc.set_compute_pipeline_state(d.get_kernel("qr_scale"));
      enc.set_output_array(a, 0, a_offset);
      enc.set_output_array(scales, 1);
      enc.set_bytes(std::array{m, n}, 2);
      enc.dispatch_threadgroups(
          {batch, size_t(n), 1}, {reduction_threads(m), 1, 1});
    }

    auto apply = [&](int start, int width, bool form_q) {
      const int rows = m - start;
      enc.set_compute_pipeline_state(d.get_kernel("qr_block"));
      enc.set_input_array(a, 0, a_offset);
      enc.set_input_array(tau, 1);
      enc.set_output_array(v, 2);
      enc.set_output_array(w, 3);
      enc.set_bytes(std::array{m, n, start, width}, 4);
      enc.dispatch_threadgroups(
          {size_t(width), batch, 1}, {reduction_threads(rows), 1, 1});

      // Apply I - V W^T to A, or I - W V^T to Q, in column-major order.
      const int first = form_q ? start : start + width;
      const int total = form_q ? k : n;
      const int cols = total - first;
      auto& tile = form_q ? qt : a;
      const size_t offset = (form_q ? q_offset : a_offset) +
          (size_t(first) * m + start) * sizeof(float);
      const UpdateParams params{m, total, rows, width, cols};

      enc.set_compute_pipeline_state(d.get_kernel("qr_project"));
      enc.set_input_array(tile, 0, offset);
      enc.set_input_array(form_q ? v : w, 1);
      enc.set_output_array(proj, 2);
      enc.set_bytes(params, 3);
      const size_t groups =
          std::min<size_t>(project_groups, ceildiv(rows, 2 * partial_rows));
      enc.dispatch_threadgroups(
          {1, ceildiv(cols, frag_size), batch}, {groups * simd_width, 1, 1});

      enc.set_compute_pipeline_state(d.get_kernel("qr_update"));
      enc.set_input_array(proj, 0);
      enc.set_input_array(form_q ? w : v, 1);
      enc.set_output_array(tile, 2, offset);
      enc.set_bytes(params, 3);
      enc.dispatch_threadgroups(
          {ceildiv(rows, update_tile), ceildiv(cols, update_tile), batch},
          {simd_width, 1, 1});
    };

    for (int start = 0; start < k;) {
      const int width = small ? n : std::min(panel_width, k - start);
      enc.set_compute_pipeline_state(d.get_kernel("qr_panel"));
      enc.set_output_array(a, 0, a_offset);
      enc.set_output_array(tau, 1);
      enc.set_output_array(scales, 2);
      enc.set_bytes(std::array{m, n, start, width}, 3);
      enc.dispatch_threadgroups({batch, 1, 1}, {threads, 1, 1});
      if (start + width < n) {
        apply(start, width, false);
      }
      start += width;
    }

    enc.set_compute_pipeline_state(d.get_kernel("qr_unpack"));
    enc.set_input_array(a, 0, a_offset);
    enc.set_output_array(qt, 1, q_offset);
    enc.set_output_array(r, 2, r_offset);
    enc.set_input_array(tau, 3);
    enc.set_input_array(scales, 4);
    enc.set_bytes(std::array{m, n}, 5);
    enc.dispatch_threads(
        {size_t(std::max({m, n, simd_width})), size_t(k), batch},
        {simd_width, unpack_columns, 1});

    // Form reduced Q by applying the panels to the identity in reverse order.
    if (!small) {
      for (int start = (k - 1) / panel_width * panel_width; start >= 0;
           start -= panel_width) {
        apply(start, std::min(panel_width, k - start), true);
      }
    }
  }
}

void Cholesky::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  const auto& a = inputs[0];
  copy_gpu(
      a,
      out,
      a.flags().row_contiguous ? CopyType::Vector : CopyType::General,
      s);
  if (out.size() == 0) {
    return;
  }

  auto& d = metal::device(s.device);
  auto& enc = metal::get_command_encoder(s);
  constexpr int block = 32;
  constexpr int panel = 8 * block;
  const int n = a.shape(-1);
  const size_t batch = a.size() / n / n;
  auto diag = d.get_kernel(upper_ ? "cholesky_diag_u" : "cholesky_diag_l");
  auto solve = d.get_kernel(upper_ ? "cholesky_solve_u" : "cholesky_solve_l");
  auto update_name = upper_ ? "cholesky_update_u" : "cholesky_update_l";
#ifdef MLX_METAL_HAS_MPP
  // MPP kernels can fail to compile on macOS VMs without Apple7 support.
  // https://github.com/pytorch/pytorch/issues/196582
  if (d.mtl_device()->supportsFamily(MTL::GPUFamilyApple7)) {
    update_name = upper_ ? "cholesky_update_mpp_u" : "cholesky_update_mpp_l";
  }
#endif
  auto update = n > block ? d.get_kernel(update_name) : nullptr;
  auto dispatch = [&](auto kernel, size_t x, size_t y) {
    enc.set_compute_pipeline_state(kernel);
    enc.set_output_array(out, 0);
    enc.dispatch_threadgroups({x, y, batch}, {block, 1, 1});
  };
  enc.set_bytes(n, 1);
  for (int k = 0; k < n; k += block) {
    enc.set_bytes(k, 2);
    dispatch(diag, 1, 1);
    const int next = k + block;
    if (next >= n) {
      break;
    }
    const size_t tiles = ceildiv(n - next, block);
    dispatch(solve, tiles, 1);

    // Update only the current panel until it is complete. Apply the whole
    // panel to the trailing triangle in one pass.
    const int start = k / panel * panel;
    const int end = std::min(start + panel, n);
    if (next < end) {
      enc.set_bytes(k, 3);
      dispatch(update, ceildiv(end - next, block), tiles);
    } else {
      enc.set_bytes(start, 3);
      dispatch(update, tiles, tiles);
    }
  }
}

} // namespace mlx::core
