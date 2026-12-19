// Copyright © 2026 Apple Inc.

#include <algorithm>
#include <array>

#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/matmul.h"
#include "mlx/primitives.h"

namespace mlx::core {

void QRF::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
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
  int m = input.shape(-2);
  int n = input.shape(-1);
  int k = std::min(m, n);
  size_t batch = input.size() / m / n;
  constexpr int block = 32;
  bool small = std::max(m, n) <= block;

  // Store the columns of A and Q contiguously.
  auto a = contiguous_copy_gpu(swapaxes_in_eval(input, -1, -2), s);
  enc.add_temporary(a);
  auto shape = q.shape();
  std::swap(shape[shape.size() - 2], shape.back());
  array qt(allocator::malloc(q.nbytes()), std::move(shape), float32);
  q.copy_shared_buffer(swapaxes_in_eval(qt, -1, -2));

  auto workspace = [&](int cols, int rows) {
    array t({int(batch), cols, rows}, float32, nullptr, {});
    t.set_data(allocator::malloc(t.nbytes()));
    enc.add_temporary(t);
    return t;
  };
  auto tau = workspace(1, k);

  auto factor = [&](int start, int width) {
    enc.set_compute_pipeline_state(d.get_kernel("qr_panel"));
    enc.set_output_array(a, 0);
    enc.set_output_array(tau, 1);
    enc.set_bytes(std::array{m, n, start, width}, 2);
    enc.dispatch_threadgroups({batch, 1, 1}, {small ? 32ul : 1024ul, 1, 1});
  };
  auto unpack = [&]() {
    enc.set_compute_pipeline_state(d.get_kernel("qr_unpack"));
    enc.set_input_array(a, 0);
    enc.set_output_array(qt, 1);
    enc.set_output_array(r, 2);
    enc.set_input_array(tau, 3);
    enc.set_bytes(std::array{m, n}, 4);
    enc.dispatch_threads(
        {size_t(std::max({m, n, 32})), size_t(k), batch}, {32, 8, 1});
  };

  if (small) {
    factor(0, n);
    unpack();
    return;
  }

  int max_width = std::min(k, block);
  auto v = workspace(max_width, m);
  auto w = workspace(max_width, m);
  auto proj = workspace(n, max_width);
  auto apply = [&](int start, int width, bool form_q) {
    int rows = m - start;
    size_t threads = std::min(1024, (rows + 31) / 32 * 32);
    enc.set_compute_pipeline_state(d.get_kernel("qr_block"));
    enc.set_input_array(a, 0);
    enc.set_input_array(tau, 1);
    enc.set_output_array(v, 2);
    enc.set_output_array(w, 3);
    enc.set_bytes(std::array{m, n, start, width}, 4);
    enc.dispatch_threadgroups({batch * width, 1, 1}, {threads, 1, 1});

    // Apply I - V W^T to A, or I - W V^T to Q, in column-major order.
    int first = form_q ? start : start + width;
    int total = form_q ? k : n;
    int cols = total - first;
    int64_t stride = int64_t(total) * m;
    int64_t vs = int64_t(width) * rows;
    int64_t ps = int64_t(cols) * width;
    array tile({int(batch), cols, rows}, float32, nullptr, {});
    tile.copy_shared_buffer(
        form_q ? qt : a,
        {stride, m, 1},
        {false, false, false},
        tile.size(),
        int64_t(first) * m + start);
    std::vector<array> copies;
    // clang-format off
    steel_matmul_regular(
        s, d, tile, form_q ? v : w, proj, cols, width, rows, batch,
        m, rows, width, false, true, copies, {1}, {0}, stride, vs, ps);
    steel_matmul_regular_axpby(
        s, d, proj, form_q ? w : v, tile, tile, cols, rows, width, batch,
        width, rows, m, false, false, copies, {1}, {0}, ps, vs, stride, stride,
        -1.0f, 1.0f);
    // clang-format on
  };

  for (int start = 0; start < k; start += block) {
    int width = std::min(block, k - start);
    factor(start, width);
    if (start + width < n) {
      apply(start, width, false);
    }
  }

  unpack();
  // Form reduced Q by applying the panels to the identity in reverse order.
  for (int start = (k - 1) / block * block; start >= 0; start -= block) {
    apply(start, std::min(block, k - start), true);
  }
}

} // namespace mlx::core
