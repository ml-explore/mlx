// Copyright © 2026 Apple Inc.

#include <algorithm>
#include <array>

#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/kernels/qr.h"
#include "mlx/backend/metal/kernels/svd.h"
#include "mlx/backend/metal/kernels/tri_inv.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/primitives.h"

namespace mlx::core {

void QRF::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  using namespace mlx::qr;
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& enc = metal::get_command_encoder(s);

  const auto& input = inputs[0];
  auto& q = outputs[0];
  auto& r = outputs[1];
  r.set_data(enc.malloc(r.nbytes()));
  if (input.size() == 0) {
    q.set_data(allocator::malloc(0));
    return;
  }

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
  array qt(enc.malloc(q.nbytes()), std::move(shape), float32);
  q.copy_shared_buffer(swapaxes_in_eval(qt, -1, -2));

  auto workspace = [&](int cols, int rows) {
    return scratch_alloc(
        {static_cast<int>(capacity), cols, rows}, float32, enc);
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

namespace {

struct Buffer {
  array& data;
  size_t offset;
  Buffer(array& data, size_t offset = 0) : data(data), offset(offset) {}
};
using Buffers = std::initializer_list<Buffer>;

void svd_bidiagonal(
    array& a,
    std::vector<array>& outputs,
    const svd::Params& params,
    size_t batch,
    metal::Device& d,
    metal::CommandEncoder& enc) {
  using namespace mlx::svd;
  const bool compute_uv = outputs.size() == 3;
  const int m = ceildiv(params.m, panel_size) * panel_size;
  const int n = ceildiv(params.n, panel_size) * panel_size;
  const std::array dims{m, n, a.shape(-2), a.shape(-1)};
  const int elements = m * (compute_uv ? m : n);
  const int chunk = std::clamp<size_t>(chunk_elements / elements, 1, batch);
  array exponent = scratch_alloc({chunk}, int32, enc);
  array work = scratch_alloc(
      {chunk, std::max(reduction_size(m, n), 2 * n * n)}, float32, enc);
  array basis = scratch_alloc({chunk, m + n, n}, float32, enc);
  array bands = scratch_alloc({chunk, 2, n}, float32, enc);
  array poles = scratch_alloc(
      {chunk, n, int(sizeof(Pole) / sizeof(float))}, float32, enc);
  array x = scratch_alloc({2, chunk, n, n}, float32, enc);
  array y = scratch_alloc({2, chunk, n, n}, float32, enc);
  array extended =
      compute_uv && m != n ? scratch_alloc({chunk, m, m}, float32, enc) : x;

  // Kernels take inputs, outputs and one argument block, in that order.
  auto bind = [&](auto kernel, auto args, Buffers in, Buffers out) {
    enc.set_compute_pipeline_state(kernel);
    int i = 0;
    for (auto& [buf, offset] : in) {
      enc.set_input_array(buf, i++, offset);
    }
    for (auto& [buf, offset] : out) {
      enc.set_output_array(buf, i++, offset);
    }
    enc.set_bytes(args, i);
  };

  const MTL::Size simd{simd_width, 1, 1};
  const MTL::Size tile{simd_width, fragment_size, 1};
  auto combine = d.get_kernel("svd_combine");
  auto columns = d.get_kernel("svd_columns");
  auto rows = d.get_kernel("svd_rows");

  for (size_t start = 0; start < batch; start += chunk) {
    const size_t size = std::min<size_t>(chunk, batch - start);
    const size_t offset = start * params.n * sizeof(float);
    Buffer input{a, offset * params.m};
    bind(
        d.get_kernel("svd_exponent"), params.m * params.n, {input}, {exponent});
    enc.dispatch_threadgroups({size, 1, 1}, {max_threads, 1, 1});
    bind(d.get_kernel("svd_prepare"), dims, {input, exponent}, {work, basis});
    enc.dispatch_threads({size_t(n), size_t(m), size}, tile);

    // Alternate left and right reflectors to form the bidiagonal matrix.
    for (int t = 0; t < 2 * n - 1; ++t) {
      bool row = t % 2;
      int k = (t + 1) / 2;
      size_t groups =
          row ? m / row_width - k / row_width : std::max(1, n - k - 1);
      int entries = row ? row_entries : column_entries;
      size_t threads =
          simd_width * ceildiv((row ? n : m) - k, simd_width * entries);
      auto kernel = row ? rows : columns;
      if (threads > max_threads) {
        kernel = d.get_kernel(row ? "svd_rows_long" : "svd_columns_long");
        threads = max_threads;
      }
      bind(kernel, std::array{m, n, t}, {}, {work, basis, bands});
      enc.dispatch_threadgroups({groups, size, 1}, {threads, 1, 1});
    }

    // Merge adjacent blocks and double their width at each step.
    const size_t right_offset = size * n * n * sizeof(float);
    for (int h = 2; h / 2 < n; h *= 2) {
      std::array args{n, h};
      // A trailing block without a sibling keeps its poles and vectors.
      int tail = n % h;
      const MTL::Size per_column{size_t(tail <= h / 2 ? n - tail : n), size, 1};
      bind(
          d.get_kernel("svd_poles"), args, {bands, {x, right_offset}}, {poles});
      enc.dispatch_threads(per_column, simd);
      bind(d.get_kernel("svd_roots"), args, {}, {poles});
      enc.dispatch_threadgroups(per_column, simd);
      if (!compute_uv && h >= n) {
        break;
      }
      bind(d.get_kernel("svd_weights"), args, {}, {poles});
      enc.dispatch_threadgroups(per_column, simd);
      bind(
          d.get_kernel("svd_merge"), args, {poles, bands}, {h == 2 ? x : work});
      enc.dispatch_threadgroups(per_column, simd);
      if (h > 2) {
        int width = std::min(h, panel_size);
        bind(combine, args, {work, x}, {y});
        enc.dispatch_threadgroups(
            {size_t(h / width), size_t(n / width), 2 * size}, simd);
        std::swap(x, y);
      }
    }

    auto& left = m == n ? x : extended;
    if (compute_uv) {
      if (m != n) {
        bind(d.get_kernel("svd_extend"), dims, {x}, {left});
        enc.dispatch_threads({size_t(m), size_t(m), size}, tile);
      }

      // Equal sizes share one dispatch for both sets of vectors.
      size_t count = m == n ? 2 * size : size;
      auto project = d.get_kernel("svd_project");
      auto solve = d.get_kernel("svd_solve");
      auto update = d.get_kernel("svd_update");
      auto apply = [&](int dim, Buffer vectors, Buffer panel) {
        for (int k = n - panel_size; k >= 0; k -= panel_size) {
          std::array args{dim, k, n};
          bind(project, args, {vectors, panel}, {work});
          enc.dispatch_threadgroups(
              {size_t((dim + panel_size) / fragment_size), count, 1},
              {panel_threads, 1, 1});
          bind(solve, dim, {}, {work});
          enc.dispatch_threadgroups({size_t(dim), count, 1}, simd);
          bind(update, args, {work, panel}, {vectors});
          enc.dispatch_threadgroups(
              {size_t((dim - k) / panel_size), size_t(dim / panel_size), count},
              simd);
        }
      };
      apply(m, left, basis);
      if (m != n) {
        apply(n, {x, right_offset}, {basis, size * m * n * sizeof(float)});
      }
    }

    auto result = d.get_kernel(compute_uv ? "svd_result" : "svd_values");
    Buffer values{outputs[compute_uv ? 1 : 0], offset};
    bind(result, dims, {poles, exponent}, {values});
    if (compute_uv) {
      enc.set_input_array(left, 4);
      enc.set_input_array(x, 5, right_offset);
      auto& u = outputs[params.wide ? 2 : 0];
      auto& vt = outputs[params.wide ? 0 : 2];
      enc.set_output_array(u, 6, start * params.m * params.m * sizeof(float));
      enc.set_output_array(vt, 7, offset * params.n);
    }
    enc.dispatch_threadgroups(
        {size_t(compute_uv ? params.m : params.n), size, 1}, simd);
  }
}
} // namespace

void SVD::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  using namespace mlx::svd;
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& enc = metal::get_command_encoder(s);

  for (auto& out : outputs) {
    out.set_data(enc.malloc(out.nbytes()));
  }
  auto a = inputs[0];
  if (a.size() == 0) {
    return;
  }

  if (!a.flags().row_contiguous) {
    a = contiguous_copy_gpu(a, s);
    enc.add_temporary(a);
  }

  const auto [n, m] = std::minmax({a.shape(-2), a.shape(-1)});
  const Params params{m, n, a.shape(-2) < a.shape(-1)};
  auto& values = outputs[compute_uv_ ? 1 : 0];
  const size_t batch = values.size() / n;
  // Two padded factors must fit in the reduction kernels' 32-bit indices.
  const int64_t padded = int64_t(m) + panel_size - 1;
  const int64_t extent = compute_uv_ ? padded : int64_t(n) + panel_size - 1;
  if (a.dtype() == float32 && n >= max_columns &&
      padded * extent <= INT_MAX / 2) {
    svd_bidiagonal(a, outputs, params, batch, d, enc);
    return;
  }

  const std::string suffix = (compute_uv_ ? "_" : "_vals_") + type_to_name(a);
  const size_t pairs = (size_t(n) + 1) / 2;
  auto kernel = d.get_kernel("svd" + suffix);
  const size_t bytes =
      ceildiv(size_t(m) * n * a.itemsize(), threadgroup_alignment) *
      threadgroup_alignment;
  auto capacity = d.mtl_device()->maxThreadgroupMemoryLength();
  bool local = bytes + kernel->staticThreadgroupMemoryLength() <= capacity &&
      (compute_uv_ ? m : n) <= max_columns;

  enc.set_bytes(params, 0);
  enc.set_input_array(a, 5);
  enc.set_output_array(values, 6);
  if (compute_uv_) {
    enc.set_output_array(outputs[params.wide ? 2 : 0], 3);
    enc.set_output_array(outputs[params.wide ? 0 : 2], 7);
  }
  if (local) {
    enc.set_compute_pipeline_state(kernel);
    const auto grid = get_2d_grid_dims(values.shape(), values.strides(), n);
    enc.set_threadgroup_memory_length(bytes, 0);
    auto threads =
        std::min(pairs * simd_width, kernel->maxTotalThreadsPerThreadgroup());
    enc.dispatch_threadgroups({1, grid.width, grid.height}, {threads, 1, 1});
    return;
  }

  kernel = d.get_kernel("svd_global" + suffix);
  enc.set_compute_pipeline_state(kernel);
  auto shape = values.shape();
  shape.push_back(sizeof(Column) / sizeof(uint32_t));
  array cols = scratch_alloc(shape, uint32, enc);
  shape.pop_back();
  shape.back() = sizeof(State) / sizeof(uint32_t);
  array state = scratch_alloc(shape, uint32, enc);
  array work = scratch_alloc(a.shape(), a.dtype(), enc);
  enc.set_output_array(state, 1);
  enc.set_output_array(work, 2);
  enc.set_output_array(cols, 4);
  enc.set_bytes(false, 8);
  MTL::Size threads{kernel->maxTotalThreadsPerThreadgroup(), 1, 1};
  enc.dispatch_threadgroups({1, batch, 1}, threads);

  // Keep params, state, work and left bound across rounds.
  if (n > 1) {
    enc.set_compute_pipeline_state(d.get_kernel("svd_rotate" + suffix));
    for (unsigned sweep = 0; sweep < max_sweeps; ++sweep) {
      enc.set_bytes(sweep, 4);
      for (unsigned round = 0; round < 2 * pairs - 1; ++round) {
        enc.barrier();
        enc.set_bytes(round, 5);
        enc.dispatch_threadgroups({pairs, batch, 1}, {simd_width, 1, 1});
      }
    }
  }
  enc.set_compute_pipeline_state(kernel);
  enc.set_output_array(cols, 4);
  enc.set_input_array(a, 5);
  enc.set_bytes(true, 8);
  enc.dispatch_threadgroups({1, batch, 1}, threads);
  if (compute_uv_) {
    enc.set_compute_pipeline_state(
        d.get_kernel("svd_complete_" + type_to_name(a)));
    for (int k = 0; k <= n; ++k) {
      enc.barrier();
      enc.set_bytes(k, 5);
      enc.dispatch_threadgroups({size_t(m), batch, 1}, {simd_width, 1, 1});
    }
  }
  enc.barrier();
}

void Inverse::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& enc = metal::get_command_encoder(s);
  out.set_data(enc.malloc(out.nbytes()));
  if (out.size() == 0) {
    return;
  }

  array a = inputs[0];
  if (!a.flags().row_contiguous) {
    a = contiguous_copy_gpu(a, s);
    enc.add_temporary(a);
  }

  using mlx::tri_inv::block;
  const int n = a.shape(-1);
  const size_t batch = a.size() / n / n;
  const size_t tiles = ceildiv(n, block);
  auto dispatch = [&](auto kernel, size_t cols, size_t rows, size_t simds = 1) {
    enc.set_compute_pipeline_state(kernel);
    for (size_t base = 0; base < batch; base += UINT32_MAX) {
      const size_t count = std::min<size_t>(batch - base, UINT32_MAX);
      const size_t offset = base * n * n * sizeof(float);
      enc.set_input_array(a, 0, offset);
      enc.set_output_array(out, 1, offset);
      enc.dispatch_threadgroups({cols, rows, count}, {block * simds, 1, 1});
    }
  };

  enc.set_bytes(n, 2);
  enc.set_bytes(upper_, 3);
  dispatch(d.get_kernel("tri_inv_solve"), tiles, tiles);
  if (tiles > 1) {
    // Use smaller tiles when even the last merge has few simdgroups.
    const bool small = tiles <= block;
    const int width = small ? tri_inv::small_tile : block;
    auto left = d.get_kernel(small ? "tri_inv_left_small" : "tri_inv_left");
    auto right = d.get_kernel(small ? "tri_inv_right_small" : "tri_inv_right");
    // Merge adjacent diagonal inverses in parallel, doubling their size.
    for (int k = block; k < n; k *= 2) {
      enc.set_bytes(k, 4);
      const size_t cols = k / width;
      const size_t rows = ceildiv(n, 2 * k) * cols;
      dispatch(right, cols, rows);
      dispatch(left, cols, rows);
    }
    dispatch(d.get_kernel("tri_inv_finish"), tiles, tiles);
  }
  if (!tri_) {
    // One simdgroup per row of the 8x8 matrix fragment.
    constexpr int rows = 8;
    dispatch(d.get_kernel("getri"), ceildiv(n, rows), 1, rows);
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

void LUF::eval_gpu(
    const std::vector<array>& inputs,
    std::vector<array>& outputs) {
  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& enc = metal::get_command_encoder(s);
  const auto& a = inputs[0];
  auto& lu = outputs[0];
  auto& pivots = outputs[1];
  auto& indices = outputs[2];
  lu.set_data(enc.malloc(lu.nbytes()));
  pivots.set_data(enc.malloc(pivots.nbytes()));
  indices.set_data(enc.malloc(indices.nbytes()));
  if (indices.size() == 0) {
    return;
  }

  const int m = a.shape(-2);
  const int n = a.shape(-1);
  auto input = a;
  if (n > 0 && !a.flags().row_contiguous) {
    input = contiguous_copy_gpu(a, s);
    enc.add_temporary(input);
  }
  constexpr int block = 16;
  const int k = std::min(m, n);
  const int longest = std::max(m, n);
  const size_t count = indices.size() / m;
  const size_t capacity = std::min<size_t>(count, INT_MAX);
  const size_t threads = ceildiv(longest, 32) * 32;
  // A lower thread limit leaves more registers per thread on smaller panels.
  auto small = d.get_kernel(threads <= 512 ? "lu_small" : "lu_small_1024");
  const bool single = threads <= small->maxTotalThreadsPerThreadgroup();

  for (size_t base = 0; base < count; base += capacity) {
    const size_t batch = std::min(count - base, capacity);
    const size_t a_offset = base * m * n * sizeof(float);
    const size_t p_offset = base * k * sizeof(uint32_t);
    const size_t i_offset = base * m * sizeof(uint32_t);
    // An m x 0 matrix still has an identity permutation.
    if (n == 0) {
      enc.set_compute_pipeline_state(d.get_kernel("lu_identity"));
      enc.set_output_array(indices, 0, i_offset);
      enc.dispatch_threads({static_cast<size_t>(m), 1, batch}, {256, 1, 1});
      continue;
    }
    if (single) {
      enc.set_compute_pipeline_state(small);
      enc.set_output_array(lu, 0, a_offset);
      enc.set_output_array(pivots, 1, p_offset);
      enc.set_output_array(indices, 2, i_offset);
      enc.set_input_array(input, 3, a_offset);
      enc.set_bytes(std::array{m, n}, 4);
      enc.dispatch_threadgroups({1, 1, batch}, {threads, 1, 1});
      continue;
    }
    // Larger matrices share a panel across separate solve and update grids.
    array scales = scratch_alloc({static_cast<int>(batch), n}, float32, enc);
    enc.set_compute_pipeline_state(d.get_kernel("lu_prepare"));
    enc.set_input_array(input, 0, a_offset);
    enc.set_output_array(lu, 1, a_offset);
    enc.set_output_array(scales, 2);
    enc.set_bytes(std::array{m, n}, 3);
    enc.dispatch_threadgroups({ceildiv(n, 128), 1, batch}, {128, 1, 1});

    auto panel = d.get_kernel("lu_panel");
    const size_t groups = panel->maxTotalThreadsPerThreadgroup() / 32;
    auto solve = d.get_kernel("lu_solve");
    auto update = d.get_kernel("lu_update");
    for (int start = 0; start < k;) {
      int width = std::min(block, k - start), next = start + width;
      size_t nt = std::min(groups, ceildiv(m - start, 32)) * 32;
      enc.set_compute_pipeline_state(panel);
      enc.set_output_array(lu, 0, a_offset);
      enc.set_output_array(pivots, 1, p_offset);
      enc.set_bytes(std::array{m, n, start, width}, 2);
      enc.dispatch_threadgroups({1, 1, batch}, {nt, 1, 1});

      if (n > width) {
        enc.set_compute_pipeline_state(solve);
        enc.set_output_array(lu, 0, a_offset);
        enc.set_input_array(pivots, 1, p_offset);
        enc.set_output_array(scales, 3);
        enc.dispatch_threadgroups(
            {ceildiv(n - width, block * block), 1, batch},
            {block * block, 1, 1});
      }
      if (next < k) {
        enc.set_compute_pipeline_state(update);
        enc.set_output_array(lu, 0, a_offset);
        enc.dispatch_threadgroups(
            {ceildiv(n - next, block), ceildiv(m - next, block), batch},
            {32, 1, 1});
      }
      start = next;
    }

    enc.set_compute_pipeline_state(d.get_kernel("lu_finish"));
    enc.set_output_array(lu, 0, a_offset);
    enc.set_input_array(pivots, 1, p_offset);
    enc.set_output_array(indices, 2, i_offset);
    enc.set_input_array(scales, 3);
    enc.set_bytes(std::array{m, n}, 4);
    enc.dispatch_threadgroups({ceildiv(longest, 256), 1, batch}, {256, 1, 1});
  }
}

} // namespace mlx::core
