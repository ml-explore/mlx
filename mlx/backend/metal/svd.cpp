// Copyright © 2026 Apple Inc.

#include "mlx/backend/metal/kernels/svd.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/primitives.h"

namespace mlx::core {

using namespace mlx::svd;

namespace {

array temporary(
    metal::CommandEncoder& enc,
    Shape shape,
    Dtype dtype = float32) {
  array tmp(std::move(shape), dtype, nullptr, {});
  tmp.set_data(allocator::malloc(tmp.nbytes()));
  enc.add_temporary(tmp);
  return tmp;
}

struct Buffer {
  array& data;
  size_t offset;
  Buffer(array& data, size_t offset = 0) : data(data), offset(offset) {}
};

void svd_bidiagonal(
    array& a,
    std::vector<array>& outputs,
    const Params& params,
    size_t batch,
    metal::Device& d,
    metal::CommandEncoder& enc) {
  const bool compute_uv = outputs.size() == 3;
  const int m = ceildiv(params.m, panel_size) * panel_size;
  const int n = ceildiv(params.n, panel_size) * panel_size;
  const std::array<int, 4> dims{m, n, a.shape(-2), a.shape(-1)};
  // Keep at least one matrix per chunk, even if it exceeds the scratch budget.
  constexpr int chunk_elements = 4096 * 4096;
  const int elements = m * (compute_uv ? m : n);
  const int chunk =
      std::min<size_t>(batch, std::max(1, chunk_elements / elements));
  auto exponent = temporary(enc, {chunk}, int32);
  auto work =
      temporary(enc, {chunk, std::max(reduction_size(m, n), 2 * n * n)});
  auto basis = temporary(enc, {chunk, m + n, n});
  auto bands = temporary(enc, {chunk, 2, n});
  auto poles = temporary(enc, {chunk, n, int(sizeof(Pole) / sizeof(float))});
  auto x = temporary(enc, {2, chunk, n, n});
  auto y = temporary(enc, {2, chunk, n, n});
  std::optional<array> extended;
  if (compute_uv && m != n) {
    extended = temporary(enc, {chunk, m, m});
  }

  // Kernels take inputs, outputs and one argument block, in that order.
  auto bind = [&](auto kernel,
                  auto args,
                  std::initializer_list<Buffer> in,
                  std::initializer_list<Buffer> out) {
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

  auto combine_name = "svd_combine";
  auto update_name = "svd_update";
#ifdef MLX_METAL_HAS_MPP
  if (d.mtl_device()->supportsFamily(MTL::GPUFamilyApple7)) {
    combine_name = "svd_combine_mpp";
    update_name = "svd_update_mpp";
  }
#endif
  const MTL::Size simd{simd_width, 1, 1};
  constexpr int max_threads = simd_width * simd_width;
  auto combine = d.get_kernel(combine_name);
  auto columns = d.get_kernel("svd_columns");
  auto rows = d.get_kernel("svd_rows");
  auto long_columns = m > max_threads * column_entries
      ? d.get_kernel("svd_columns_long")
      : columns;
  auto long_rows =
      n > max_threads * row_entries ? d.get_kernel("svd_rows_long") : rows;

  for (size_t start = 0; start < batch; start += chunk) {
    const size_t size = std::min<size_t>(chunk, batch - start);
    const MTL::Size per_column{size_t(n), size, 1};
    const size_t offset = start * params.n * sizeof(float);
    Buffer input{a, offset * params.m};
    bind(
        d.get_kernel("svd_exponent"), params.m * params.n, {input}, {exponent});
    enc.dispatch_threadgroups({size, 1, 1}, {max_threads, 1, 1});
    bind(d.get_kernel("svd_prepare"), dims, {input, exponent}, {work, basis});
    enc.dispatch_threads(
        {size_t(n), size_t(m), size}, {simd_width, fragment_size, 1});

    // Alternate left and right reflectors to form the bidiagonal matrix.
    for (int t = 0; t < 2 * n - 1; ++t) {
      bool row = t % 2;
      int j = t / 2 + 1;
      int length = (row ? n : m) - (t + 1) / 2;
      int entries = row ? row_entries : column_entries;
      int groups = row ? m / 4 - j / 4 : std::max(1, n - j);
      int threads = simd_width * ceildiv(length, simd_width * entries);
      auto kernel = row ? rows : columns;
      if (threads > max_threads) {
        kernel = row ? long_rows : long_columns;
        threads = max_threads;
      }
      bind(kernel, std::array{m, n, t}, {}, {work, basis, bands});
      enc.dispatch_threadgroups(
          {size_t(groups), size, 1}, {size_t(threads), 1, 1});
    }

    // Merge adjacent blocks and double their width at each step.
    const size_t right_offset = size * n * n * sizeof(float);
    auto& coeff = work;
    for (int h = 2; h / 2 < n; h *= 2) {
      std::array args{n, h};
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
      auto& out = h == 2 ? x : coeff;
      bind(d.get_kernel("svd_merge"), args, {poles, bands}, {out});
      enc.dispatch_threadgroups(per_column, simd);
      if (h > 2) {
        int tile = std::min(h, panel_size);
        bind(combine, args, {coeff, x}, {y});
        enc.dispatch_threadgroups(
            {size_t(h / tile), size_t(n / tile), 2 * size}, simd);
        std::swap(x, y);
      }
    }

    auto& left = extended ? *extended : x;
    if (compute_uv) {
      if (m != n) {
        bind(d.get_kernel("svd_extend"), dims, {x}, {left});
        enc.dispatch_threads(
            {size_t(m), size_t(m), size}, {simd_width, fragment_size, 1});
      }

      // Equal sizes share one dispatch for both sets of vectors.
      size_t count = m == n ? 2 * size : size;
      auto project = d.get_kernel("svd_project");
      auto solve = d.get_kernel("svd_solve");
      auto update = d.get_kernel(update_name);
      auto& proj = work;
      auto apply = [&](int dim, Buffer vectors, Buffer panel) {
        for (int k = n - panel_size; k >= 0; k -= panel_size) {
          std::array args{dim, k, n};
          bind(project, args, {vectors, panel}, {proj});
          enc.dispatch_threadgroups(
              {size_t((dim + panel_size) / fragment_size), count, 1},
              {panel_threads, 1, 1});
          bind(solve, dim, {}, {proj});
          enc.dispatch_threadgroups({size_t(dim), count, 1}, simd);
          bind(update, args, {proj, panel}, {vectors});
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
  for (auto& out : outputs) {
    out.set_data(allocator::malloc(out.nbytes()));
  }
  auto a = inputs[0];
  if (a.size() == 0) {
    return;
  }

  auto& s = stream();
  auto& d = metal::device(s.device);
  auto& enc = metal::get_command_encoder(s);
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
  size_t bytes = (size_t(m) * n * a.itemsize() + 15) & ~size_t(15);
  auto capacity = d.mtl_device()->maxThreadgroupMemoryLength();
  bool local = bytes + kernel->staticThreadgroupMemoryLength() <= capacity &&
      (compute_uv_ ? m : n) <= max_columns;
  if (!local) {
    kernel = d.get_kernel("svd_global" + suffix);
  }

  enc.set_compute_pipeline_state(kernel);
  enc.set_bytes(params, 0);
  enc.set_input_array(a, 5);
  enc.set_output_array(values, 6);
  if (compute_uv_) {
    enc.set_output_array(outputs[params.wide ? 2 : 0], 3);
    enc.set_output_array(outputs[params.wide ? 0 : 2], 7);
  }
  if (local) {
    const auto grid = get_2d_grid_dims(values.shape(), values.strides(), n);
    enc.set_threadgroup_memory_length(bytes, 0);
    auto threads =
        std::min(pairs * simd_width, kernel->maxTotalThreadsPerThreadgroup());
    enc.dispatch_threadgroups({1, grid.width, grid.height}, {threads, 1, 1});
    return;
  }

  auto shape = values.shape();
  shape.push_back(sizeof(Column) / sizeof(uint32_t));
  auto cols = temporary(enc, shape, uint32);
  shape.pop_back();
  shape.back() = sizeof(State) / sizeof(uint32_t);
  auto state = temporary(enc, shape, uint32);
  auto work = temporary(enc, a.shape(), a.dtype());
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

} // namespace mlx::core
