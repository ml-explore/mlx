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

void svd_bidiagonal(
    const array& a,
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

  const MTL::Size simd{simd_width, 1, 1};
  for (size_t start = 0; start < batch; start += chunk) {
    const size_t size = std::min<size_t>(chunk, batch - start);
    const MTL::Size per_column{size_t(n), size, 1};
    const size_t input_offset = start * params.m * params.n * sizeof(float);
    const size_t values_offset = start * params.n * sizeof(float);
    enc.set_compute_pipeline_state(d.get_kernel("svd_exponent"));
    enc.set_input_array(a, 0, input_offset);
    enc.set_output_array(exponent, 1);
    enc.set_bytes(params.m * params.n, 2);
    enc.dispatch_threadgroups({size, 1, 1}, {simd_width * simd_width, 1, 1});

    enc.set_compute_pipeline_state(d.get_kernel("svd_prepare"));
    enc.set_input_array(a, 0, input_offset);
    enc.set_input_array(exponent, 1);
    enc.set_output_array(work, 2);
    enc.set_output_array(basis, 3);
    enc.set_bytes(dims, 4);
    enc.dispatch_threads(
        {size_t(n), size_t(m), size}, {simd_width, fragment_size, 1});

    // Alternate left and right reflectors to form the bidiagonal matrix.
    auto columns = d.get_kernel("svd_columns");
    auto rows = d.get_kernel("svd_rows");
    constexpr int max_threads = simd_width * simd_width;
    auto long_columns = m > max_threads * column_entries
        ? d.get_kernel("svd_columns_long")
        : columns;
    auto long_rows =
        n > max_threads * row_entries ? d.get_kernel("svd_rows_long") : rows;
    for (int t = 0; t < 2 * n - 1; ++t) {
      const bool row = t % 2;
      const int j = t / 2 + 1;
      const int length = (row ? n : m) - (t + 1) / 2;
      const int entries = row ? row_entries : column_entries;
      const bool reload = length > max_threads * entries;
      auto kernel = row ? rows : columns;
      if (reload) {
        kernel = row ? long_rows : long_columns;
      }
      enc.set_compute_pipeline_state(kernel);
      enc.set_output_array(work, 0);
      enc.set_output_array(basis, 1);
      enc.set_output_array(bands, 2);
      enc.set_bytes(std::array{m, n, t}, 3);
      const size_t threads = reload
          ? max_threads
          : simd_width * ceildiv(length, simd_width * entries);
      const size_t groups = row ? m / 4 - j / 4 : std::max(1, n - j);
      enc.dispatch_threadgroups({groups, size, 1}, {threads, 1, 1});
    }

    // Merge adjacent blocks and double their width at each step.
    auto combine = d.get_kernel("svd_combine");
    auto combine_panels = combine;
    auto update_name = "svd_update";
#ifdef MLX_METAL_HAS_MPP
    // Some virtual GPUs cannot compile MPP kernels.
    if (d.mtl_device()->supportsFamily(MTL::GPUFamilyApple7)) {
      combine_panels = d.get_kernel("svd_combine_mpp");
      update_name = "svd_update_mpp";
    }
#endif
    // Store all left factors before the right factors.
    const size_t right_offset = size * n * n * sizeof(float);
    auto& coeff = work;
    for (int h = 2; h / 2 < n; h *= 2) {
      std::array<int, 2> args{n, h};
      enc.set_compute_pipeline_state(d.get_kernel("svd_poles"));
      enc.set_input_array(bands, 0);
      enc.set_input_array(x, 1, right_offset);
      enc.set_output_array(poles, 2);
      enc.set_bytes(args, 3);
      enc.dispatch_threads(per_column, simd);
      enc.set_compute_pipeline_state(d.get_kernel("svd_roots"));
      enc.set_output_array(poles, 0);
      enc.set_bytes(args, 1);
      enc.dispatch_threadgroups(per_column, simd);
      if (!compute_uv && h >= n) {
        break;
      }
      enc.set_compute_pipeline_state(d.get_kernel("svd_weights"));
      enc.set_output_array(poles, 0);
      enc.set_bytes(args, 1);
      enc.dispatch_threadgroups(per_column, simd);
      enc.set_compute_pipeline_state(d.get_kernel("svd_merge"));
      enc.set_input_array(poles, 0);
      enc.set_output_array(h == 2 ? x : coeff, 1);
      enc.set_input_array(bands, 2);
      enc.set_bytes(args, 3);
      enc.dispatch_threadgroups(per_column, simd);
      if (h > 2) {
        int tile =
            h >= 2 * panel_size ? panel_size : std::min(fragment_size, h);
        enc.set_compute_pipeline_state(
            tile == panel_size ? combine_panels : combine);
        enc.set_input_array(x, 0);
        enc.set_input_array(coeff, 1);
        enc.set_output_array(y, 2);
        enc.set_bytes(args, 3);
        enc.dispatch_threadgroups(
            {size_t(h / tile), size_t(n / tile), 2 * size}, simd);
        std::swap(x, y);
      }
    }

    if (!compute_uv) {
      enc.set_compute_pipeline_state(d.get_kernel("svd_values"));
      enc.set_input_array(poles, 0);
      enc.set_input_array(exponent, 1);
      enc.set_bytes(dims, 2);
      enc.set_output_array(outputs[0], 3, values_offset);
      enc.dispatch_threadgroups({size_t(params.n), size, 1}, simd);
      continue;
    }

    // Extend the left singular vectors with an identity matrix.
    auto& left = m == n ? x : *extended;
    if (m != n) {
      enc.set_compute_pipeline_state(d.get_kernel("svd_extend"));
      enc.set_input_array(x, 0);
      enc.set_output_array(left, 1);
      enc.set_bytes(dims, 2);
      enc.dispatch_threads(
          {size_t(m), size_t(m), size}, {simd_width, fragment_size, 1});
    }

    // Apply panels to both sets of singular vectors in reverse order.
    auto& proj = work;
    auto project = d.get_kernel("svd_project");
    auto solve = d.get_kernel("svd_solve");
    auto update = d.get_kernel(update_name);
    // Equal sizes share one dispatch for both factors.
    const size_t count = m == n ? 2 * size : size;
    auto apply = [&](bool right) {
      auto& vectors = right ? x : left;
      const int dim = right ? n : m;
      const size_t offset = right ? right_offset : 0;
      const size_t basis_offset = right ? size * m * n * sizeof(float) : 0;
      for (int k = n - panel_size; k >= 0; k -= panel_size) {
        std::array<int, 3> args{dim, k, n};
        enc.set_compute_pipeline_state(project);
        enc.set_input_array(vectors, 0, offset);
        enc.set_input_array(basis, 1, basis_offset);
        enc.set_output_array(proj, 2);
        enc.set_bytes(args, 3);
        enc.dispatch_threadgroups(
            {size_t((dim + panel_size) / fragment_size), count, 1},
            {panel_threads, 1, 1});
        enc.set_compute_pipeline_state(solve);
        enc.set_output_array(proj, 0);
        enc.set_bytes(dim, 1);
        enc.dispatch_threadgroups({size_t(dim), count, 1}, simd);
        enc.set_compute_pipeline_state(update);
        enc.set_output_array(vectors, 0, offset);
        enc.set_input_array(basis, 1, basis_offset);
        enc.set_input_array(proj, 2);
        enc.set_bytes(args, 3);
        enc.dispatch_threadgroups(
            {size_t((dim - k) / panel_size), size_t(dim / panel_size), count},
            simd);
      }
    };
    apply(false);
    if (m != n) {
      apply(true);
    }

    enc.set_compute_pipeline_state(d.get_kernel("svd_result"));
    enc.set_input_array(poles, 0);
    enc.set_input_array(exponent, 1);
    enc.set_bytes(dims, 2);
    enc.set_output_array(outputs[1], 3, values_offset);
    enc.set_input_array(left, 4);
    enc.set_input_array(x, 5, right_offset);
    enc.set_output_array(
        outputs[params.wide ? 2 : 0],
        6,
        start * params.m * params.m * sizeof(float));
    enc.set_output_array(
        outputs[params.wide ? 0 : 2],
        7,
        start * params.n * params.n * sizeof(float));
    enc.dispatch_threadgroups({size_t(params.m), size, 1}, simd);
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
  auto bind_outputs = [&](int idx) {
    enc.set_output_array(values, idx);
    if (compute_uv_) {
      enc.set_output_array(outputs[params.wide ? 2 : 0], idx + 1);
      enc.set_output_array(outputs[params.wide ? 0 : 2], idx + 2);
    }
  };

  // Keep a small matrix and, if possible, both factors in threadgroup memory.
  const size_t pairs = (size_t(n) + 1) / 2;
  auto kernel = d.get_kernel("svd" + suffix);
  const size_t capacity = (d.mtl_device()->maxThreadgroupMemoryLength() -
                           kernel->staticThreadgroupMemoryLength()) &
      ~size_t(15);
  size_t bytes = size_t(m) * (compute_uv_ ? m : n) * a.itemsize();
  if (bytes <= capacity && (compute_uv_ ? m : n) <= max_columns) {
    const size_t v_bytes = size_t(n) * n * a.itemsize();
    const bool stage_v = compute_uv_ && bytes + v_bytes <= capacity;
    if (stage_v) {
      bytes += v_bytes;
    }
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(a, 0);
    enc.set_bytes(params, 1);
    enc.set_bytes(stage_v, 2);
    bind_outputs(3);
    enc.set_threadgroup_memory_length((bytes + 15) & ~size_t(15), 0);
    size_t threads =
        std::min(pairs * simd_width, kernel->maxTotalThreadsPerThreadgroup());
    const auto grid = get_2d_grid_dims(values.shape(), values.strides(), n);
    enc.dispatch_threadgroups({1, grid.width, grid.height}, {threads, 1, 1});
    return;
  }

  auto work = temporary(enc, a.shape(), a.dtype());
  auto state_shape = values.shape();
  state_shape.back() = sizeof(State) / sizeof(uint32_t);
  auto state = temporary(enc, state_shape, uint32);
  auto norms = temporary(enc, values.shape(), float32);
  std::optional<array> v, order;
  if (compute_uv_) {
    v = temporary(enc, outputs[params.wide ? 0 : 2].shape(), a.dtype());
    order = temporary(enc, values.shape(), uint32);
  }

  auto bind_work = [&](const std::string& name) {
    auto kernel = d.get_kernel(name + suffix);
    enc.set_compute_pipeline_state(kernel);
    enc.set_bytes(params, 0);
    enc.set_output_array(state, 1);
    enc.set_output_array(work, 2);
    if (compute_uv_) {
      enc.set_output_array(*v, 3);
    }
    return MTL::Size(kernel->maxTotalThreadsPerThreadgroup(), 1, 1);
  };
  const MTL::Size per_matrix{1, batch, 1};
  auto init_threads = bind_work("svd_init");
  enc.set_input_array(a, 4);
  enc.dispatch_threadgroups(per_matrix, init_threads);

  // A dispatch boundary separates rounds so columns can change owners.
  if (n > 1) {
    bind_work("svd_rotate");
    for (unsigned sweep = 0; sweep < max_sweeps; ++sweep) {
      enc.set_bytes(sweep, 4);
      for (int round = 0; round < int(2 * pairs - 1); ++round) {
        enc.set_bytes(round, 5);
        enc.dispatch_threadgroups({pairs, batch, 1}, {simd_width, 1, 1});
        enc.barrier();
      }
    }
  }

  auto sort_threads = bind_work("svd_sort");
  enc.set_output_array(norms, 4);
  if (compute_uv_) {
    enc.set_output_array(*order, 5);
  }
  bind_outputs(6);
  enc.dispatch_threadgroups(per_matrix, sort_threads);
  if (!compute_uv_) {
    return;
  }

  auto& left = outputs[params.wide ? 2 : 0];
  enc.set_compute_pipeline_state(
      d.get_kernel("svd_complete_" + type_to_name(a)));
  enc.set_bytes(params, 0);
  enc.set_input_array(state, 1);
  enc.set_input_array(work, 2);
  enc.set_input_array(*order, 3);
  enc.set_output_array(left, 4);
  for (int k = 0; k <= n; ++k) {
    enc.set_bytes(k, 5);
    enc.dispatch_threadgroups({size_t(m), batch, 1}, {simd_width, 1, 1});
    enc.barrier();
  }
}

} // namespace mlx::core
