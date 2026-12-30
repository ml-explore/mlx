// Copyright © 2023-2024 Apple Inc.
#include <algorithm>
#include <cassert>
#include <numeric>

#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/gpu/slicing.h"
#include "mlx/backend/metal/binary.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/kernels.h"
#include "mlx/backend/metal/kernels/defines.h"
#include "mlx/backend/metal/kernels/steel/conv/params.h"
#include "mlx/backend/metal/matmul.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/primitives.h"
#include "mlx/utils.h"

using namespace mlx::steel;

namespace mlx::core {

namespace {

// Each phase table is passed inline with Metal's 4 KiB setBytes limit.
constexpr int max_conv_phases = 4096 / sizeof(Conv2DGeneralBaseInfo);

inline array
ensure_row_contiguous(const array& x, metal::Device& d, const Stream& s) {
  if (x.flags().row_contiguous) {
    return x;
  }
  auto result = contiguous_copy_gpu(x, s);
  metal::get_command_encoder(s).add_temporary(result);
  return result;
}

inline int max_unfold_rows(metal::Device& d, size_t row_bytes, int total_rows) {
  size_t max_buffer = d.mtl_device()->maxBufferLength();
  size_t max_rows = row_bytes == 0 ? total_rows : max_buffer / row_bytes;
  // Force a smaller tile (tests, or to bound the unfold buffer further).
  if (int forced = config::get("MLX_CONV_UNFOLD_TILE_ROWS", 0); forced > 0) {
    max_rows = std::min(max_rows, static_cast<size_t>(forced));
  }
  if (max_rows == 0) {
    std::ostringstream msg;
    msg << "[conv] A single unfolding row needs " << row_bytes
        << " bytes, which exceeds the maximum Metal buffer size of "
        << max_buffer << " bytes.";
    throw std::runtime_error(msg.str());
  }
  return static_cast<int>(std::min(max_rows, static_cast<size_t>(total_rows)));
}

inline auto winograd_padded_size(const MLXConvParams<2>& conv_params) {
  // pad has only the low padding, so size the buffer from the output tiles.
  int padded_h = safe_cast(6 * ceildiv(conv_params.oS[0], 6) + 2, "conv");
  int padded_w = safe_cast(6 * ceildiv(conv_params.oS[1], 6) + 2, "conv");
  return std::make_tuple(padded_h, padded_w);
}

// Limit of tiles per step. A large input needs several times its size as
// scratch space when done at once, and the gemm is just as fast with this many
// tiles.
constexpr int winograd_max_tiles = 2048;

// Return how many rows of winograd tiles to compute per each step.
inline int winograd_row_step(const MLXConvParams<2>& conv_params) {
  int tiles_h = ceildiv(conv_params.oS[0], 6);
  int tiles_w = ceildiv(conv_params.oS[1], 6);
  int rows = config::get("MLX_CONV_WINOGRAD_TILE_ROWS", 0);
  if (rows <= 0) {
    rows = std::max(winograd_max_tiles / tiles_w, 1);
    // Make the steps even, a short last one would be slow.
    rows = ceildiv(tiles_h, ceildiv(tiles_h, rows));
  }
  return std::min(rows, tiles_h);
}

// Return how many images to compute per each step, 0 if not even one fits.
inline int winograd_batch_step(
    metal::Device& d,
    const array& in,
    const MLXConvParams<2>& conv_params,
    int row_step) {
  int total_n = conv_params.N;

  size_t itemsize = in.itemsize();
  auto [padded_h, padded_w] = winograd_padded_size(conv_params);
  int tiles_per_n =
      ceildiv(conv_params.oS[0], 6) * ceildiv(conv_params.oS[1], 6);

  // Limit of maximum memory can be used for the step.
  size_t working_set = d.mtl_device()->recommendedMaxWorkingSetSize();
  if (int env_ws = config::get("MLX_CONV_WINOGRAD_WORKING_SET", 0);
      env_ws > 0) {
    working_set = env_ws;
  }
  size_t limit = working_set / 4 * 3;

  // Memory used by inputs.
  size_t filt_bytes =
      static_cast<size_t>(8 * 8) * conv_params.C * conv_params.O * itemsize;
  size_t io_bytes = itemsize *
      (static_cast<size_t>(total_n) * conv_params.iS[0] * conv_params.iS[1] *
           conv_params.C +
       static_cast<size_t>(total_n) * conv_params.oS[0] * conv_params.oS[1] *
           conv_params.O);
  size_t used = io_bytes + filt_bytes;
  size_t budget = limit > used ? limit - used : 0;

  // Images done in rows of tiles go one at a time.
  if (row_step < ceildiv(conv_params.oS[0], 6)) {
    size_t tiles =
        static_cast<size_t>(row_step) * ceildiv(conv_params.oS[1], 6);
    size_t bytes = itemsize *
        ((6 * static_cast<size_t>(row_step) + 2) * padded_w * conv_params.C +
         8 * 8 * tiles * (conv_params.C + conv_params.O));
    return bytes <= budget ? 1 : 0;
  }

  // How many images to use per step to avoid running over limit.
  size_t bytes_per_n =
      static_cast<size_t>(padded_h) * padded_w * conv_params.C * itemsize +
      static_cast<size_t>(8 * 8) * tiles_per_n *
          (conv_params.C + conv_params.O) * itemsize;
  auto max_n = static_cast<int64_t>(budget / bytes_per_n);
  int safe_n = static_cast<int>(std::min<int64_t>(max_n, total_n));
  if (int forced = config::get("MLX_CONV_WINOGRAD_TILE_BATCH", 0); forced > 0) {
    return std::min(forced, safe_n);
  }

  // When the budget forces tiling, each tile must carry enough gemm rows to
  // amortize fixed cost, below that the implicit gemm fallback is much faster.
  constexpr int min_rows_per_tile = 32;
  if ((safe_n < total_n) && (safe_n * tiles_per_n < min_rows_per_tile)) {
    return 0;
  }

  // Limit the tiles of the whole step, with even steps as for the rows.
  int step_n = std::max(winograd_max_tiles / tiles_per_n, 1);
  step_n = ceildiv(total_n, ceildiv(total_n, step_n));
  return std::min(step_n, safe_n);
}

template <int N>
void explicit_gemm_conv_ND_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in,
    const array& wt,
    array& out,
    const MLXConvParams<N>& conv_params) {
  // Get gemm shapes
  int implicit_M = safe_cast(out.size() / conv_params.O, "conv");
  int implicit_K = safe_cast(wt.size() / conv_params.O, "conv");
  int implicit_N = conv_params.O;
  // Prepare unfolding kernel
  std::string kname;
  kname.reserve(32);
  concatenate(kname, "naive_unfold_nd_", type_to_name(in), "_", N);
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = d.get_kernel(kname);

  // Reshape weight
  Shape wt_reshape{implicit_K, implicit_N};
  Strides wt_restride{1, implicit_K};
  array wt_reshaped(wt_reshape, wt.dtype(), nullptr, {});
  auto wt_flags = wt.flags();
  wt_flags.row_contiguous = false;
  wt_flags.col_contiguous = true;
  wt_reshaped.copy_shared_buffer(wt, wt_restride, wt_flags, wt.data_size());

  // 2D view of the output; each tile writes a row window of it.
  Strides out_2d_strides{out.strides(-2), out.strides(-1)};
  array out_2d({implicit_M, implicit_N}, out.dtype(), nullptr, {});
  out_2d.copy_shared_buffer(out, out_2d_strides, out.flags(), out.data_size());

  // The full unfold buffer can exceed maxBufferLength, so unfold and gemm in
  // row tiles reusing one buffer, keeping peak memory at a single tile.
  size_t row_bytes = static_cast<size_t>(implicit_K) * in.itemsize();
  int max_rows = max_unfold_rows(d, row_bytes, implicit_M);

  array in_unfolded({max_rows, implicit_K}, in.dtype(), nullptr, {});
  in_unfolded.set_data(compute_encoder.malloc(in_unfolded.nbytes()));

  for (int row_offset = 0; row_offset < implicit_M; row_offset += max_rows) {
    int tile_rows = std::min(max_rows, implicit_M - row_offset);

    // Tile view of the reused unfold buffer.
    array in_tile({tile_rows, implicit_K}, in.dtype(), nullptr, {});
    in_tile.copy_shared_buffer(
        in_unfolded,
        in_unfolded.strides(),
        in_unfolded.flags(),
        in_tile.size());

    compute_encoder.set_compute_pipeline_state(kernel);
    compute_encoder.set_input_array(in, 0);
    compute_encoder.set_output_array(in_tile, 1);
    compute_encoder.set_bytes(conv_params, 2);
    compute_encoder.set_bytes(row_offset, 3);

    size_t tgp_x = std::min(conv_params.C, 64);
    tgp_x = 32 * ((tgp_x + 32 - 1) / 32);
    size_t tgp_y = 256 / tgp_x;

    MTL::Size grid_dims =
        MTL::Size(conv_params.C, implicit_K / conv_params.C, tile_rows);
    MTL::Size group_dims = MTL::Size(
        std::min(tgp_x, grid_dims.width), std::min(tgp_y, grid_dims.height), 1);
    compute_encoder.dispatch_threads(grid_dims, group_dims);

    // Gemm the tile into its output rows.
    array out_tile({tile_rows, implicit_N}, out.dtype(), nullptr, {});
    out_tile.copy_shared_buffer(
        out_2d,
        out_2d_strides,
        out_2d.flags(),
        out_tile.size(),
        static_cast<int64_t>(row_offset) * out_2d_strides[0]);

    std::vector<array> copies = {in_tile};
    steel_matmul(
        s,
        d,
        /*a = */ in_tile,
        /*b = */ wt_reshaped,
        /*c = */ out_tile,
        /*M = */ tile_rows,
        /*N = */ implicit_N,
        /*K = */ implicit_K,
        /*batch_size_out = */ 1,
        /*a_cols = */ implicit_K,
        /*b_cols = */ implicit_K,
        /*a_transposed = */ false,
        /*b_transposed = */ true,
        /*copies = */ copies);
  }
}

template <int N>
void explicit_gemm_conv_group_ND_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in,
    const array& wt,
    array& out,
    const MLXConvParams<N>& conv_params) {
  const int groups = conv_params.groups;
  const int C_per_group = conv_params.C / conv_params.groups;
  const int O_per_group = conv_params.O / conv_params.groups;
  // Get gemm shapes
  const int implicit_M = safe_cast(out.size() / conv_params.O, "conv");
  const int implicit_K = safe_cast(wt.size() / conv_params.O, "conv");
  const int implicit_N = O_per_group;

  int kernel_size = 1;
  for (int i = 0; i < N; ++i) {
    kernel_size *= conv_params.wS[i];
  }

  // Prepare unfolding kernel
  std::string kname;
  kname.reserve(32);
  concatenate(kname, "naive_unfold_transpose_nd_", type_to_name(in), '_', N);

  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = d.get_kernel(kname);

  // Transpose kernel weights so that we can slice them by contiguous chunks
  // of channel groups.
  array wt_view(
      {wt.shape(0), C_per_group, kernel_size}, wt.dtype(), nullptr, {});
  wt_view.copy_shared_buffer(
      wt, {wt.strides(0), 1, C_per_group}, wt.flags(), wt.size());

  // Materialize
  array wt_transpose = contiguous_copy_gpu(wt_view, s);

  // 2D view of the output; each tile writes a row window of it.
  Strides out_2d_strides{out.strides(-2), out.strides(-1)};
  array out_2d({implicit_M, conv_params.O}, out.dtype(), nullptr, {});
  out_2d.copy_shared_buffer(out, out_2d_strides, out.flags(), out.data_size());

  // The full unfold buffer can exceed maxBufferLength, so unfold and gemm in
  // row tiles reusing one buffer, keeping peak memory at a single tile.
  size_t row_bytes = static_cast<size_t>(implicit_K) * groups * in.itemsize();
  int max_rows = max_unfold_rows(d, row_bytes, implicit_M);

  array in_unfolded({max_rows, implicit_K * groups}, in.dtype(), nullptr, {});
  in_unfolded.set_data(compute_encoder.malloc(in_unfolded.nbytes()));

  for (int row_offset = 0; row_offset < implicit_M; row_offset += max_rows) {
    int tile_rows = std::min(max_rows, implicit_M - row_offset);

    // Tile view of the reused unfold buffer.
    array in_tile({tile_rows, implicit_K * groups}, in.dtype(), nullptr, {});
    in_tile.copy_shared_buffer(
        in_unfolded,
        in_unfolded.strides(),
        in_unfolded.flags(),
        in_tile.size());

    compute_encoder.set_compute_pipeline_state(kernel);
    compute_encoder.set_input_array(in, 0);
    compute_encoder.set_output_array(in_tile, 1);
    compute_encoder.set_bytes(conv_params, 2);
    compute_encoder.set_bytes(row_offset, 3);

    size_t tgp_x = std::min(conv_params.C, 64);
    tgp_x = 32 * ((tgp_x + 32 - 1) / 32);
    size_t tgp_y = 256 / tgp_x;

    MTL::Size grid_dims = MTL::Size(
        conv_params.C, (implicit_K * groups) / conv_params.C, tile_rows);
    MTL::Size group_dims = MTL::Size(
        std::min(tgp_x, grid_dims.width), std::min(tgp_y, grid_dims.height), 1);
    compute_encoder.dispatch_threads(grid_dims, group_dims);

    // Gemm the tile into its output rows.
    array out_tile({tile_rows, conv_params.O}, out.dtype(), nullptr, {});
    out_tile.copy_shared_buffer(
        out_2d,
        out_2d_strides,
        out_2d.flags(),
        out_tile.size(),
        static_cast<int64_t>(row_offset) * out_2d_strides[0]);

    std::vector<array> copies = {in_tile, wt_transpose};
    steel_matmul_regular(
        /* const Stream& s = */ s,
        /* Device& d = */ d,
        /* const array& a = */ in_tile,
        /* const array& b = */ wt_transpose,
        /* array& c = */ out_tile,
        /* int M = */ tile_rows,
        /* int N = */ implicit_N,
        /* int K = */ implicit_K,
        /* int batch_size_out = */ groups,
        /* int lda = */ implicit_K * groups,
        /* int ldb = */ implicit_K,
        /* int ldd = */ implicit_N * groups,
        /* bool transpose_a = */ false,
        /* bool transpose_b = */ true,
        /* std::vector<array>& copies = */ copies,
        /* Shape batch_shape = */ {1},
        /* Strides batch_strides = */ {0},
        /* int64_t A_batch_strides = */ int64_t(implicit_K),
        /* int64_t B_batch_strides = */ int64_t(implicit_N) * implicit_K,
        /* int64_t matrix_stride_out = */ int64_t(implicit_N));
  }
}

void implicit_gemm_conv_2D_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in,
    const array& wt,
    array& out,
    const MLXConvParams<2>& conv_params) {
  const int groups = conv_params.groups;
  const int C_per_group = conv_params.C / conv_params.groups;
  const int O_per_group = conv_params.O / conv_params.groups;

  // Deduce implicit gemm size
  const int implicit_M = safe_cast(
      static_cast<int64_t>(conv_params.N) * conv_params.oS[0] *
          conv_params.oS[1],
      "conv");
  const int implicit_N = O_per_group;
  const int implicit_K = conv_params.wS[0] * conv_params.wS[1] * C_per_group;

  // Determine block and warp tiles
  int wm = 2, wn = 2;

  int bm = implicit_M >= 8192 && C_per_group >= 64 ? 64 : 32;
  int bn = (bm == 64 || implicit_N >= 64) ? 64 : 32;
  int bk = 16;

  if (implicit_N <= 16) {
    bn = 8;
    wm = 4;
    wn = 1;
  }

  // The 8 channel loader reads one row per thread, so it needs bm = 64
  if (C_per_group == 8) {
    bm = 64;
  }

  int tn = (implicit_N + bn - 1) / bn;
  int tm = (static_cast<int64_t>(implicit_M) + bm - 1) / bm;
  int swizzle_log = 0;

  // Fix small channel specialization
  int n_channel_specialization = 0;
  int channel_k_iters = ((C_per_group + bk - 1) / bk);
  int gemm_k_iters = conv_params.wS[0] * conv_params.wS[1] * channel_k_iters;

  if (C_per_group <= 2) {
    gemm_k_iters = (implicit_K + bk - 1) / bk;
    n_channel_specialization = C_per_group;
  } else if (C_per_group <= 4) {
    gemm_k_iters = ((conv_params.wS[0] * conv_params.wS[1] * 4) + bk - 1) / bk;
    n_channel_specialization = C_per_group;
  } else if (C_per_group == 8) {
    gemm_k_iters = ((conv_params.wS[0] * conv_params.wS[1] * 8) + bk - 1) / bk;
    n_channel_specialization = 8;
  }

  bool small_filter = (!n_channel_specialization) &&
      (conv_params.wS[0] <= 16 && conv_params.wS[1] <= 16);

  // Fix host side helper params
  int sign = (conv_params.flip ? -1 : 1);
  int ijw = conv_params.in_strides[2] * conv_params.kdil[1];
  int ijh = conv_params.in_strides[1] * conv_params.kdil[0];

  int inp_jump_w = sign * ijw;
  int inp_jump_h = sign * (ijh - (conv_params.wS[1] - 1) * ijw);
  int inp_jump_c = bk - sign * (conv_params.wS[0] - 1) * ijh -
      sign * (conv_params.wS[1] - 1) * ijw;

  // Build implicit gemm params
  ImplicitGemmConv2DParams gemm_params{
      /* const int M = */ implicit_M,
      /* const int N = */ implicit_N,
      /* const int K = */ implicit_K,

      /* const int gemm_k_iterations = */ gemm_k_iters,

      /* const int inp_jump_w = */ inp_jump_w,
      /* const int inp_jump_h = */ inp_jump_h,
      /* const int inp_jump_c = */ inp_jump_c,

      /* const int tiles_n = */ tn,
      /* const int tiles_m = */ tm,
      /* const int swizzle_log = */ swizzle_log};

  // Determine kernel
  std::string kname;
  kname.reserve(64);

  // clang-format off
  concatenate(
      kname,
      "implicit_gemm_conv_2d_",
      type_to_name(out),
      "_bm", bm, "_bn", bn, "_bk", bk,
      "_wm", wm, "_wn", wn,
      "_channel_",
      n_channel_specialization ? std::to_string(n_channel_specialization) : "l",
      "_filter_", small_filter ? 's' : 'l'); // clang-format on

  // Encode and dispatch kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_steel_conv_kernel(
      d,
      kname,
      out,
      bm,
      bn,
      bk,
      wm,
      wn,
      n_channel_specialization,
      small_filter);
  compute_encoder.set_compute_pipeline_state(kernel);

  // Deduce grid launch dimensions
  int tile = 1 << swizzle_log;
  size_t grid_dim_y = (tm + tile - 1) / tile;
  size_t grid_dim_x = tn * tile;

  MTL::Size group_dims = MTL::Size(32, wn, wm);
  MTL::Size grid_dims = MTL::Size(grid_dim_x, grid_dim_y, groups);

  // Encode arrays
  compute_encoder.set_input_array(in, 0);
  compute_encoder.set_input_array(wt, 1);
  compute_encoder.set_output_array(out, 2);

  // Encode params
  compute_encoder.set_bytes(conv_params, 3);
  compute_encoder.set_bytes(gemm_params, 4);

  // Launch kernel
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void implicit_gemm_conv_2D_general_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in,
    const array& wt,
    array& out,
    const MLXConvParams<2>& conv_params) {
  // Deduce implicit gemm size
  int implicit_M = safe_cast(
      static_cast<int64_t>(conv_params.N) * conv_params.oS[0] *
          conv_params.oS[1],
      "conv");
  int implicit_N = conv_params.O;
  int implicit_K = conv_params.wS[0] * conv_params.wS[1] * conv_params.C;

  // Determine block and warp tiles
  int wm = 2, wn = 2;

  // Make jump params
  int f_wgt_jump_h =
      std::lcm(conv_params.idil[0], conv_params.kdil[0]) / conv_params.kdil[0];
  int f_wgt_jump_w =
      std::lcm(conv_params.idil[1], conv_params.kdil[1]) / conv_params.kdil[1];

  int f_out_jump_h =
      std::lcm(conv_params.idil[0], conv_params.str[0]) / conv_params.str[0];
  int f_out_jump_w =
      std::lcm(conv_params.idil[1], conv_params.str[1]) / conv_params.str[1];

  if (f_out_jump_h > max_conv_phases || f_out_jump_w > max_conv_phases ||
      wt.size() > INT32_MAX) {
    return explicit_gemm_conv_ND_gpu(s, d, in, wt, out, conv_params);
  }

  int adj_out_h = (conv_params.oS[0] + f_out_jump_h - 1) / f_out_jump_h;
  int adj_out_w = (conv_params.oS[1] + f_out_jump_w - 1) / f_out_jump_w;
  int adj_out_hw = adj_out_h * adj_out_w;
  int adj_implicit_m = conv_params.N * adj_out_hw;

  Conv2DGeneralJumpParams jump_params{
      /* const int f_wgt_jump_h = */ f_wgt_jump_h,
      /* const int f_wgt_jump_w = */ f_wgt_jump_w,

      /* const int f_out_jump_h = */ f_out_jump_h,
      /* const int f_out_jump_w = */ f_out_jump_w,

      /* const int adj_out_h = */ adj_out_h,
      /* const int adj_out_w = */ adj_out_w,
      /* const int adj_out_hw = */ adj_out_hw,
      /* const int adj_implicit_m = */ adj_implicit_m};

  // Make base info
  std::vector<Conv2DGeneralBaseInfo> base_h(f_out_jump_h);
  std::vector<Conv2DGeneralBaseInfo> base_w(f_out_jump_w);

  int jump_h = conv_params.flip ? -conv_params.kdil[0] : conv_params.kdil[0];
  int jump_w = conv_params.flip ? -conv_params.kdil[1] : conv_params.kdil[1];

  int init_h =
      (conv_params.flip ? (conv_params.wS[0] - 1) * conv_params.kdil[0] : 0);
  int init_w =
      (conv_params.flip ? (conv_params.wS[1] - 1) * conv_params.kdil[1] : 0);

  for (int i = 0; i < f_out_jump_h; ++i) {
    int ih_loop = i * conv_params.str[0] - conv_params.pad[0] + init_h;

    int wh_base = 0;
    while (wh_base < conv_params.wS[0] && ih_loop % conv_params.idil[0] != 0) {
      wh_base++;
      ih_loop += jump_h;
    }

    int wh_size =
        ((conv_params.wS[0] - wh_base) + f_wgt_jump_h - 1) / f_wgt_jump_h;
    base_h[i] = {wh_base, wh_size};
  }

  for (int j = 0; j < f_out_jump_w; ++j) {
    int iw_loop = j * conv_params.str[1] - conv_params.pad[1] + init_w;

    int ww_base = 0;
    while (ww_base < conv_params.wS[1] && iw_loop % conv_params.idil[1] != 0) {
      ww_base++;
      iw_loop += jump_w;
    }

    int ww_size =
        ((conv_params.wS[1] - ww_base) + f_wgt_jump_w - 1) / f_wgt_jump_w;
    base_w[j] = {ww_base, ww_size};
  }

  // Collect block sizes
  int bm = adj_implicit_m >= 8192 && conv_params.C >= 64 ? 64 : 32;
  int bn = (bm == 64 && implicit_N >= 64) ? 64 : 32;
  int bk = 16;

  int tn = (implicit_N + bn - 1) / bn;
  int tm = (static_cast<int64_t>(adj_implicit_m) + bm - 1) / bm;
  int swizzle_log = 0;

  // Get channel iteration info
  int channel_k_iters = ((conv_params.C + bk - 1) / bk);
  int gemm_k_iters = channel_k_iters;
  bool align_C = conv_params.C % bk == 0;

  // Fix host side helper params
  int sign = (conv_params.flip ? -1 : 1);
  int ijw = conv_params.in_strides[2] * conv_params.kdil[1];
  int ijh = conv_params.in_strides[1] * conv_params.kdil[0];

  int inp_jump_w = sign * ijw;
  int inp_jump_h = sign * (ijh - (conv_params.wS[1] - 1) * ijw);
  int inp_jump_c = bk - sign * (conv_params.wS[0] - 1) * ijh -
      sign * (conv_params.wS[1] - 1) * ijw;

  // Build implicit gemm params
  ImplicitGemmConv2DParams gemm_params{
      /* const int M = */ implicit_M,
      /* const int N = */ implicit_N,
      /* const int K = */ implicit_K,

      /* const int gemm_k_iterations = */ gemm_k_iters,

      /* const int inp_jump_w = */ inp_jump_w,
      /* const int inp_jump_h = */ inp_jump_h,
      /* const int inp_jump_c = */ inp_jump_c,

      /* const int tiles_n = */ tn,
      /* const int tiles_m = */ tm,
      /* const int swizzle_log = */ swizzle_log};

  // Determine kernel
  std::string kname;
  kname.reserve(64);

  // clang-format off
  concatenate(
      kname,
      "implicit_gemm_conv_2d_general_",
      type_to_name(out),
      "_bm", bm, "_bn", bn, "_bk", bk,
      "_wm", wm, "_wn", wn); // clang-format on

  std::string hash_name;
  hash_name.reserve(64);
  concatenate(hash_name, kname, "_alC_", align_C);
  metal::MTLFCList func_consts = {
      {&align_C, MTL::DataType::DataTypeBool, 200},
  };

  // Encode and dispatch kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = get_steel_conv_general_kernel(
      d, kname, hash_name, func_consts, out, bm, bn, bk, wm, wn);
  compute_encoder.set_compute_pipeline_state(kernel);

  // Deduce grid launch dimensions
  int tile = 1 << swizzle_log;
  size_t grid_dim_y = (tm + tile - 1) / tile;
  size_t grid_dim_x = tn * tile;
  size_t grid_dim_z = f_out_jump_h * f_out_jump_w;

  MTL::Size group_dims = MTL::Size(32, wn, wm);
  MTL::Size grid_dims = MTL::Size(grid_dim_x, grid_dim_y, grid_dim_z);

  // Encode arrays
  compute_encoder.set_input_array(in, 0);
  compute_encoder.set_input_array(wt, 1);
  compute_encoder.set_output_array(out, 2);

  // Encode params
  compute_encoder.set_bytes(conv_params, 3);
  compute_encoder.set_bytes(gemm_params, 4);
  compute_encoder.set_bytes(jump_params, 5);

  compute_encoder.set_vector_bytes(base_h, 6);
  compute_encoder.set_vector_bytes(base_w, 7);

  // Launch kernel
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void implicit_gemm_conv_3D_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in,
    const array& wt,
    array& out,
    const MLXConvParams<3>& conv_params) {
  const int groups = conv_params.groups;
  const int C_per_group = conv_params.C / conv_params.groups;
  const int O_per_group = conv_params.O / conv_params.groups;

  // Deduce implicit gemm size
  const int implicit_M = safe_cast(
      static_cast<int64_t>(conv_params.N) * conv_params.oS[0] *
          conv_params.oS[1] * conv_params.oS[2],
      "conv");
  const int implicit_N = O_per_group;
  const int implicit_K =
      conv_params.wS[0] * conv_params.wS[1] * conv_params.wS[2] * C_per_group;

  // Determine block and warp tiles
  int wm = 2, wn = 2;

  int bm = implicit_M >= 8192 && C_per_group >= 64 ? 64 : 32;
  int bn = (bm == 64 || implicit_N >= 64) ? 64 : 32;
  int bk = 16;

  if (implicit_N <= 16) {
    bn = 8;
    wm = 4;
    wn = 1;
  }

  int tn = (implicit_N + bn - 1) / bn;
  int tm = (static_cast<int64_t>(implicit_M) + bm - 1) / bm;
  int swizzle_log = 0;

  bool small_filter =
      (conv_params.wS[0] <= 16 && conv_params.wS[1] <= 16 &&
       conv_params.wS[2] <= 16);

  int channel_k_iters = ((C_per_group + bk - 1) / bk);
  int gemm_k_iters = conv_params.wS[0] * conv_params.wS[1] * conv_params.wS[2] *
      channel_k_iters;

  // Fix host side helper params
  int sign = (conv_params.flip ? -1 : 1);
  int ijw = conv_params.in_strides[3] * conv_params.kdil[2];
  int ijh = conv_params.in_strides[2] * conv_params.kdil[1];
  int ijd = conv_params.in_strides[1] * conv_params.kdil[0];

  int inp_jump_w = sign * ijw;
  int inp_jump_h = sign * (ijh - (conv_params.wS[2] - 1) * ijw);
  int inp_jump_d = sign *
      (ijd - (conv_params.wS[1] - 1) * ijh - (conv_params.wS[2] - 1) * ijw);
  int inp_jump_c = bk - sign * (conv_params.wS[0] - 1) * ijd -
      sign * (conv_params.wS[1] - 1) * ijh -
      sign * (conv_params.wS[2] - 1) * ijw;

  // Build implicit gemm params
  ImplicitGemmConv3DParams gemm_params{
      /* const int M = */ implicit_M,
      /* const int N = */ implicit_N,
      /* const int K = */ implicit_K,

      /* const int gemm_k_iterations = */ gemm_k_iters,

      /* const int inp_jump_w = */ inp_jump_w,
      /* const int inp_jump_h = */ inp_jump_h,
      /* const int inp_jump_d = */ inp_jump_d,
      /* const int inp_jump_c = */ inp_jump_c,

      /* const int tiles_n = */ tn,
      /* const int tiles_m = */ tm,
      /* const int swizzle_log = */ swizzle_log};

  // Determine kernel
  std::string kname;
  kname.reserve(64);

  // clang-format off
  concatenate(
      kname,
      "implicit_gemm_conv_3d_",
      type_to_name(out),
      "_bm", bm, "_bn", bn, "_bk", bk,
      "_wm", wm, "_wn", wn, 
      "_filter_", small_filter ? 's' : 'l'); // clang-format on

  // Encode and dispatch kernel
  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel =
      get_steel_conv_3d_kernel(d, kname, out, bm, bn, bk, wm, wn, small_filter);
  compute_encoder.set_compute_pipeline_state(kernel);

  // Deduce grid launch dimensions
  int tile = 1 << swizzle_log;
  size_t grid_dim_y = (tm + tile - 1) / tile;
  size_t grid_dim_x = tn * tile;

  MTL::Size group_dims = MTL::Size(32, wn, wm);
  MTL::Size grid_dims = MTL::Size(grid_dim_x, grid_dim_y, groups);

  // Encode arrays
  compute_encoder.set_input_array(in, 0);
  compute_encoder.set_input_array(wt, 1);
  compute_encoder.set_output_array(out, 2);

  // Encode params
  compute_encoder.set_bytes(conv_params, 3);
  compute_encoder.set_bytes(gemm_params, 4);

  // Launch kernel
  compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
}

void pad_and_slice_conv_3D_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in_pre,
    const array& wt_pre,
    array& out,
    const MLXConvParams<3>& conv_params) {
  // For now assume conv_params.groups == 1
  int extra_c = ((conv_params.C + 15) / 16) * 16 - conv_params.C;
  int extra_o = ((conv_params.O + 15) / 16) * 16 - conv_params.O;
  auto& compute_encoder = metal::get_command_encoder(s);

  // Pad function
  auto pad_array = [&](const array& x, int pad_ax_first, int pad_ax_last) {
    if (pad_ax_first == 0 && pad_ax_last == 0) {
      return ensure_row_contiguous(x, d, s);
    }

    auto xshape = x.shape();
    xshape.front() += pad_ax_first;
    xshape.back() += pad_ax_last;
    array x_copy(xshape, x.dtype(), nullptr, {});
    array zero(0, x.dtype());
    pad_gpu(x, zero, x_copy, {0, -1}, {0, 0}, s);
    compute_encoder.add_temporary(zero);
    compute_encoder.add_temporary(x_copy);

    return x_copy;
  };

  // Allocate space for the intermediate output. Don't save it as a temporary
  // since it will be sliced to the output so they share the buffer.
  auto oshape = out.shape();
  oshape.back() += extra_o;
  array intermediate(oshape, out.dtype(), nullptr, {});
  intermediate.set_data(compute_encoder.malloc(intermediate.nbytes()));

  // Actually pad and conv
  array in = pad_array(in_pre, 0, extra_c);
  array wt = pad_array(wt_pre, extra_o, extra_c);
  auto new_params =
      MLXConvParams<3>::with_padded_channels(conv_params, extra_o, extra_c);
  implicit_gemm_conv_3D_gpu(s, d, in, wt, intermediate, new_params);

  // Slice out
  auto [_, row_contiguous, col_contiguous] =
      check_contiguity(out.shape(), intermediate.strides());
  bool contiguous = row_contiguous || col_contiguous;
  out.copy_shared_buffer(
      intermediate,
      intermediate.strides(),
      {contiguous, row_contiguous, col_contiguous},
      contiguous ? out.size() : intermediate.data_size());
}

void conv_2D_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in_pre,
    const array& wt_pre,
    array& out,
    const std::vector<int>& padding,
    const std::vector<int>& wt_strides,
    const std::vector<int>& wt_dilation,
    const std::vector<int>& in_dilation,
    const int groups,
    bool flip,
    std::vector<array>& copies);

void small_kd_conv_3D_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in,
    const array& wt,
    array& out,
    const MLXConvParams<3>& conv_params,
    std::vector<array>& copies) {
  const int H = conv_params.iS[1];
  const int W = conv_params.iS[2];
  const int C = conv_params.C;
  const int O = conv_params.O;
  const int KD = conv_params.wS[0];
  const int KH = conv_params.wS[1];
  const int KW = conv_params.wS[2];
  const int OD = conv_params.oS[0];
  const int OH = conv_params.oS[1];
  const int OW = conv_params.oS[2];

  array acc({OD, OH, OW, O}, out.dtype(), nullptr, {});
  for (int kd = 0; kd < KD; ++kd) {
    array in_2d({OD, H, W, C}, in.dtype(), nullptr, {});
    in_2d.copy_shared_buffer(
        in,
        {static_cast<int64_t>(H) * W * C,
         static_cast<int64_t>(W) * C,
         static_cast<int64_t>(C),
         1},
        {true, true, false},
        static_cast<size_t>(OD) * H * W * C,
        static_cast<int64_t>(kd) * H * W * C);

    // The 2D conv only flips the last two kernel axes, so mirror the depth
    // axis here when the convolution is flipped.
    const int kd_wt = conv_params.flip ? KD - 1 - kd : kd;

    array wt_2d({O, KH, KW, C}, wt.dtype(), nullptr, {});
    wt_2d.copy_shared_buffer(
        wt,
        {static_cast<int64_t>(KD) * KH * KW * C,
         static_cast<int64_t>(KW) * C,
         static_cast<int64_t>(C),
         1},
        {false, false, false},
        static_cast<size_t>(O - 1) * KD * KH * KW * C +
            static_cast<size_t>(KH) * KW * C,
        static_cast<int64_t>(kd_wt) * KH * KW * C);

    array conv_out({OD, OH, OW, O}, out.dtype(), nullptr, {});
    conv_2D_gpu(
        s,
        d,
        in_2d,
        wt_2d,
        conv_out,
        {conv_params.pad[1], conv_params.pad[2]},
        {conv_params.str[1], conv_params.str[2]},
        {conv_params.kdil[1], conv_params.kdil[2]},
        {conv_params.idil[1], conv_params.idil[2]},
        /* groups = */ 1,
        conv_params.flip,
        copies);

    if (kd == 0) {
      acc = conv_out;
    } else {
      binary_op_gpu_inplace({acc, conv_out}, acc, "Add", s);
      copies.push_back(conv_out);
    }
  }

  // Output shape is [1, OD, OH, OW, O].
  out.copy_shared_buffer(
      acc,
      {static_cast<int64_t>(OD) * OH * OW * O,
       static_cast<int64_t>(OH) * OW * O,
       static_cast<int64_t>(OW) * O,
       static_cast<int64_t>(O),
       1},
      {true, true, false},
      static_cast<size_t>(OD) * OH * OW * O,
      0);
}

// A stride-2, kernel-2 transposed convolution has exactly one valid kernel
// phase for every output coordinate. The explicit unfold path nevertheless
// materializes all eight phases and fills seven of them with zeros. Compute
// each phase as a small regular GEMM instead. This path is intentionally
// narrow: other transposed-convolution configurations retain the general
// implementation below.
bool is_stride_two_conv_transpose_3D(const MLXConvParams<3>& p) {
  return p.groups == 1 && p.flip && p.str[0] == 1 && p.str[1] == 1 &&
      p.str[2] == 1 && p.idil[0] == 2 && p.idil[1] == 2 && p.idil[2] == 2 &&
      p.kdil[0] == 1 && p.kdil[1] == 1 && p.kdil[2] == 1 && p.wS[0] == 2 &&
      p.wS[1] == 2 && p.wS[2] == 2 && p.pad[0] == 1 && p.pad[1] == 1 &&
      p.pad[2] == 1 && static_cast<int64_t>(p.oS[0]) == 2LL * p.iS[0] &&
      static_cast<int64_t>(p.oS[1]) == 2LL * p.iS[1] &&
      static_cast<int64_t>(p.oS[2]) == 2LL * p.iS[2];
}

void stride_two_conv_transpose_3D_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in,
    const array& wt,
    array& out,
    const MLXConvParams<3>& p,
    std::vector<array>& copies) {
  constexpr int kernel_volume = 8;
  const int C = p.C;
  const int O = p.O;
  auto& compute_encoder = metal::get_command_encoder(s);

  // The input and weight are contiguous by the time this helper is called.
  // Every phase covers the complete input volume; the phase bit only selects
  // the interleaved output coordinates and the corresponding weight slice.
  for (int phase = 0; phase < kernel_volume; ++phase) {
    const int pd = (phase >> 2) & 1;
    const int ph = (phase >> 1) & 1;
    const int pw = phase & 1;
    const int D = p.iS[0];
    const int H = p.iS[1];
    const int W = p.iS[2];

    const int M = safe_cast(static_cast<int64_t>(p.N) * D * H * W, "conv");

    // The weight is [O, 2, 2, 2, C]. Present one spatial phase as a [C, O]
    // matrix with the layout expected by a transposed Steel GEMM.
    array wt_phase({C, O}, wt.dtype(), nullptr, {});
    array::Flags wt_flags = wt.flags();
    wt_flags.contiguous = false;
    wt_flags.row_contiguous = false;
    wt_flags.col_contiguous = true;
    wt_phase.copy_shared_buffer(
        wt,
        {1, wt.strides(0)},
        wt_flags,
        wt.data_size(),
        static_cast<int64_t>(pd * 4 + ph * 2 + pw) * C);

    array in_matrix({M, C}, in.dtype(), nullptr, {});
    in_matrix.copy_shared_buffer(in, {C, 1}, in.flags(), in.data_size());

    array phase_out({M, O}, out.dtype(), nullptr, {});
    phase_out.set_data(compute_encoder.malloc(phase_out.nbytes()));

    std::vector<array> gemm_copies;
    steel_matmul(
        s,
        d,
        /* a = */ in_matrix,
        /* b = */ wt_phase,
        /* out = */ phase_out,
        /* M = */ M,
        /* N = */ O,
        /* K = */ C,
        /* batch_size_out = */ 1,
        /* lda = */ C,
        /* ldb = */ kernel_volume * C,
        /* a_transposed = */ false,
        /* b_transposed = */ true,
        /* copies = */ gemm_copies);

    Shape phase_out_shape{p.N, D, H, W, O};
    array phase_out_nd(phase_out_shape, out.dtype(), nullptr, {});
    phase_out_nd.copy_shared_buffer(
        phase_out,
        make_contiguous_strides(phase_out_shape),
        phase_out.flags(),
        phase_out.data_size());

    Strides out_phase_strides = out.strides();
    out_phase_strides[1] *= 2;
    out_phase_strides[2] *= 2;
    out_phase_strides[3] *= 2;
    array::Flags out_phase_flags = out.flags();
    out_phase_flags.contiguous = false;
    out_phase_flags.row_contiguous = false;
    out_phase_flags.col_contiguous = false;
    array out_phase_view(phase_out_shape, out.dtype(), nullptr, {});
    out_phase_view.copy_shared_buffer(
        out,
        out_phase_strides,
        out_phase_flags,
        out.data_size(),
        pd * out.strides(1) + ph * out.strides(2) + pw * out.strides(3));

    copy_gpu_inplace(phase_out_nd, out_phase_view, CopyType::GeneralGeneral, s);
    copies.push_back(phase_out);
    copies.push_back(phase_out_nd);
  }
}

void dispatch_conv_3D_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in_pre,
    const array& wt_pre,
    array& out,
    const MLXConvParams<3>& conv_params,
    std::vector<array>& copies) {
  bool is_idil_one = conv_params.idil[0] == 1 && conv_params.idil[1] == 1 &&
      conv_params.idil[2] == 1;
  const int C_per_group = conv_params.C / conv_params.groups;
  const int O_per_group = conv_params.O / conv_params.groups;

  bool mod16_channels =
      C_per_group % 16 == 0 && (O_per_group <= 16 || O_per_group % 16 == 0);

  // Check if we can do implicit gemm but the channels are not divisible by 16
  // so we can pad and slice.
  //
  // We check it first because it doesn't need contiguous inputs and it needs
  // different output allocation.
  if (is_idil_one && !mod16_channels && conv_params.groups == 1) {
    return pad_and_slice_conv_3D_gpu(s, d, in_pre, wt_pre, out, conv_params);
  }

  // Allocate the output and ensure contiguous inputs
  out.set_data(metal::get_command_encoder(s).malloc(out.nbytes()));
  auto in = ensure_row_contiguous(in_pre, d, s);
  auto wt = ensure_row_contiguous(wt_pre, d, s);

  if (is_stride_two_conv_transpose_3D(conv_params)) {
    return stride_two_conv_transpose_3D_gpu(
        s, d, in, wt, out, conv_params, copies);
  }

  // Decompose 3D conv to per-frame 2D convs when there is no depth padding.
  // pad has only the low padding, so check the output depth.
  constexpr int kSmallKdLimit3D = 7;
  if (is_idil_one && mod16_channels && conv_params.groups == 1 &&
      conv_params.N == 1 && conv_params.wS[0] <= kSmallKdLimit3D &&
      conv_params.str[0] == 1 && conv_params.kdil[0] == 1 &&
      conv_params.oS[0] == conv_params.iS[0] - conv_params.wS[0] + 1) {
    return small_kd_conv_3D_gpu(s, d, in, wt, out, conv_params, copies);
  }

  // Perform the implicit gemm
  if (is_idil_one && mod16_channels) {
    return implicit_gemm_conv_3D_gpu(s, d, in, wt, out, conv_params);
  }

  // Explicit gemms where we unfold and do a matmul
  // (separate one for groups > 1)
  if (conv_params.groups > 1) {
    return explicit_gemm_conv_group_ND_gpu(s, d, in, wt, out, conv_params);
  }
  return explicit_gemm_conv_ND_gpu(s, d, in, wt, out, conv_params);
}

void winograd_conv_2D_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in,
    const array& wt,
    array& out,
    const MLXConvParams<2>& conv_params,
    std::vector<array>& copies_w,
    int n_step,
    int row_step) {
  int O_c = conv_params.O;
  int C_c = conv_params.C;
  int padded_h = 6 * row_step + 2;
  int padded_w = std::get<1>(winograd_padded_size(conv_params));

  int N_tiles_h = ceildiv(conv_params.oS[0], 6);
  int N_tiles_w = ceildiv(conv_params.oS[1], 6);
  int tiles_per_step = row_step * N_tiles_w;
  auto& compute_encoder = metal::get_command_encoder(s);

  // Do filter transform.
  Shape filt_wg_shape = {8 * 8, conv_params.C, conv_params.O};
  array filt_wg(std::move(filt_wg_shape), wt.dtype(), nullptr, {});
  filt_wg.set_data(compute_encoder.malloc(filt_wg.nbytes()));
  copies_w.push_back(filt_wg);
  {
    int bc = 32;
    int bo = 4;
    std::string kname;
    kname.reserve(32);
    // clang-format off
    concatenate(
        kname,
        "winograd_conv_2d_weight_transform_",
        type_to_name(out),
        "_bc", bc); // clang-format on

    auto kernel = d.get_kernel(kname);
    compute_encoder.set_compute_pipeline_state(kernel);

    compute_encoder.set_input_array(wt, 0);
    compute_encoder.set_output_array(filt_wg, 1);

    compute_encoder.set_bytes(C_c, 2);
    compute_encoder.set_bytes(O_c, 3);

    MTL::Size group_dims = MTL::Size(32, bo, 1);
    MTL::Size grid_dims = MTL::Size(O_c / bo, 1, 1);

    compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
  }

  // Scratch space reused by every step.
  array inp_wg({8 * 8, n_step * tiles_per_step, C_c}, in.dtype(), nullptr, {});
  inp_wg.set_data(compute_encoder.malloc(inp_wg.nbytes()));
  copies_w.push_back(inp_wg);

  array out_wg({8 * 8, n_step * tiles_per_step, O_c}, in.dtype(), nullptr, {});
  out_wg.set_data(compute_encoder.malloc(out_wg.nbytes()));
  copies_w.push_back(out_wg);

  array in_padded({n_step, padded_h, padded_w, C_c}, in.dtype(), nullptr, {});
  copies_w.push_back(in_padded);

  // Fill padding with zeros.
  array zero_arr = array(0, in.dtype());
  fill_gpu(zero_arr, in_padded, s);
  copies_w.push_back(zero_arr);

  int row_steps = ceildiv(N_tiles_h, row_step);
  int steps = ceildiv(conv_params.N, n_step) * row_steps;

  // Loop over the batch and, within an image, over rows of winograd tiles.
  for (int step = 0; step < steps; step++) {
    int n_offset = step / row_steps * n_step;
    int row_offset = step % row_steps * row_step;
    int tile_n = std::min(n_step, conv_params.N - n_offset);
    int tile_rows = std::min(row_step, N_tiles_h - row_offset);
    int N_tiles = tile_n * tile_rows * N_tiles_w;

    // Input rows read by this step. Neighboring steps overlap by two rows, and
    // rows outside of the image are padding.
    int row_begin = 6 * row_offset - conv_params.pad[0];
    int row_end = row_begin + 6 * tile_rows + 2;
    int in_begin = std::max(row_begin, 0);
    int in_end = std::max(std::min(row_end, conv_params.iS[0]), in_begin);
    int out_rows = std::min(6 * tile_rows, conv_params.oS[0] - 6 * row_offset);

    // Padding rows may still hold the input of the previous step.
    if (row_steps > 1 && step > 0 &&
        (in_begin > row_begin || in_end < row_end)) {
      copy_gpu_inplace(zero_arr, in_padded, CopyType::Scalar, s);
    }

    // Views for current step.
    array in_tile(
        {tile_n, in_end - in_begin, conv_params.iS[1], C_c},
        in.dtype(),
        nullptr,
        {});
    in_tile.copy_shared_buffer(
        in,
        in.strides(),
        in.flags(),
        in_tile.size(),
        n_offset * in.strides()[0] + in_begin * in.strides()[1]);

    array out_tile(
        {tile_n, out_rows, conv_params.oS[1], O_c}, out.dtype(), nullptr, {});
    out_tile.copy_shared_buffer(
        out,
        out.strides(),
        out.flags(),
        out_tile.size(),
        n_offset * out.strides()[0] + 6 * row_offset * out.strides()[1]);

    array in_padded_slice(in_tile.shape(), in_padded.dtype(), nullptr, {});
    in_padded_slice.copy_shared_buffer(
        in_padded,
        in_padded.strides(),
        in_padded.flags(),
        in_padded_slice.size(),
        (in_begin - row_begin) * in_padded.strides()[1] +
            conv_params.pad[1] * in_padded.strides()[2]);

    // Copy input values into the slice.
    if (in_tile.size() > 0) {
      copy_gpu_inplace(in_tile, in_padded_slice, CopyType::GeneralGeneral, s);
      copies_w.push_back(in_padded_slice);
    }

    MLXConvParams<2> conv_params_updated{
        /* const int  N = */ tile_n,
        /* const int  C = */ C_c,
        /* const int  O = */ O_c,
        /* const int iS[NDIM] = */ {padded_h, padded_w},
        /* const int wS[NDIM] = */
        {static_cast<int>(wt.shape(1)), static_cast<int>(wt.shape(2))},
        /* const int oS[NDIM] = */
        {out_rows, conv_params.oS[1]},
        /* const int str[NDIM] = */ {1, 1},
        /* const int pad[NDIM] = */ {0, 0},
        /* const int kdil[NDIM] = */ {1, 1},
        /* const int idil[NDIM] = */ {1, 1},
        /* const size_t in_strides[NDIM + 2] = */
        {in_padded.strides()[0],
         in_padded.strides()[1],
         in_padded.strides()[2],
         in_padded.strides()[3]},
        /* const size_t wt_strides[NDIM + 2] = */
        {wt.strides()[0], wt.strides()[1], wt.strides()[2], wt.strides()[3]},
        /* const size_t out_strides[NDIM + 2] = */
        {out.strides()[0],
         out.strides()[1],
         out.strides()[2],
         out.strides()[3]},
        /* const int groups = */ 1,
        /* const bool flip = */ false,
    };

    // Do input transform, result layout is (8 x 8 x N_tiles x channels).
    {
      int bc = 32;
      int wm = 2;
      int wn = 2;
      std::string kname;
      kname.reserve(32);

      // clang-format off
      concatenate(
          kname,
          "winograd_conv_2d_input_transform_",
          type_to_name(out),
          "_bc", bc); // clang-format on

      auto kernel = d.get_kernel(kname);
      compute_encoder.set_compute_pipeline_state(kernel);

      compute_encoder.set_input_array(in_padded, 0);
      compute_encoder.set_output_array(inp_wg, 1);

      compute_encoder.set_bytes(conv_params_updated, 2);

      MTL::Size group_dims = MTL::Size(32, wn, wm);
      MTL::Size grid_dims = MTL::Size(N_tiles_w, tile_rows, tile_n);

      compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
    }

    // Do batched gemm.
    {
      array inp_wg_tile({8 * 8, N_tiles, C_c}, inp_wg.dtype(), nullptr, {});
      inp_wg_tile.copy_shared_buffer(
          inp_wg,
          {static_cast<int64_t>(N_tiles) * C_c, C_c, 1},
          inp_wg.flags(),
          inp_wg_tile.size());

      array out_wg_tile({8 * 8, N_tiles, O_c}, out_wg.dtype(), nullptr, {});
      out_wg_tile.copy_shared_buffer(
          out_wg,
          {static_cast<int64_t>(N_tiles) * O_c, O_c, 1},
          out_wg.flags(),
          out_wg_tile.size());

      std::vector<array> empty_copies;
      steel_matmul(
          s,
          d,
          /*a = */ inp_wg_tile,
          /*b = */ filt_wg,
          /*c = */ out_wg_tile,
          /*M = */ N_tiles,
          /*N = */ O_c,
          /*K = */ C_c,
          /*batch_size_out = */ 8 * 8,
          /*a_cols = */ C_c,
          /*b_cols = */ O_c,
          /*a_transposed = */ false,
          /*b_transposed = */ false,
          /*copies = */ empty_copies);
    }

    // Do output transform.
    {
      int bc = 32;
      int wm = 2;
      int wn = 2;
      std::string kname;
      kname.reserve(32);

      // clang-format off
      concatenate(
          kname,
          "winograd_conv_2d_output_transform_",
          type_to_name(out),
          "_bo", bc); // clang-format on

      auto kernel = d.get_kernel(kname);
      compute_encoder.set_compute_pipeline_state(kernel);

      compute_encoder.set_input_array(out_wg, 0);
      compute_encoder.set_output_array(out_tile, 1);

      compute_encoder.set_bytes(conv_params_updated, 2);

      MTL::Size group_dims = MTL::Size(32, wn, wm);
      MTL::Size grid_dims = MTL::Size(N_tiles_w, tile_rows, tile_n);

      compute_encoder.dispatch_threadgroups(grid_dims, group_dims);
    }
  }
}

void depthwise_conv_2D_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in,
    const array& wt,
    array& out,
    const MLXConvParams<2>& conv_params) {
  std::string base_name;
  base_name.reserve(32);
  concatenate(base_name, "depthwise_conv_2d_", type_to_name(out));
  const bool large = std::max({in.size(), wt.size(), out.size()}) > INT32_MAX;
  if (large) {
    concatenate(base_name, "_large");
  }

  const int N = conv_params.N;
  const int ker_h = conv_params.wS[0];
  const int ker_w = conv_params.wS[1];
  const int str_h = conv_params.str[0];
  const int str_w = conv_params.str[1];
  const bool do_flip = conv_params.flip;
  const int pairs = conv_params.C / 2;

  // Before M3, use dedicated threadgroup memory to share filter weights.
  const bool before_m3 = d.get_architecture_gen() < 15;
  const int weight_pairs = before_m3 ? std::min(16, pairs & -pairs) : 0;

  metal::MTLFCList func_consts = {
      {&ker_h, MTL::DataType::DataTypeInt, 00},
      {&ker_w, MTL::DataType::DataTypeInt, 01},
      {&str_h, MTL::DataType::DataTypeInt, 10},
      {&str_w, MTL::DataType::DataTypeInt, 11},
      {&weight_pairs, MTL::DataType::DataTypeInt, 100},
      {&do_flip, MTL::DataType::DataTypeBool, 200},
  };

  // clang-format off
  std::string hash_name;
  hash_name.reserve(64);
  concatenate(
      hash_name,
      base_name,
  "_ker_h_", ker_h,
  "_ker_w_", ker_w,
  "_str_h_", str_h,
  "_str_w_", str_w,
  "_weight_pairs_", weight_pairs,
  "_do_flip_", do_flip ? 't' : 'n'); // clang-format on

  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = d.get_kernel(base_name, hash_name, func_consts);
  compute_encoder.set_compute_pipeline_state(kernel);

  compute_encoder.set_input_array(in, 0);
  compute_encoder.set_input_array(wt, 1);
  compute_encoder.set_output_array(out, 2);
  compute_encoder.set_bytes(conv_params, 3);

  // Each thread computes four adjacent columns for a pair of channels.
  const int strips = ceildiv(conv_params.oS[1], 4);
  if (weight_pairs) {
    constexpr int strips_per_group = 8;
    const int threads = weight_pairs * strips_per_group;
    const auto groups =
        ceildiv(size_t(strips) * conv_params.oS[0], strips_per_group);
    compute_encoder.set_threadgroup_memory_length(
        2 * weight_pairs * ker_h * ker_w * sizeof(float), 0);
    dispatch_threadgroups_in_slices(
        compute_encoder,
        groups,
        threads,
        [&](int64_t first) {
          if (large) {
            compute_encoder.set_bytes(first * threads, 4);
          }
        },
        pairs / weight_pairs,
        N);
    return;
  }

  MTL::Size grid_dims;
  if (large) {
    grid_dims = get_2d_grid_dims({pairs, strips, conv_params.oS[0]}, {1, 1, 1});
    grid_dims.depth = N;
  } else {
    grid_dims = MTL::Size(strips * pairs, conv_params.oS[0], N);
  }
  compute_encoder.dispatch_threads(grid_dims, MTL::Size(64, 1, 1));
}

void pad_in_channels_conv_2D_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in_pre,
    const array& wt_pre,
    array& out,
    const MLXConvParams<2>& conv_params) {
  // Only the input channels are padded, so the kernel writes straight into out
  // and the output stays contiguous. Assumes conv_params.groups == 1.
  int extra_c = ((conv_params.C + 15) / 16) * 16 - conv_params.C;

  // Pad function
  auto pad_array = [&](const array& x) {
    auto xshape = x.shape();
    xshape.back() += extra_c;
    array x_copy(xshape, x.dtype(), nullptr, {});
    array zero(0, x.dtype());
    pad_gpu(x, zero, x_copy, {-1}, {0}, s);
    metal::get_command_encoder(s).add_temporary(zero);
    metal::get_command_encoder(s).add_temporary(x_copy);

    return x_copy;
  };

  array in = pad_array(in_pre);
  array wt = pad_array(wt_pre);
  auto new_params =
      MLXConvParams<2>::with_padded_channels(conv_params, 0, extra_c);
  implicit_gemm_conv_2D_gpu(s, d, in, wt, out, new_params);
}

void dispatch_conv_2D_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in,
    const array& wt,
    array& out,
    const MLXConvParams<2>& conv_params,
    std::vector<array>& copies) {
  bool is_stride_one = conv_params.str[0] == 1 && conv_params.str[1] == 1;
  bool is_kdil_one = conv_params.kdil[0] == 1 && conv_params.kdil[1] == 1;
  bool is_idil_one = conv_params.idil[0] == 1 && conv_params.idil[1] == 1;

  if (conv_params.groups > 1) {
    const int C_per_group = conv_params.C / conv_params.groups;
    const int O_per_group = conv_params.O / conv_params.groups;

    if (!is_idil_one) {
      return explicit_gemm_conv_group_ND_gpu(s, d, in, wt, out, conv_params);
    }

    if (C_per_group == 1 && O_per_group == 1 && is_kdil_one &&
        conv_params.wS[0] <= 7 && conv_params.wS[1] <= 7 &&
        conv_params.str[0] <= 2 && conv_params.str[1] <= 2 &&
        conv_params.wt_strides[1] == conv_params.wS[1] &&
        conv_params.C % 8 == 0 && conv_params.C == conv_params.O) {
      return depthwise_conv_2D_gpu(s, d, in, wt, out, conv_params);
    }

    if ((C_per_group <= 4 || C_per_group == 8 || C_per_group % 16 == 0) &&
        (O_per_group <= 16 || O_per_group % 16 == 0)) {
      return implicit_gemm_conv_2D_gpu(s, d, in, wt, out, conv_params);
    } else {
      return explicit_gemm_conv_group_ND_gpu(s, d, in, wt, out, conv_params);
    }
  }

  // Direct to winograd conv
  bool inp_large = (static_cast<int64_t>(conv_params.N) * conv_params.iS[0] *
                    conv_params.iS[1]) >= 4096;
  bool channels_large = (conv_params.C + conv_params.O) >= 256;
  bool out_large = (static_cast<int64_t>(conv_params.N) * conv_params.oS[0] *
                    conv_params.oS[1]) >= 256;
  if (!conv_params.flip && is_stride_one && is_kdil_one && is_idil_one &&
      conv_params.wS[0] == 3 && conv_params.wS[1] == 3 &&
      conv_params.C % 32 == 0 && conv_params.O % 32 == 0 && inp_large &&
      channels_large && config::get("MLX_CONV_WINOGRAD", 1)) {
    // Only use winograd conv when having enough memory.
    int row_step = winograd_row_step(conv_params);
    if (int n_step = winograd_batch_step(d, in, conv_params, row_step);
        n_step > 0) {
      return winograd_conv_2D_gpu(
          s, d, in, wt, out, conv_params, copies, n_step, row_step);
    }
  }

  // Whether the specialized implicit gemm kernel can take the channels as-is.
  bool specialized_channels = (conv_params.C <= 4 || conv_params.C % 16 == 0) &&
      (conv_params.O <= 16 || conv_params.O % 16 == 0);

  // Pad the input channels up to a multiple of 16 to use the faster specialized
  // kernel instead of the general one. Only worth the padded work for stride-1
  // convs with a large enough output and kernel, and only when the output
  // channels are already aligned so the kernel writes contiguously into out
  // (padding those too needs a copy that can cost more than the kernel saves).
  bool out_channels_aligned = conv_params.O <= 16 || conv_params.O % 16 == 0;
  if (is_idil_one && is_stride_one && out_large && !specialized_channels &&
      out_channels_aligned && (conv_params.wS[0] * conv_params.wS[1]) >= 9) {
    return pad_in_channels_conv_2D_gpu(s, d, in, wt, out, conv_params);
  }

  // Direct to implicit gemm conv
  if (is_idil_one && specialized_channels) {
    return implicit_gemm_conv_2D_gpu(s, d, in, wt, out, conv_params);
  }

  else if ((conv_params.C % 16 == 0 && conv_params.O % 16 == 0) || out_large) {
    return implicit_gemm_conv_2D_general_gpu(s, d, in, wt, out, conv_params);
  }

  // Direct to explicit gemm conv
  else {
    return explicit_gemm_conv_ND_gpu(s, d, in, wt, out, conv_params);
  }
}

void depthwise_conv_1D_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in,
    const array& wt,
    array& out,
    int padding,
    bool flip) {
  bool large = in.size() > INT32_MAX || in.data_size() > INT32_MAX ||
      out.size() > INT32_MAX;
  std::string base_name;
  base_name.reserve(32);
  concatenate(
      base_name,
      "depthwise_conv_1d_",
      type_to_name(out),
      large ? "_large" : "");

  auto& compute_encoder = metal::get_command_encoder(s);
  auto kernel = d.get_kernel(base_name);
  compute_encoder.set_compute_pipeline_state(kernel);

  auto B = in.shape(0);
  auto L = in.shape(1);
  auto Tout = out.shape(1);
  auto D = in.shape(2);
  auto K = wt.shape(1);

  compute_encoder.set_input_array(in, 0);
  compute_encoder.set_input_array(wt, 1);
  compute_encoder.set_output_array(out, 2);
  if (large) {
    int64_t strides[3] = {in.strides(0), in.strides(1), in.strides(2)};
    compute_encoder.set_bytes(strides, 3, 3);

  } else {
    int strides[3] = {
        static_cast<int>(in.strides(0)),
        static_cast<int>(in.strides(1)),
        static_cast<int>(in.strides(2))};
    compute_encoder.set_bytes(strides, 3, 3);
  }

  compute_encoder.set_bytes(K, 4);
  compute_encoder.set_bytes(L, 5);
  compute_encoder.set_bytes(padding, 6);
  compute_encoder.set_bytes(flip, 7);
  auto group_dims = get_block_dims(D, Tout, B);
  MTL::Size grid_dims = MTL::Size(D, Tout, B);

  compute_encoder.dispatch_threads(grid_dims, group_dims);
}

void conv_1D_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in_pre,
    const array& wt_pre,
    array& out,
    const std::vector<int>& padding,
    const std::vector<int>& wt_strides,
    const std::vector<int>& wt_dilation,
    const std::vector<int>& in_dilation,
    int groups,
    bool flip,
    std::vector<array>& copies) {
  // Allocate space and ensure weights are contiguous
  out.set_data(metal::get_command_encoder(s).malloc(out.nbytes()));
  auto in = ensure_row_contiguous(in_pre, d, s);
  auto wt = ensure_row_contiguous(wt_pre, d, s);

  bool is_idil_one = in_dilation[0] == 1;
  int C = in.shape(2);
  int O = wt.shape(0);
  // Fast path for fully separable 1D convolution. A kernel longer than the
  // output (e.g. a batch-1 weight gradient) is faster with the grouped GEMM.
  int K = wt.shape(1);
  if (is_idil_one && (groups == C) && groups == O && wt_strides[0] == 1 &&
      wt_dilation[0] == 1 &&
      ((padding[0] == 0 && !flip) || K <= out.shape(1))) {
    depthwise_conv_1D_gpu(s, d, in, wt, out, padding[0], flip);
    return;
  }

  bool use_implicit;
  if (is_idil_one) {
    const int C_per_group = C / groups;
    const int O_per_group = O / groups;
    use_implicit =
        (C_per_group <= 4 || C_per_group == 8 || C_per_group % 16 == 0) &&
        (O_per_group <= 16 || O_per_group % 16 == 0);
  } else {
    // The general kernel skips inserted zeros. Give each phase at least
    // one tile of rows and leave long weight gradients on explicit GEMM.
    int64_t rows_per_phase =
        static_cast<int64_t>(out.shape(0)) * (out.shape(1) / in_dilation[0]);
    use_implicit = groups == 1 && C % 16 == 0 && O % 16 == 0 &&
        wt_strides[0] == 1 && wt_dilation[0] == 1 &&
        in_dilation[0] <= max_conv_phases && rows_per_phase >= 32 &&
        K <= out.shape(1);
  }

  if (use_implicit) {
    MLXConvParams<2> conv_params{
        /* const int  N = */ static_cast<int>(in.shape(0)),
        /* const int  C = */ C,
        /* const int  O = */ O,
        /* const int iS[NDIM] = */ {static_cast<int>(in.shape(1)), 1},
        /* const int wS[NDIM] = */ {static_cast<int>(wt.shape(1)), 1},
        /* const int oS[NDIM] = */ {static_cast<int>(out.shape(1)), 1},
        /* const int str[NDIM] = */ {wt_strides[0], 1},
        /* const int pad[NDIM] = */ {padding[0], 0},
        /* const int kdil[NDIM] = */ {wt_dilation[0], 1},
        /* const int idil[NDIM] = */ {in_dilation[0], 1},
        /* const size_t in_strides[NDIM + 2] = */
        {in.strides()[0], in.strides()[1], 0, in.strides()[2]},
        /* const size_t wt_strides[NDIM + 2] = */
        {wt.strides()[0], wt.strides()[1], 0, wt.strides()[2]},
        /* const size_t out_strides[NDIM + 2] = */
        {out.strides()[0], out.strides()[1], 0, out.strides()[2]},
        /* const int groups = */ groups,
        /* const bool flip = */ flip};

    dispatch_conv_2D_gpu(s, d, in, wt, out, conv_params, copies);
    return;
  }

  // Make conv params
  MLXConvParams<1> conv_params{
      /* const int  N = */ static_cast<int>(in.shape(0)),
      /* const int  C = */ static_cast<int>(in.shape(2)),
      /* const int  O = */ static_cast<int>(wt.shape(0)),
      /* const int iS[NDIM] = */ {static_cast<int>(in.shape(1))},
      /* const int wS[NDIM] = */ {static_cast<int>(wt.shape(1))},
      /* const int oS[NDIM] = */ {static_cast<int>(out.shape(1))},
      /* const int str[NDIM] = */ {wt_strides[0]},
      /* const int pad[NDIM] = */ {padding[0]},
      /* const int kdil[NDIM] = */ {wt_dilation[0]},
      /* const int idil[NDIM] = */ {in_dilation[0]},
      /* const size_t in_strides[NDIM + 2] = */
      {in.strides()[0], in.strides()[1], in.strides()[2]},
      /* const size_t wt_strides[NDIM + 2] = */
      {wt.strides()[0], wt.strides()[1], wt.strides()[2]},
      /* const size_t out_strides[NDIM + 2] = */
      {out.strides()[0], out.strides()[1], out.strides()[2]},
      /* const int groups = */ groups,
      /* const bool flip = */ flip};

  // Direct to explicit gemm conv
  if (groups > 1) {
    return explicit_gemm_conv_group_ND_gpu(s, d, in, wt, out, conv_params);
  } else {
    return explicit_gemm_conv_ND_gpu(s, d, in, wt, out, conv_params);
  }
}

void conv_2D_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in_pre,
    const array& wt_pre,
    array& out,
    const std::vector<int>& padding,
    const std::vector<int>& wt_strides,
    const std::vector<int>& wt_dilation,
    const std::vector<int>& in_dilation,
    const int groups,
    bool flip,
    std::vector<array>& copies) {
  // Allocate space and ensure weights are contiguous
  out.set_data(metal::get_command_encoder(s).malloc(out.nbytes()));
  auto in = ensure_row_contiguous(in_pre, d, s);
  auto wt = ensure_row_contiguous(wt_pre, d, s);

  // Make conv params
  MLXConvParams<2> conv_params{
      /* const int  N = */ static_cast<int>(in.shape(0)),
      /* const int  C = */ static_cast<int>(in.shape(3)),
      /* const int  O = */ static_cast<int>(wt.shape(0)),
      /* const int iS[NDIM] = */
      {static_cast<int>(in.shape(1)), static_cast<int>(in.shape(2))},
      /* const int wS[NDIM] = */
      {static_cast<int>(wt.shape(1)), static_cast<int>(wt.shape(2))},
      /* const int oS[NDIM] = */
      {static_cast<int>(out.shape(1)), static_cast<int>(out.shape(2))},
      /* const int str[NDIM] = */ {wt_strides[0], wt_strides[1]},
      /* const int pad[NDIM] = */ {padding[0], padding[1]},
      /* const int kdil[NDIM] = */ {wt_dilation[0], wt_dilation[1]},
      /* const int idil[NDIM] = */ {in_dilation[0], in_dilation[1]},
      /* const size_t in_strides[NDIM + 2] = */
      {in.strides(0), in.strides(1), in.strides(2), in.strides(3)},
      /* const size_t wt_strides[NDIM + 2] = */
      {wt.strides(0), wt.strides(1), wt.strides(2), wt.strides(3)},
      /* const size_t out_strides[NDIM + 2] = */
      {out.strides(0), out.strides(1), out.strides(2), out.strides(3)},
      /* const int groups = */ groups,
      /* const bool flip = */ flip,
  };
  dispatch_conv_2D_gpu(s, d, in, wt, out, conv_params, copies);
}

void conv_3D_gpu(
    const Stream& s,
    metal::Device& d,
    const array& in,
    const array& wt,
    array out,
    const std::vector<int>& padding,
    const std::vector<int>& wt_strides,
    const std::vector<int>& wt_dilation,
    const std::vector<int>& in_dilation,
    int groups,
    bool flip,
    std::vector<array>& copies) {
  // We will use the contiguous strides for the conv params because that is
  // what the rest of the code expects.
  constexpr int NDIM = 3;
  int64_t in_arr_strides[NDIM + 2];
  int64_t wt_arr_strides[NDIM + 2];
  in_arr_strides[NDIM + 1] = wt_arr_strides[NDIM + 1] = 1;
  for (int i = NDIM; i >= 0; i--) {
    in_arr_strides[i] = in_arr_strides[i + 1] * in.shape(i + 1);
    wt_arr_strides[i] = wt_arr_strides[i + 1] * wt.shape(i + 1);
  }

  // Make conv params
  MLXConvParams<3> conv_params{
      /* const int  N = */ static_cast<int>(in.shape(0)),
      /* const int  C = */ static_cast<int>(in.shape(4)),
      /* const int  O = */ static_cast<int>(wt.shape(0)),
      /* const int iS[NDIM] = */
      {static_cast<int>(in.shape(1)),
       static_cast<int>(in.shape(2)),
       static_cast<int>(in.shape(3))},
      /* const int wS[NDIM] = */
      {static_cast<int>(wt.shape(1)),
       static_cast<int>(wt.shape(2)),
       static_cast<int>(wt.shape(3))},
      /* const int oS[NDIM] = */
      {static_cast<int>(out.shape(1)),
       static_cast<int>(out.shape(2)),
       static_cast<int>(out.shape(3))},
      /* const int str[NDIM] = */ {wt_strides[0], wt_strides[1], wt_strides[2]},
      /* const int pad[NDIM] = */ {padding[0], padding[1], padding[2]},
      /* const int kdil[NDIM] = */
      {wt_dilation[0], wt_dilation[1], wt_dilation[2]},
      /* const int idil[NDIM] = */
      {in_dilation[0], in_dilation[1], in_dilation[2]},
      /* const size_t in_strides[NDIM + 2] = */
      {in_arr_strides[0],
       in_arr_strides[1],
       in_arr_strides[2],
       in_arr_strides[3],
       in_arr_strides[4]},
      /* const size_t wt_strides[NDIM + 2] = */
      {wt_arr_strides[0],
       wt_arr_strides[1],
       wt_arr_strides[2],
       wt_arr_strides[3],
       wt_arr_strides[4]},
      /* const size_t out_strides[NDIM + 2] = */
      {out.strides(0),
       out.strides(1),
       out.strides(2),
       out.strides(3),
       out.strides(4)},
      /* const int groups = */ groups,
      /* const bool flip = */ flip,
  };
  return dispatch_conv_3D_gpu(s, d, in, wt, out, conv_params, copies);
}

} // namespace

void Convolution::eval_gpu(const std::vector<array>& inputs, array& out) {
  auto& s = stream();
  auto& d = metal::device(s.device);

  // Intermediates that are put here will be added to the command encoder as
  // temporaries.
  std::vector<array> copies;

  // Some shortcuts for brevity
  const array& in = inputs[0];
  const array& wt = inputs[1];

  if (out.size() == 0) {
    out.set_data(allocator::malloc(0));
    return;
  }

  // Return 0s if either input is empty
  if (in.size() == 0 || wt.size() == 0) {
    array zero = array(0, out.dtype());
    fill_gpu(zero, out, s);
    metal::get_command_encoder(s).add_temporary(std::move(zero));
    return;
  }

  // 3D conv
  if (out.ndim() == 5) {
    conv_3D_gpu(
        s,
        d,
        in,
        wt,
        out,
        padding_lo_,
        kernel_strides_,
        kernel_dilation_,
        input_dilation_,
        groups_,
        flip_,
        copies);
  }
  // 2D conv
  else if (out.ndim() == 4) {
    conv_2D_gpu(
        s,
        d,
        in,
        wt,
        out,
        padding_lo_,
        kernel_strides_,
        kernel_dilation_,
        input_dilation_,
        groups_,
        flip_,
        copies);
  }
  // 1D conv
  else if (out.ndim() == 3) {
    conv_1D_gpu(
        s,
        d,
        in,
        wt,
        out,
        padding_lo_,
        kernel_strides_,
        kernel_dilation_,
        input_dilation_,
        groups_,
        flip_,
        copies);
  }
  // Throw error
  else {
    throw std::invalid_argument(
        "[Convolution::eval_gpu] Only supports 1D, 2D or 3D convolutions.");
  }

  // Record copies
  if (!copies.empty()) {
    metal::get_command_encoder(s).add_temporaries(std::move(copies));
  }
}

} // namespace mlx::core
