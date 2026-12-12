// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <optional>

#include "mlx/api.h"
#include "mlx/backend/common/custom_kernel.h"
#include "mlx/utils.h"

namespace mlx::core::fast {

/** Fused root-mean-square normalization. */
MLX_API array rms_norm(
    const array& x,
    const std::optional<array>& weight,
    float eps,
    StreamOrDevice s = {});

/** Fused layer normalization. */
MLX_API array layer_norm(
    const array& x,
    const std::optional<array>& weight,
    const std::optional<array>& bias,
    float eps,
    StreamOrDevice s = {});

/** Fused cross entropy with class indices as targets. */
MLX_API array
cross_entropy(const array& logits, const array& targets, StreamOrDevice s = {});

/** Applies rotary position embeddings with a scalar offset. */
MLX_API array rope(
    const array& x,
    int dims,
    bool traditional,
    std::optional<float> base,
    float scale,
    int offset,
    const std::optional<array>& freqs = std::nullopt,
    StreamOrDevice s = {});

/** Applies rotary position embeddings with per-token offsets. */
MLX_API array rope(
    const array& x,
    int dims,
    bool traditional,
    std::optional<float> base,
    float scale,
    const array& offset,
    const std::optional<array>& freqs = std::nullopt,
    StreamOrDevice s = {});

/** Computes: O = softmax(Q @ K.T) @ V **/
MLX_API array scaled_dot_product_attention(
    const array& queries,
    const array& keys,
    const array& values,
    const float scale,
    int window_size = -1,
    const std::string& mask_mode = "",
    std::optional<array> mask_arr = {},
    const std::optional<array>& sinks = {},
    bool force_fused = false,
    StreamOrDevice s = {});

/**
 * Same as scaled_dot_product_attention. When return_lse is true, also returns
 * the float32 logsumexp of the attention scores with shape [B, N_q, T_q, 1].
 * For float16/bfloat16 inputs the output is float32 as well.
 */
MLX_API std::vector<array> scaled_dot_product_attention(
    const array& queries,
    const array& keys,
    const array& values,
    const float scale,
    int window_size,
    const std::string& mask_mode,
    std::optional<array> mask_arr,
    const std::optional<array>& sinks,
    bool force_fused,
    bool return_lse,
    StreamOrDevice s = {});

/**
 * Updates recurrent state with the gated delta rule.
 *
 * Returns the output and the final state [B, Hv, Dv, Dk]. With `state_at`
 * = c (0 < c < T) the state output is [2, B, Hv, Dv, Dk] and holds the states
 * after c and after T time steps. With `intermediate_states` it is [T, B, Hv,
 * Dv, Dk] and holds the state after every time step.
 */
MLX_API std::vector<array> gated_delta_update(
    const array& queries,
    const array& keys,
    const array& values,
    const array& gates,
    const array& beta_,
    const std::optional<array>& initial_state = std::nullopt,
    const std::optional<array>& mask = std::nullopt,
    std::optional<int> state_at = std::nullopt,
    bool intermediate_states = false,
    StreamOrDevice s = {});

using CustomKernelFunction = std::function<std::vector<array>(
    const std::vector<array>&,
    const std::vector<Shape>&,
    const std::vector<Dtype>&,
    std::tuple<int, int, int>,
    std::tuple<int, int, int>,
    std::vector<std::pair<std::string, TemplateArg>>,
    std::optional<float>,
    bool,
    StreamOrDevice)>;

/** Creates a callable for a custom Metal kernel. */
MLX_API CustomKernelFunction metal_kernel(
    const std::string& name,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names,
    const std::string& source,
    const std::string& header = "",
    bool ensure_row_contiguous = true,
    bool atomic_outputs = false,
    const CompileOptions& compile_options = {});

/** Creates a callable for a custom CUDA kernel. */
MLX_API CustomKernelFunction cuda_kernel(
    const std::string& name,
    const std::vector<std::string>& input_names,
    const std::vector<std::string>& output_names,
    const std::string& source,
    const std::string& header = "",
    bool ensure_row_contiguous = true,
    int shared_memory = 0);

/** Runs a precompiled CUDA kernel with the given inputs and launch parameters.
 */
MLX_API std::vector<array> precompiled_cuda_kernel(
    const std::string& name,
    const std::string& compiled_source,
    const std::vector<array>& inputs,
    const std::vector<Shape>& output_shapes,
    const std::vector<Dtype>& output_dtypes,
    const std::vector<ScalarArg>& scalars,
    std::tuple<int, int, int> grid,
    std::tuple<int, int, int> threadgroup,
    int shared_memory = 0,
    std::optional<float> init_value = std::nullopt,
    bool ensure_row_contiguous = false,
    StreamOrDevice s = {});

} // namespace mlx::core::fast
