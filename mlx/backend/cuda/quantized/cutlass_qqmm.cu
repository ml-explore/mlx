// Copyright © 2026 Apple Inc.

#include "mlx/backend/cuda/quantized/cutlass_qqmm.h"

#include "mlx/backend/cuda/cutlass_utils.cuh"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/utils.h"
#include "mlx/dtype_utils.h"

#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/detail/sm100_blockscaled_layout.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>

namespace mlx::core {

namespace {

#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)

using namespace cute;

template <
    typename ElementA_,
    int AlignmentA_,
    typename ElementB_,
    int AlignmentB_,
    typename ElementD_,
    typename MmaTileShape_,
    typename ClusterShape_>
struct MxBlockScaledGemmConfig {
  using ElementA = ElementA_;
  using LayoutATag = cutlass::layout::RowMajor;
  static constexpr int AlignmentA = AlignmentA_;

  using ElementB = ElementB_;
  using LayoutBTag = cutlass::layout::ColumnMajor;
  static constexpr int AlignmentB = AlignmentB_;

  using ElementD = ElementD_;
  using ElementC = void;
  using LayoutCTag = cutlass::layout::RowMajor;
  using LayoutDTag = cutlass::layout::RowMajor;
  static constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;
  static constexpr int AlignmentC = AlignmentD;

  using ElementAccumulator = float;
  using ArchTag = cutlass::arch::Sm100;
  using OperatorClass = cutlass::arch::OpClassBlockScaledTensorOp;
  using MmaTileShape = MmaTileShape_;
  using ClusterShape = ClusterShape_;

  using CollectiveEpilogue =
      typename cutlass::epilogue::collective::CollectiveBuilder<
          ArchTag,
          OperatorClass,
          MmaTileShape,
          ClusterShape,
          cutlass::epilogue::collective::EpilogueTileAuto,
          ElementAccumulator,
          ElementAccumulator,
          ElementC,
          LayoutCTag,
          AlignmentC,
          ElementD,
          LayoutDTag,
          AlignmentD,
          cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;

  using CollectiveMainloop =
      typename cutlass::gemm::collective::CollectiveBuilder<
          ArchTag,
          OperatorClass,
          ElementA,
          LayoutATag,
          AlignmentA,
          ElementB,
          LayoutBTag,
          AlignmentB,
          ElementAccumulator,
          MmaTileShape,
          ClusterShape,
          cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
              sizeof(typename CollectiveEpilogue::SharedStorage))>,
          cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      cute::Shape<int, int, int, int>,
      CollectiveMainloop,
      CollectiveEpilogue,
      void>;

  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
};

template <typename Config>
void run_cutlass_gemm(
    cu::CommandEncoder& encoder,
    int M,
    int N,
    int K,
    array& out,
    const array& a,
    const array& b,
    const array& a_scale,
    const array& b_scale) {
  using Gemm = typename Config::Gemm;
  using GemmKernel = typename Config::GemmKernel;
  using ElementA = typename Config::ElementA;
  using ElementB = typename Config::ElementB;
  using ElementD = typename Config::ElementD;
  using ClusterShape = typename Config::ClusterShape;
  using BlkScaledConfig =
      typename GemmKernel::CollectiveMainloop::Sm1xxBlkScaledConfig;

  typename GemmKernel::StrideA stride_A{
      int64_t(K), cute::Int<1>{}, int64_t(M) * K};
  typename GemmKernel::StrideB stride_B{
      int64_t(K), cute::Int<1>{}, int64_t(N) * K};
  typename GemmKernel::StrideD stride_D{
      int64_t(N), cute::Int<1>{}, int64_t(M) * N};

  auto layout_SFA =
      BlkScaledConfig::tile_atom_to_shape_SFA(make_shape(M, N, K, 1));
  auto layout_SFB =
      BlkScaledConfig::tile_atom_to_shape_SFB(make_shape(M, N, K, 1));

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = encoder.device().cuda_device();
  static thread_local int cached_dev = -1;
  static thread_local int cached_sm_count = 0;
  if (cached_dev != hw_info.device_id) {
    cached_dev = hw_info.device_id;
    cached_sm_count =
        cutlass::KernelHardwareInfo::query_device_multiprocessor_count(
            hw_info.device_id);
  }
  hw_info.sm_count = cached_sm_count;

  typename Gemm::Arguments arguments{
      cutlass::gemm::GemmUniversalMode::kGemm,
      {M, N, K, 1},
      {reinterpret_cast<const typename ElementA::DataType*>(gpu_ptr<void>(a)),
       stride_A,
       reinterpret_cast<const typename ElementB::DataType*>(gpu_ptr<void>(b)),
       stride_B,
       reinterpret_cast<const typename ElementA::ScaleFactorType*>(
           gpu_ptr<void>(a_scale)),
       layout_SFA,
       reinterpret_cast<const typename ElementB::ScaleFactorType*>(
           gpu_ptr<void>(b_scale)),
       layout_SFB},
      {{1.0f, 0.0f},
       nullptr,
       stride_D,
       reinterpret_cast<ElementD*>(gpu_ptr<void>(out)),
       stride_D},
      hw_info};

  CHECK_CUTLASS_ERROR(Gemm::can_implement(arguments));

  size_t workspace_size = Gemm::get_workspace_size(arguments);
  void* workspace_ptr = nullptr;
  if (workspace_size > 0) {
    array workspace(
        cu::malloc_async(workspace_size, encoder),
        {static_cast<int>(workspace_size)},
        int8);
    encoder.add_temporary(workspace);
    workspace_ptr = gpu_ptr<void>(workspace);
    auto capture = encoder.capture_context();
    CHECK_CUTLASS_ERROR(GemmKernel::initialize_workspace(
        arguments, workspace_ptr, encoder.stream()));
  }

  constexpr int smem_size = GemmKernel::SharedStorageSize;
  if constexpr (smem_size >= (48 << 10)) {
    static thread_local int attr_dev = -1;
    if (attr_dev != hw_info.device_id) {
      CHECK_CUDA_ERROR(cudaFuncSetAttribute(
          cutlass::device_kernel<GemmKernel>,
          cudaFuncAttributeMaxDynamicSharedMemorySize,
          smem_size));
      attr_dev = hw_info.device_id;
    }
  }

  auto params = GemmKernel::to_underlying_arguments(arguments, workspace_ptr);
  dim3 grid = Gemm::get_grid_shape(params);
  dim3 block = GemmKernel::get_block_shape();
  dim3 cluster = (cute::size(ClusterShape{}) > 1)
      ? dim3(
            cute::size<0>(ClusterShape{}),
            cute::size<1>(ClusterShape{}),
            cute::size<2>(ClusterShape{}))
      : dim3(0, 0, 0);

  encoder.set_input_array(a);
  encoder.set_input_array(b);
  encoder.set_input_array(a_scale);
  encoder.set_input_array(b_scale);
  encoder.set_output_array(out);

  encoder.add_kernel_node_ex(
      cutlass::device_kernel<GemmKernel>,
      grid,
      block,
      cluster,
      smem_size,
      params);
}

template <
    typename ElementA,
    int AlignmentA,
    typename ElementB,
    int AlignmentB,
    typename TileSmall,
    typename TileMedium,
    typename TileLarge,
    int LargeMinM,
    int LargeMinN,
    typename ElementD>
void dispatch_tile(
    cu::CommandEncoder& encoder,
    int M,
    int N,
    int K,
    array& out,
    const array& a,
    const array& b,
    const array& a_scale,
    const array& b_scale) {
  if constexpr (LargeMinM > 0 && LargeMinN > 0) {
    if (M >= LargeMinM && N >= LargeMinN) {
      using Config = MxBlockScaledGemmConfig<
          ElementA,
          AlignmentA,
          ElementB,
          AlignmentB,
          ElementD,
          TileLarge,
          cute::Shape<_2, _1, _1>>;
      run_cutlass_gemm<Config>(encoder, M, N, K, out, a, b, a_scale, b_scale);
      return;
    }
  }
  if (M > 128 && N > 128) {
    using Config = MxBlockScaledGemmConfig<
        ElementA,
        AlignmentA,
        ElementB,
        AlignmentB,
        ElementD,
        TileMedium,
        cute::Shape<_2, _1, _1>>;
    run_cutlass_gemm<Config>(encoder, M, N, K, out, a, b, a_scale, b_scale);
  } else {
    using Config = MxBlockScaledGemmConfig<
        ElementA,
        AlignmentA,
        ElementB,
        AlignmentB,
        ElementD,
        TileSmall,
        cute::Shape<_1, _1, _1>>;
    run_cutlass_gemm<Config>(encoder, M, N, K, out, a, b, a_scale, b_scale);
  }
}

template <
    typename ElementA,
    int AlignmentA,
    typename ElementB,
    int AlignmentB,
    typename TileSmall,
    typename TileMedium,
    typename TileLarge = TileMedium,
    int LargeMinM = 0,
    int LargeMinN = 0>
void dispatch_out_dtype(
    cu::CommandEncoder& encoder,
    int M,
    int N,
    int K,
    array& out,
    const array& a,
    const array& b,
    const array& a_scale,
    const array& b_scale) {
  switch (out.dtype()) {
    case bfloat16:
      dispatch_tile<
          ElementA,
          AlignmentA,
          ElementB,
          AlignmentB,
          TileSmall,
          TileMedium,
          TileLarge,
          LargeMinM,
          LargeMinN,
          cutlass::bfloat16_t>(encoder, M, N, K, out, a, b, a_scale, b_scale);
      break;
    case float16:
      dispatch_tile<
          ElementA,
          AlignmentA,
          ElementB,
          AlignmentB,
          TileSmall,
          TileMedium,
          TileLarge,
          LargeMinM,
          LargeMinN,
          cutlass::half_t>(encoder, M, N, K, out, a, b, a_scale, b_scale);
      break;
    case float32:
      dispatch_tile<
          ElementA,
          AlignmentA,
          ElementB,
          AlignmentB,
          TileSmall,
          TileMedium,
          TileLarge,
          LargeMinM,
          LargeMinN,
          float>(encoder, M, N, K, out, a, b, a_scale, b_scale);
      break;
    default:
      throw std::runtime_error(
          fmt::format(
              "[cutlass_qqmm] Unsupported output dtype: {}.",
              dtype_to_string(out.dtype())));
  }
}

#endif // defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)

} // namespace

bool cutlass_qqmm_supported(
    cu::Device& device,
    QuantizationMode mode_x,
    QuantizationMode mode_w,
    int M,
    int N,
    int K,
    Dtype out_dtype) {
#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
  if (device.compute_capability_major() != 10) {
    return false;
  }
  if (out_dtype != bfloat16 && out_dtype != float16 && out_dtype != float32) {
    return false;
  }
  if ((N * size_of(out_dtype)) % 16 != 0) {
    return false;
  }
  if (mode_x == QuantizationMode::Mxfp4 && mode_w == QuantizationMode::Mxfp4) {
    return (K % 32 == 0);
  }
  if ((mode_x == QuantizationMode::Mxfp8 &&
       mode_w == QuantizationMode::Mxfp4) ||
      (mode_x == QuantizationMode::Mxfp4 &&
       mode_w == QuantizationMode::Mxfp8)) {
    return (K % 128 == 0);
  }
#endif
  return false;
}

void cutlass_qqmm(
    cu::CommandEncoder& encoder,
    int M,
    int N,
    int K,
    array& out,
    const array& a,
    const array& b,
    const array& a_scale,
    const array& b_scale,
    QuantizationMode mode_x,
    QuantizationMode mode_w) {
#if defined(CUTLASS_ARCH_MMA_SM100_SUPPORTED)
  using MxFp8 = cutlass::mx_float8_t<cutlass::float_e4m3_t>;
  using MxFp4 = cutlass::mx_float4_t<cutlass::float_e2m1_t>;

  if (mode_x == QuantizationMode::Mxfp8 && mode_w == QuantizationMode::Mxfp4) {
    dispatch_out_dtype<
        MxFp8,
        16,
        MxFp4,
        128,
        cute::Shape<_128, _128, _128>,
        cute::Shape<_256, _128, _128>,
        cute::Shape<_256, _256, _128>,
        8192,
        8192>(encoder, M, N, K, out, a, b, a_scale, b_scale);
  } else if (
      mode_x == QuantizationMode::Mxfp4 && mode_w == QuantizationMode::Mxfp8) {
    dispatch_out_dtype<
        MxFp4,
        128,
        MxFp8,
        16,
        cute::Shape<_128, _128, _128>,
        cute::Shape<_256, _128, _128>>(
        encoder, M, N, K, out, a, b, a_scale, b_scale);
  } else if (
      mode_x == QuantizationMode::Mxfp4 && mode_w == QuantizationMode::Mxfp4) {
    dispatch_out_dtype<
        MxFp4,
        32,
        MxFp4,
        32,
        cute::Shape<_128, _128, _256>,
        cute::Shape<_256, _128, _256>,
        cute::Shape<_256, _256, _256>,
        4096,
        8192>(encoder, M, N, K, out, a, b, a_scale, b_scale);
  } else {
    throw std::runtime_error("[cutlass_qqmm] Unsupported mode combination.");
  }
#else
  throw std::runtime_error(
      "[cutlass_qqmm] CUTLASS SM100 block-scaled GEMM is not available.");
#endif
}

} // namespace mlx::core
