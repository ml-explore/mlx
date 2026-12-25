// Copyright © 2025 Apple Inc.

#include "mlx/backend/cuda/cublas_utils.h"
#include "mlx/backend/cuda/cutlass_utils.cuh"
#include "mlx/backend/cuda/device.h"
#include "mlx/backend/cuda/gemms/grouped_gemm.h"
#include "mlx/backend/cuda/kernel_utils.cuh"
#include "mlx/dtype_utils.h"

#include <cooperative_groups.h>
#include <cutlass/gemm/device/default_gemm_configuration.h>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <nvtx3/nvtx3.hpp>

namespace mlx::core {

using ProblemSize = cutlass::gemm::GemmCoord;

namespace cu {

namespace cg = cooperative_groups;

template <int N_READS>
__global__ void prepare_grouped_mm_data(
    const uint32_t* indices,
    size_t size,
    int group_count,
    int K,
    int N,
    int lda,
    int ldb,
    int item_size,
    int8_t* a_start,
    int8_t* b_start,
    int8_t* out_start,
    int64_t a_batch_stride,
    int64_t b_batch_stride,
    int64_t out_batch_stride,
    ProblemSize* problem_sizes,
    int64_t* a_lds,
    int64_t* b_lds,
    int64_t* out_lds,
    void** a_ptrs,
    void** b_ptrs,
    void** out_ptrs) {
  auto block = cg::this_thread_block();

  // cumsum(histogram(indices)) - offset for each group.
  extern __shared__ uint32_t cum_histo[];

  int group = block.thread_rank();
  if (group < group_count) {
    cum_histo[group] = 0;
  }

  block.sync();

  // Since |indices| is sorted, the position where element changes would be its
  // cumulative histogram.
  size_t elems_per_block = block.num_threads() * N_READS;
  for (int r = 0; r < cuda::ceil_div(size, elems_per_block); ++r) {
    // TODO: Use vectorized read.
    for (int i = 0; i < N_READS; ++i) {
      size_t pos = r * elems_per_block + group * N_READS + i;
      if (pos >= size) {
        break;
      }
      auto elem = indices[pos];
      auto next = pos < size - 1 ? indices[pos + 1] : group_count;
      while (elem < next) {
        cum_histo[elem] = pos + 1;
        elem++;
      }
    }
  }

  block.sync();

  if (group < group_count) {
    // Fill shapes.
    int delta =
        group == 0 ? cum_histo[0] : cum_histo[group] - cum_histo[group - 1];
    problem_sizes[group] = {delta, N, K};
    a_lds[group] = lda;
    b_lds[group] = ldb;
    out_lds[group] = N;
    // Fill pointers.
    auto offset = group == 0 ? 0 : cum_histo[group - 1];
    a_ptrs[group] =
        a_start + static_cast<int64_t>(offset) * item_size * a_batch_stride;
    b_ptrs[group] =
        b_start + static_cast<int64_t>(group) * item_size * b_batch_stride;
    out_ptrs[group] =
        out_start + static_cast<int64_t>(offset) * item_size * out_batch_stride;
  }
}

__global__ void prepare_segmented_mm_data(
    const uint32_t* segments,
    int num_segments,
    int M,
    int N,
    int lda,
    int ldb,
    int item_size,
    bool a_transposed,
    bool b_transposed,
    int8_t* a_start,
    int8_t* b_start,
    int8_t* out_start,
    ProblemSize* problem_sizes,
    int64_t* a_lds,
    int64_t* b_lds,
    int64_t* out_lds,
    void** a_ptrs,
    void** b_ptrs,
    void** out_ptrs) {
  int idx = cg::this_grid().thread_rank();
  if (idx >= num_segments)
    return;

  int64_t start = segments[2 * idx];
  int64_t end = segments[2 * idx + 1];
  int K_i = (end > start) ? static_cast<int>(end - start) : 0;

  problem_sizes[idx] = {M, N, K_i};
  a_lds[idx] = lda;
  b_lds[idx] = ldb;
  out_lds[idx] = N;

  // Offset into K dimension depends on layout:
  // A [M,K]: row-major offset = start, col-major offset = start * lda
  // B [K,N]: row-major offset = start * ldb, col-major offset = start
  int64_t a_offset = a_transposed ? start * lda : start;
  int64_t b_offset = b_transposed ? start : start * ldb;

  a_ptrs[idx] = a_start + a_offset * item_size;
  b_ptrs[idx] = b_start + b_offset * item_size;
  out_ptrs[idx] = out_start + static_cast<int64_t>(idx) * M * N * item_size;
}

} // namespace cu

namespace {

// Shared GEMM configuration for every type and arch.
template <typename T, typename ArchTag, int kAlignmentC>
struct CommonGemmConfiguration {
  using Element = T;
  using Arch = ArchTag;
  using Accumulator = std::conditional_t<(sizeof(T) < 4), float, T>;
  using EpilogueOutputOp = cutlass::epilogue::thread::
      LinearCombination<T, kAlignmentC, Accumulator, Accumulator>;
};

// Slow GEMM configuration as fallback.
template <
    typename T,
    typename Arch,
    int kAlignmentC = 1,
    bool kEnableTF32 = false,
    typename Enable = void>
struct GemmConfiguration : public CommonGemmConfiguration<T, Arch, 1> {
  using OpClass = cutlass::arch::OpClassSimt;
  using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 8>;
  using WarpShape = cutlass::gemm::GemmShape<32, 64, 8>;
  using InstructionShape = cutlass::gemm::GemmShape<1, 1, 1>;
  static const int kAlignmentAB = 1;
  static const int kStages = 2;
};

// Tensor core GEMM configuration for sm80 and later.
template <typename T, int kAlignmentC, int Stages>
struct TensorOpGemmConfiguration
    : public CommonGemmConfiguration<T, cutlass::arch::Sm80, kAlignmentC> {
  using OpClass = cutlass::arch::OpClassTensorOp;
  using ThreadblockShape = cutlass::gemm::GemmShape<256, 128, 32>;
  using WarpShape = cutlass::gemm::GemmShape<64, 64, 32>;
  using InstructionShape = cutlass::gemm::GemmShape<16, 8, 32 / sizeof(T)>;
  static const int kAlignmentAB = 1;
  static const int kStages = Stages;
};

// Specialized GEMM configuration for sm80 and later.
template <typename T, typename Arch, int kAlignmentC>
struct GemmConfiguration<
    T,
    Arch,
    kAlignmentC,
    true,
    std::enable_if_t<Arch::kMinComputeCapability >= 80 && sizeof(T) <= 4>>
    : public TensorOpGemmConfiguration<T, kAlignmentC, 2> {};

// Specialized GEMM configuration for tf32 on sm80, with 3 stages to use
// SM80_CP_ASYNC. That needs 144 KiB of shared memory, and sm86 and sm89 only
// allow 99 KiB per block, so they fall back to 2 stages.
template <int kAlignmentC>
struct GemmConfiguration<float, cutlass::arch::Sm80, kAlignmentC, true>
    : public TensorOpGemmConfiguration<float, kAlignmentC, 3> {
  using Fallback = TensorOpGemmConfiguration<float, kAlignmentC, 2>;
};

// Specialized GEMM configuration for 16-bit types with 128-bit loads on sm80
// and later.
template <typename T, int TileM, int TileN, int Stages>
struct AlignedGemmConfiguration
    : public CommonGemmConfiguration<T, cutlass::arch::Sm80, 8> {
  using OpClass = cutlass::arch::OpClassTensorOp;
  using ThreadblockShape = cutlass::gemm::GemmShape<TileM, TileN, 32>;
  using WarpShape = cutlass::gemm::GemmShape<64, 64, 32>;
  using InstructionShape = cutlass::gemm::GemmShape<16, 8, 16>;
  static const int kAlignmentAB = 8;
  static const int kStages = Stages;
};

// Get direct access to kernel.
template <typename GemmKernel>
class GemmGroupedEncoder
    : public cutlass::gemm::device::GemmGrouped<GemmKernel> {
 public:
  void encode(cu::CommandEncoder& encoder) {
    encoder.add_kernel_node_ex(
        cutlass::Kernel<GemmKernel>,
        {static_cast<uint32_t>(this->params_.threadblock_count), 1, 1},
        {GemmKernel::kThreadCount, 1, 1},
        {},
        sizeof(typename GemmKernel::SharedStorage),
        this->params_);
  }
};

template <typename GemmConfiguration, typename LayoutA, typename LayoutB>
using GroupedGemmKernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
    typename GemmConfiguration::Element,
    LayoutA,
    cutlass::ComplexTransform::kNone,
    GemmConfiguration::kAlignmentAB,
    typename GemmConfiguration::Element,
    LayoutB,
    cutlass::ComplexTransform::kNone,
    GemmConfiguration::kAlignmentAB,
    typename GemmConfiguration::Accumulator,
    cutlass::layout::RowMajor,
    typename GemmConfiguration::Accumulator,
    typename GemmConfiguration::OpClass,
    typename GemmConfiguration::Arch,
    typename GemmConfiguration::ThreadblockShape,
    typename GemmConfiguration::WarpShape,
    typename GemmConfiguration::InstructionShape,
    typename GemmConfiguration::EpilogueOutputOp,
    cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
    GemmConfiguration::kStages>::GemmKernel;

// A configuration that does not fit in the shared memory of every device can
// name a smaller one as its Fallback.
template <typename GemmConfiguration, typename = void>
struct has_fallback : std::false_type {};

template <typename GemmConfiguration>
struct has_fallback<
    GemmConfiguration,
    std::void_t<typename GemmConfiguration::Fallback>> : std::true_type {};

template <typename GemmConfiguration, typename LayoutA, typename LayoutB>
void grouped_gemm_v2_launch(
    int group_count,
    ProblemSize* problem_sizes,
    int64_t* a_lds,
    int64_t* b_lds,
    int64_t* out_lds,
    void* a_ptrs,
    void* b_ptrs,
    void* out_ptrs,
    cu::CommandEncoder& encoder) {
  using GemmKernel = GroupedGemmKernel<GemmConfiguration, LayoutA, LayoutB>;
  constexpr int smem_bytes = sizeof(typename GemmKernel::SharedStorage);
  int max_smem_bytes = encoder.device().max_shared_memory_per_block_optin();
  if (smem_bytes > max_smem_bytes) {
    if constexpr (has_fallback<GemmConfiguration>::value) {
      return grouped_gemm_v2_launch<
          typename GemmConfiguration::Fallback,
          LayoutA,
          LayoutB>(
          group_count,
          problem_sizes,
          a_lds,
          b_lds,
          out_lds,
          a_ptrs,
          b_ptrs,
          out_ptrs,
          encoder);
    } else {
      throw std::runtime_error(
          fmt::format(
              "[grouped_gemm] Kernel needs {} bytes of shared memory but the "
              "device allows {}.",
              smem_bytes,
              max_smem_bytes));
    }
  }

  using GemmGrouped = GemmGroupedEncoder<GemmKernel>;
  static int threadblock_count = GemmGrouped::sufficient();
  typename GemmGrouped::Arguments args(
      problem_sizes,
      group_count,
      threadblock_count,
      {/* alpha */ 1, /* beta */ 0},
      reinterpret_cast<typename GemmGrouped::ElementA**>(a_ptrs),
      reinterpret_cast<typename GemmGrouped::ElementB**>(b_ptrs),
      reinterpret_cast<typename GemmGrouped::ElementC**>(out_ptrs),
      reinterpret_cast<typename GemmGrouped::ElementC**>(out_ptrs),
      a_lds,
      b_lds,
      out_lds,
      out_lds);

  GemmGrouped gemm;
  CHECK_CUTLASS_ERROR(gemm.initialize(
      args,
      allocate_workspace(encoder, gemm.get_workspace_size(args)),
      encoder.stream()));
  gemm.encode(encoder);
}

// Invoke the grouped GEMM of CUTLASS 2.x API, which supports small alignments.
template <typename GemmConfiguration>
void grouped_gemm_v2(
    bool a_transposed,
    bool b_transposed,
    int group_count,
    ProblemSize* problem_sizes,
    int64_t* a_lds,
    int64_t* b_lds,
    int64_t* out_lds,
    void* a_ptrs,
    void* b_ptrs,
    void* out_ptrs,
    cu::CommandEncoder& encoder) {
  dispatch_bool(a_transposed, [&](auto a_transposed_tag) {
    dispatch_bool(b_transposed, [&](auto b_transposed_tag) {
      using LayoutA = std::conditional_t<
          a_transposed_tag.value,
          cutlass::layout::ColumnMajor,
          cutlass::layout::RowMajor>;
      using LayoutB = std::conditional_t<
          b_transposed_tag.value,
          cutlass::layout::ColumnMajor,
          cutlass::layout::RowMajor>;
      grouped_gemm_v2_launch<GemmConfiguration, LayoutA, LayoutB>(
          group_count,
          problem_sizes,
          a_lds,
          b_lds,
          out_lds,
          a_ptrs,
          b_ptrs,
          out_ptrs,
          encoder);
    });
  });
}

template <typename F>
void dispatch_cutlass_arch(cu::Device& device, F&& f) {
  if (device.compute_capability_major() < 8) {
    f(type_identity<cutlass::arch::Sm75>{});
  } else if (device.compute_capability_major() == 8) {
    f(type_identity<cutlass::arch::Sm80>{});
  } else {
    f(type_identity<cutlass::arch::Sm90>{});
  }
}

template <int kTileM, int kTileN, int kStages>
auto* get_grouped_mm_funcion(
    Dtype dtype,
    int N,
    bool aligned,
    cu::Device& device) {
  auto* fun = grouped_gemm_v2<GemmConfiguration<float, cutlass::arch::Sm75>>;
  dispatch_float_types(dtype, "grouped_gemm_v2", [&](auto type_tag) {
    using DataType = cutlass_type_t<MLX_GET_TYPE(type_tag)>;
    if constexpr (sizeof(DataType) == 2) {
      if (aligned && device.compute_capability_major() >= 8) {
        fun = grouped_gemm_v2<
            AlignedGemmConfiguration<DataType, kTileM, kTileN, kStages>>;
        return;
      }
    }
    dispatch_cutlass_arch(device, [&](auto arch_tag) {
      using Arch = MLX_GET_TYPE(arch_tag);
      dispatch_bool(N % 8 == 0, [&](auto is_out_aligned) {
        constexpr int kAlignmentC = is_out_aligned ? 8 : 1;
        dispatch_bool(env::enable_tf32(), [&](auto kEnableTF32) {
          fun = grouped_gemm_v2<
              GemmConfiguration<DataType, Arch, kAlignmentC, kEnableTF32>>;
        });
      });
    });
  });
  return fun;
}

inline bool is_16_byte_aligned(const array& x) {
  return reinterpret_cast<uintptr_t>(gpu_ptr<void>(x)) % 16 == 0;
}

} // namespace

void cutlass_grouped_gemm_unaligned(
    bool a_transposed,
    int lda,
    bool b_transposed,
    int ldb,
    int64_t b_batch_stride,
    int group_count,
    const array& a,
    const array& b,
    const array& indices,
    array& out,
    cu::CommandEncoder& encoder) {
  if (group_count > 1024) {
    throw std::runtime_error(
        "[gather_mm] Group count can not be larger than 1024.");
  }

  int K = a.shape(-1);
  int N = b.shape(-1);

  // Prepare device pointers for matmul.
  int problem_sizes_nbytes =
      group_count * cuda::ceil_div(sizeof(ProblemSize), 8) * 8;
  int nbytes = problem_sizes_nbytes +
      group_count * (3 * sizeof(void*) + 3 * sizeof(int64_t));
  nbytes = cuda::ceil_div(nbytes, 256) * 256;
  array gemm_args(cu::malloc_async(nbytes, encoder), {nbytes}, int8);
  encoder.add_temporary(gemm_args);

  ProblemSize* problem_sizes = gpu_ptr<ProblemSize>(gemm_args);
  int64_t* a_lds = gpu_ptr<int64_t>(gemm_args) + problem_sizes_nbytes / 8;
  int64_t* b_lds = a_lds + group_count;
  int64_t* out_lds = b_lds + group_count;
  void** a_ptrs = reinterpret_cast<void**>(out_lds + group_count);
  void** b_ptrs = a_ptrs + group_count;
  void** out_ptrs = b_ptrs + group_count;

  // Fill the pointers by computing offsets from indices.
  constexpr int N_READS = 4;
  int n_threads = cuda::ceil_div(indices.size(), N_READS);
  n_threads = group_count < n_threads ? n_threads : group_count;
  dim3 block_dims(std::min(n_threads, 1024));
  dim3 num_blocks(1);

  encoder.set_input_array(indices);
  encoder.set_output_array(gemm_args);
  encoder.add_kernel_node_ex(
      cu::prepare_grouped_mm_data<N_READS>,
      num_blocks,
      block_dims,
      {},
      group_count * sizeof(uint32_t), // sizeof(cum_histo)
      gpu_ptr<uint32_t>(indices),
      indices.size(),
      group_count,
      K,
      N,
      lda,
      ldb,
      out.itemsize(),
      gpu_ptr<int8_t>(a),
      gpu_ptr<int8_t>(b),
      gpu_ptr<int8_t>(out),
      int64_t(a.shape(-2)) * a.shape(-1), // a_batch_stride
      b_batch_stride,
      int64_t(out.shape(-2)) * out.shape(-1), // out_batch_stride
      problem_sizes,
      a_lds,
      b_lds,
      out_lds,
      a_ptrs,
      b_ptrs,
      out_ptrs);

  // Invoke grouped GEMM.
  encoder.set_input_array(a);
  encoder.set_input_array(b);
  encoder.set_input_array(gemm_args);
  encoder.set_output_array(out);
  // Use 128-bit loads when the rows of all groups are 16-byte aligned.
  bool aligned = !a_transposed && K % 8 == 0 && N % 8 == 0 && lda % 8 == 0 &&
      ldb % 8 == 0 && b_batch_stride % 8 == 0 && is_16_byte_aligned(a) &&
      is_16_byte_aligned(b) && is_16_byte_aligned(out);
  auto* fun = get_grouped_mm_funcion<128, 256, 4>(
      a.dtype(), N, aligned, encoder.device());
  fun(a_transposed,
      b_transposed,
      group_count,
      problem_sizes,
      a_lds,
      b_lds,
      out_lds,
      a_ptrs,
      b_ptrs,
      out_ptrs,
      encoder);
}

void cutlass_segmented_mm(
    bool a_transposed,
    int lda,
    bool b_transposed,
    int ldb,
    int num_segments,
    int M,
    int N,
    const array& a,
    const array& b,
    const array& segments,
    array& out,
    cu::CommandEncoder& encoder) {
  // Allocate grouped GEMM args on device.
  int problem_sizes_nbytes =
      num_segments * cuda::ceil_div(sizeof(ProblemSize), 8) * 8;
  int nbytes = problem_sizes_nbytes +
      num_segments * (3 * sizeof(void*) + 3 * sizeof(int64_t));
  nbytes = cuda::ceil_div(nbytes, 256) * 256;
  array gemm_args(cu::malloc_async(nbytes, encoder), {nbytes}, int8);
  encoder.add_temporary(gemm_args);

  ProblemSize* problem_sizes = gpu_ptr<ProblemSize>(gemm_args);
  int64_t* a_lds = gpu_ptr<int64_t>(gemm_args) + problem_sizes_nbytes / 8;
  int64_t* b_lds = a_lds + num_segments;
  int64_t* out_lds = b_lds + num_segments;
  void** a_ptrs = reinterpret_cast<void**>(out_lds + num_segments);
  void** b_ptrs = a_ptrs + num_segments;
  void** out_ptrs = b_ptrs + num_segments;

  // Build problem descriptions from segments on the GPU.
  int block_size = std::min(num_segments, 256);
  int num_blocks = cuda::ceil_div(num_segments, block_size);

  encoder.set_input_array(segments);
  encoder.set_output_array(gemm_args);
  encoder.add_kernel_node_ex(
      cu::prepare_segmented_mm_data,
      dim3(num_blocks),
      dim3(block_size),
      {},
      0,
      gpu_ptr<uint32_t>(segments),
      num_segments,
      M,
      N,
      static_cast<int>(lda),
      static_cast<int>(ldb),
      static_cast<int>(out.itemsize()),
      a_transposed,
      b_transposed,
      gpu_ptr<int8_t>(a),
      gpu_ptr<int8_t>(b),
      gpu_ptr<int8_t>(out),
      problem_sizes,
      a_lds,
      b_lds,
      out_lds,
      a_ptrs,
      b_ptrs,
      out_ptrs);

  // Dispatch grouped GEMM.
  encoder.set_input_array(a);
  encoder.set_input_array(b);
  encoder.set_input_array(gemm_args);
  encoder.set_output_array(out);
  // Use 128-bit loads when all segments start at aligned rows of a and b. This
  // needs a column-major a and a row-major b. Keep the 2 stages of the default
  // configuration, as with more stages the pipeline loads tiles for empty
  // segments.
  bool aligned = a_transposed && !b_transposed && M % 8 == 0 && N % 8 == 0 &&
      lda % 8 == 0 && ldb % 8 == 0 && is_16_byte_aligned(a) &&
      is_16_byte_aligned(b) && is_16_byte_aligned(out);
  auto* fun = get_grouped_mm_funcion<256, 128, 2>(
      a.dtype(), N, aligned, encoder.device());
  fun(a_transposed,
      b_transposed,
      num_segments,
      problem_sizes,
      a_lds,
      b_lds,
      out_lds,
      a_ptrs,
      b_ptrs,
      out_ptrs,
      encoder);
}

} // namespace mlx::core
