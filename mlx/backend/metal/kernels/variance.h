#include <metal_stdlib>
using namespace metal;

kernel void variance_f16(
    device const half* x [[buffer(0)]],
    device half* y [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant float& divisor [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd [[simdgroup_index_in_threadgroup]]) {
  threadgroup float partial[32];
  x += row * n;
  float mean = float(x[0]);
  for (int pass = 0; pass < 2; ++pass) {
    float sum = 0;
    for (uint i = tid; i < n; i += threads) {
      float d = float(x[i]) - mean;
      sum += pass == 0 ? d : d * d;
    }
    sum = simd_sum(sum);
    if (lane == 0) {
      partial[simd] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < threads / 32 ? partial[lane] : 0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (pass == 0) {
      mean += sum / n;
    } else if (tid == 0) {
      y[row] = half(sum / divisor);
    }
  }
}
