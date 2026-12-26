// Copyright © 2026 Apple Inc.

#include "doctest/doctest.h"
#include "mlx/mlx.h"

#include "mlx/backend/cuda/allocator.h"
#include "mlx/backend/cuda/dlpack.h"

#ifdef _WIN32
#include "mlx/backend/cuda/wddm.h"
#endif

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

using namespace mlx::core;

namespace {

bool memory_pools_supported() {
  int supported = 0;
  REQUIRE_EQ(
      cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported, 0),
      cudaSuccess);
  return supported;
}

cudaMemoryType residency(void* ptr) {
  cudaPointerAttributes attr{};
  REQUIRE_EQ(cudaPointerGetAttributes(&attr, ptr), cudaSuccess);
  return attr.type;
}

struct CacheLimitGuard {
  ~CacheLimitGuard() {
    set_cache_limit(previous);
  }

  size_t previous;
};

struct MemoryLimitGuard {
  ~MemoryLimitGuard() {
    set_memory_limit(previous);
  }

  size_t previous;
};

} // namespace

constexpr uint64_t gib = 1ULL << 30;

#ifdef _WIN32
TEST_CASE("test memory limit from budget") {
  CHECK_EQ(
      cu::memory_limit_from_budget(24 * gib, 8 * gib, 6 * gib),
      22 * gib - (24 * gib) / 20);
  CHECK_EQ(
      cu::memory_limit_from_budget(24 * gib, 4 * gib, 6 * gib),
      24 * gib - (24 * gib) / 20);
  CHECK_EQ(cu::memory_limit_from_budget(24 * gib, 25 * gib, 0), 0);
}

TEST_CASE("test wddm memory limit") {
  MemoryLimitGuard memory_limit{
      set_memory_limit(std::numeric_limits<size_t>::max())};
  cudaDeviceProp default_properties{};
  REQUIRE_EQ(cudaGetDeviceProperties(&default_properties, 0), cudaSuccess);
  auto default_limit = get_memory_limit();
  if (default_properties.memoryPoolsSupported &&
      !default_properties.integrated && !default_properties.tccDriver &&
      default_properties.luidDeviceNodeMask != 0) {
    CHECK_LT(default_limit, std::numeric_limits<size_t>::max());
  }
}
#endif // _WIN32

TEST_CASE("test clear cache trims CUDA pool") {
  if (!memory_pools_supported()) {
    return;
  }

  cudaMemPool_t pool = nullptr;
  REQUIRE_EQ(cudaDeviceGetDefaultMemPool(&pool, 0), cudaSuccess);

  CacheLimitGuard cache_limit{set_cache_limit(gib)};
  clear_cache();

  uint64_t initial_reserved = 0;
  REQUIRE_EQ(
      cudaMemPoolGetAttribute(
          pool, cudaMemPoolAttrReservedMemCurrent, &initial_reserved),
      cudaSuccess);

  auto s = default_stream(Device::gpu);
  {
    auto a = zeros({16 * 1024 * 1024}, float32, s);
    eval(a);
    synchronize(s);
  }
  CHECK_GE(get_cache_memory(), 64ULL << 20);

  uint64_t allocated_reserved = 0;
  REQUIRE_EQ(
      cudaMemPoolGetAttribute(
          pool, cudaMemPoolAttrReservedMemCurrent, &allocated_reserved),
      cudaSuccess);
  CHECK_GT(allocated_reserved, initial_reserved);

  clear_cache();
  uint64_t final_reserved = 0;
  REQUIRE_EQ(
      cudaMemPoolGetAttribute(
          pool, cudaMemPoolAttrReservedMemCurrent, &final_reserved),
      cudaSuccess);
  CHECK_LT(final_reserved, allocated_reserved);
}

TEST_CASE("test host data is moved to device memory") {
  auto data = [](const array& a) {
    return static_cast<cu::CudaBuffer*>(a.buffer().ptr())->data;
  };
  std::vector<float> v(1 << 20, 2.0f);
  array a(v.begin(), {1 << 20});
  CHECK_NE(residency(data(a)), cudaMemoryTypeHost);
  CHECK_EQ(sum(a).item<float>(), 2.0f * (1 << 20));

  // Arrays for a CPU default device stay on the host.
  set_default_device(Device::cpu);
  array b(v.begin(), {1 << 20});
  set_default_device(Device::gpu);
  CHECK_NE(residency(data(b)), cudaMemoryTypeDevice);
}

TEST_CASE("test eval after cuda error") {
  auto s = default_stream(Device::gpu);
  // A failed allocation sets a CUDA error on the calling thread.
  CHECK_THROWS(eval(zeros({1 << 20, 1 << 20}, float32, s)));
  // The error must not resurface in later evaluations.
  auto a = ones({4}, float32, s);
  CHECK_NOTHROW(eval(a));
  CHECK(array_equal(a, ones({4})).item<bool>());
}

TEST_CASE("test shared cuda memory") {
  int n = 1 << 14;
  int* ptr;
  REQUIRE_EQ(cudaMalloc(&ptr, n * sizeof(int)), cudaSuccess);
  std::vector<int> values(n, 3);
  REQUIRE_EQ(
      cudaMemcpy(ptr, values.data(), n * sizeof(int), cudaMemcpyHostToDevice),
      cudaSuccess);

  // Worker threads free the memory, so wait for them.
  auto is_freed = [active = get_active_memory()]() {
    for (int i = 0; i < 1000 && get_active_memory() > active; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return get_active_memory() <= active;
  };

  // Memory of another framework survives a host read and a release.
  {
    array x(
        allocator::Data(
            cu::wrap_memory(ptr, n * sizeof(int), 0, false),
            [](allocator::Buffer b) { allocator::release(b); }),
        {n},
        int32);
    CHECK_FALSE(x.is_donatable());
    CHECK(array_equal(x + 1, full({n}, 4), Device::gpu).item<bool>());
    CHECK_EQ(x.data<int>()[n - 1], 3);
    CHECK_EQ(residency(ptr), cudaMemoryTypeDevice);
  }
  CHECK(is_freed());
  CHECK_EQ(cudaFree(ptr), cudaSuccess);

  // Exported memory stays valid after a host read until its release.
  auto y = std::make_unique<array>(full({n}, 5, Device::gpu));
  y->eval();
  auto* shared = cu::share_memory(*y);
  auto data = y->data_shared_ptr();
  CHECK_EQ(y->data<int>()[0], 5);
  y.reset();
  int value = 0;
  CHECK_EQ(cudaMemcpy(&value, shared, 4, cudaMemcpyDefault), cudaSuccess);
  CHECK_EQ(value, 5);

  cu::release_after_consumer(std::move(data), 0, true);
  CHECK(is_freed());
}
