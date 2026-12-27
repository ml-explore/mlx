// Copyright © 2023-2026 Apple Inc.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>

#include "doctest/doctest.h"

#include "mlx/allocator.h"
#include "mlx/device.h"
#include "mlx/memory.h"
#include "mlx/ops.h"
#include "mlx/scheduler.h"
#include "mlx/stream.h"
#include "mlx/transforms.h"

using namespace mlx::core;

TEST_CASE("test simple allocations") {
  {
    auto buffer = allocator::allocator().malloc(sizeof(float));
    auto fptr = static_cast<float*>(buffer.raw_ptr());
    *fptr = 0.5f;
    CHECK_EQ(*fptr, 0.5f);
    allocator::allocator().free(buffer);
  }

  {
    auto buffer = allocator::allocator().malloc(128 * sizeof(int));
    int* ptr = static_cast<int*>(buffer.raw_ptr());
    for (int i = 0; i < 128; ++i) {
      ptr[i] = i;
    }
    allocator::allocator().free(buffer);
  }

  {
    auto buffer = allocator::allocator().malloc(0);
    allocator::allocator().free(buffer);
  }
}

TEST_CASE("test size of a zero-sized allocation") {
  auto buffer = allocator::allocator().malloc(0);
  CHECK_EQ(allocator::allocator().size(buffer), 0);
  allocator::allocator().free(buffer);

  auto x = zeros({0});
  auto y = remainder(x, array(2.0f));
  eval(y);
  CHECK_EQ(y.size(), 0);
}

TEST_CASE("test free can skip the cache") {
  clear_cache();
  size_t size = 1 << 20;
  auto buffer = allocator::allocator().malloc(size);
  allocator::allocator().free(buffer, /* skip_cache = */ true);
  CHECK_LT(get_cache_memory(), size);
}

TEST_CASE("test failed allocation throws") {
  // Adding a header to this size overflows
  auto size = std::numeric_limits<size_t>::max() - 3;
  CHECK_THROWS_AS(allocator::allocator().malloc(size), std::runtime_error);
}

TEST_CASE("test peak memory is the largest active memory") {
  clear_cache();
  reset_peak_memory();
  size_t size = 1 << 20;
  size_t active_with_buffer = 0;
  for (int i = 0; i < 10; ++i) {
    auto buffer = allocator::allocator().malloc(size);
    active_with_buffer = std::max(active_with_buffer, get_active_memory());
    allocator::allocator().free(buffer);
  }
  CHECK_GE(get_peak_memory(), active_with_buffer);
  CHECK_GE(get_peak_memory(), size);
  CHECK_LT(get_peak_memory(), 5 * size);
  clear_cache();
}

TEST_CASE("test memory stats are readable while another thread allocates") {
  std::atomic<bool> done{false};
  std::thread allocating([&done] {
    for (int i = 0; i < 1000; ++i) {
      auto buffer = allocator::allocator().malloc(4096);
      allocator::allocator().free(buffer);
    }
    done = true;
  });
  bool peak_never_decreased = true;
  auto last_peak = get_peak_memory();
  do {
    get_active_memory();
    get_cache_memory();
    get_memory_limit();
    allocator::over_memory_limit();
    auto peak = get_peak_memory();
    peak_never_decreased = peak_never_decreased && peak >= last_peak;
    last_peak = peak;
  } while (!done);
  allocating.join();
  CHECK(peak_never_decreased);
  CHECK_GE(get_peak_memory(), 4096);
}

TEST_CASE("test over memory limit follows the memory limit") {
  auto buffer = allocator::allocator().malloc(1 << 20);
  auto old_limit = set_memory_limit(1);
  CHECK(allocator::over_memory_limit());
  set_memory_limit(std::numeric_limits<size_t>::max());
  CHECK_FALSE(allocator::over_memory_limit());
  set_memory_limit(old_limit);
  allocator::allocator().free(buffer);
}

TEST_CASE("test large allocations") {
  size_t size = 1 << 30;
  for (int i = 0; i < 100; ++i) {
    auto buffer = allocator::allocator().malloc(size);
    allocator::allocator().free(buffer);
  }
}

TEST_CASE("test cached allocation keeps capacity") {
  auto old_limit = set_cache_limit(1 << 20);
  clear_cache();

  auto large = allocator::allocator().malloc(8192);
  allocator::allocator().free(large);
  auto cached = get_cache_memory();
  CHECK_GE(cached, 8192);

  auto small = allocator::allocator().malloc(6000);
  CHECK_GE(allocator::allocator().size(small), cached);
  allocator::allocator().free(small);
  CHECK_GE(get_cache_memory(), cached);

  clear_cache();
  set_cache_limit(old_limit);
}

TEST_CASE("test array buffer size") {
  auto a = array({1.0f, 2.0f, 3.0f, 4.0f});
  auto view = reshape(a, {2, 2});

  CHECK_THROWS_AS(get_array_buffer_size({view}), std::invalid_argument);

  eval(view);
  auto a_size = a.buffer_size();
  CHECK_EQ(get_array_buffer_size({}), 0);
  CHECK_EQ(get_array_buffer_size({a}), a_size);
  CHECK_EQ(get_array_buffer_size({a, a}), a_size);
  CHECK_EQ(get_array_buffer_size({a, view}), a_size);

  auto b = array({5.0f, 6.0f});
  CHECK_EQ(get_array_buffer_size({a, b}), a_size + b.buffer_size());
  CHECK_EQ(get_array_buffer_size({array({})}), 0);
}

TEST_CASE("test clear cache synchronizes cpu streams") {
  if (is_available(Device{Device::gpu})) {
    return;
  }

  auto old_limit = set_cache_limit(1 << 20);
  clear_cache();

  auto cached = allocator::allocator().malloc(8192);
  allocator::allocator().free(cached);
  CHECK_GE(get_cache_memory(), 8192);

  auto task_started = std::make_shared<std::promise<void>>();
  auto task_started_future = task_started->get_future();
  auto release_task = std::make_shared<std::promise<void>>();
  auto release_task_future = release_task->get_future().share();
  auto task_finished = std::make_shared<std::promise<void>>();
  auto task_finished_future = task_finished->get_future();
  auto clear_finished = std::make_shared<std::promise<void>>();
  auto clear_finished_future = clear_finished->get_future();

  auto stream = new_stream(Device{Device::cpu});
  scheduler::enqueue(
      stream, [task_started, release_task_future, task_finished] {
        task_started->set_value();
        release_task_future.wait();
        task_finished->set_value();
      });

  task_started_future.wait();

  std::thread clear_thread([clear_finished] {
    clear_cache();
    clear_finished->set_value();
  });

  CHECK_EQ(
      clear_finished_future.wait_for(std::chrono::milliseconds(50)),
      std::future_status::timeout);

  release_task->set_value();

  CHECK_EQ(
      task_finished_future.wait_for(std::chrono::seconds(10)),
      std::future_status::ready);
  CHECK_EQ(
      clear_finished_future.wait_for(std::chrono::seconds(10)),
      std::future_status::ready);
  clear_thread.join();

  set_cache_limit(old_limit);
}
