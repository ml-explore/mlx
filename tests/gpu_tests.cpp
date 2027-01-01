// Copyright © 2023-2024 Apple Inc.

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <future>
#include <limits>
#include <vector>

#if defined(__APPLE__) && !__has_feature(address_sanitizer) && \
    !__has_feature(thread_sanitizer)
#include <malloc/malloc.h>
#endif

#include "doctest/doctest.h"
#include "mlx/config.h"
#include "mlx/mlx.h"

using namespace mlx::core;

static const std::array<Dtype, 5> types =
    {bool_, uint32, int32, int64, float32};

TEST_CASE("test gpu arange") {
  for (auto t : types) {
    if (t == bool_) {
      continue;
    }
    auto out_cpu = arange(1, 100, 2, t, Device::cpu);
    auto out_gpu = arange(1, 100, 2, t, Device::gpu);
    CHECK(array_equal(out_gpu, out_cpu, Device::cpu).item<bool>());

    out_cpu = arange(1, 5, 0.25, t, Device::cpu);
    out_gpu = arange(1, 5, 0.25, t, Device::gpu);
    CHECK(array_equal(out_gpu, out_cpu, Device::cpu).item<bool>());
  }
}

TEST_CASE("test gpu full") {
  for (auto t : types) {
    auto out_cpu = full({4, 4}, 2, t, Device::cpu);
    auto out_gpu = full({4, 4}, 2, t, Device::gpu);
    CHECK(array_equal(out_gpu, out_cpu, Device::cpu).item<bool>());
  }

  // Check broadcasting works
  {
    auto x = full({2, 2}, array({3, 4}, {2, 1}), Device::gpu);
    CHECK(
        array_equal(x, array({3, 3, 4, 4}, {2, 2}), Device::cpu).item<bool>());
    x = full({2, 2}, array({3, 4}, {1, 2}), Device::gpu);
    CHECK(
        array_equal(x, array({3, 4, 3, 4}, {2, 2}), Device::cpu).item<bool>());
  }

  // Check zeros and ones
  {
    auto x = zeros({2, 2}, float32, Device::gpu);
    auto y = array({0.0, 0.0, 0.0, 0.0}, {2, 2});
    CHECK(array_equal(x, y, Device::cpu).item<bool>());

    x = ones({2, 2}, float32, Device::gpu);
    y = array({1.0, 1.0, 1.0, 1.0}, {2, 2});
    CHECK(array_equal(x, y, Device::cpu).item<bool>());
  }
}

TEST_CASE("test gpu strided scan grid") {
  // Regression for #4419 strided_scan writes out of bounds.
  std::vector<float> values(72, 1.0f);
  auto x = array(values.data(), {72});
  x = transpose(reshape(x, {2, 9, 4}, Device::gpu), {0, 2, 1}, Device::gpu);
  x = cumsum(x, -1, false, true, Device::gpu);

  auto causal = tril(ones({9, 9}, float32, Device::gpu), 0, Device::gpu);
  auto relative = subtract(
      expand_dims(x, -1, Device::gpu),
      expand_dims(x, -2, Device::gpu),
      Device::gpu);
  eval(relative, causal);

  auto expected = tri(9, 9, 0, float32, Device::cpu);
  CHECK(array_equal(causal, expected, Device::cpu).item<bool>());
}

TEST_CASE("test gpu astype") {
  array x = array({-4, -3, -2, -1, 0, 1, 2, 3});
  // Check all types work
  for (auto t : types) {
    auto out_cpu = astype(x, t, Device::cpu);
    auto out_gpu = astype(x, t, Device::gpu);
    CHECK(array_equal(out_gpu, out_cpu, Device::cpu).item<bool>());
  }

  x = transpose(reshape(x, {2, 2, 2}), {1, 2, 0});
  for (auto t : types) {
    auto out_cpu = astype(x, t, Device::cpu);
    auto out_gpu = astype(x, t, Device::gpu);
    CHECK(array_equal(out_gpu, out_cpu, Device::cpu).item<bool>());
  }
}

TEST_CASE("test gpu reshape") {
  array x = array({0, 1, 2, 3, 4, 5, 6, 7});
  auto out_cpu = reshape(x, {2, 2, 2});
  auto out_gpu = reshape(x, {2, 2, 2}, Device::gpu);
  CHECK(array_equal(out_gpu, out_cpu, Device::cpu).item<bool>());

  x = transpose(reshape(x, {2, 2, 2}), {1, 2, 0});
  out_cpu = reshape(x, {4, 2});
  out_gpu = reshape(x, {4, 2}, Device::gpu);
  CHECK(array_equal(out_gpu, out_cpu, Device::cpu).item<bool>());

  out_cpu = reshape(x, {8});
  out_gpu = reshape(x, {8}, Device::gpu);
  CHECK(array_equal(out_gpu, out_cpu, Device::cpu).item<bool>());
}

TEST_CASE("test gpu reduce") {
  {
    array a(true);
    CHECK_EQ(all(a, Device::gpu).item<bool>(), true);
    CHECK_EQ(any(a, Device::gpu).item<bool>(), true);

    a = array(std::initializer_list<bool>{});
    CHECK_EQ(all(a, Device::gpu).item<bool>(), true);
    CHECK_EQ(any(a, Device::gpu).item<bool>(), false);
  }

  {
    std::vector<int> vals(33, 1);
    array a(vals.data(), {33});
    CHECK_EQ(all(a, Device::gpu).item<bool>(), true);

    vals[32] = 0;
    a = array(vals.data(), {33});
    CHECK_EQ(all(a, Device::gpu).item<bool>(), false);
  }

  {
    std::vector<int> vals(33, 0);
    array a(vals.data(), {33});
    CHECK_EQ(any(a, Device::gpu).item<bool>(), false);

    vals[32] = 1;
    a = array(vals.data(), {33});
    CHECK_EQ(any(a, Device::gpu).item<bool>(), true);
  }

  {
    std::vector<int> vals(1 << 14, 0);
    array a(vals.data(), {1 << 14});
    CHECK_EQ(all(a, Device::gpu).item<bool>(), false);
    CHECK_EQ(any(a, Device::gpu).item<bool>(), false);

    vals[4] = 1;
    vals[999] = 1;
    vals[2000] = 1;
    a = array(vals.data(), {1 << 14});
    CHECK_EQ(all(a, Device::gpu).item<bool>(), false);
    CHECK_EQ(any(a, Device::gpu).item<bool>(), true);
  }

  // sum and prod
  {
    array a = array({true, false, true});
    CHECK_EQ(sum(a, Device::gpu).item<uint32_t>(), 2);
    CHECK_EQ(prod(a, Device::gpu).item<bool>(), false);

    a = array({true, true, true});
    CHECK_EQ(sum(a, Device::gpu).item<uint32_t>(), 3);
    CHECK_EQ(prod(a, Device::gpu).item<bool>(), true);

    a = full({2, 2, 2}, 2.0f);
    CHECK_EQ(sum(a, Device::gpu).item<float>(), 16.0f);
    CHECK_EQ(prod(a, Device::gpu).item<float>(), 256.0f);

    a = full({500, 2, 2}, 1u);
    CHECK_EQ(sum(a, Device::gpu).item<uint32_t>(), 2000);
    CHECK_EQ(prod(a, Device::gpu).item<uint32_t>(), 1u);

    a = full({500, 2, 2}, 1);
    CHECK_EQ(sum(a, Device::gpu).item<int32_t>(), 2000);
    CHECK_EQ(prod(a, Device::gpu).item<int32_t>(), 1);
  }

  // sum and prod overflow
  {
    auto a = full({256, 2, 2}, 1u, uint8);
    CHECK_EQ(sum(a, Device::gpu).item<uint32_t>(), 256 * 4);
    CHECK_EQ(prod(a, Device::gpu).item<uint32_t>(), 1);

    a = full({65535, 2, 2}, 1u, uint16);
    CHECK_EQ(sum(a, Device::gpu).item<uint32_t>(), 65535 * 4);
    CHECK_EQ(prod(a, Device::gpu).item<uint32_t>(), 1);
  }
}

TEST_CASE("test gpu reduce with axes") {
  // reducing only some axes and irregular layouts
  {
    array a(1.0f);
    a = broadcast_to(a, {2, 2, 2});
    CHECK_EQ(sum(a, Device::gpu).item<float>(), 8.0f);

    a = ones({2, 4, 8, 16});
    for (auto ax : {0, 1, 2, 3}) {
      auto out_gpu = sum(a, ax, false, Device::gpu);
      auto out_cpu = sum(a, ax, false, Device::cpu);
      CHECK(array_equal(out_gpu, out_cpu, Device::cpu).item<bool>());
    }

    for (auto ax : {1, 2, 3}) {
      auto out_gpu = sum(a, {0, ax}, false, Device::gpu);
      auto out_cpu = sum(a, {0, ax}, false, Device::cpu);
      CHECK(array_equal(out_gpu, out_cpu, Device::cpu).item<bool>());
    }
    for (auto ax : {2, 3}) {
      auto out_gpu = sum(a, {0, 1, ax}, false, Device::gpu);
      auto out_cpu = sum(a, {0, 1, ax}, false, Device::cpu);
      CHECK(array_equal(out_gpu, out_cpu, Device::cpu).item<bool>());
    }
  }
}

TEST_CASE("test gpu binary ops") {
  // scalar-scalar
  {
    array a(2.0f);
    array b(4.0f);
    auto out = add(a, b, Device::gpu);
    CHECK_EQ(out.item<float>(), 6.0f);
  }

  // scalar-vector and vector-scalar
  {
    array a(2.0f);
    array b({2.0f, 4.0f, 6.0f});
    auto out = add(a, b, Device::gpu);
    auto expected = array({4.0f, 6.0f, 8.0f});
    CHECK(array_equal(out, expected, Device::cpu).item<bool>());
    out = add(b, a, Device::gpu);
    CHECK(array_equal(out, expected, Device::cpu).item<bool>());
  }

  // vector-vector
  {
    array a({0.0f, 1.0f, 2.0f});
    array b({3.0f, 4.0f, 5.0f});
    auto out = add(a, b, Device::gpu);
    auto expected = array({3.0f, 5.0f, 7.0f});
    CHECK(array_equal(out, expected, Device::cpu).item<bool>());
  }

  // general
  {
    array a({0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f}, {2, 2, 2});
    array b({0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f}, {2, 2, 2});
    a = transpose(a, {0, 2, 1});
    b = transpose(b, {1, 0, 2});
    auto out_gpu = add(a, b, Device::gpu);
    auto out_cpu = add(a, b, Device::cpu);
    auto expected =
        array({0.0f, 3.0f, 5.0f, 8.0f, 6.0f, 9.0f, 11.0f, 14.0f}, {2, 2, 2});
    CHECK(array_equal(out_gpu, out_cpu, Device::cpu).item<bool>());
    CHECK(array_equal(out_gpu, expected, Device::cpu).item<bool>());
  }

  // Check all types work
  for (auto t : types) {
    auto a = astype(array({0, 1, 2}), t);
    auto b = astype(array({3, 4, 5}), t);
    auto out_cpu = add(a, b, Device::cpu);
    auto out_gpu = add(a, b, Device::gpu);
    CHECK(array_equal(out_gpu, out_cpu, Device::cpu).item<bool>());
  }

  // Check subtraction
  {
    auto a = array({3, 2, 1});
    auto b = array({1, 1, 1});
    auto out = subtract(a, b, Device::gpu);
    CHECK(array_equal(out, array({2, 1, 0}), Device::cpu).item<bool>());
  }

  // Check multiplication
  {
    auto a = array({1, 2, 3});
    auto b = array({2, 2, 2});
    auto out = multiply(a, b, Device::gpu);
    CHECK(array_equal(out, array({2, 4, 6}), Device::cpu).item<bool>());
  }

  // Check division
  {
    auto x = array(1.0f);
    auto y = array(1.0f);
    CHECK_EQ(divide(x, y, Device::gpu).item<float>(), 1.0f);

    x = array(1.0f);
    y = array(0.5);
    CHECK_EQ(divide(x, y, Device::gpu).item<float>(), 2.0f);

    x = array(1.0f);
    y = array(0.0f);
    CHECK(std::isinf(divide(x, y, Device::gpu).item<float>()));

    x = array(0.0f);
    y = array(0.0f);
    CHECK(std::isnan(divide(x, y, Device::gpu).item<float>()));
  }

  // Check maximum and minimum
  {
    auto x = array(1.0f);
    auto y = array(0.0f);
    CHECK_EQ(maximum(x, y, Device::gpu).item<float>(), 1.0f);
    CHECK_EQ(minimum(x, y, Device::gpu).item<float>(), 0.0f);
    y = array(2.0f);
    CHECK_EQ(maximum(x, y, Device::gpu).item<float>(), 2.0f);
    CHECK_EQ(minimum(x, y, Device::gpu).item<float>(), 1.0f);
  }

  // Check equal
  {
    array x(1.0f);
    array y(1.0f);
    CHECK(equal(x, y, Device::gpu).item<bool>());
    x = array(0.0f);
    CHECK(!equal(x, y, Device::gpu).item<bool>());
  }

  // Greater and less
  {
    array x(1.0f);
    array y(0.0f);
    CHECK(greater(x, y, Device::gpu).item<bool>());
    CHECK(greater_equal(x, y, Device::gpu).item<bool>());
    CHECK(!greater(y, x, Device::gpu).item<bool>());
    CHECK(!greater_equal(y, x, Device::gpu).item<bool>());
    y = array(1.0f);
    CHECK(!greater(x, y, Device::gpu).item<bool>());
    CHECK(greater_equal(x, y, Device::gpu).item<bool>());

    x = array(0.0f);
    y = array(1.0f);
    CHECK(less(x, y, Device::gpu).item<bool>());
    CHECK(less_equal(x, y, Device::gpu).item<bool>());
    CHECK(!less(y, x, Device::gpu).item<bool>());
    CHECK(!less_equal(y, x, Device::gpu).item<bool>());
    y = array(0.0f);
    CHECK(!less(x, y, Device::gpu).item<bool>());
    CHECK(less_equal(x, y, Device::gpu).item<bool>());
  }

  // Check logaddexp
  {
    constexpr float inf = std::numeric_limits<float>::infinity();
    array x(inf);
    array y(2.0f);
    auto out = logaddexp(x, y, Device::gpu);
    CHECK_EQ(out.item<float>(), inf);

    x = array(-inf);
    out = logaddexp(x, y, Device::gpu);
    CHECK_EQ(out.item<float>(), 2.0f);

    y = array(-inf);
    out = logaddexp(x, y, Device::gpu);
    CHECK_EQ(out.item<float>(), -inf);
  }
}

TEST_CASE("test gpu unary ops") {
  // contiguous
  {
    array x({-1.0f, 0.0f, 1.0f});
    auto expected = array({1.0f, 0.0f, 1.0f});
    CHECK(array_equal(abs(x, Device::gpu), expected, Device::cpu).item<bool>());
  }

  // general
  {
    array x({-1.0f, 0.0f, 1.0f, 1.0f, -1.0f, 1.0f, 3.0f, -3.0f});
    auto y = slice(x, {0}, {8}, {2});
    auto expected = array({1.0f, 1.0f, 1.0f, 3.0f});
    CHECK(array_equal(abs(y, Device::gpu), expected, Device::cpu).item<bool>());

    y = slice(x, {4}, {8});
    expected = array({1.0f, 1.0f, 3.0f, 3.0f});
    CHECK(array_equal(abs(y, Device::gpu), expected, Device::cpu).item<bool>());
  }

  // Test negative
  {
    array x(1.0f);
    CHECK_EQ(negative(x, Device::gpu).item<float>(), -1.0f);
  }

  // Check all types work
  for (auto t : types) {
    if (t == bool_) {
      continue;
    }
    auto in = astype(array({1}), t);
    auto out_cpu = negative(in, Device::cpu);
    auto out_gpu = negative(in, Device::gpu);
    CHECK(array_equal(out_gpu, out_cpu, Device::cpu).item<bool>());
  }

  // Test log1p
  {
    constexpr float inf = std::numeric_limits<float>::infinity();
    array x(-1.0f);
    CHECK_EQ(log1p(x, Device::gpu).item<float>(), -inf);

    x = array(0.0f);
    CHECK_EQ(log1p(x, Device::gpu).item<float>(), 0.0f);

    x = array(1e-9f);
    CHECK_EQ(log1p(x, Device::gpu).item<float>(), 1e-9f);

    x = array(-2.0f);
    CHECK(std::isnan(log1p(x, Device::gpu).item<float>()));
  }
}

TEST_CASE("test gpu random") {
  {
    auto key = random::key(0);
    auto x = random::bits({}, 4, key, Device::gpu);
    auto y = random::bits({}, 4, key, Device::gpu);
    CHECK_EQ(x.item<uint32_t>(), 1797259609u);
    CHECK_EQ(x.item<uint32_t>(), y.item<uint32_t>());
  }

  {
    auto key = random::key(1);
    auto x = random::bits({}, 4, key, Device::gpu);
    CHECK_EQ(x.item<uint32_t>(), 507451445u);
  }

  {
    auto key = random::key(0);
    auto x = random::bits({3, 1}, 4, key, Device::gpu);
    auto expected = array({4146024105u, 1351547692u, 2718843009u}, {3, 1});
    CHECK(array_equal(x, expected, Device::cpu).item<bool>());
  }
}

TEST_CASE("test gpu matmul") {
  {
    auto a = ones({2, 2});
    auto b = ones({2, 2});
    auto out = matmul(a, b, Device::gpu);
    CHECK(array_equal(out, full({2, 2}, 2.0f), Device::cpu).item<bool>());
  }

  // Batched matmul
  {
    auto a = ones({3, 2, 2});
    auto b = ones({3, 2, 2});
    auto out = matmul(a, b, Device::gpu);
    CHECK(array_equal(out, full({3, 2, 2}, 2.0f), Device::cpu).item<bool>());
  }

  // Broadcast batched matmul
  {
    auto a = ones({1, 3, 2, 2});
    auto b = ones({3, 1, 2, 2});
    auto out = matmul(a, b, Device::gpu);
    CHECK(array_equal(out, full({3, 3, 2, 2}, 2.0f), Device::cpu).item<bool>());
  }
}

TEST_CASE("test gpu gather/scatter indices") {
  // Run with METAL_DEVICE_WRAPPER_TYPE=1 to validate the metadata bindings.

  SUBCASE("scatter scalar indices") {
    auto x = array({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, {3, 4});

    SUBCASE("non-leading axis") {
      auto out = take(x, array(2), 1, Device::gpu);
      CHECK(array_equal(out, array({2, 6, 10}), Device::cpu).item<bool>());
    }

    SUBCASE("strided source") {
      auto src = transpose(x, Device::gpu);
      auto out = take(src, array(-1), 0, Device::gpu);
      CHECK(array_equal(out, array({3, 7, 11}), Device::cpu).item<bool>());
    }

    SUBCASE("multiple scalar indices") {
      auto out = gather(x, {array(1), array(-2)}, {0, 1}, {1, 1}, Device::gpu);
      CHECK(array_equal(out, array({6}, {1, 1}), Device::cpu).item<bool>());
    }
  }

  SUBCASE("gather without indices") {
    SUBCASE("scalar source") {
      auto out = gather(array(7), {}, std::vector<int>{}, {}, Device::gpu);
      CHECK_EQ(out.item<int>(), 7);
    }

    SUBCASE("matrix source") {
      auto x = array({0, 1, 2, 3}, {2, 2});
      auto out = gather(x, {}, std::vector<int>{}, {2, 2}, Device::gpu);
      CHECK(array_equal(out, x, Device::cpu).item<bool>());
    }
  }

  SUBCASE("scatter without indices") {
    SUBCASE("scalar update") {
      auto out =
          scatter_max(array(1), {}, array(2), std::vector<int>{}, Device::gpu);
      CHECK_EQ(out.item<int>(), 2);
    }

    SUBCASE("strided update") {
      auto x = array({0, 1, 2, 3}, {2, 2});
      auto updates = transpose(array({1, 2, 3, 4}, {2, 2}), Device::gpu);
      auto out = scatter_add(x, {}, updates, std::vector<int>{}, Device::gpu);
      CHECK(array_equal(out, array({1, 4, 4, 7}, {2, 2}), Device::cpu)
                .item<bool>());
    }
  }
}

TEST_CASE("test gpu validation") {
  // Run this test with Metal validation enabled
  // METAL_DEVICE_WRAPPER_TYPE=1 METAL_DEBUG_ERROR_MODE=0 ./tests/tests \
  //     -tc="test metal validation"

  auto x = array({});
  eval(exp(x));

  auto y = array({});
  eval(add(x, y));

  eval(sum(x));

  x = array({1, 2, 3});
  y = array(0);
  eval(gather(x, y, 0, {0}));
  eval(gather(x, y, 0, {2}));

  eval(gather(x, y, 0, {0}));
  eval(gather(x, y, 0, {2}));

  eval(scatter(x, y, array({2}), 0));

  x = arange(0, -3, 1);
  eval(x);
  array_equal(x, array({})).item<bool>();

  x = array({1.0, 0.0});
  eval(argmax(x));

  eval(scatter_max(array(1), {}, array(2), std::vector<int>{}));
}

TEST_CASE("test dynamic slice update waits for its start") {
  // Regression for #3880: a donated array-valued start could be read
  // stale when a command-buffer boundary lands between its producer
  // and the dynamic slice. The boundary occurs when the buffer's op
  // or memory limits split the graph (or with MLX_MAX_OPS_PER_BUFFER
  // set low); without a split the checks still assert the correct
  // update position.
  auto source = ones({2, 1 << 26}, int32);
  auto target = zeros({4, 4}, int32);
  auto update = full({1, 1}, 7, int32);
  eval(source, target, update);

  {
    auto recycled = zeros({2}, int32);
    eval(recycled);
  }

  auto out = [&] {
    auto start = max(source, 1, false);
    return slice_update(target, update, start, {0, 1});
  }();

  CHECK_EQ(slice(out, {1, 1}, {2, 2}).item<int>(), 7);
  CHECK_EQ(slice(out, {0, 0}, {1, 1}).item<int>(), 0);
}

TEST_CASE("test gpu int32 shape overflow errors") {
  // (2^30, 2).flatten() — product 2^31 doesn't fit in ShapeElem.
  // Issue #2681 reported wrapped shape (-2147483648,) and a
  // 2^64 - X reported size. The lazy graph is never evaluated.
  auto a = zeros({1 << 30, 2});
  CHECK_THROWS_AS(flatten(a), std::overflow_error);

  // conv_general output > 2^31 elements with each per-dim < 2^31.
  // Total elements 524290 * 64 * 64 = 2,147,491,840.
  int n = static_cast<int>((int64_t{1} << 31) / (64 * 64) + 2);
  auto x = ones({n, 8, 8, 1}, float16);
  auto w = ones({1, 1, 1, 1}, float16);
  auto y = conv_general(
      /* input = */ x,
      /* weight = */ w,
      /* stride = */ {1, 1},
      /* padding_lo = */ {0, 0},
      /* padding_hi = */ {0, 0},
      /* kernel_dilation = */ {1, 1},
      /* input_dilation = */ {9, 9},
      /* groups = */ 1,
      /* flip = */ false);
  CHECK_EQ(y.shape(), Shape{n, 64, 64, 1});

  // reshape with inferred dim that won't fit in ShapeElem — issue #3327.
  CHECK_THROWS_AS(reshape(y, {-1}), std::overflow_error);

  // take(a, idx) routes through an internal flatten — overflows on flatten.
  auto idx = array({0u}, uint32);
  CHECK_THROWS_AS(take(y, idx), std::overflow_error);
}

TEST_CASE("test memory info") {
  // Test cache limits
  {
    auto old_limit = set_cache_limit(0);
    {
      auto a = zeros({4096});
      eval(a);
    }
    CHECK_EQ(get_cache_memory(), 0);
    CHECK_EQ(set_cache_limit(old_limit), 0);
    CHECK_EQ(set_cache_limit(old_limit), old_limit);
  }

  // Test memory limits
  {
    auto old_limit = set_memory_limit(10);
    CHECK_EQ(set_memory_limit(old_limit), 10);
    CHECK_EQ(set_memory_limit(old_limit), old_limit);
  }

  // Query active and peak memory
  {
    auto a = zeros({4096});
    eval(a);
    synchronize();
    auto active_mem = get_active_memory();
    CHECK(active_mem >= 4096 * 4);
    {
      auto b = zeros({4096});
      eval(b);
    }
    synchronize();
    auto new_active_mem = get_active_memory();
    CHECK_EQ(new_active_mem, active_mem);
    auto peak_mem = get_peak_memory();
    CHECK(peak_mem >= 4096 * 8);

    auto cache_mem = get_cache_memory();
    CHECK(cache_mem >= 4096 * 4);
  }

  clear_cache();
  CHECK_EQ(get_cache_memory(), 0);
}

TEST_CASE("test scatter_prod with NaN does not hang") {
  // Regression test for the NaN CAS workaround in atomic.h. The std::async
  // timeout converts a wedged GPU into a test failure.
  auto run_with_timeout = [](auto fn) {
    auto fut = std::async(std::launch::async, std::move(fn));
    REQUIRE(
        fut.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    return fut.get();
  };

  float nan = std::nanf("");

  // NaN-valued update colliding with a normal update on the same slot.
  {
    auto out = run_with_timeout([&] {
      auto x = array({1.0f, 1.0f, 1.0f, 1.0f});
      auto idx = array({0, 0});
      auto upd = array({nan, 2.0f}, {2, 1});
      auto y = scatter_prod(x, idx, upd, 0, Device::gpu);
      eval(y);
      return y;
    });
    CHECK(std::isnan(out.data<float>()[0]));
  }

  // NaN already in memory before any update lands.
  {
    auto out = run_with_timeout([&] {
      auto x = array({nan, 1.0f, 1.0f, 1.0f});
      auto idx = array({0, 0});
      auto upd = array({2.0f, 3.0f}, {2, 1});
      auto y = scatter_prod(x, idx, upd, 0, Device::gpu);
      eval(y);
      return y;
    });
    CHECK(std::isnan(out.data<float>()[0]));
  }
}

TEST_CASE("test gpu depthwise conv2d non-mod-8 spatial") {
  // Depthwise Metal kernel is gated on C_per_group == 1, C == O, C % 16 == 0,
  // kernel <= 7, stride <= 2. Previously the dispatch also required the
  // output spatial dims to be multiples of 8; non-multiples fell back to the
  // gemm path. These cases exercise the tail-tile dispatch now handled by
  // the depthwise kernel itself and verify GPU ≈ CPU.
  struct Case {
    int N, H, W, C, kH, kW;
    std::pair<int, int> stride;
    std::pair<int, int> padding;
  };
  std::vector<Case> cases = {
      // Matches the issue reproducer resolutions, reduced batch.
      {1, 15, 15, 16, 3, 3, {1, 1}, {1, 1}},
      {1, 30, 30, 32, 3, 3, {1, 1}, {1, 1}},
      {1, 60, 60, 16, 3, 3, {1, 1}, {1, 1}},
      // Non-square and non-matching alignment on the two spatial axes.
      {1, 17, 30, 16, 5, 5, {1, 1}, {2, 2}},
      {1, 8, 13, 16, 3, 3, {1, 1}, {1, 1}},
      // Stride 2 with non-mod-8 output.
      {1, 19, 19, 32, 3, 3, {2, 2}, {1, 1}},
  };

  auto key = random::key(42);
  for (const auto& c : cases) {
    auto in = random::normal(
        {c.N, c.H, c.W, c.C}, float32, 0.0f, 1.0f, key, Device::cpu);
    auto wt = random::normal(
        {c.C, c.kH, c.kW, 1}, float32, 0.0f, 1.0f, key, Device::cpu);
    eval(in);
    eval(wt);

    auto out_cpu =
        conv2d(in, wt, c.stride, c.padding, {1, 1}, c.C, Device::cpu);
    auto out_gpu =
        conv2d(in, wt, c.stride, c.padding, {1, 1}, c.C, Device::gpu);
    CHECK(allclose(out_cpu, out_gpu, 1e-4, 1e-4).item<bool>());
  }
}

TEST_CASE("test layer norm vjp bias grad race") {
  // Regression test for a write-after-read (WAR) hazard in
  // LayerNormVJP::eval_gpu (mlx/backend/metal/normalization.cpp).
  //
  // The bias-gradient reduction reads the cotangent `g` and is dispatched
  // before the main vjp kernel. When the cotangent is donatable the kernel
  // overwrites `g`'s buffer in place (gx / gw_temp alias g), a WAR hazard.
  // The Metal command encoder uses concurrent dispatch and only auto-inserts
  // barriers for read-after-write, so without an explicit barrier the reduction
  // races the kernel and the bias gradient is intermittently wrong (error on
  // the order of the value magnitude). The gradients for x and w are
  // unaffected.
  //
  // A batched input makes the cotangent donatable, which is required to trigger
  // the aliasing. It is a race, so we loop; pre-fix this trips within a couple
  // thousand iterations, post-fix the GPU result matches the CPU reference
  // exactly on every iteration.
  auto x = random::normal({2, 4, 8}, float32, 0.0f, 1.0f, random::key(0));
  auto w = random::normal({8}, float32, 0.0f, 1.0f, random::key(1));
  auto b = random::normal({8}, float32, 0.0f, 1.0f, random::key(2));
  eval(x, w, b);

  auto loss = [](const std::vector<array>& p, Device dev) {
    return mean(fast::layer_norm(p[0], p[1], p[2], 1e-5f, dev), dev);
  };
  auto gb_fn = [&](Device dev) {
    return grad(
        [&loss, dev](const std::vector<array>& p) { return loss(p, dev); },
        std::vector<int>{0, 1, 2});
  };

  // CPU reference for d/db (ground truth). Verify it is deterministic: a
  // CPU-vs-CPU self-check must be exactly zero before trusting it.
  auto gb_ref = gb_fn(Device::cpu)({x, w, b})[2];
  auto gb_ref2 = gb_fn(Device::cpu)({x, w, b})[2];
  eval(gb_ref, gb_ref2);
  CHECK_EQ(max(abs(gb_ref - gb_ref2)).item<float>(), 0.0f);

  auto gpu_grad = gb_fn(Device::gpu);
  float worst = 0.0f;
  for (int i = 0; i < 3000; ++i) {
    auto gb_gpu = gpu_grad({x, w, b})[2];
    float diff = max(abs(gb_gpu - gb_ref), Device::cpu).item<float>();
    worst = std::max(worst, diff);
    if (diff > 1e-5) {
      break; // Fail fast once the race is observed.
    }
  }
  CHECK(worst <= 1e-5);
}

TEST_CASE("test gpu gated delta chunk size does not stick to the first call") {
  auto step = [](int T) {
    auto q =
        random::normal({1, T, 16, 128}, bfloat16, 0.0, 0.1, random::key(0));
    auto k =
        random::normal({1, T, 16, 128}, bfloat16, 0.0, 0.1, random::key(1));
    auto v =
        random::normal({1, T, 32, 128}, bfloat16, 0.0, 1.0, random::key(2));
    auto g = random::uniform(0.9, 1.0, {1, T, 32}, float32, random::key(3));
    auto beta = random::uniform({1, T, 32}, float32, random::key(4));
    auto h =
        random::normal({1, 32, 128, 128}, float32, 0.0, 1.0, random::key(5));
    return fast::gated_delta_update(q, k, v, g, beta, h)[1];
  };

  // A long first call must not change the kernel of later one-step calls.
  eval(step(32));
  auto state = step(1);
  eval(state);

  auto expected = step(1);
  {
    auto sequential = config::scoped_update({{"MLX_GATED_DELTA_CHUNK", 1}});
    eval(expected);
  }
  CHECK(array_equal(state, expected).item<bool>());
}

TEST_CASE("test int8 qmm edge cases") {
  if (!metal::is_available()) {
    return;
  }
  auto guard = config::scoped_update({{"MLX_ENABLE_INT8_QMM", 1}});

  // Large shapes to ensure Metal NAX int8 qmm dispatch (2 * tiles >= 3 * cores)
  // for both non-split-K (M=256, N=4096, K=256) and split-K (M=64, N=4096,
  // K=512).
  struct ShapeCfg {
    int M, N, K;
  };
  const std::vector<ShapeCfg> shapes = {
      {256, 4096, 256},
      {64, 4096, 512},
  };

  auto key = random::key(0);
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  const float inf_val = std::numeric_limits<float>::infinity();

  SUBCASE("NaN and Inf propagation") {
    for (int group_size : {64, 128}) {
      for (int bits : {4, 6, 8}) {
        for (const auto& s : shapes) {
          for (Dtype dtype : {bfloat16, float16}) {
            auto w = astype(
                random::normal(
                    {s.N, s.K}, float32, 0.0f, 1.0f, key, Device::gpu),
                dtype,
                Device::gpu);
            auto q = quantize(
                w, group_size, bits, "affine", std::nullopt, Device::gpu);

            std::vector<float> x_data(static_cast<size_t>(s.M) * s.K, 1.0f);
            // Row 0: single NaN inside a finite group.
            x_data[0] = nan_val;
            // Row 1: entire first group is NaN.
            for (int k = 0; k < group_size; ++k) {
              x_data[s.K + k] = nan_val;
            }
            // Row 2: +Inf inside a finite group.
            x_data[2 * s.K] = inf_val;
            // Row 3: -Inf inside a finite group.
            x_data[3 * s.K] = -inf_val;

            auto x =
                astype(array(x_data.data(), {s.M, s.K}), dtype, Device::gpu);
            auto out = quantized_matmul(
                x,
                q[0],
                q[1],
                q[2],
                /*transpose=*/true,
                group_size,
                bits,
                "affine",
                std::nullopt,
                Device::gpu);
            eval(out);

            auto r0 = slice(out, {0, 0}, {1, s.N}, Device::gpu);
            auto r1 = slice(out, {1, 0}, {2, s.N}, Device::gpu);
            auto r2 = slice(out, {2, 0}, {3, s.N}, Device::gpu);
            auto r3 = slice(out, {3, 0}, {4, s.N}, Device::gpu);
            auto rest = slice(out, {4, 0}, {s.M, s.N}, Device::gpu);

            CHECK(all(isnan(r0, Device::gpu), Device::gpu).item<bool>());
            CHECK(all(isnan(r1, Device::gpu), Device::gpu).item<bool>());
            CHECK(all(logical_not(isfinite(r2, Device::gpu), Device::gpu),
                      Device::gpu)
                      .item<bool>());
            CHECK(all(logical_not(isfinite(r3, Device::gpu), Device::gpu),
                      Device::gpu)
                      .item<bool>());
            CHECK(all(isfinite(rest, Device::gpu), Device::gpu).item<bool>());
          }
        }
      }
    }

    // Zero weights, scales, and biases must still propagate NaN from x.
    {
      constexpr int M = 256, N = 4096, K = 256;
      auto w = zeros({N, K}, bfloat16, Device::gpu);
      auto q = quantize(w, 64, 4, "affine", std::nullopt, Device::gpu);
      std::vector<float> x_data(static_cast<size_t>(M) * K, 1.0f);
      x_data[0] = nan_val;
      auto x = astype(array(x_data.data(), {M, K}), bfloat16, Device::gpu);
      auto out = quantized_matmul(
          x,
          q[0],
          q[1],
          q[2],
          true,
          64,
          4,
          "affine",
          std::nullopt,
          Device::gpu);
      eval(out);
      auto r0 = slice(out, {0, 0}, {1, N}, Device::gpu);
      auto rest = slice(out, {1, 0}, {M, N}, Device::gpu);
      CHECK(all(isnan(r0, Device::gpu), Device::gpu).item<bool>());
      CHECK(all(equal(rest, array(0.0f, bfloat16), Device::gpu), Device::gpu)
                .item<bool>());
    }
  }

  SUBCASE("bfloat16 subnormal and tiny normal inputs") {
    constexpr int M = 256, N = 4096, K = 256;
    for (int group_size : {64, 128}) {
      for (int bits : {4, 8}) {
        auto w = astype(
            random::normal({N, K}, float32, 0.0f, 1.0f, key, Device::gpu),
            bfloat16,
            Device::gpu);
        auto q =
            quantize(w, group_size, bits, "affine", std::nullopt, Device::gpu);

        std::vector<float> x_data(static_cast<size_t>(M) * K, 0.0f);
        // Row 0: bfloat16 subnormal 2^-130 across the whole row.
        const float subnormal = std::ldexp(1.0f, -130);
        for (int k = 0; k < K; ++k) {
          x_data[k] = subnormal;
        }
        // Row 1: tiny normal 1e-38 (127 / 1e-38 overflows float32) mixed with
        // 0.
        for (int k = 0; k < K; k += 2) {
          x_data[K + k] = 1e-38f;
        }
        // Row 2: alternating +-1e-38.
        for (int k = 0; k < K; ++k) {
          x_data[2 * K + k] = (k % 2 == 0) ? 1e-38f : -1e-38f;
        }
        // Row 3: smallest positive bfloat16 subnormal 2^-133.
        const float min_subnormal = std::ldexp(1.0f, -133);
        for (int k = 0; k < K; ++k) {
          x_data[3 * K + k] = min_subnormal;
        }

        auto x = astype(array(x_data.data(), {M, K}), bfloat16, Device::gpu);
        auto out = quantized_matmul(
            x,
            q[0],
            q[1],
            q[2],
            true,
            group_size,
            bits,
            "affine",
            std::nullopt,
            Device::gpu);
        eval(out);

        CHECK(all(isfinite(out, Device::gpu), Device::gpu).item<bool>());
        float max_abs = max(abs(astype(out, float32, Device::gpu)), Device::gpu)
                            .item<float>();
        CHECK(max_abs < 1e-3f);
      }
    }
  }

  SUBCASE("float16 large finite group sum above 65504") {
    constexpr int M = 256, N = 4096, K = 256;
    for (int group_size : {64, 128}) {
      for (int bits : {4, 8}) {
        // Small weights so true matmul result is well within float16 range,
        // while sum(x) per group = 2048 * group_size >= 131072 > 65504.
        auto w = astype(
            random::normal({N, K}, float32, 0.0f, 1e-3f, key, Device::gpu),
            float16,
            Device::gpu);
        auto q =
            quantize(w, group_size, bits, "affine", std::nullopt, Device::gpu);
        auto w_hat = dequantize(
            q[0],
            q[1],
            q[2],
            group_size,
            bits,
            "affine",
            std::nullopt,
            float32,
            Device::gpu);

        auto x = full({M, K}, 2048.0f, float16, Device::gpu);
        auto out = quantized_matmul(
            x,
            q[0],
            q[1],
            q[2],
            true,
            group_size,
            bits,
            "affine",
            std::nullopt,
            Device::gpu);
        auto ref = matmul(
            astype(x, float32, Device::gpu),
            transpose(w_hat, Device::gpu),
            Device::gpu);
        eval(out, ref);

        CHECK(all(isfinite(out, Device::gpu), Device::gpu).item<bool>());
        auto delta = abs(astype(out, float32, Device::gpu) - ref, Device::gpu);
        float rel_err = max(delta, Device::gpu).item<float>() /
            std::max(max(abs(ref, Device::gpu), Device::gpu).item<float>(),
                     1.0f);
        CHECK(rel_err < 1e-2f);
      }
    }
  }

  SUBCASE("bfloat16 tiny normal inputs with large weights stay accurate") {
    constexpr int M = 256, N = 4096, K = 256;
    // Normal bfloat16 inputs at 2^-101, 2^-119, and 127 * 2^-126 (exact
    // threshold where scale = amax / 127 == FLT_MIN) must not be zeroed out.
    struct TinyCase {
      float x_val, w_val, expected;
    };
    const std::array<TinyCase, 3> cases = {{
        {std::ldexp(1.0f, -101), std::ldexp(1.0f, 100), 128.0f},
        {std::ldexp(1.0f, -119), std::ldexp(1.0f, 118), 128.0f},
        {std::ldexp(127.0f, -126), std::ldexp(1.0f, 119), 254.0f},
    }};
    for (const auto& c : cases) {
      auto w_q = full({N, K / 8}, uint32_t(0x88888888u), uint32, Device::gpu);
      auto w_s = full({N, K / 128}, 0.0f, bfloat16, Device::gpu);
      auto w_b = full({N, K / 128}, c.w_val, bfloat16, Device::gpu);
      auto x = full({M, K}, c.x_val, bfloat16, Device::gpu);
      auto out = quantized_matmul(
          x, w_q, w_s, w_b, true, 128, 4, "affine", std::nullopt, Device::gpu);
      eval(out);
      auto delta =
          abs(astype(out, float32, Device::gpu) - c.expected, Device::gpu);
      CHECK(max(delta, Device::gpu).item<float>() <= 1.0f);
    }
  }

  SUBCASE("bfloat16 large finite group sum stays exact when output fits") {
    // x = 2^122 across group_size = 128 would overflow raw sum (2^129 >
    // FLT_MAX), but storing group mean keeps it finite. With q = 8 (e = 0),
    // scale = bias = 2^-10, w_hat = 9 * 2^-10, so dot product = K * 2^122 *
    // 9 * 2^-10 = 9 * (K / 256) * 2^120 (exact in bfloat16 for both non-split-K
    // and split-K shapes).
    for (const auto& s : shapes) {
      auto w_q =
          full({s.N, s.K / 8}, uint32_t(0x88888888u), uint32, Device::gpu);
      auto w_s =
          full({s.N, s.K / 128}, std::ldexp(1.0f, -10), bfloat16, Device::gpu);
      auto w_b =
          full({s.N, s.K / 128}, std::ldexp(1.0f, -10), bfloat16, Device::gpu);
      auto x = full({s.M, s.K}, std::ldexp(1.0f, 122), bfloat16, Device::gpu);
      auto out = quantized_matmul(
          x, w_q, w_s, w_b, true, 128, 4, "affine", std::nullopt, Device::gpu);
      eval(out);
      float expected = std::ldexp(9.0f * (s.K / 256), 120);
      CHECK(all(isfinite(out, Device::gpu), Device::gpu).item<bool>());
      auto rel =
          abs(astype(out, float32, Device::gpu) - expected, Device::gpu) /
          expected;
      CHECK(max(rel, Device::gpu).item<float>() < 1e-2f);
    }
  }

  SUBCASE("bfloat16 overflowing positive product keeps +Inf instead of NaN") {
    constexpr int M = 256, N = 4096, K = 256;
    // Positive quantized weights with positive scales and biases (q = 15 ->
    // signed e = +7 > 0, scales = 0.1, biases = 1.0) so all terms are positive.
    // x = 3e36 across group_size = 128 overflows the matmul to +Inf; storing
    // finite group means avoids Inf - Inf (NaN) in the affine bias/scale term.
    auto w_q = full({N, K / 8}, uint32_t(0xffffffffu), uint32, Device::gpu);
    auto w_s = full({N, K / 128}, 0.1f, bfloat16, Device::gpu);
    auto w_b = full({N, K / 128}, 1.0f, bfloat16, Device::gpu);
    auto x = full({M, K}, 3e36f, bfloat16, Device::gpu);
    auto out = quantized_matmul(
        x, w_q, w_s, w_b, true, 128, 4, "affine", std::nullopt, Device::gpu);
    eval(out);
    CHECK(all(equal(out, array(inf_val, bfloat16), Device::gpu), Device::gpu)
              .item<bool>());
  }

  SUBCASE("exact +-amax boundary values do not wrap int8") {
    constexpr int M = 65, N = 4096, K = 256;
    auto w = astype(
        random::normal({N, K}, float32, 0.0f, 0.1f, key, Device::gpu),
        bfloat16,
        Device::gpu);
    auto q = quantize(w, 64, 8, "affine", std::nullopt, Device::gpu);
    auto w_hat = dequantize(
        q[0], q[1], q[2], 64, 8, "affine", std::nullopt, float32, Device::gpu);

    std::vector<float> x_data(static_cast<size_t>(M) * K);
    const std::array<float, 4> amps = {1.0f, 3.0f, 127.0f, 1024.0f};
    for (int m = 0; m < M; ++m) {
      float a = amps[m % amps.size()];
      for (int k = 0; k < K; ++k) {
        x_data[static_cast<size_t>(m) * K + k] = (k % 2 == 0) ? a : -a;
      }
    }
    auto x = astype(array(x_data.data(), {M, K}), bfloat16, Device::gpu);
    auto out = quantized_matmul(
        x, q[0], q[1], q[2], true, 64, 8, "affine", std::nullopt, Device::gpu);
    auto ref = matmul(
        astype(x, float32, Device::gpu),
        transpose(w_hat, Device::gpu),
        Device::gpu);
    eval(out, ref);

    CHECK(all(isfinite(out, Device::gpu), Device::gpu).item<bool>());
    auto delta = abs(astype(out, float32, Device::gpu) - ref, Device::gpu);
    float rel_err = max(delta, Device::gpu).item<float>() /
        std::max(max(abs(ref, Device::gpu), Device::gpu).item<float>(), 1.0f);
    CHECK(rel_err < 1e-2f);
  }
}

#if defined(__APPLE__) && !__has_feature(address_sanitizer) && \
    !__has_feature(thread_sanitizer)
TEST_CASE("test metal fast synch no leak") {
  auto fast = config::scoped_update({{"MLX_METAL_FAST_SYNCH", 1}});
  auto step = [](array x) {
    for (int i = 0; i < 50; ++i) {
      x = add(x, array(1.0f), Device::gpu);
      x = multiply(x, array(1.0f), Device::cpu);
    }
    eval(x);
    return x;
  };

  auto x = zeros({8}, float32);
  for (int i = 0; i < 50; ++i) {
    x = step(x);
  }
  synchronize(default_stream(Device::gpu));
  synchronize(default_stream(Device::cpu));

  malloc_statistics_t before{};
  malloc_zone_statistics(nullptr, &before);

  for (int i = 0; i < 400; ++i) {
    x = step(x);
  }
  synchronize(default_stream(Device::gpu));
  synchronize(default_stream(Device::cpu));

  malloc_statistics_t after{};
  malloc_zone_statistics(nullptr, &after);

  std::ptrdiff_t leaked_bytes = static_cast<std::ptrdiff_t>(after.size_in_use) -
      static_cast<std::ptrdiff_t>(before.size_in_use);
  CHECK_LT(leaked_bytes, 1024 * 1024);
}
#endif
