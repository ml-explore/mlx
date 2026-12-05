// Copyright © 2023-2024 Apple Inc.

#include <unordered_set>

#include "doctest/doctest.h"

#include "mlx/mlx.h"
#include "mlx/primitives.h"

using namespace mlx::core;

TEST_CASE("test simple custom vjp") {
  auto one = array(1.0);
  auto x = array(2.0);
  auto y = array(3.0);

  auto fn = [](const std::vector<array>& inputs) {
    return std::vector<array>{inputs[0] * inputs[1], inputs[0] + inputs[1]};
  };
  auto transformed_fn = custom_vjp(
      fn,
      [&](const std::vector<array>&,
          const std::vector<array>&,
          const std::vector<array>&) { return std::vector<array>{one, one}; });

  auto [z, g] = vjp(fn, {x, y}, {one, one});
  CHECK_EQ(z[0].item<float>(), 6.0f);
  CHECK_EQ(z[1].item<float>(), 5.0f);
  CHECK_EQ(g[0].item<float>(), 4.0f);
  CHECK_EQ(g[1].item<float>(), 3.0f);

  std::tie(z, g) = vjp(transformed_fn, {x, y}, {one, one});
  CHECK_EQ(z[0].item<float>(), 6.0f);
  CHECK_EQ(z[1].item<float>(), 5.0f);
  CHECK_EQ(g[0].item<float>(), 1.0f);
  CHECK_EQ(g[1].item<float>(), 1.0f);
}

TEST_CASE("test checkpointing") {
  auto one = array(1.0);
  auto x = array(2.0);
  auto y = array(3.0);

  int cnt = 0;
  auto fn = [&cnt](const std::vector<array>& inputs) {
    cnt++;
    auto x = inputs[0] * inputs[1];
    auto y = inputs[0] + inputs[1];
    return std::vector<array>{square(x + y)};
  };
  auto checkpointed_fn = checkpoint(fn);

  auto [z, g] = vjp(checkpointed_fn, {x, y}, {one});
  CHECK_EQ(z[0].item<float>(), 121.0f);
  CHECK_EQ(g[0].item<float>(), 88.0f);
  CHECK_EQ(g[1].item<float>(), 66.0f);
  CHECK_EQ(cnt, 2);
}

TEST_CASE("test checkpointing captured arrays") {
  auto x = array({1.0f, 2.0f});
  auto w = array(0.5f);
  auto one = array(1.0f);

  // f(x, w) = sum(sin(x * 2w)) with w captured and 2w computed inside the
  // checkpointed function
  auto f = [](const std::vector<array>& inputs) {
    auto w = inputs[1];
    auto fn = checkpoint([w](const std::vector<array>& in) {
      return std::vector<array>{sin(in[0] * (2 * w))};
    });
    return std::vector<array>{sum(fn({inputs[0]})[0])};
  };

  // df/dw = sum(2x cos(2wx)), df/dx = 2w cos(2wx)
  auto [out, g] = vjp(f, {x, w}, {one});
  CHECK(allclose(out[0], array(std::sin(1.0f) + std::sin(2.0f))).item<bool>());
  CHECK(allclose(g[1], array(2 * std::cos(1.0f) + 4 * std::cos(2.0f)))
            .item<bool>());
  CHECK(allclose(g[0], array({std::cos(1.0f), std::cos(2.0f)})).item<bool>());

  // The tangent of the captured array
  auto [jout, jt] = jvp(f, {x, w}, {zeros_like(x), one});
  CHECK(allclose(jt[0], array(2 * std::cos(1.0f) + 4 * std::cos(2.0f)))
            .item<bool>());

  // A captured array that depends on an explicit argument
  auto h = [](const std::vector<array>& inputs) {
    auto y = 3 * inputs[0];
    auto fn = checkpoint([y](const std::vector<array>& in) {
      return std::vector<array>{in[0] * y};
    });
    return std::vector<array>{sum(fn({inputs[0]})[0])};
  };
  // d/dx sum(3 x^2) = 6x
  auto [hout, hg] = vjp(h, {x}, {one});
  CHECK(allclose(hg[0], array({6.0f, 12.0f})).item<bool>());

  // The function must build the same graph when it is recomputed
  int cnt = 0;
  auto changing = [&cnt, w](const std::vector<array>& inputs) {
    auto fn = checkpoint([&cnt, w](const std::vector<array>& in) {
      return std::vector<array>{(cnt++ == 0) ? sin(in[0] * w) : cos(in[0] * w)};
    });
    return std::vector<array>{sum(fn(inputs)[0])};
  };
  CHECK_THROWS_AS(vjp(changing, {x}, {one}), std::runtime_error);
}

TEST_CASE("test checkpointing jvp and random keys") {
  auto x = array({0.5f, 1.0f, 2.0f});
  auto v = array({1.0f, 2.0f, 3.0f});
  auto idx = array({2, 0});

  // The captured indices are not differentiated: d/dx sum(sin(x[idx]))
  // in direction v is cos(x2) v2 + cos(x0) v0
  auto f = [idx](const std::vector<array>& inputs) {
    auto fn = checkpoint([idx](const std::vector<array>& in) {
      return std::vector<array>{sin(take(in[0], idx))};
    });
    return std::vector<array>{sum(fn(inputs)[0])};
  };
  auto [out, t] = jvp(f, {x}, {v});
  CHECK(
      allclose(t[0], array(3 * std::cos(2.0f) + std::cos(0.5f))).item<bool>());

  // The recomputation draws the same random numbers as the first call and
  // the default key advances as without checkpointing
  auto masked = [](const std::vector<array>& in) {
    return std::vector<array>{
        sum(in[0] * random::bernoulli(array(0.5f), in[0].shape()))};
  };
  auto y = random::normal({64});
  random::seed(3);
  auto [o1, g1] = vjp(masked, {y}, {array(1.0f)});
  auto after1 = random::bits({4});
  random::seed(3);
  auto [o2, g2] = vjp(checkpoint(masked), {y}, {array(1.0f)});
  auto after2 = random::bits({4});
  CHECK(array_equal(g1[0], g2[0]).item<bool>());
  CHECK(array_equal(after1, after2).item<bool>());
}

TEST_CASE("test checkpointing keeps the caller's stream") {
  auto check_stream = [](const array& out, const Stream& s) {
    std::vector<array> stack{out};
    std::unordered_set<std::uintptr_t> seen;
    while (!stack.empty()) {
      auto a = stack.back();
      stack.pop_back();
      if (!seen.insert(a.id()).second || !a.has_primitive()) {
        continue;
      }
      CHECK_EQ(a.primitive().stream(), s);
      for (auto& in : a.inputs()) {
        stack.push_back(in);
      }
    }
  };

  // The default random key is an input of the checkpoint. Seeding makes it a
  // leaf so the walk does not reach nodes left by earlier random calls.
  random::seed(0);
  auto s = new_stream(default_device());
  auto x = ones({4, 5}, float32, s);
  auto w = full({4, 5}, 2.0f, float32, s);
  auto t = ones({4, 5}, float32, s);
  auto f = [&](const std::vector<array>& in) {
    auto fn = checkpoint([&](const std::vector<array>& a) {
      return std::vector<array>{multiply(sin(a[0], s), w, s)};
    });
    return fn(in);
  };
  for (auto& g : vjp(f, {x}, {t}).second) {
    check_stream(g, s);
  }
  for (auto& g : jvp(f, {x}, {t}).second) {
    check_stream(g, s);
  }
}
