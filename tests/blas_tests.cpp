// Copyright © 2023 Apple Inc.

#include <numeric>

#include "doctest/doctest.h"

#include "mlx/mlx.h"

using namespace mlx::core;

TEST_CASE("test matmul") {
  auto a = array(1);
  auto b = array({1.0});
  CHECK_THROWS_AS(matmul(a, b), std::invalid_argument);

  a = array({1.0});
  b = array({1.0});
  auto out = matmul(a, b);
  CHECK_EQ(out.shape(), Shape{});
  CHECK_EQ(out.size(), 1);
  CHECK_EQ(out.dtype(), float32);
  CHECK_EQ(out.item<float>(), 1.0f);

  a = ones({2, 4});
  b = ones({2});
  CHECK_THROWS_AS(matmul(a, b), std::invalid_argument);

  a = ones({2, 4});
  b = ones({3, 2});
  CHECK_THROWS_AS(matmul(a, b), std::invalid_argument);

  a = ones({2, 4});
  b = ones({4, 3, 2});
  CHECK_THROWS_AS(matmul(a, b), std::invalid_argument);

  a = ones({2});
  b = ones({4, 2});
  CHECK_THROWS_AS(matmul(a, b), std::invalid_argument);

  a = ones({2, 3});
  b = ones({4, 2});
  CHECK_THROWS_AS(matmul(a, b), std::invalid_argument);

  a = ones({2, 4, 3});
  b = ones({4, 2});
  CHECK_THROWS_AS(matmul(a, b), std::invalid_argument);

  a = ones({2, 4});
  b = ones({4, 2});
  out = matmul(a, b);
  CHECK(array_equal(out, full({2, 2}, 4.0f)).item<bool>());

  a = ones({2, 4}, int32);
  b = ones({4, 2}, float32);
  out = matmul(a, b);
  CHECK(array_equal(out, full({2, 2}, 4.0f)).item<bool>());

  // Check single dimensions
  a = ones({4});
  b = ones({4, 2});
  out = matmul(a, b);
  CHECK(array_equal(out, full({2}, 4.0f)).item<bool>());

  a = ones({2, 4});
  b = ones({4});
  out = matmul(a, b);
  CHECK(array_equal(out, full({2}, 4.0f)).item<bool>());

  a = ones({4});
  b = ones({4});
  out = matmul(a, b);
  CHECK(array_equal(out, full({}, 4.0f)).item<bool>());

  // Test transposed arrays
  a = array({1.0f, 1.0f, 1.0f, 1.0f}, {1, 4});
  b = array({1.0f, 1.0f, 1.0f, 1.0f}, {4, 1});
  out = matmul(transpose(a), transpose(b));
  CHECK(array_equal(out, ones({4, 4})).item<bool>());

  a = array({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2});
  b = array({1.0f, 2.0f, 1.0f, 2.0f}, {2, 2});
  out = matmul(transpose(a), b);
  CHECK(
      array_equal(out, array({4.0f, 8.0f, 6.0f, 12.0f}, {2, 2})).item<bool>());

  out = matmul(a, transpose(b));
  CHECK(
      array_equal(out, array({5.0f, 5.0f, 11.0f, 11.0f}, {2, 2})).item<bool>());

  out = matmul(transpose(a), transpose(b));
  CHECK(
      array_equal(out, array({7.0f, 7.0f, 10.0f, 10.0f}, {2, 2})).item<bool>());

  // Test broadcasting for both arrays
  a = ones({5, 4, 2});
  b = ones({2, 3});
  out = matmul(a, b);
  CHECK(array_equal(out, full({5, 4, 3}, 2.0f)).item<bool>());

  a = ones({5, 1, 4, 2});
  b = ones({1, 7, 2, 3});
  out = matmul(a, b);
  CHECK(array_equal(out, full({5, 7, 4, 3}, 2.0f)).item<bool>());

  // Test batched matmul with transpose
  a = ones({2, 2, 4});
  b = ones({2, 4, 2});
  out = matmul(transpose(a, {0, 2, 1}), transpose(b, {0, 2, 1}));
  CHECK(array_equal(out, full({2, 4, 4}, 2.0f)).item<bool>());
}

TEST_CASE("test segmented_mm float16 and bfloat16") {
  auto a_f32 = reshape(arange(0, 4 * 12, float32), {4, 12}) * 0.1f;
  auto b_f32 = reshape(arange(0, 12 * 6, float32), {12, 6}) * 0.1f;
  auto segments = array({0u, 3u, 3u, 8u, 8u, 12u}, {3, 2}, uint32);

  for (auto dt : {float16, bfloat16}) {
    auto a = astype(a_f32, dt);
    auto b = astype(b_f32, dt);
    auto a_ref = astype(a, float32);
    auto b_ref = astype(b, float32);

    // Non-transposed
    auto expected = astype(segmented_mm(a_ref, b_ref, segments), float32);
    auto actual = astype(segmented_mm(a, b, segments), float32);
    CHECK(allclose(actual, expected, 1e-2, 1e-2).item<bool>());

    // Transposed a
    auto a_t = transpose(
        astype(reshape(arange(0, 12 * 4, float32), {12, 4}) * 0.1f, dt));
    auto a_t_ref = astype(a_t, float32);
    expected = astype(segmented_mm(a_t_ref, b_ref, segments), float32);
    actual = astype(segmented_mm(a_t, b, segments), float32);
    CHECK(allclose(actual, expected, 1e-2, 1e-2).item<bool>());

    // Transposed b
    auto b_t = transpose(
        astype(reshape(arange(0, 6 * 12, float32), {6, 12}) * 0.1f, dt));
    auto b_t_ref = astype(b_t, float32);
    expected = astype(segmented_mm(a_ref, b_t_ref, segments), float32);
    actual = astype(segmented_mm(a, b_t, segments), float32);
    CHECK(allclose(actual, expected, 1e-2, 1e-2).item<bool>());

    // Both transposed
    expected = astype(segmented_mm(a_t_ref, b_t_ref, segments), float32);
    actual = astype(segmented_mm(a_t, b_t, segments), float32);
    CHECK(allclose(actual, expected, 1e-2, 1e-2).item<bool>());
  }
}

TEST_CASE("test segmented_mm empty dimensions") {
  auto segs = array({0u, 2u, 2u, 4u}, {2, 2}, uint32);
  auto empty_segs = zeros({0, 2}, uint32);
  auto zero_segs = array({0u, 0u}, {1, 2}, uint32);

  for (auto dt : {float32, float16, bfloat16}) {
    // M == 0 (contiguous and transposed)
    auto out_m0 = segmented_mm(zeros({0, 4}, dt), zeros({4, 3}, dt), segs);
    CHECK_EQ(out_m0.shape(), Shape{2, 0, 3});
    CHECK_EQ(out_m0.dtype(), dt);
    eval(out_m0);

    auto out_m0_t =
        segmented_mm(transpose(zeros({4, 0}, dt)), zeros({4, 3}, dt), segs);
    CHECK_EQ(out_m0_t.shape(), Shape{2, 0, 3});
    eval(out_m0_t);

    // N == 0 (contiguous and transposed)
    auto out_n0 = segmented_mm(zeros({3, 4}, dt), zeros({4, 0}, dt), segs);
    CHECK_EQ(out_n0.shape(), Shape{2, 3, 0});
    eval(out_n0);

    auto out_n0_t =
        segmented_mm(zeros({3, 4}, dt), transpose(zeros({0, 4}, dt)), segs);
    CHECK_EQ(out_n0_t.shape(), Shape{2, 3, 0});
    eval(out_n0_t);

    // K == 0 (both inputs and single empty inner dim) with empty and non-empty
    // segment ranges
    for (const auto& s : {zero_segs, segs}) {
      auto out_k0 = segmented_mm(zeros({3, 0}, dt), zeros({0, 4}, dt), s);
      CHECK_EQ(out_k0.shape(), Shape{s.shape(0), 3, 4});
      CHECK(array_equal(out_k0, zeros(out_k0.shape(), dt)).item<bool>());
    }
    auto out_ka0 = segmented_mm(zeros({3, 0}, dt), zeros({4, 5}, dt), segs);
    CHECK_EQ(out_ka0.shape(), Shape{2, 3, 5});
    CHECK(array_equal(out_ka0, zeros({2, 3, 5}, dt)).item<bool>());

    auto out_kb0 = segmented_mm(ones({3, 4}, dt), zeros({0, 5}, dt), segs);
    CHECK_EQ(out_kb0.shape(), Shape{2, 3, 5});
    CHECK(array_equal(out_kb0, zeros({2, 3, 5}, dt)).item<bool>());

    auto out_kb0_t =
        segmented_mm(ones({3, 4}, dt), transpose(zeros({5, 0}, dt)), segs);
    CHECK_EQ(out_kb0_t.shape(), Shape{2, 3, 5});
    CHECK(array_equal(out_kb0_t, zeros({2, 3, 5}, dt)).item<bool>());

    // Zero segments (2D and 3D)
    auto out_s0 =
        segmented_mm(zeros({3, 4}, dt), zeros({4, 5}, dt), empty_segs);
    CHECK_EQ(out_s0.shape(), Shape{0, 3, 5});
    eval(out_s0);

    auto out_s0_3d = segmented_mm(
        zeros({3, 4}, dt), zeros({4, 5}, dt), zeros({2, 0, 2}, uint32));
    CHECK_EQ(out_s0_3d.shape(), Shape{2, 0, 3, 5});
    eval(out_s0_3d);
  }
}
