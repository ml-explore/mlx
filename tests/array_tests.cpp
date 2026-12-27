// Copyright © 2023 Apple Inc.
#include <atomic>
#include <cassert>
#include <chrono>
#include <climits>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "doctest/doctest.h"

#include "mlx/mlx.h"

using namespace mlx::core;

TEST_CASE("test array basics") {
  // Scalar
  array x(1.0);
  CHECK_EQ(x.size(), 1);
  CHECK_EQ(x.ndim(), 0);
  CHECK_EQ(x.shape(), Shape{});
  CHECK_THROWS_AS(x.shape(0), std::out_of_range);
  CHECK_THROWS_AS(x.shape(-1), std::out_of_range);
  CHECK_EQ(x.strides(), Strides{});
  CHECK_EQ(x.itemsize(), sizeof(float));
  CHECK_EQ(x.nbytes(), sizeof(float));
  CHECK_EQ(x.dtype(), float32);
  CHECK_EQ(x.item<float>(), 1.0);

  // Scalar with specified type
  x = array(1, float32);
  CHECK_EQ(x.dtype(), float32);
  CHECK_EQ(x.item<float>(), 1.0);

  // Scalar with specified type
  x = array(1, bool_);
  CHECK_EQ(x.dtype(), bool_);
  CHECK_EQ(x.itemsize(), sizeof(bool));
  CHECK_EQ(x.nbytes(), sizeof(bool));
  CHECK_EQ(x.item<bool>(), true);

  // Check shaped arrays
  x = array({1.0});
  CHECK_EQ(x.dtype(), float32);
  CHECK_EQ(x.size(), 1);
  CHECK_EQ(x.ndim(), 1);
  CHECK_EQ(x.shape(), Shape{1});
  CHECK_EQ(x.shape(0), 1);
  CHECK_EQ(x.shape(-1), 1);
  CHECK_THROWS_AS(x.shape(1), std::out_of_range);
  CHECK_THROWS_AS(x.shape(-2), std::out_of_range);
  CHECK_EQ(x.strides(), Strides{1});
  CHECK_EQ(x.item<float>(), 1.0);

  // Check empty array
  x = array({});
  CHECK_EQ(x.size(), 0);
  CHECK_EQ(x.dtype(), float32);
  CHECK_EQ(x.itemsize(), sizeof(float));
  CHECK_EQ(x.nbytes(), 0);
  CHECK_THROWS_AS(x.item<float>(), std::invalid_argument);

  x = array({1.0, 1.0});
  CHECK_EQ(x.size(), 2);
  CHECK_EQ(x.shape(), Shape{2});
  CHECK_EQ(x.itemsize(), sizeof(float));
  CHECK_EQ(x.nbytes(), x.itemsize() * x.size());

  // Accessing item in non-scalar array throws
  CHECK_THROWS_AS(x.item<float>(), std::invalid_argument);

  x = array({1.0, 1.0, 1.0}, {1, 3});
  CHECK_EQ(x.size(), 3);
  CHECK_EQ(x.shape(), Shape{1, 3});
  CHECK_EQ(x.strides(), Strides{3, 1});

  // Test wrong size/shapes throw:
  CHECK_THROWS_AS(array({1.0, 1.0, 1.0}, {4}), std::invalid_argument);
  CHECK_THROWS_AS(array({1.0, 1.0, 1.0}, {1, 4}), std::invalid_argument);
  CHECK_THROWS_AS(array({1.0, 1.0, 1.0}, {1, 2}), std::invalid_argument);

  // Test array ids work as expected
  x = array(1.0);
  auto y = x;
  CHECK_EQ(y.id(), x.id());
  array z(2.0);
  CHECK_NE(z.id(), x.id());
  z = x;
  CHECK_EQ(z.id(), x.id());

  // Array creation from pointer
  float data[] = {0.0, 1.0, 2.0, 3.0};
  x = array(data, {4});
  CHECK_EQ(x.dtype(), float32);
  CHECK(array_equal(x, array({0.0, 1.0, 2.0, 3.0})).item<bool>());

  // Array creation from vectors
  {
    std::vector<int> data = {0, 1, 2, 3};
    x = array(data.begin(), {4});
    CHECK_EQ(x.dtype(), int32);
    CHECK(array_equal(x, array({0, 1, 2, 3})).item<bool>());
  }

  {
    std::vector<bool> data = {false, true, false, true};
    x = array(data.begin(), {4});
    CHECK_EQ(x.dtype(), bool_);
    CHECK(array_equal(x, array({false, true, false, true})).item<bool>());
  }

  // Regression: vector<bool>::reference to fp16/bf16 stored raw bits
  {
    std::vector<bool> data = {true, false, true};
    auto bf = array(data.begin(), {3}, bfloat16);
    CHECK(array_equal(bf, array({1.0f, 0.0f, 1.0f}, bfloat16)).item<bool>());

    auto fp = array(data.begin(), {3}, float16);
    CHECK(array_equal(fp, array({1.0f, 0.0f, 1.0f}, float16)).item<bool>());
  }
}

TEST_CASE("test array types") {
#define basic_dtype_test(T, mlx_type) \
  T val = 42;                         \
  array x(val);                       \
  CHECK_EQ(x.dtype(), mlx_type);      \
  CHECK_EQ(x.item<T>(), val);         \
  x = array({val, val});              \
  CHECK_EQ(x.dtype(), mlx_type);

  // bool_
  {
    array x(true);
    CHECK_EQ(x.dtype(), bool_);
    CHECK_EQ(x.item<bool>(), true);

    x = array({true, false});
    CHECK_EQ(x.dtype(), bool_);

    x = array({true, false}, float32);
    CHECK_EQ(x.dtype(), float32);
    CHECK(array_equal(x, array({1.0f, 0.0f})).item<bool>());
  }

  // uint8
  {
    basic_dtype_test(uint8_t, uint8);
  }

  // uint16
  {
    basic_dtype_test(uint16_t, uint16);
  }

  // uint32
  {
    basic_dtype_test(uint32_t, uint32);
  }

  // uint64
  {
    basic_dtype_test(uint64_t, uint64);
  }

  // int8
  {
    basic_dtype_test(int8_t, int8);
  }

  // int16
  {
    basic_dtype_test(int16_t, int16);
  }

  // int32
  {
    basic_dtype_test(int32_t, int32);
  }

  // int64
  {
    basic_dtype_test(int64_t, int64);
  }

  // float16
  {
    basic_dtype_test(float16_t, float16);
  }

  // float32
  {
    basic_dtype_test(float, float32);
  }

  // bfloat16
  {
    basic_dtype_test(bfloat16_t, bfloat16);
  }

#undef basic_dtype_test

  // uint32
  {
    uint32_t val = UINT_MAX;
    array x(val);
    CHECK_EQ(x.dtype(), uint32);
    CHECK_EQ(x.item<uint32_t>(), val);

    x = array({1u, 2u});
    CHECK_EQ(x.dtype(), uint32);
  }

  // int32
  {
    array x(-1);
    CHECK_EQ(x.dtype(), int32);
    CHECK_EQ(x.item<int>(), -1);

    x = array({-1, 2});
    CHECK_EQ(x.dtype(), int32);

    std::vector<int> data{0, 1, 2};
    x = array(data.data(), {static_cast<int>(data.size())}, bool_);
    CHECK_EQ(x.dtype(), bool_);
    CHECK(array_equal(x, array({false, true, true})).item<bool>());
  }

  // int64
  {
    int64_t val = static_cast<int64_t>(INT_MIN) - 1;
    array x(val);
    CHECK_EQ(x.dtype(), int64);
    CHECK_EQ(x.item<int64_t>(), val);

    x = array({val, val});
    CHECK_EQ(x.dtype(), int64);
  }

  // float32
  {
    array x(3.14f);
    CHECK_EQ(x.dtype(), float32);
    CHECK_EQ(x.item<float>(), 3.14f);

    x = array(1.25);
    CHECK_EQ(x.dtype(), float32);
    CHECK_EQ(x.item<float>(), 1.25f);

    x = array({1.0f, 2.0f});
    CHECK_EQ(x.dtype(), float32);

    x = array({1.0, 2.0});
    CHECK_EQ(x.dtype(), float32);

    std::vector<double> data{1.0, 2.0, 4.0};
    x = array(data.data(), {static_cast<int>(data.size())});
    CHECK_EQ(x.dtype(), float32);
    CHECK(array_equal(x, array({1.0f, 2.0f, 4.0f})).item<bool>());
  }

  // complex64
  {
    CHECK_EQ(sizeof(complex64_t), sizeof(std::complex<float>));

    complex64_t v = {1.0f, 1.0f};
    array x(v);
    CHECK_EQ(x.dtype(), complex64);
    CHECK_EQ(x.item<complex64_t>(), v);

    array y(std::complex<float>{1.0f, 1.0f});
    CHECK_EQ(x.dtype(), complex64);
    CHECK_EQ(x.item<complex64_t>(), v);
  }
}

TEST_CASE("test array metadata") {
  array x(1.0f);
  CHECK_EQ(x.data_size(), 1);
  CHECK_EQ(x.flags().contiguous, true);
  CHECK_EQ(x.flags().row_contiguous, true);
  CHECK_EQ(x.flags().col_contiguous, true);

  x = array({1.0f}, {1, 1, 1});
  CHECK_EQ(x.data_size(), 1);
  CHECK_EQ(x.flags().contiguous, true);
  CHECK_EQ(x.flags().row_contiguous, true);
  CHECK_EQ(x.flags().col_contiguous, true);

  x = array({1.0f, 1.0f}, {1, 2});
  CHECK_EQ(x.data_size(), 2);
  CHECK_EQ(x.flags().contiguous, true);
  CHECK_EQ(x.flags().row_contiguous, true);
  CHECK_EQ(x.flags().col_contiguous, true);

  x = zeros({1, 1, 4});
  eval(x);
  CHECK_EQ(x.data_size(), 4);
  CHECK_EQ(x.flags().contiguous, true);
  CHECK_EQ(x.flags().row_contiguous, true);
  CHECK_EQ(x.flags().col_contiguous, true);

  x = zeros({2, 4});
  eval(x);
  CHECK_EQ(x.data_size(), 8);
  CHECK_EQ(x.flags().contiguous, true);
  CHECK_EQ(x.flags().row_contiguous, true);
  CHECK_EQ(x.flags().col_contiguous, false);

  x = array(1.0f);
  auto y = broadcast_to(x, {1, 1, 1});
  eval(y);
  CHECK_EQ(y.data_size(), 1);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  y = broadcast_to(x, {2, 8, 10});
  eval(y);
  CHECK_EQ(y.data_size(), 1);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, false);
  CHECK_EQ(y.flags().col_contiguous, false);

  y = broadcast_to(x, {1, 0});
  eval(y);
  CHECK_EQ(y.data_size(), 0);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  y = broadcast_to(zeros({4, 2, 1}), {4, 2, 0});
  eval(y);
  CHECK_EQ(y.data_size(), 0);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = array(1.0f);
  y = transpose(x);
  eval(y);
  CHECK_EQ(y.data_size(), 1);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = ones({1, 1, 1});
  y = transpose(x);
  eval(y);
  CHECK_EQ(y.data_size(), 1);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = ones({1, 1, 1});
  y = transpose(x, {0, 1, 2});
  eval(y);
  CHECK_EQ(y.data_size(), 1);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = ones({1, 1, 1});
  y = transpose(x, {1, 2, 0});
  eval(y);
  CHECK_EQ(y.data_size(), 1);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = ones({4, 1});
  y = transpose(x);
  eval(y);
  CHECK_EQ(y.data_size(), 4);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = ones({2, 3, 4});
  y = transpose(x);
  eval(y);
  CHECK_EQ(y.data_size(), 24);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, false);
  CHECK_EQ(y.flags().col_contiguous, true);

  y = transpose(x, {0, 2, 1});
  eval(y);
  CHECK_EQ(y.data_size(), 24);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, false);
  CHECK_EQ(y.flags().col_contiguous, false);

  y = transpose(transpose(x, {0, 2, 1}), {0, 2, 1});
  eval(y);
  CHECK_EQ(y.data_size(), 24);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, false);

  x = array(1.0f);
  y = reshape(x, {1, 1, 1});
  eval(y);
  CHECK_EQ(y.data_size(), 1);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = ones({2, 4});
  y = reshape(x, {8});
  eval(y);
  CHECK_EQ(y.data_size(), 8);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  y = reshape(x, {8, 1, 1});
  eval(y);
  CHECK_EQ(y.data_size(), 8);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  y = reshape(x, {1, 8, 1});
  eval(y);
  CHECK_EQ(y.data_size(), 8);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = ones({12});
  y = reshape(x, {2, 3, 2});
  eval(y);
  CHECK_EQ(y.data_size(), 12);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, false);

  x = array(1.0f);
  y = slice(x, {}, {});
  eval(y);
  CHECK_EQ(y.data_size(), 1);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = array({1.0f});
  y = slice(x, {-10}, {10}, {10});
  eval(y);
  CHECK_EQ(y.data_size(), 1);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = array({1.0f, 2.0f, 3.0f}, {1, 3});
  y = slice(x, {0, 0}, {1, 3}, {1, 1});
  eval(y);
  CHECK_EQ(y.data_size(), 3);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = array({1.0f, 2.0f, 3.0f}, {1, 3});
  y = slice(x, {0, 0}, {1, 3}, {1, 1});
  eval(y);
  CHECK_EQ(y.data_size(), 3);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = array({1.0f, 2.0f, 3.0f}, {1, 3});
  y = slice(x, {0, 0}, {0, 3}, {1, 1});
  eval(y);
  CHECK_EQ(y.data_size(), 0);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = array({1.0f, 2.0f, 3.0f}, {1, 3});
  y = slice(x, {0, 0}, {1, 2}, {1, 1});
  eval(y);
  CHECK_EQ(y.data_size(), 2);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = array({1.0f, 2.0f, 3.0f}, {1, 3});
  y = slice(x, {0, 0}, {1, 2}, {2, 3});
  eval(y);
  CHECK_EQ(y.shape(), Shape{1, 1});
  CHECK_EQ(y.data_size(), 1);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = array({0.0f, 1.0f, 2.0f, 3.0f}, {1, 4});
  y = slice(x, {0, 0}, {1, 4}, {1, 2});
  eval(y);
  CHECK_EQ(y.shape(), Shape{1, 2});
  CHECK_EQ(y.flags().contiguous, false);
  CHECK_EQ(y.flags().row_contiguous, false);
  CHECK_EQ(y.flags().col_contiguous, false);

  x = broadcast_to(array(1.0f), {4, 10});
  y = slice(x, {0, 0}, {4, 10}, {2, 2});
  eval(y);
  CHECK_EQ(y.shape(), Shape{2, 5});
  CHECK_EQ(y.data_size(), 1);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, false);
  CHECK_EQ(y.flags().col_contiguous, false);

  x = broadcast_to(array({1.0f, 2.0f}), {4, 2});
  y = slice(x, {0, 0}, {1, 2}, {1, 1});
  eval(y);
  CHECK_EQ(y.data_size(), 2);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  y = slice(x, {1, 0}, {2, 2}, {1, 1});
  eval(y);
  CHECK_EQ(y.data_size(), 2);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = array({0.0f, 1.0f, 2.0f, 3.0f}, {2, 2});
  y = slice(x, {0, 0}, {2, 2}, {1, 1});
  eval(y);
  CHECK_EQ(y.data_size(), 4);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, true);
  CHECK_EQ(y.flags().col_contiguous, false);

  y = slice(transpose(x), {0, 0}, {2, 2}, {1, 1});
  eval(y);
  CHECK_EQ(y.data_size(), 4);
  CHECK_EQ(y.flags().contiguous, true);
  CHECK_EQ(y.flags().row_contiguous, false);
  CHECK_EQ(y.flags().col_contiguous, true);

  x = ones({2, 4});
  auto out = split(x, 2);
  eval(out);
  for (auto y : out) {
    CHECK_EQ(y.data_size(), 4);
    CHECK_EQ(y.flags().contiguous, true);
    CHECK_EQ(y.flags().row_contiguous, true);
    CHECK_EQ(y.flags().col_contiguous, true);
  }
  out = split(x, 4, 1);
  eval(out);
  for (auto y : out) {
    CHECK_EQ(y.flags().contiguous, false);
    CHECK_EQ(y.flags().row_contiguous, false);
    CHECK_EQ(y.flags().col_contiguous, false);
  }
}

TEST_CASE("test array iteration") {
  // Dim 0 arrays
  auto arr = array(1);
  CHECK_THROWS(arr.begin());

  // Iterated arrays are read only
  CHECK(std::is_const_v<decltype(*arr.begin())>);

  arr = array({1, 2, 3, 4, 5});
  int i = 0;
  for (auto a : arr) {
    i++;
    CHECK_EQ(a.item<int>(), i);
  }
  CHECK_EQ(i, 5);

  arr = array({1, 2, 3, 4}, {2, 2});
  CHECK(array_equal(*arr.begin(), array({1, 2})).item<bool>());
  CHECK(array_equal(*(arr.begin() + 1), array({3, 4})).item<bool>());
  CHECK_EQ(arr.begin() + 2, arr.end());
}

TEST_CASE("test array shared buffer") {
  Shape shape = {2, 2};
  auto n_elem = shape[0] * shape[1];

  allocator::Buffer buf_b =
      allocator::allocator().malloc(n_elem * sizeof(float));
  void* buf_b_ptr = buf_b.raw_ptr();
  float* float_buf_b = (float*)buf_b_ptr;

  for (int i = 0; i < n_elem; i++) {
    float_buf_b[i] = 2.;
  }

  CHECK_EQ(float_buf_b[0], ((float*)buf_b_ptr)[0]);

  auto deleter = [float_buf_b](allocator::Buffer buf) {
    CHECK_EQ(float_buf_b, (float*)buf.raw_ptr());
    CHECK_EQ(float_buf_b[0], ((float*)buf.raw_ptr())[0]);
    allocator::allocator().free(buf);
  };

  array a = ones(shape, float32);
  array b = array(allocator::Data(buf_b, deleter), shape, float32);

  eval(a + b);
}

TEST_CASE("test make empty array") {
  auto a = array({});
  CHECK_EQ(a.size(), 0);
  CHECK_EQ(a.dtype(), float32);

  a = array({}, int32);
  CHECK_EQ(a.size(), 0);
  CHECK_EQ(a.dtype(), int32);

  a = array({}, float32);
  CHECK_EQ(a.size(), 0);
  CHECK_EQ(a.dtype(), float32);

  a = array({}, bool_);
  CHECK_EQ(a.size(), 0);
  CHECK_EQ(a.dtype(), bool_);
}

TEST_CASE("test make array from user buffer") {
  int size = 4096;
  std::vector<int> buffer(size, 0);

  auto count = std::make_shared<std::atomic<int>>(0);
  auto deleter = [count, data = buffer.data()](void* ptr) {
    // make sure pointer is correct
    if (ptr == data) {
      ++*count;
    }
  };

  {
    auto a = array(buffer.data(), Shape{size}, int32, deleter);
    if (metal::is_available()) {
      CHECK_EQ(buffer.data(), a.data<int>());
    }
    auto b = a + array(1);
    eval(b);
    auto expected = ones({4096});
    CHECK(array_equal(b, expected).item<bool>());
  }
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (*count == 0 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  CHECK_EQ(*count, 1);
}

TEST_CASE("test user buffer is not donated") {
  int size = 4096;
  std::vector<float> buffer(size, 1.0f);
  auto out = exp(array(buffer.data(), Shape{size}, float32, [](void*) {}));
  eval(out);
  CHECK_EQ(buffer[0], 1.0f);
}

TEST_CASE("test null deleter is not owned") {
  allocator::Data data(allocator::Buffer(nullptr), nullptr);
  CHECK_FALSE(data.is_owned());
}

TEST_CASE("test negative indexing for shape/strides") {
  // 2D array: shape = {2, 3}
  std::vector<float> data(6, 1.0f);
  array a(data.begin(), Shape{2, 3});

  // Valid negative indexing
  CHECK_EQ(a.shape(-1), a.shape(1));
  CHECK_EQ(a.shape(-2), a.shape(0));
  CHECK_EQ(a.shape(-1), 3);
  CHECK_EQ(a.shape(-2), 2);

  CHECK_EQ(a.strides(-1), a.strides(1));
  CHECK_EQ(a.strides(-2), a.strides(0));
  CHECK_EQ(a.strides(-1), 1);
  CHECK_EQ(a.strides(-2), 3);

  // Invalid: too negative
  CHECK_THROWS_AS(a.shape(-3), std::out_of_range);
  CHECK_THROWS_AS(a.strides(-3), std::out_of_range);

  // Invalid: too positive
  CHECK_THROWS_AS(a.shape(2), std::out_of_range);
  CHECK_THROWS_AS(a.strides(2), std::out_of_range);
}

// https://github.com/ml-explore/mlx/pull/1590
TEST_CASE("test siblings circular references without eval") {
  std::weak_ptr<array::Data> tracker;
  auto fun = [&]() {
    array key({1, 2});
    auto splits = split(key, 2);
    {
      // Set fake data as a tracker for ArrayDesc's lifetime.
      splits[0].set_data(allocator::malloc(0));
      tracker = splits[0].data_shared_ptr();
    }
    auto a = reshape(splits[0], {});
    auto b = reshape(splits[1], {});
    return b;
  };
  fun();
  CHECK(tracker.expired());
}

// https://github.com/ml-explore/mlx/pull/4453
TEST_CASE("test siblings circular references released by assignment") {
  std::weak_ptr<array::Data> tracker;
  auto fun = [&]() {
    array sink({3, 4});
    array key({1, 2});
    auto splits = split(key, 2);
    {
      // Set fake data as a tracker for ArrayDesc's lifetime.
      splits[0].set_data(allocator::malloc(0));
      tracker = splits[0].data_shared_ptr();
    }
    // Drop both outputs by assigning over them rather than destroying
    // them. The siblings hold each other, so unless assignment runs the
    // same check the destructor does, nothing ever releases them.
    splits[0] = sink; // copy assignment
    splits[1] = array({5, 6}); // move assignment
  };
  fun();
  CHECK(tracker.expired());
}

TEST_CASE("test siblings circular references released by overwrite") {
  std::weak_ptr<array::Data> tracker;
  auto fun = [&]() {
    array key({1, 2});
    auto splits = split(key, 2);
    {
      // Set fake data as a tracker for ArrayDesc's lifetime.
      splits[0].set_data(allocator::malloc(0));
      tracker = splits[0].data_shared_ptr();
    }
    // Leave one output as the last reference, then replace it in place.
    // This is the path __setitem__ takes, with no compile involved.
    array last = splits[0];
    splits.clear();
    last.overwrite_descriptor(array({7, 8}));
  };
  fun();
  CHECK(tracker.expired());
}

TEST_CASE("test assigning a sibling over the last reference keeps the cycle") {
  array key({1, 2});
  auto splits = split(key, 2);
  // Leave one output as the last outside reference to the pair, then assign
  // its sibling over it. The sibling is reachable only through the array
  // being replaced, so it has to be held before the old descriptor is
  // checked: checked first, the pair looks unreferenced, its cycle is broken
  // and the sibling list the new value lives in is freed before it is read.
  array last = splits[0];
  splits.clear();
  last = last.siblings()[0];
  REQUIRE_EQ(last.siblings().size(), 1);
  CHECK(array_equal(last, array({2})).item<bool>());
}

namespace {

constexpr int deep_graph_depth = 50000;

// Set fake data as a tracker for the ArrayDesc's lifetime.
std::weak_ptr<array::Data> track(array& a) {
  a.set_data(allocator::malloc(0));
  return a.data_shared_ptr();
}

} // namespace

TEST_CASE("test destroying a deep graph") {
  std::weak_ptr<array::Data> tracker;
  {
    array x({1.0f});
    auto first = negative(x);
    tracker = track(first);
    x = first;
    for (int i = 0; i < deep_graph_depth; ++i) {
      x = negative(x);
    }
  }
  CHECK(tracker.expired());
}

TEST_CASE("test destroying a deep graph with repeated inputs") {
  std::weak_ptr<array::Data> tracker;
  {
    array x({1.0f});
    auto first = add(x, x);
    tracker = track(first);
    x = first;
    for (int i = 0; i < deep_graph_depth; ++i) {
      x = add(x, x);
    }
  }
  CHECK(tracker.expired());
}

TEST_CASE("test destroying a deep graph of multi-output primitives") {
  std::weak_ptr<array::Data> both_used;
  std::weak_ptr<array::Data> one_used;
  {
    array x({1.0f, 2.0f});
    for (int i = 0; i < deep_graph_depth; ++i) {
      auto halves = split(x, 2);
      if (i == 0) {
        both_used = track(halves[1]);
      }
      x = concatenate({halves[0], halves[1]});
    }
    for (int i = 0; i < deep_graph_depth; ++i) {
      auto halves = split(x, 2);
      if (i == 0) {
        one_used = track(halves[1]);
      }
      x = concatenate({halves[0], halves[0]});
    }
  }
  CHECK(both_used.expired());
  CHECK(one_used.expired());
}

TEST_CASE("test destroying a deep graph whose levels have two inputs") {
  std::weak_ptr<array::Data> tracker;
  {
    array x({1.0f});
    auto first = negative(x);
    tracker = track(first);
    x = first;
    for (int i = 0; i < deep_graph_depth; ++i) {
      x = add(x, exp(array({static_cast<float>(i)})));
    }
  }
  CHECK(tracker.expired());
}

TEST_CASE("test destroying a graph with unused outputs") {
  std::weak_ptr<array::Data> used;
  std::weak_ptr<array::Data> unused;
  {
    array x({1.0f, 2.0f, 3.0f});
    auto thirds = split(x, 3);
    used = track(thirds[0]);
    unused = track(thirds[2]);
    auto y = exp(thirds[0]);
    thirds.clear();
  }
  CHECK(used.expired());
  CHECK(unused.expired());
}

TEST_CASE("test unaligned scalar item") {
  uint64_t expected = 0x0123456789abcdef;
  for (size_t offset = 1; offset < sizeof(expected); ++offset) {
    std::vector<uint8_t> data(offset + sizeof(expected));
    std::memcpy(data.data() + offset, &expected, sizeof(expected));
    auto storage = array(data.data(), {static_cast<int>(data.size())}, uint8);
    auto scalar = view(as_strided(storage, {8}, {1}, offset), uint64);
    eval(scalar);
    if (default_device() == Device::cpu) {
      CHECK_EQ(scalar.data<void>(), storage.data<uint8_t>() + offset);
    }
    CHECK_EQ(scalar.item<uint64_t>(), expected);
    CHECK_EQ(static_cast<const array&>(scalar).item<uint64_t>(), expected);
  }
}

TEST_CASE("test unevaluated lazy array flags") {
  // Eagerly constructed arrays keep their materialized layout flags.
  array w({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, {2, 3});
  CHECK(w.is_available());
  CHECK(w.flags().contiguous);
  CHECK(w.flags().row_contiguous);
  CHECK_FALSE(w.flags().col_contiguous);

  // Unevaluated lazy transpose reports conservative false flags before eval.
  auto wt = transpose(w);
  CHECK_FALSE(wt.is_available());
  CHECK(wt.has_primitive());
  CHECK_FALSE(wt.flags().contiguous);
  CHECK_FALSE(wt.flags().row_contiguous);
  CHECK_FALSE(wt.flags().col_contiguous);

  eval(wt);
  CHECK(wt.is_available());
  CHECK_FALSE(wt.has_primitive());
  CHECK(wt.flags().contiguous);
  CHECK_FALSE(wt.flags().row_contiguous);
  CHECK(wt.flags().col_contiguous);

  // Unevaluated lazy creation op also reports false flags until eval.
  auto z = zeros({4, 8}, float32);
  CHECK_FALSE(z.is_available());
  CHECK(z.has_primitive());
  CHECK_FALSE(z.flags().contiguous);
  CHECK_FALSE(z.flags().row_contiguous);
  CHECK_FALSE(z.flags().col_contiguous);

  eval(z);
  CHECK(z.is_available());
  CHECK(z.flags().contiguous);
  CHECK(z.flags().row_contiguous);
  CHECK_FALSE(z.flags().col_contiguous);

  // Unevaluated strided slice stays conservative before and after eval.
  auto s = slice(w, {0, 0}, {2, 3}, {1, 2});
  CHECK_FALSE(s.is_available());
  CHECK_FALSE(s.flags().contiguous);
  CHECK_FALSE(s.flags().row_contiguous);
  CHECK_FALSE(s.flags().col_contiguous);

  eval(s);
  CHECK(s.is_available());
  CHECK_FALSE(s.flags().contiguous);
  CHECK_FALSE(s.flags().row_contiguous);
  CHECK_FALSE(s.flags().col_contiguous);
}
