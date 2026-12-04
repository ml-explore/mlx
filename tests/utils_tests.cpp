// Copyright © 2023 Apple Inc.

#include <memory>
#include <new>

#include "doctest/doctest.h"

#include "mlx/mlx.h"
#include "mlx/small_vector.h"

using namespace mlx::core;

TEST_CASE("test type promotion") {
  for (auto t : {bool_, uint32, int32, int64, float32}) {
    auto a = array(0, t);
    CHECK_EQ(result_type({a}), t);

    std::vector<array> arrs = {array(0, t), array(0, t)};
    CHECK_EQ(result_type(arrs), t);
  }

  {
    std::vector<array> arrs = {array(false), array(0, int32)};
    CHECK_EQ(result_type(arrs), int32);
  }

  {
    std::vector<array> arrs = {array(0, int32), array(false), array(0.0f)};
    CHECK_EQ(result_type(arrs), float32);
  }
}

TEST_CASE("test normalize axis") {
  struct TestCase {
    int axis;
    int ndim;
    int expected;
  };

  std::vector<TestCase> testCases = {
      {0, 3, 0}, {1, 3, 1}, {2, 3, 2}, {-1, 3, 2}, {-2, 3, 1}, {-3, 3, 0}};

  for (const auto& tc : testCases) {
    CHECK_EQ(normalize_axis_index(tc.axis, tc.ndim), tc.expected);
  }

  CHECK_THROWS(normalize_axis_index(3, 3));
  CHECK_THROWS(normalize_axis_index(-4, 3));
}

TEST_CASE("test finfo") {
  CHECK_EQ(finfo(float32).dtype, float32);
  CHECK_EQ(finfo(complex64).dtype, float32);
  CHECK_EQ(finfo(float16).dtype, float16);
  CHECK_EQ(finfo(float32).min, std::numeric_limits<float>::lowest());
  CHECK_EQ(finfo(float32).max, std::numeric_limits<float>::max());
  CHECK_EQ(finfo(complex64).min, std::numeric_limits<float>::lowest());
  CHECK_EQ(finfo(complex64).max, std::numeric_limits<float>::max());
  CHECK_EQ(finfo(float16).min, -65504);
  CHECK_EQ(finfo(float16).max, 65504);
}

TEST_CASE("test iinfo") {
  CHECK_EQ(iinfo(int8).dtype, int8);
  CHECK_EQ(iinfo(int64).dtype, int64);
  CHECK_EQ(iinfo(int64).max, std::numeric_limits<int64_t>::max());
  CHECK_EQ(iinfo(uint64).max, std::numeric_limits<uint64_t>::max());
  CHECK_EQ(iinfo(uint64).max, std::numeric_limits<uint64_t>::max());
  CHECK_EQ(iinfo(uint64).min, 0);
  CHECK_EQ(iinfo(int64).min, std::numeric_limits<int64_t>::min());
}

namespace {

// Allocations left before the next one throws std::bad_alloc, -1 = no limit.
int vector_allocation_budget = -1;

template <typename T>
struct BudgetAllocator {
  using value_type = T;
  BudgetAllocator() = default;
  template <typename U>
  BudgetAllocator(const BudgetAllocator<U>&) {}
  T* allocate(size_t n) {
    if (vector_allocation_budget == 0) {
      throw std::bad_alloc();
    }
    if (vector_allocation_budget > 0) {
      vector_allocation_budget--;
    }
    return std::allocator<T>{}.allocate(n);
  }
  void deallocate(T* p, size_t n) {
    std::allocator<T>{}.deallocate(p, n);
  }
  friend bool operator==(const BudgetAllocator&, const BudgetAllocator&) {
    return true;
  }
};

// Copies throw once copies_left reaches 0.
struct CopyThrows {
  static inline int copies_left = -1;
  int v;
  explicit CopyThrows(int v) : v(v) {}
  CopyThrows(const CopyThrows& other) : v(other.v) {
    if (copies_left == 0) {
      throw std::runtime_error("copy");
    }
    if (copies_left > 0) {
      copies_left--;
    }
  }
  CopyThrows& operator=(const CopyThrows&) = default;
};

} // namespace

TEST_CASE("test small vector copy assignment failure keeps the target") {
  using Vec = SmallVector<int, 4, BudgetAllocator<int>>;
  Vec source;
  Vec target;
  for (int i = 0; i < 100; ++i) {
    source.push_back(i);
  }
  for (int i = 0; i < 10; ++i) {
    target.push_back(-i);
  }
  vector_allocation_budget = 0;
  CHECK_THROWS_AS(target = source, std::bad_alloc);
  vector_allocation_budget = -1;
  REQUIRE_EQ(target.size(), 10);
  for (int i = 0; i < 10; ++i) {
    CHECK_EQ(target[i], -i);
  }
  target = source;
  CHECK_EQ(target.size(), 100);
  CHECK_EQ(target[99], 99);

  SmallVector<CopyThrows, 2> things;
  SmallVector<CopyThrows, 2> more;
  for (int i = 0; i < 4; ++i) {
    things.push_back(CopyThrows(-i));
  }
  for (int i = 0; i < 8; ++i) {
    more.push_back(CopyThrows(i));
  }
  CopyThrows::copies_left = 3;
  CHECK_THROWS_AS(things = more, std::runtime_error);
  CopyThrows::copies_left = -1;
  REQUIRE_EQ(things.size(), 4);
  for (int i = 0; i < 4; ++i) {
    CHECK_EQ(things[i].v, -i);
  }
}
