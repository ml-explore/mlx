// Copyright © 2026 Apple Inc.

#include <algorithm>
#include <functional>
#include <memory>
#include <new>
#include <random>
#include <set>
#include <type_traits>
#include <vector>

#include "doctest/doctest.h"

#include "mlx/small_unordered_set.h"

using namespace mlx::core;

TEST_CASE("test small unordered set") {
  std::mt19937 generator(42);
  std::uniform_int_distribution<int> distribution(-500, 500);

  SUBCASE("insert") {
    SmallUnorderedSet<int, 32, 64> set;
    std::set<int> expected;
    for (int i = 0; i < 128; ++i) {
      int value = distribution(generator);
      auto a = set.insert(value);
      auto b = expected.insert(value);
      CHECK_EQ(*a.first, *b.first);
      CHECK_EQ(a.second, b.second);
      CHECK_EQ(std::set<int>(set.begin(), set.end()), expected);
    }
  }

  SUBCASE("constructor") {
    for (int size : {12, 18, 33}) {
      std::vector<int> values;
      for (int i = 0; i < size; ++i) {
        values.push_back(distribution(generator));
      }
      SmallUnorderedSet<int, 16, 32> set(values.begin(), values.end());
      std::set<int> expected(values.begin(), values.end());
      CHECK_EQ(set.size(), expected.size());
      CHECK_EQ(std::set<int>(set.begin(), set.end()), expected);
    }
  }

  auto create = [&](int size) {
    SmallUnorderedSet<int, 16, 32> set;
    std::set<int> expected;
    for (int i = 0; i < size; ++i) {
      int value = distribution(generator);
      set.insert(value);
      expected.insert(value);
    }
    return std::make_pair(set, expected);
  };

  SUBCASE("erase") {
    for (int size : {12, 18, 33}) {
      auto [set, expected] = create(size);
      std::vector<int> elements(expected.begin(), expected.end());
      std::shuffle(elements.begin(), elements.end(), generator);
      for (int value : elements) {
        CHECK_EQ(set.erase(value), 1);
        expected.erase(value);
        CHECK_EQ(std::set<int>(set.begin(), set.end()), expected);
      }
      CHECK(set.empty());
    }
  }

  SUBCASE("copy") {
    for (int size : {12, 18, 33}) {
      auto [set, expected] = create(size);
      auto copy = set;
      CHECK_EQ(std::set<int>(copy.begin(), copy.end()), expected);
    }
  }

  SUBCASE("move") {
    for (int size : {12, 18, 33}) {
      auto [set, expected] = create(size);
      auto moved = std::move(set);
      CHECK(set.empty());
      CHECK_EQ(std::set<int>(moved.begin(), moved.end()), expected);
    }
  }
}

namespace {

// Hashed like its underlying value; counts the calls, to observe the switch.
enum class Counted : int {};
int hash_calls = 0;

} // namespace

template <>
struct std::hash<Counted> {
  size_t operator()(Counted c) const {
    hash_calls++;
    return std::hash<int>{}(static_cast<int>(c));
  }
};

TEST_CASE("test small unordered set grows past the threshold") {
  auto run = [](auto set, int threshold) {
    hash_calls = 0;
    for (int i = 0; i < threshold; ++i) {
      set.insert(Counted(i));
      set.contains(Counted(i));
    }
    CHECK_EQ(hash_calls, 0);
    set.insert(Counted(threshold));
    CHECK_GT(hash_calls, 0);
    CHECK_EQ(set.size(), threshold + 1);
    // Copies stay switched.
    auto copy = set;
    hash_calls = 0;
    CHECK(copy.contains(Counted(0)));
    CHECK_GT(hash_calls, 0);
    set.clear();
    hash_calls = 0;
    for (int i = 0; i < threshold; ++i) {
      set.insert(Counted(i));
    }
    CHECK_EQ(hash_calls, 0);
  };
  run(SmallUnorderedSet<Counted>(), 32);
  run(SmallUnorderedSet<Counted, 0>(), 32);
  run(SmallUnorderedSet<Counted, 4, 6>(), 6);
}

namespace {

// Allocations left before the next one throws std::bad_alloc, -1 = no limit.
int allocation_budget = -1;

template <typename T>
struct FailingAllocator {
  using value_type = T;
  FailingAllocator() = default;
  template <typename U>
  FailingAllocator(const FailingAllocator<U>&) {}
  T* allocate(size_t n) {
    if (allocation_budget == 0) {
      throw std::bad_alloc();
    }
    if (allocation_budget > 0) {
      allocation_budget--;
    }
    return std::allocator<T>{}.allocate(n);
  }
  void deallocate(T* p, size_t n) {
    std::allocator<T>{}.deallocate(p, n);
  }
  friend bool operator==(const FailingAllocator&, const FailingAllocator&) {
    return true;
  }
};

} // namespace

TEST_CASE("test small unordered set allocation failure") {
  SmallUnorderedSet<int, 16, 32, std::less<int>, FailingAllocator<int>> set;
  for (int i = 0; i < 16; ++i) {
    CHECK(set.insert(i).second);
  }

  allocation_budget = 0;
  CHECK_THROWS_AS(set.insert(16), std::bad_alloc);
  allocation_budget = -1;

  CHECK_EQ(set.size(), 16);
  for (int i = 0; i < 16; ++i) {
    CHECK(set.contains(i));
  }
  CHECK_FALSE(set.contains(16));
  CHECK(set.insert(16).second);
  CHECK_EQ(set.size(), 17);
  CHECK(set.contains(16));
}
