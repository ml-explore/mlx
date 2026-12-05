// Copyright © 2026 Apple Inc.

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

namespace {

// Pointer-like ids, as returned by array::id().
std::uintptr_t id(size_t i) {
  return 0x7f0000001000 + 16 * i;
}

template <typename Set>
std::set<typename Set::value_type> contents(const Set& s) {
  return {s.begin(), s.end()};
}

std::set<std::uintptr_t> first_ids(size_t n) {
  std::set<std::uintptr_t> out;
  for (size_t i = 0; i < n; ++i) {
    out.insert(id(i));
  }
  return out;
}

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

// Like NS::SharedPtr in backend/metal/device.cpp: std::less compares one
// field while std::hash and == look at the whole value.
struct Tagged {
  int id;
  int tag;
  bool operator==(const Tagged&) const = default;
};

// Hashed like its underlying value; counts the calls, to observe the switch.
enum class Counted : int {};
int hash_calls = 0;

// Ordered, but has no std::hash.
struct Key {
  int v;
  bool operator<(const Key& other) const {
    return v < other.v;
  }
};

} // namespace

template <>
struct std::less<Tagged> {
  bool operator()(const Tagged& lhs, const Tagged& rhs) const {
    return lhs.id < rhs.id;
  }
};

template <>
struct std::hash<Tagged> {
  size_t operator()(const Tagged& t) const {
    return std::hash<int>{}(t.id) * 31 + std::hash<int>{}(t.tag);
  }
};

template <>
struct std::hash<Counted> {
  size_t operator()(Counted c) const {
    hash_calls++;
    return std::hash<int>{}(static_cast<int>(c));
  }
};

using ThresholdSet = SmallUnorderedSet<
    std::uintptr_t,
    4,
    std::allocator<std::uintptr_t>,
    std::less<std::uintptr_t>,
    6>;

TEST_CASE("test small unordered set switches past the threshold") {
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
  run(SmallUnorderedSet<
          Counted,
          4,
          std::allocator<Counted>,
          std::less<Counted>,
          6>(),
      6);
}

TEST_CASE("test small unordered set around the threshold") {
  auto run = [](auto set, size_t threshold) {
    for (size_t n : {threshold - 1, threshold, threshold + 1, 3 * threshold}) {
      set.clear();
      for (size_t i = 0; i < n; ++i) {
        auto [it, inserted] = set.insert(id(i));
        CHECK(inserted);
        CHECK_EQ(*it, id(i));
        CHECK_EQ(set.size(), i + 1);
      }
      for (size_t i = 0; i < n; ++i) {
        auto [it, inserted] = set.insert(id(i));
        CHECK_FALSE(inserted);
        CHECK_EQ(*it, id(i));
        CHECK_EQ(*set.find(id(i)), id(i));
        CHECK_EQ(set.count(id(i)), 1);
        CHECK_FALSE(set.contains(id(i) + 8));
      }
      CHECK_EQ(contents(set), first_ids(n));
      if (n <= threshold) {
        // Not switched yet: insertion order, which here is ascending.
        auto ids = first_ids(n);
        CHECK_EQ(
            std::vector<std::uintptr_t>(set.begin(), set.end()),
            std::vector<std::uintptr_t>(ids.begin(), ids.end()));
      }
    }
  };
  run(SmallUnorderedSet<std::uintptr_t>(), 32);
  run(SmallUnorderedSet<std::uintptr_t, 0>(), 32);
  run(ThresholdSet(), 6);
}

TEST_CASE("test small unordered set erase clear and reuse") {
  SmallUnorderedSet<std::uintptr_t> set;
  for (size_t i = 0; i < 60; ++i) {
    set.insert(id(i));
  }
  auto expected = first_ids(60);
  for (size_t i = 0; i < 60; i += 2) {
    CHECK_EQ(set.erase(id(i)), 1);
    CHECK_EQ(set.erase(id(i)), 0);
    expected.erase(id(i));
  }
  auto it = set.erase(set.find(id(1)));
  expected.erase(id(1));
  CHECK((it == set.end() || expected.count(*it) == 1));
  CHECK_EQ(contents(set), expected);
  CHECK_EQ(set.size(), 29);

  set.clear();
  CHECK(set.empty());
  CHECK(set.begin() == set.end());
  CHECK_FALSE(set.contains(id(3)));
  for (size_t i = 0; i < 5; ++i) {
    set.insert(id(i));
  }
  // Back to the linear representation: insertion order.
  CHECK_EQ(
      std::vector<std::uintptr_t>(set.begin(), set.end()),
      std::vector<std::uintptr_t>{id(0), id(1), id(2), id(3), id(4)});
  set.erase(set.find(id(2)));
  CHECK_EQ(
      std::vector<std::uintptr_t>(set.begin(), set.end()),
      std::vector<std::uintptr_t>{id(0), id(1), id(3), id(4)});
  for (size_t i = 0; i < 70; ++i) {
    set.insert(id(i));
  }
  CHECK_EQ(contents(set), first_ids(70));
}

TEST_CASE("test small unordered set copy move swap") {
  SmallUnorderedSet<std::uintptr_t> small = {id(0), id(1), id(2)};
  SmallUnorderedSet<std::uintptr_t> large;
  for (size_t i = 0; i < 60; ++i) {
    large.insert(id(i));
  }
  auto small_copy = small;
  auto large_copy = large;
  CHECK_EQ(contents(small_copy), first_ids(3));
  CHECK_EQ(contents(large_copy), first_ids(60));

  small_copy = large;
  CHECK_EQ(contents(small_copy), first_ids(60));
  large_copy = small;
  CHECK_EQ(contents(large_copy), first_ids(3));
  large_copy.insert(id(99));
  CHECK_FALSE(small.contains(id(99)));

  auto moved = std::move(large_copy);
  CHECK(large_copy.empty());
  CHECK_EQ(moved.size(), 4);
  SmallUnorderedSet<std::uintptr_t> assigned;
  assigned = std::move(small_copy);
  CHECK(small_copy.empty());
  CHECK_EQ(contents(assigned), first_ids(60));
  small_copy.insert(id(5));
  CHECK_EQ(contents(small_copy), std::set<std::uintptr_t>{id(5)});

  small.swap(large);
  CHECK_EQ(contents(small), first_ids(60));
  CHECK_EQ(contents(large), first_ids(3));
  large.insert(id(70));
  small.erase(id(59));
  CHECK_EQ(large.size(), 4);
  CHECK_EQ(small.size(), 59);
}

TEST_CASE("test small unordered set keys that never switch") {
  // A custom comparator and keys without a usable std::hash stay linear:
  // iteration is insertion order at any size.
  SmallUnorderedSet<int, 8, std::allocator<int>, std::greater<int>> desc;
  SmallUnorderedSet<Key> keys;
  for (int i = 0; i < 100; ++i) {
    int j = (i * 7) % 100;
    desc.insert(j);
    keys.insert(Key{j});
  }
  auto d = desc.begin();
  auto k = keys.begin();
  for (int i = 0; i < 100; ++i, ++d, ++k) {
    CHECK_EQ(*d, (i * 7) % 100);
    CHECK_EQ(k->v, (i * 7) % 100);
  }
  CHECK_FALSE(desc.insert(7).second);
  CHECK_FALSE(keys.insert(Key{7}).second);

  // std::less decides equivalence, even though std::hash exists and disagrees.
  SmallUnorderedSet<Tagged> tagged;
  for (int i = 0; i < 100; ++i) {
    CHECK(tagged.insert(Tagged{i, 0}).second);
  }
  for (int i = 0; i < 100; ++i) {
    auto [it, inserted] = tagged.insert(Tagged{i, 1});
    CHECK_FALSE(inserted);
    CHECK_EQ(it->tag, 0);
    CHECK(tagged.contains(Tagged{i, 7}));
  }
  CHECK_EQ(tagged.size(), 100);
}

TEST_CASE("test small unordered set constructors deduplicate") {
  SmallUnorderedSet<int> init = {3, 1, 3, 2, 1};
  CHECK_EQ(
      std::vector<int>(init.begin(), init.end()), std::vector<int>{3, 1, 2});
  std::vector<std::uintptr_t> ids;
  for (size_t i = 0; i < 100; ++i) {
    ids.push_back(id(i % 40));
  }
  SmallUnorderedSet<std::uintptr_t> set(ids.begin(), ids.end());
  CHECK_EQ(contents(set), first_ids(40));
}

TEST_CASE("test small unordered set under allocation failure") {
  // Fail each allocation of an insert in turn, for every insert up to well
  // past the switch, and of a copy assignment: a failed operation leaves the
  // set unchanged (and still linear before the switch).
  using Set =
      SmallUnorderedSet<std::uintptr_t, 8, FailingAllocator<std::uintptr_t>>;
  Set set;
  for (size_t n = 0; n < 80; ++n) {
    for (int budget = 0;; ++budget) {
      allocation_budget = budget;
      bool inserted = false;
      try {
        inserted = set.insert(id(n)).second;
      } catch (const std::bad_alloc&) {
      }
      allocation_budget = -1;
      if (inserted) {
        break;
      }
      REQUIRE_EQ(contents(set), first_ids(n));
      if (n <= 32) {
        auto ids = first_ids(n);
        CHECK_EQ(
            std::vector<std::uintptr_t>(set.begin(), set.end()),
            std::vector<std::uintptr_t>(ids.begin(), ids.end()));
      }
      REQUIRE(budget < 64);
    }
    REQUIRE_EQ(contents(set), first_ids(n + 1));
  }
  for (size_t target_size : {size_t(3), size_t(40)}) {
    for (int budget = 0;; ++budget) {
      Set target;
      for (size_t i = 0; i < target_size; ++i) {
        target.insert(id(100 + i));
      }
      auto before = contents(target);
      allocation_budget = budget;
      bool assigned = false;
      try {
        target = set;
        assigned = true;
      } catch (const std::bad_alloc&) {
      }
      allocation_budget = -1;
      if (assigned) {
        CHECK_EQ(contents(target), first_ids(80));
        break;
      }
      CHECK_EQ(contents(target), before);
      REQUIRE(budget < 256);
    }
  }
}

TEST_CASE("test small unordered set against std::set") {
  std::mt19937 rng(7);
  for (int universe : {20, 70, 400}) {
    SmallUnorderedSet<std::uintptr_t> set;
    std::set<std::uintptr_t> ref;
    for (int step = 0; step < 20000; ++step) {
      auto key = id(rng() % universe);
      switch (rng() % 8) {
        case 0:
        case 1:
          CHECK_EQ(set.erase(key), ref.erase(key));
          break;
        case 2:
          if (rng() % 500 == 0) {
            set.clear();
            ref.clear();
          }
          break;
        default:
          CHECK_EQ(set.insert(key).second, ref.insert(key).second);
      }
      REQUIRE_EQ(set.size(), ref.size());
      auto probe = id(rng() % universe);
      CHECK_EQ(set.contains(probe), ref.count(probe) == 1);
    }
    CHECK_EQ(contents(set), ref);
  }
}

TEST_CASE("test small unordered set nothrow move") {
  using VectorSet = SmallUnorderedSet<std::uintptr_t, 0>;
  static_assert(std::is_nothrow_move_constructible_v<VectorSet>);
  static_assert(std::is_nothrow_move_assignable_v<VectorSet>);
  using InlineSet = SmallUnorderedSet<std::uintptr_t>;
  static_assert(
      std::is_nothrow_move_constructible_v<InlineSet> ==
      std::is_nothrow_move_constructible_v<SmallVector<std::uintptr_t, 8>>);
  CHECK(true);
}
