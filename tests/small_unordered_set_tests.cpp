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

namespace {

using IdSet = SmallUnorderedSet<std::uintptr_t>;
constexpr size_t kThreshold = IdSet::kIndexThreshold;

// Aligned, pointer-like ids, as returned by array::id().
std::uintptr_t id(size_t i) {
  return 0x7f0000001000 + 16 * i;
}

std::vector<std::uintptr_t> elements(const IdSet& set) {
  return {set.begin(), set.end()};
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

// Ordered by value with no std::hash, so it is never hashed.
struct Key {
  int v;
  bool operator<(const Key& other) const {
    return v < other.v;
  }
};

// Like NS::SharedPtr in backend/metal/device.cpp: std::less is specialized to
// compare one field, while std::hash looks at the whole value, so equivalent
// keys can hash differently.
struct Tagged {
  int id;
  int tag;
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

namespace {

// The set holds exactly ids [0, n) in insertion order, and nothing else.
template <typename Set>
void check_holds_first(const Set& set, size_t n) {
  REQUIRE_EQ(set.size(), n);
  size_t i = 0;
  for (auto x : set) {
    CHECK_EQ(x, id(i++));
  }
  for (size_t j = 0; j < n + 5; ++j) {
    auto it = set.find(id(j));
    if (j < n) {
      CHECK_EQ(it - set.begin(), j);
    } else {
      CHECK(it == set.end());
    }
  }
}

} // namespace

TEST_CASE("test small unordered set insert and find around threshold") {
  for (size_t n :
       {kThreshold - 1,
        kThreshold,
        kThreshold + 1,
        4 * kThreshold + 3,
        size_t(1000)}) {
    IdSet set;
    std::vector<std::uintptr_t> expected;
    for (size_t i = 0; i < n; ++i) {
      auto [it, inserted] = set.insert(id(i));
      CHECK(inserted);
      CHECK_EQ(*it, id(i));
      CHECK_EQ(it - set.begin(), i);
      CHECK_EQ(set.size(), i + 1);
      expected.push_back(id(i));
    }
    // Duplicates are rejected and point at the original element.
    for (size_t i = 0; i < n; ++i) {
      auto [it, inserted] = set.insert(id(i));
      CHECK_FALSE(inserted);
      CHECK_EQ(it - set.begin(), i);
    }
    CHECK_EQ(set.size(), n);
    CHECK_EQ(elements(set), expected);
    for (size_t i = 0; i < n; ++i) {
      CHECK_EQ(set.find(id(i)) - set.begin(), i);
      CHECK_EQ(set.count(id(i)), 1);
      CHECK(set.contains(id(i)));
      // Between two ids, and past the last one.
      CHECK(set.find(id(i) + 8) == set.end());
      CHECK_FALSE(set.contains(id(n + i)));
      CHECK_EQ(set.count(id(n + i)), 0);
    }
    const IdSet& cset = set;
    CHECK_EQ(cset.find(id(n - 1)) - cset.begin(), n - 1);
    CHECK(cset.find(id(n)) == cset.end());
  }
}

TEST_CASE("test small unordered set erase") {
  const size_t n = 200;
  IdSet set;
  for (size_t i = 0; i < n; ++i) {
    set.insert(id(i));
  }
  // Remove every third id, 67 of them.
  std::vector<std::uintptr_t> kept;
  for (size_t i = 0; i < n; ++i) {
    if (i % 3 == 0) {
      CHECK_EQ(set.erase(id(i)), 1);
      CHECK_EQ(set.erase(id(i)), 0);
    } else {
      kept.push_back(id(i));
    }
  }
  CHECK_EQ(set.size(), 133);
  CHECK_EQ(elements(set), kept);
  for (size_t i = 0; i < n; ++i) {
    CHECK_EQ(set.contains(id(i)), i % 3 != 0);
  }
  for (size_t j = 0; j < kept.size(); ++j) {
    CHECK_EQ(set.find(kept[j]) - set.begin(), j);
  }

  // Erasing by iterator returns the next element.
  auto it = set.erase(set.begin() + 5);
  CHECK_EQ(*it, kept[6]);
  kept.erase(kept.begin() + 5);
  it = set.erase(set.begin() + 10, set.begin() + 20);
  CHECK_EQ(*it, kept[20]);
  kept.erase(kept.begin() + 10, kept.begin() + 20);
  CHECK_EQ(set.size(), 122);
  CHECK_EQ(elements(set), kept);
  CHECK(set.erase(set.begin(), set.begin()) == set.begin());
  CHECK_EQ(set.size(), 122);

  // Erase down below the threshold, then grow past it again.
  while (set.size() > kThreshold - 1) {
    set.erase(kept.back());
    kept.pop_back();
  }
  CHECK_EQ(elements(set), kept);
  for (size_t j = 0; j < kept.size(); ++j) {
    CHECK_EQ(set.find(kept[j]) - set.begin(), j);
  }
  CHECK_FALSE(set.contains(id(199)));
  for (size_t i = 0; i < n; ++i) {
    if (set.insert(id(i)).second) {
      kept.push_back(id(i));
    }
  }
  CHECK_EQ(set.size(), n);
  CHECK_EQ(elements(set), kept);
  for (size_t j = 0; j < kept.size(); ++j) {
    CHECK_EQ(set.find(kept[j]) - set.begin(), j);
  }
}

TEST_CASE("test small unordered set clear and reuse") {
  IdSet set;
  for (size_t i = 0; i < 500; ++i) {
    set.insert(id(i));
  }
  set.clear();
  CHECK(set.empty());
  CHECK_EQ(set.size(), 0);
  CHECK(set.begin() == set.end());
  CHECK_FALSE(set.contains(id(0)));
  CHECK_FALSE(set.contains(id(499)));
  for (size_t i = 0; i < 100; ++i) {
    CHECK(set.insert(id(1000 + i)).second);
  }
  CHECK_EQ(set.size(), 100);
  CHECK_FALSE(set.contains(id(0)));
  CHECK_EQ(set.find(id(1099)) - set.begin(), 99);
}

TEST_CASE("test small unordered set constructors deduplicate") {
  SmallUnorderedSet<int> init = {3, 1, 3, 2, 1};
  CHECK_EQ(init.size(), 3);
  CHECK_EQ(
      std::vector<int>(init.begin(), init.end()), std::vector<int>{3, 1, 2});

  std::vector<std::uintptr_t> ids;
  for (size_t i = 0; i < 100; ++i) {
    ids.push_back(id(i % 40));
  }
  IdSet set(ids.begin(), ids.end());
  CHECK_EQ(set.size(), 40);
  for (size_t i = 0; i < 40; ++i) {
    CHECK_EQ(set.find(id(i)) - set.begin(), i);
  }
}

TEST_CASE("test small unordered set copy move swap") {
  SmallUnorderedSet<std::uintptr_t, 0> big;
  for (size_t i = 0; i < 300; ++i) {
    big.insert(id(i));
  }
  auto copy = big;
  auto moved = std::move(big);
  for (size_t i = 0; i < 300; ++i) {
    CHECK_EQ(copy.find(id(i)) - copy.begin(), i);
    CHECK_EQ(moved.find(id(i)) - moved.begin(), i);
  }
  CHECK_FALSE(moved.contains(id(300)));

  // Assigning over a set that has its own table.
  SmallUnorderedSet<std::uintptr_t, 0> assigned;
  for (size_t i = 0; i < 100; ++i) {
    assigned.insert(id(1000 + i));
  }
  assigned = copy;
  CHECK_EQ(assigned.size(), 300);
  for (size_t i = 0; i < 300; ++i) {
    CHECK_EQ(assigned.find(id(i)) - assigned.begin(), i);
  }
  CHECK_FALSE(assigned.contains(id(1000)));
  auto& alias = assigned;
  assigned = alias;
  CHECK_EQ(assigned.find(id(299)) - assigned.begin(), 299);
  SmallUnorderedSet<std::uintptr_t, 0> move_assigned = {id(7000)};
  move_assigned = std::move(assigned);
  CHECK_EQ(move_assigned.size(), 300);
  CHECK_EQ(move_assigned.find(id(150)) - move_assigned.begin(), 150);
  CHECK_FALSE(move_assigned.contains(id(7000)));
  // A small set assigned over a large one.
  SmallUnorderedSet<std::uintptr_t, 0> few = {id(3), id(4)};
  move_assigned = few;
  CHECK_EQ(move_assigned.size(), 2);
  CHECK_FALSE(move_assigned.contains(id(150)));
  CHECK_EQ(move_assigned.find(id(4)) - move_assigned.begin(), 1);
  for (size_t i = 0; i < 100; ++i) {
    move_assigned.insert(id(5000 + i));
  }
  CHECK_EQ(move_assigned.find(id(5099)) - move_assigned.begin(), 101);

  SmallUnorderedSet<std::uintptr_t, 0> small = {id(500), id(501)};
  small.swap(moved);
  CHECK_EQ(small.size(), 300);
  CHECK_EQ(moved.size(), 2);
  CHECK_EQ(small.find(id(299)) - small.begin(), 299);
  CHECK_FALSE(small.contains(id(500)));
  CHECK_EQ(moved.find(id(501)) - moved.begin(), 1);
  CHECK_FALSE(moved.contains(id(0)));
  for (size_t i = 0; i < 100; ++i) {
    moved.insert(id(600 + i));
  }
  CHECK_EQ(moved.size(), 102);
  CHECK_EQ(moved.find(id(699)) - moved.begin(), 101);
}

TEST_CASE("test small unordered set other key types") {
  // A comparator that is not std::less never uses the hash table.
  SmallUnorderedSet<int, 8, std::allocator<int>, std::greater<int>> desc;
  for (int i = 0; i < 100; ++i) {
    CHECK(desc.insert(i).second);
  }
  CHECK_FALSE(desc.insert(42).second);
  CHECK_EQ(desc.find(42) - desc.begin(), 42);
  CHECK(desc.find(100) == desc.end());

  std::vector<std::shared_ptr<int>> ptrs;
  SmallUnorderedSet<std::shared_ptr<int>, 0> owners;
  for (int i = 0; i < 100; ++i) {
    ptrs.push_back(std::make_shared<int>(i));
    CHECK(owners.insert(ptrs.back()).second);
  }
  CHECK_FALSE(owners.insert(ptrs[7]).second);
  CHECK_EQ(owners.find(ptrs[63]) - owners.begin(), 63);
  CHECK(owners.find(std::make_shared<int>(63)) == owners.end());
  CHECK_EQ(owners.erase(ptrs[63]), 1);
  CHECK_EQ(owners.find(ptrs[64]) - owners.begin(), 63);

  enum class Color : int {};
  SmallUnorderedSet<Color> colors;
  std::vector<int> values(100);
  SmallUnorderedSet<int*> addresses;
  for (int i = 0; i < 100; ++i) {
    CHECK(colors.insert(Color(i * 7)).second);
    CHECK(addresses.insert(&values[i]).second);
  }
  CHECK_FALSE(colors.insert(Color(49)).second);
  CHECK_EQ(colors.find(Color(49)) - colors.begin(), 7);
  CHECK(colors.find(Color(50)) == colors.end());
  CHECK_EQ(addresses.find(&values[99]) - addresses.begin(), 99);
  CHECK(addresses.find(nullptr) == addresses.end());
}

TEST_CASE("test small unordered set against std::set") {
  // Random inserts, erases and lookups over a small key space, checked against
  // std::set for membership and against a vector for the insertion order the
  // set keeps.
  std::mt19937 rng(7);
  for (int universe : {20, 70, 400}) {
    IdSet set;
    std::set<std::uintptr_t> ref;
    std::vector<std::uintptr_t> order;
    for (int step = 0; step < 20000; ++step) {
      auto key = id(rng() % universe);
      switch (rng() % 8) {
        case 0:
        case 1: {
          auto n = set.erase(key);
          CHECK_EQ(n, ref.erase(key));
          if (n) {
            order.erase(std::find(order.begin(), order.end(), key));
          }
          break;
        }
        case 2:
          if (rng() % 500 == 0) {
            set.clear();
            ref.clear();
            order.clear();
          }
          break;
        default: {
          auto [it, inserted] = set.insert(key);
          CHECK_EQ(inserted, ref.insert(key).second);
          if (inserted) {
            order.push_back(key);
          }
          CHECK_EQ(*it, key);
        }
      }
      auto probe = id(rng() % universe);
      CHECK_EQ(set.contains(probe), ref.count(probe) == 1);
      REQUIRE_EQ(set.size(), ref.size());
    }
    CHECK_EQ(elements(set), order);
    for (size_t j = 0; j < order.size(); ++j) {
      CHECK_EQ(set.find(order[j]) - set.begin(), j);
    }
  }
}

TEST_CASE("test small unordered set copy of unhashed keys") {
  // Keys that are never hashed have no table; copying a large set must not
  // touch one.
  SmallUnorderedSet<int, 8, std::allocator<int>, std::greater<int>> desc;
  SmallUnorderedSet<Key, 0> keys;
  for (int i = 0; i < 40; ++i) {
    desc.insert(i);
    keys.insert(Key{i});
  }
  auto desc_copy = desc;
  auto keys_copy = keys;
  decltype(desc) desc_assigned = {100, 101};
  decltype(keys) keys_assigned = {Key{100}};
  desc_assigned = desc;
  keys_assigned = keys;
  for (int i = 0; i < 40; ++i) {
    CHECK_EQ(desc_copy.find(i) - desc_copy.begin(), i);
    CHECK_EQ(desc_assigned.find(i) - desc_assigned.begin(), i);
    CHECK_EQ(keys_copy.find(Key{i}) - keys_copy.begin(), i);
    CHECK_EQ(keys_assigned.find(Key{i}) - keys_assigned.begin(), i);
  }
  CHECK_EQ(desc_assigned.size(), 40);
  CHECK_FALSE(desc_assigned.contains(100));
  CHECK_EQ(keys_assigned.size(), 40);
  CHECK_FALSE(keys_assigned.contains(Key{100}));
}

TEST_CASE("test small unordered set insert under allocation failure") {
  // Fail every allocation an insert makes in turn, at every size up to 200
  // (crossing the threshold, growing the table and the storage). A failed
  // insert must leave the set unchanged; the retried insert must work.
  auto run = [](auto set) {
    for (size_t n = 0; n < 200; ++n) {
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
        check_holds_first(set, n);
        REQUIRE(budget < 16);
      }
      check_holds_first(set, n + 1);
    }
  };
  run(SmallUnorderedSet<std::uintptr_t, 8, FailingAllocator<std::uintptr_t>>());
  run(SmallUnorderedSet<std::uintptr_t, 0, FailingAllocator<std::uintptr_t>>());
}

TEST_CASE("test small unordered set copy assignment under allocation failure") {
  using Set =
      SmallUnorderedSet<std::uintptr_t, 8, FailingAllocator<std::uintptr_t>>;
  Set source;
  for (size_t i = 0; i < 100; ++i) {
    source.insert(id(i));
  }
  for (size_t target_size : {size_t(3), size_t(40)}) {
    for (int budget = 0;; ++budget) {
      Set target;
      for (size_t i = 0; i < target_size; ++i) {
        target.insert(id(i));
      }
      allocation_budget = budget;
      bool assigned = false;
      try {
        target = source;
        assigned = true;
      } catch (const std::bad_alloc&) {
      }
      allocation_budget = -1;
      if (assigned) {
        check_holds_first(target, 100);
        break;
      }
      check_holds_first(target, target_size);
      REQUIRE(budget < 16);
    }
  }
}

TEST_CASE("test small unordered set erase from the back") {
  IdSet set;
  for (size_t i = 0; i < 100; ++i) {
    set.insert(id(i));
  }
  for (size_t n = 100; n > 0; --n) {
    CHECK_EQ(set.erase(id(n - 1)), 1);
    check_holds_first(set, n - 1);
  }
}

TEST_CASE("test small unordered set nothrow move") {
  // Moves are noexcept exactly when the storage's are, as for the set before
  // it had a table.
  using VectorSet = SmallUnorderedSet<std::uintptr_t, 0>;
  static_assert(std::is_nothrow_move_constructible_v<VectorSet>);
  static_assert(std::is_nothrow_move_assignable_v<VectorSet>);
  using InlineSet = SmallUnorderedSet<std::uintptr_t>;
  static_assert(
      std::is_nothrow_move_constructible_v<InlineSet> ==
      std::is_nothrow_move_constructible_v<SmallVector<std::uintptr_t, 8>>);
  static_assert(
      std::is_nothrow_move_assignable_v<InlineSet> ==
      std::is_nothrow_move_assignable_v<SmallVector<std::uintptr_t, 8>>);
  CHECK(true);
}

TEST_CASE("test small unordered set comparator specialized against its hash") {
  // The comparator decides equivalence: a key that differs only in tag is a
  // duplicate, at any size. Such keys must not be hashed.
  SmallUnorderedSet<Tagged> set;
  for (int i = 0; i < 40; ++i) {
    CHECK(set.insert(Tagged{i, 0}).second);
  }
  for (int i = 0; i < 40; ++i) {
    auto [it, inserted] = set.insert(Tagged{i, 1});
    CHECK_FALSE(inserted);
    CHECK_EQ(it - set.begin(), i);
    CHECK_EQ(it->tag, 0);
    CHECK_EQ(set.find(Tagged{i, 7}) - set.begin(), i);
  }
  CHECK_EQ(set.size(), 40);
  CHECK_EQ(set.erase(Tagged{20, 9}), 1);
  CHECK_FALSE(set.contains(Tagged{20, 0}));
  CHECK_EQ(set.size(), 39);
}
