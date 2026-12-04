// Copyright © 2026 Apple Inc.

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "mlx/small_vector.h"

namespace mlx::core {

namespace detail {

template <typename T>
struct is_shared_ptr : std::false_type {};

template <typename T>
struct is_shared_ptr<std::shared_ptr<T>> : std::true_type {};

} // namespace detail

// Like std::unordered_set but store elements in a SmallVector.
//
// Elements are kept contiguous and in insertion order and small sets are
// searched linearly, which is much faster than hashing while they fit in a
// cache line or two. Past kIndexThreshold elements a hash table of element
// positions is built on the side, so lookups in large sets (e.g. the visited
// sets of graph walks) stay O(1). The table only maps keys to positions, so
// iterators and iteration order never depend on it. Small sets pay one size
// comparison per lookup and the storage of a null pointer.
//
// The table is used only for integral, enum, pointer and std::shared_ptr keys
// compared with std::less, whose equivalence is equality and agrees with
// std::hash. Other keys, e.g. classes with a specialized std::less, are always
// searched linearly.
template <
    typename T,
    size_t kSize = 8,
    typename Allocator = std::allocator<T>,
    typename Compare = std::less<T>>
class SmallUnorderedSet {
 public:
  // Passing kSize=0 would select std::vector as backend.
  using storage_type = std::conditional_t<
      kSize == 0,
      std::vector<T, Allocator>,
      SmallVector<T, kSize, Allocator>>;

  using key_type = T;
  using value_type = T;
  using key_compare = Compare;
  using value_compare = Compare;
  using size_type = std::size_t;
  using difference_type = std::ptrdiff_t;
  using reference = const T&;
  using const_reference = const T&;
  using iterator = storage_type::iterator;
  using const_iterator = storage_type::const_iterator;

  // Sets with more elements than this are indexed by a hash table.
  static constexpr size_type kIndexThreshold = 16;

  SmallUnorderedSet() = default;

  explicit SmallUnorderedSet(
      const Compare& compare,
      const Allocator& allocator = Allocator())
      : storage_(allocator),
        compare_(compare),
        index_(nullptr, IndexDeleter(allocator)) {}

  explicit SmallUnorderedSet(const Allocator& allocator)
      : storage_(allocator), index_(nullptr, IndexDeleter(allocator)) {}

  template <
      typename InputIt,
      typename = std::enable_if_t<is_iterator_v<InputIt>>>
  SmallUnorderedSet(
      InputIt first,
      InputIt last,
      const Compare& compare = Compare(),
      const Allocator& allocator = Allocator())
      : storage_(allocator),
        compare_(compare),
        index_(nullptr, IndexDeleter(allocator)) {
    insert(first, last);
  }

  SmallUnorderedSet(
      std::initializer_list<T> init,
      const Compare& compare = Compare(),
      const Allocator& allocator = Allocator())
      : storage_(allocator),
        compare_(compare),
        index_(nullptr, IndexDeleter(allocator)) {
    insert(init.begin(), init.end());
  }

  SmallUnorderedSet(const SmallUnorderedSet& other)
      : storage_(other.storage_),
        compare_(other.compare_),
        index_(nullptr, other.index_.get_deleter()) {
    if constexpr (kHashable) {
      if (other.indexed()) {
        index_ = other.copy_table();
      }
    }
  }
  SmallUnorderedSet(SmallUnorderedSet&& other) noexcept(
      std::is_nothrow_move_constructible_v<storage_type> &&
      std::is_nothrow_move_constructible_v<Compare>)
      : storage_(std::move(other.storage_)),
        compare_(std::move(other.compare_)),
        index_(std::move(other.index_)) {
    other.storage_.clear();
  }

  SmallUnorderedSet& operator=(const SmallUnorderedSet& other) {
    if (this != &other) {
      // Copy first, so a failed allocation leaves this set unchanged.
      SmallUnorderedSet copy(other);
      swap(copy);
    }
    return *this;
  }
  SmallUnorderedSet& operator=(SmallUnorderedSet&& other) noexcept(
      std::is_nothrow_move_assignable_v<storage_type> &&
      std::is_nothrow_move_assignable_v<Compare>) {
    if (this != &other) {
      storage_ = std::move(other.storage_);
      compare_ = std::move(other.compare_);
      index_ = std::move(other.index_);
      other.storage_.clear();
    }
    return *this;
  }

  iterator begin() {
    return storage_.begin();
  }
  const_iterator begin() const {
    return storage_.cbegin();
  }
  const_iterator cbegin() const {
    return storage_.cbegin();
  }
  iterator end() {
    return storage_.end();
  }
  const_iterator end() const {
    return storage_.cend();
  }
  const_iterator cend() const {
    return storage_.cend();
  }

  bool empty() const {
    return storage_.empty();
  }
  size_type size() const {
    return storage_.size();
  }
  // Like std::unordered_set::clear, keeps the table's memory for reuse.
  void clear() {
    storage_.clear();
  }

  std::pair<iterator, bool> insert(const T& value) {
    return insert_value(value);
  }
  std::pair<iterator, bool> insert(T&& value) {
    return insert_value(std::move(value));
  }

  template <
      typename InputIt,
      typename = std::enable_if_t<is_iterator_v<InputIt>>>
  void insert(InputIt first, InputIt last) {
    for (; first != last; ++first) {
      insert(*first);
    }
  }

  template <typename... Args>
  std::pair<iterator, bool> emplace(Args&&... args) {
    return insert(T(std::forward<Args>(args)...));
  }

  size_type erase(const T& value) {
    auto it = find(value);
    if (it == end()) {
      return 0;
    }
    erase(it);
    return 1;
  }
  iterator erase(iterator pos) {
    return erase(pos, pos + 1);
  }
  iterator erase(iterator first, iterator last) {
    if constexpr (kHashable) {
      if (indexed() && first != last) [[unlikely]] {
        unindex(first - begin(), last - begin());
      }
    }
    return storage_.erase(first, last);
  }

  void swap(SmallUnorderedSet& other) {
    using std::swap;
    swap(storage_, other.storage_);
    swap(compare_, other.compare_);
    swap(index_, other.index_);
  }

  iterator find(const T& value) {
    if constexpr (kHashable) {
      if (indexed()) [[unlikely]] {
        return begin() + find_indexed(value);
      }
    }
    for (auto it = begin(); it != end(); ++it) {
      if (equivalent(*it, value)) {
        return it;
      }
    }
    return end();
  }
  const_iterator find(const T& value) const {
    if constexpr (kHashable) {
      if (indexed()) [[unlikely]] {
        return cbegin() + find_indexed(value);
      }
    }
    for (auto it = cbegin(); it != cend(); ++it) {
      if (equivalent(*it, value)) {
        return it;
      }
    }
    return cend();
  }
  size_type count(const T& value) const {
    return find(value) == end() ? 0 : 1;
  }
  bool contains(const T& value) const {
    return find(value) != end();
  }

 private:
  static constexpr bool kHashable = std::is_same_v<Compare, std::less<T>> &&
      (std::is_integral_v<T> || std::is_enum_v<T> || std::is_pointer_v<T> ||
       detail::is_shared_ptr<T>::value);

  using slot_allocator_type =
      std::allocator_traits<Allocator>::template rebind_alloc<uint32_t>;

  // Open addressing with linear probing. Slots hold positions in storage_
  // plus one, 0 marks an empty slot. The capacity is a power of two and the
  // load factor at most 1/2.
  struct Index {
    explicit Index(const slot_allocator_type& allocator) : slots(allocator) {}
    std::vector<uint32_t, slot_allocator_type> slots;
    int shift{0};
  };

  using index_allocator_type =
      std::allocator_traits<Allocator>::template rebind_alloc<Index>;
  using index_traits = std::allocator_traits<index_allocator_type>;

  struct IndexDeleter : index_allocator_type {
    IndexDeleter() = default;
    explicit IndexDeleter(const Allocator& allocator)
        : index_allocator_type(allocator) {}
    void operator()(Index* index) {
      index_traits::destroy(*this, index);
      index_traits::deallocate(*this, index, 1);
    }
  };
  using index_ptr = std::unique_ptr<Index, IndexDeleter>;

  // The table is valid exactly when the set has more than kIndexThreshold
  // elements: a new one is built whenever the set grows past the threshold, so
  // the small path tests the size it already has in registers and never loads
  // index_.
  bool indexed() const {
    return storage_.size() > kIndexThreshold;
  }

  bool equivalent(const T& lhs, const T& rhs) const {
    return !compare_(lhs, rhs) && !compare_(rhs, lhs);
  }

  template <typename Value>
  std::pair<iterator, bool> insert_value(Value&& value) {
    if constexpr (kHashable) {
      if (indexed()) [[unlikely]] {
        return insert_indexed(std::forward<Value>(value));
      }
    }
    auto pos = find(value);
    if (pos != end()) {
      return {pos, false};
    }
    if constexpr (kHashable) {
      if (storage_.size() == kIndexThreshold) [[unlikely]] {
        return insert_rebuild(std::forward<Value>(value));
      }
    }
    storage_.push_back(std::forward<Value>(value));
    return {end() - 1, true};
  }

  // The cold paths are defined after the class: in-class definitions are
  // implicitly inline, and inlining them into insert() costs the small sets
  // extra register spills on every call.
  template <typename Value>
  std::pair<iterator, bool> insert_indexed(Value&& value);
  // Insert an absent value that needs a new table (crossing the threshold or
  // growing it). The table is built before the element is added, so a failed
  // allocation leaves the set unchanged.
  template <typename Value>
  std::pair<iterator, bool> insert_rebuild(Value&& value);
  // A table for the current elements with room for n of them, at a load factor
  // of at most 1/4.
  index_ptr build_table(index_ptr table, size_type n) const;
  index_ptr new_table() const;
  index_ptr copy_table() const;
  // Update the table for erasing the elements at positions [first, last).
  void unindex(size_type first, size_type last);
  // Backward shift deletion, so lookups never need tombstones.
  void erase_slot(size_type hole);

  void check_size() const {
    if (storage_.size() >= std::numeric_limits<uint32_t>::max()) {
      throw std::length_error("[SmallUnorderedSet] Too many elements.");
    }
  }

  // Position of value in storage_, or size() when it is absent.
  size_type find_indexed(const T& value) const {
    auto slot = index_->slots[probe(*index_, value)];
    return slot == 0 ? storage_.size() : slot - 1;
  }

  // std::hash is the identity for integers and pointers on common standard
  // libraries, so take the high bits of a multiplicative (Fibonacci) mix.
  static size_type home_slot(const Index& index, const T& value) {
    uint64_t h = std::hash<T>{}(value);
    return (h * 0x9E3779B97F4A7C15ull) >> index.shift;
  }

  // The slot holding value, or the empty slot ending its probe sequence.
  size_type probe(const Index& index, const T& value) const {
    auto& slots = index.slots;
    size_type mask = slots.size() - 1;
    size_type slot = home_slot(index, value);
    while (slots[slot] != 0 && !equivalent(storage_[slots[slot] - 1], value)) {
      slot = (slot + 1) & mask;
    }
    return slot;
  }

  storage_type storage_;
  Compare compare_;
  // Null until the set first grows past kIndexThreshold. Kept, but not read,
  // while the set is at or below it.
  index_ptr index_;
};

template <typename T, size_t kSize, typename Allocator, typename Compare>
template <typename Value>
auto SmallUnorderedSet<T, kSize, Allocator, Compare>::insert_indexed(
    Value&& value) -> std::pair<iterator, bool> {
  auto slot = probe(*index_, value);
  auto& slots = index_->slots;
  if (slots[slot] != 0) {
    return {begin() + (slots[slot] - 1), false};
  }
  if (2 * (storage_.size() + 1) > slots.size()) {
    return insert_rebuild(std::forward<Value>(value));
  }
  check_size();
  storage_.push_back(std::forward<Value>(value));
  slots[slot] = static_cast<uint32_t>(storage_.size());
  return {end() - 1, true};
}

template <typename T, size_t kSize, typename Allocator, typename Compare>
template <typename Value>
auto SmallUnorderedSet<T, kSize, Allocator, Compare>::insert_rebuild(
    Value&& value) -> std::pair<iterator, bool> {
  check_size();
  // At or below the threshold index_ only holds memory kept for reuse; above
  // it, it is the live table and must survive a failure.
  auto table = build_table(
      indexed() ? index_ptr(nullptr, index_.get_deleter()) : std::move(index_),
      storage_.size() + 1);
  auto slot = probe(*table, value);
  storage_.push_back(std::forward<Value>(value));
  table->slots[slot] = static_cast<uint32_t>(storage_.size());
  index_ = std::move(table);
  return {end() - 1, true};
}

template <typename T, size_t kSize, typename Allocator, typename Compare>
auto SmallUnorderedSet<T, kSize, Allocator, Compare>::build_table(
    index_ptr table,
    size_type n) const -> index_ptr {
  if (!table) {
    table = new_table();
  }
  size_type capacity = 64;
  int shift = 58;
  while (capacity < 4 * n) {
    capacity *= 2;
    shift--;
  }
  table->slots.assign(capacity, 0);
  table->shift = shift;
  for (size_type i = 0; i < storage_.size(); ++i) {
    table->slots[probe(*table, storage_[i])] = static_cast<uint32_t>(i + 1);
  }
  return table;
}

template <typename T, size_t kSize, typename Allocator, typename Compare>
auto SmallUnorderedSet<T, kSize, Allocator, Compare>::new_table() const
    -> index_ptr {
  IndexDeleter deleter = index_.get_deleter();
  index_allocator_type& allocator = deleter;
  Index* index = index_traits::allocate(allocator, 1);
  index_traits::construct(allocator, index, slot_allocator_type(allocator));
  return index_ptr(index, deleter);
}

template <typename T, size_t kSize, typename Allocator, typename Compare>
auto SmallUnorderedSet<T, kSize, Allocator, Compare>::copy_table() const
    -> index_ptr {
  auto table = new_table();
  table->slots = index_->slots;
  table->shift = index_->shift;
  return table;
}

template <typename T, size_t kSize, typename Allocator, typename Compare>
void SmallUnorderedSet<T, kSize, Allocator, Compare>::unindex(
    size_type first,
    size_type last) {
  if (storage_.size() - (last - first) <= kIndexThreshold) {
    return;
  }
  for (auto i = first; i < last; ++i) {
    erase_slot(probe(*index_, storage_[i]));
  }
  // Elements after the erased range move down by its length.
  if (last != storage_.size()) {
    auto n = static_cast<uint32_t>(last - first);
    for (auto& slot : index_->slots) {
      slot -= (slot > last) ? n : 0;
    }
  }
}

template <typename T, size_t kSize, typename Allocator, typename Compare>
void SmallUnorderedSet<T, kSize, Allocator, Compare>::erase_slot(
    size_type hole) {
  auto& slots = index_->slots;
  size_type mask = slots.size() - 1;
  for (size_type s = (hole + 1) & mask; slots[s] != 0; s = (s + 1) & mask) {
    size_type home = home_slot(*index_, storage_[slots[s] - 1]);
    // The entry at s may fill the hole if the hole is on its probe path.
    if (((s - home) & mask) >= ((s - hole) & mask)) {
      slots[hole] = slots[s];
      hole = s;
    }
  }
  slots[hole] = 0;
}

} // namespace mlx::core
