// Copyright © 2026 Apple Inc.

#pragma once

#include "mlx/small_vector.h"

namespace mlx::core {

// Like std::unordered_set but store elements in a SmallVector.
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
  using iterator = typename storage_type::iterator;
  using const_iterator = typename storage_type::const_iterator;

  SmallUnorderedSet() = default;

  explicit SmallUnorderedSet(
      const Compare& compare,
      const Allocator& allocator = Allocator())
      : storage_(allocator), compare_(compare) {}

  explicit SmallUnorderedSet(const Allocator& allocator)
      : storage_(allocator) {}

  template <
      typename InputIt,
      typename = std::enable_if_t<is_iterator_v<InputIt>>>
  SmallUnorderedSet(
      InputIt first,
      InputIt last,
      const Compare& compare = Compare(),
      const Allocator& allocator = Allocator())
      : storage_(first, last, allocator), compare_(compare) {}

  SmallUnorderedSet(
      std::initializer_list<T> init,
      const Compare& compare = Compare(),
      const Allocator& allocator = Allocator())
      : storage_(init.begin(), init.end(), allocator), compare_(compare) {}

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
    return storage_.erase(first, last);
  }

  void swap(SmallUnorderedSet& other) {
    using std::swap;
    swap(storage_, other.storage_);
    swap(compare_, other.compare_);
  }

  iterator find(const T& value) {
    for (auto it = begin(); it != end(); ++it) {
      if (equivalent(*it, value)) {
        return it;
      }
    }
    return end();
  }
  const_iterator find(const T& value) const {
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
  bool equivalent(const T& lhs, const T& rhs) const {
    return !compare_(lhs, rhs) && !compare_(rhs, lhs);
  }

  template <typename Value>
  std::pair<iterator, bool> insert_value(Value&& value) {
    auto pos = find(value);
    if (pos != end()) {
      return {pos, false};
    }
    storage_.push_back(std::forward<Value>(value));
    return {end() - 1, true};
  }

  storage_type storage_;
  Compare compare_;
};

} // namespace mlx::core
