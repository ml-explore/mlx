// Copyright © 2026 Apple Inc.

#pragma once

#include <iterator>
#include <memory>
#include <type_traits>
#include <unordered_set>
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
// Small sets are searched linearly, which is faster than hashing. Once a set
// holds more than kHashThreshold elements they move into a std::unordered_set,
// so large sets (e.g. the visited sets of graph walks) don't become quadratic.
// Iteration follows insertion order before the switch and std::unordered_set's
// order after it; clear() goes back to the linear storage.
//
// Only integral, enum, pointer and std::shared_ptr keys compared with std::less
// switch, since std::hash agrees with std::less for them.
template <
    typename T,
    size_t kSize = 8,
    typename Allocator = std::allocator<T>,
    typename Compare = std::less<T>,
    size_t kHashThreshold = 32>
class SmallUnorderedSet {
  static constexpr bool kCanSwitch = std::is_same_v<Compare, std::less<T>> &&
      (std::is_integral_v<T> || std::is_enum_v<T> || std::is_pointer_v<T> ||
       detail::is_shared_ptr<T>::value);

  // A std::vector stands in when the set never switches.
  using hash_set_type = std::conditional_t<
      kCanSwitch,
      std::unordered_set<T, std::hash<T>, std::equal_to<T>, Allocator>,
      std::vector<T, Allocator>>;

 public:
  // Passing kSize=0 would select std::vector as backend.
  using storage_type = std::conditional_t<
      kSize == 0,
      std::vector<T, Allocator>,
      SmallVector<T, kSize, Allocator>>;

  // Iterates the elements in either representation.
  class const_iterator {
   public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = T;
    using difference_type = std::ptrdiff_t;
    using pointer = const T*;
    using reference = const T&;

    const_iterator() = default;
    reference operator*() const {
      return switched_ ? *it_ : *ptr_;
    }
    pointer operator->() const {
      return &**this;
    }
    const_iterator& operator++() {
      if (switched_) {
        ++it_;
      } else {
        ++ptr_;
      }
      return *this;
    }
    const_iterator operator++(int) {
      auto old = *this;
      ++*this;
      return old;
    }
    bool operator==(const const_iterator& other) const {
      return switched_ ? it_ == other.it_ : ptr_ == other.ptr_;
    }

   private:
    friend class SmallUnorderedSet;
    explicit const_iterator(const T* ptr) : ptr_(ptr) {}
    explicit const_iterator(typename hash_set_type::const_iterator it)
        : it_(it), switched_(true) {}

    const T* ptr_{nullptr};
    typename hash_set_type::const_iterator it_{};
    bool switched_{false};
  };

  using key_type = T;
  using value_type = T;
  using key_compare = Compare;
  using value_compare = Compare;
  using size_type = std::size_t;
  using difference_type = std::ptrdiff_t;
  using reference = const T&;
  using const_reference = const T&;
  using iterator = const_iterator;

  SmallUnorderedSet() = default;

  explicit SmallUnorderedSet(
      const Compare& compare,
      const Allocator& allocator = Allocator())
      : storage_(allocator), compare_(compare), allocator_(allocator) {}

  explicit SmallUnorderedSet(const Allocator& allocator)
      : storage_(allocator), allocator_(allocator) {}

  template <
      typename InputIt,
      typename = std::enable_if_t<is_iterator_v<InputIt>>>
  SmallUnorderedSet(
      InputIt first,
      InputIt last,
      const Compare& compare = Compare(),
      const Allocator& allocator = Allocator())
      : SmallUnorderedSet(compare, allocator) {
    insert(first, last);
  }

  SmallUnorderedSet(
      std::initializer_list<T> init,
      const Compare& compare = Compare(),
      const Allocator& allocator = Allocator())
      : SmallUnorderedSet(init.begin(), init.end(), compare, allocator) {}

  SmallUnorderedSet(const SmallUnorderedSet& other)
      : storage_(other.storage_),
        compare_(other.compare_),
        allocator_(other.allocator_),
        set_(
            other.set_ ? std::make_unique<hash_set_type>(*other.set_)
                       : nullptr) {}
  SmallUnorderedSet(SmallUnorderedSet&&) = default;

  SmallUnorderedSet& operator=(const SmallUnorderedSet& other) {
    if (this != &other) {
      SmallUnorderedSet copy(other);
      swap(copy);
    }
    return *this;
  }
  SmallUnorderedSet& operator=(SmallUnorderedSet&&) = default;

  const_iterator begin() const {
    return set_ ? const_iterator(set_->cbegin())
                : const_iterator(storage_.data());
  }
  const_iterator cbegin() const {
    return begin();
  }
  const_iterator end() const {
    return set_ ? const_iterator(set_->cend())
                : const_iterator(storage_.data() + storage_.size());
  }
  const_iterator cend() const {
    return end();
  }

  bool empty() const {
    return size() == 0;
  }
  size_type size() const {
    return set_ ? set_->size() : storage_.size();
  }
  void clear() {
    storage_.clear();
    set_.reset();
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
  iterator erase(const_iterator pos) {
    return erase(pos, std::next(pos));
  }
  iterator erase(const_iterator first, const_iterator last) {
    if (set_) {
      return iterator(set_->erase(first.it_, last.it_));
    }
    auto it = storage_.erase(
        storage_.begin() + (first.ptr_ - storage_.data()),
        storage_.begin() + (last.ptr_ - storage_.data()));
    return iterator(storage_.data() + (it - storage_.begin()));
  }

  void swap(SmallUnorderedSet& other) {
    using std::swap;
    swap(storage_, other.storage_);
    swap(compare_, other.compare_);
    swap(allocator_, other.allocator_);
    swap(set_, other.set_);
  }

  const_iterator find(const T& value) const {
    if constexpr (kCanSwitch) {
      if (set_) {
        return const_iterator(set_->find(value));
      }
    }
    for (auto& x : storage_) {
      if (equivalent(x, value)) {
        return const_iterator(&x);
      }
    }
    return end();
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
    if constexpr (kCanSwitch) {
      if (set_) {
        auto [it, inserted] = set_->insert(std::forward<Value>(value));
        return {iterator(it), inserted};
      }
    }
    auto pos = find(value);
    if (pos != end()) {
      return {pos, false};
    }
    if constexpr (kCanSwitch) {
      if (storage_.size() == kHashThreshold) {
        return switch_to_set(std::forward<Value>(value));
      }
    }
    storage_.push_back(std::forward<Value>(value));
    return {iterator(&storage_.back()), true};
  }

  // Build the std::unordered_set completely before committing, so an
  // exception leaves the set unchanged.
  template <typename Value>
  std::pair<iterator, bool> switch_to_set(Value&& value) {
    auto set = std::make_unique<hash_set_type>(
        storage_.begin(),
        storage_.end(),
        0,
        std::hash<T>(),
        std::equal_to<T>(),
        allocator_);
    auto it = set->insert(std::forward<Value>(value)).first;
    set_ = std::move(set);
    storage_.clear();
    return {iterator(it), true};
  }

  storage_type storage_;
  Compare compare_;
  [[no_unique_address]] Allocator allocator_;
  // Null until the set grows past kHashThreshold.
  std::unique_ptr<hash_set_type> set_;
};

} // namespace mlx::core
