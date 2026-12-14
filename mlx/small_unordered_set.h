// Copyright © 2026 Apple Inc.

#pragma once

#include <memory>
#include <unordered_set>
#include <vector>

#include "mlx/small_vector.h"

namespace mlx::core {

// Like std::unordered_set but store elements in a SmallVector.
//
// Small sets are searched linearly, which is faster than hashing. Once a set
// holds more than kHashThreshold elements they move into a std::unordered_set.
template <
    typename T,
    size_t kSize = 8,
    size_t kHashThreshold = 32,
    typename Compare = std::less<T>,
    typename Allocator = std::allocator<T>>
class SmallUnorderedSet {
 public:
  // Passing kSize=0 would select std::vector as backend.
  using vector_type = std::conditional_t<
      kSize == 0,
      std::vector<T, Allocator>,
      SmallVector<T, kSize, Allocator>>;

  // The hashing container to use when elements exceeds kHashThreshold.
  using hashset_type =
      std::unordered_set<T, std::hash<T>, std::equal_to<T>, Allocator>;

  // Iterates the elements in either representation.
  template <bool is_const>
  class iterator_base {
   public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = std::conditional_t<is_const, const T, T>;
    using difference_type = std::ptrdiff_t;
    using pointer = std::conditional_t<is_const, const T*, T*>;

    iterator_base() = default;

    template <bool C, typename = std::enable_if_t<is_const || is_const == C>>
    iterator_base(const iterator_base<C>& it)
        : vector_it_(it.vector_it_),
          hashset_it_(it.hashset_it_),
          is_hashset_(it.is_hashset_) {}

    const value_type& operator*() const {
      return is_hashset_ ? *hashset_it_ : *vector_it_;
    }
    pointer operator->() {
      return &**this;
    }
    pointer operator->() const {
      return &**this;
    }

    iterator_base& operator++() {
      if (is_hashset_) {
        ++hashset_it_;
      } else {
        ++vector_it_;
      }
      return *this;
    }
    iterator_base operator++(int) {
      auto old = *this;
      ++*this;
      return old;
    }

    template <bool C>
    bool operator==(const iterator_base<C>& other) const {
      return is_hashset_ ? hashset_it_ == other.hashset_it_
                         : vector_it_ == other.vector_it_;
    }

   private:
    friend class SmallUnorderedSet;

    using vector_iterator = std::conditional_t<
        is_const,
        typename vector_type::const_iterator,
        typename vector_type::iterator>;
    using hashset_iterator = std::conditional_t<
        is_const,
        typename hashset_type::const_iterator,
        typename hashset_type::iterator>;

    iterator_base(vector_iterator it) : vector_it_(it), is_hashset_(false) {}
    iterator_base(hashset_iterator it) : hashset_it_(it), is_hashset_(true) {}

    vector_iterator vector_it_;
    hashset_iterator hashset_it_;
    bool is_hashset_;
  };

  using key_type = T;
  using value_type = T;
  using key_compare = Compare;
  using value_compare = Compare;
  using size_type = std::size_t;
  using difference_type = std::ptrdiff_t;
  using reference = const T&;
  using const_reference = const T&;
  using iterator = iterator_base<false>;
  using const_iterator = iterator_base<true>;

  SmallUnorderedSet() = default;

  explicit SmallUnorderedSet(
      const Compare& compare,
      const Allocator& allocator = Allocator())
      : vector_(allocator), compare_(compare), allocator_(allocator) {}

  explicit SmallUnorderedSet(const Allocator& allocator)
      : vector_(allocator), allocator_(allocator) {}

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
      : vector_(other.vector_),
        hashset_(
            other.hashset_ ? std::make_unique<hashset_type>(*other.hashset_)
                           : nullptr),
        compare_(other.compare_),
        allocator_(other.allocator_) {}

  SmallUnorderedSet(SmallUnorderedSet&&) = default;

  SmallUnorderedSet& operator=(const SmallUnorderedSet& other) {
    if (this != &other) {
      SmallUnorderedSet copy(other);
      swap(copy);
    }
    return *this;
  }
  SmallUnorderedSet& operator=(SmallUnorderedSet&&) = default;

  iterator begin() {
    if (hashset_) {
      return hashset_->begin();
    } else {
      return vector_.begin();
    }
  }
  const_iterator begin() const {
    if (hashset_) {
      return hashset_->cbegin();
    } else {
      return vector_.begin();
    }
  }
  const_iterator cbegin() const {
    return begin();
  }

  iterator end() {
    if (hashset_) {
      return hashset_->end();
    } else {
      return vector_.end();
    }
  }
  const_iterator end() const {
    if (hashset_) {
      return hashset_->cend();
    } else {
      return vector_.end();
    }
  }
  const_iterator cend() const {
    return end();
  }

  bool empty() const {
    return size() == 0;
  }
  size_type size() const {
    return hashset_ ? hashset_->size() : vector_.size();
  }
  void clear() {
    vector_.clear();
    hashset_.reset();
  }

  template <typename Value>
  std::pair<iterator, bool> insert(Value&& value) {
    return insert_value(std::forward<Value>(value));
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
    return erase(pos, std::next(pos));
  }
  iterator erase(iterator first, iterator last) {
    if (hashset_) {
      return hashset_->erase(first.hashset_it_, last.hashset_it_);
    } else {
      return vector_.erase(first.vector_it_, last.vector_it_);
    }
  }

  void swap(SmallUnorderedSet& other) {
    using std::swap;
    swap(vector_, other.vector_);
    swap(hashset_, other.hashset_);
    swap(compare_, other.compare_);
    swap(allocator_, other.allocator_);
  }

  iterator find(const T& value) {
    if (hashset_) {
      return hashset_->find(value);
    } else {
      for (auto it = vector_.begin(); it != vector_.end(); ++it) {
        if (equivalent(*it, value)) {
          return it;
        }
      }
      return end();
    }
  }
  const_iterator find(const T& value) const {
    return const_cast<SmallUnorderedSet*>(this)->find(value);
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
    if (hashset_) {
      auto [it, inserted] = hashset_->insert(std::forward<Value>(value));
      return {iterator(it), inserted};
    } else {
      auto pos = find(value);
      if (pos != end()) {
        return {pos, false};
      }
      if (MLX_UNLIKELY(vector_.size() == kHashThreshold)) {
        return switch_to_hashset(std::forward<Value>(value));
      }
      vector_.push_back(std::forward<Value>(value));
      return {vector_.end() - 1, true};
    }
  }

  template <typename Value>
  std::pair<iterator, bool> switch_to_hashset(Value&& value) {
    auto hashset = std::make_unique<hashset_type>(
        vector_.begin(),
        vector_.end(),
        0,
        std::hash<T>(),
        std::equal_to<T>(),
        allocator_);
    auto it = hashset->insert(std::forward<Value>(value)).first;
    hashset_ = std::move(hashset);
    vector_.clear();
    return {it, true};
  }

  vector_type vector_;
  std::unique_ptr<hashset_type> hashset_;
  Compare compare_;
  [[no_unique_address]] Allocator allocator_;
};

} // namespace mlx::core
