// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <Metal/Metal.hpp>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include "mlx/array.h"
#include "mlx/backend/common/custom_kernel.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/backend/metal/resident.h"
#include "mlx/device.h"
#include "mlx/small_unordered_set.h"

namespace mlx::core::metal {

using MTLFCList =
    std::vector<std::tuple<const void*, MTL::DataType, NS::UInteger>>;

class Device;

class MLX_API CommandEncoder {
 public:
  CommandEncoder(Device& d, int index, ResidencySets& residency_sets);
  ~CommandEncoder();

  CommandEncoder(const CommandEncoder&) = delete;
  CommandEncoder& operator=(const CommandEncoder&) = delete;

  struct ConcurrentContext {
    ConcurrentContext(CommandEncoder& enc) : enc(enc) {
      enc.concurrent_ = true;
    }
    ~ConcurrentContext() {
      enc.concurrent_ = false;
      enc.prev_outputs_.insert(
          enc.concurrent_outputs_.begin(), enc.concurrent_outputs_.end());
      enc.concurrent_outputs_.clear();
    }

   private:
    CommandEncoder& enc;
  };

  void set_buffer(const MTL::Buffer* buf, int idx, int64_t offset = 0);
  void set_input_array(const array& a, int idx, int64_t offset = 0);
  void set_output_array(array& a, int idx, int64_t offset = 0);
  void register_output_array(const array& a);

  void add_temporary(array arr);
  void add_temporaries(std::vector<array> arrays);

  // Reserve capacity for retaining `arr`'s inputs/siblings (and optional
  // cross-stream output buffer) before eval_gpu queues work, so retention
  // after eval_gpu cannot fail with bad_alloc.
  void reserve_retained(const array& arr, bool needs_fence = false);
  // Retain `arr`'s input and sibling storage until the current command buffer
  // completes, skipping storage donated to `arr` itself.
  void retain_inputs(const array& arr);
  // Retain a raw MTL::Buffer until the current command buffer completes.
  void retain_buffer(MTL::Buffer* buf);

  void dispatch_threadgroups(MTL::Size grid_dims, MTL::Size group_dims);
  void dispatch_threads(MTL::Size grid_dims, MTL::Size group_dims);
  void maybeInsertBarrier();

  void set_compute_pipeline_state(MTL::ComputePipelineState* kernel) {
    get_command_encoder()->setComputePipelineState(kernel);
  }

  template <typename Vec, typename = std::enable_if_t<is_vector_v<Vec>>>
  void set_vector_bytes(const Vec& vec, size_t nelems, int idx) {
    using T = typename Vec::value_type;
    if (nelems > 0) {
      get_command_encoder()->setBytes(vec.data(), nelems * sizeof(T), idx);
    } else {
      T val{};
      get_command_encoder()->setBytes(&val, sizeof(T), idx);
    }
  }
  template <typename Vec, typename = std::enable_if_t<is_vector_v<Vec>>>
  void set_vector_bytes(const Vec& vec, int idx) {
    return set_vector_bytes(vec, vec.size(), idx);
  }

  template <typename T>
  void set_bytes(const T* v, int n, int idx) {
    return get_command_encoder()->setBytes(v, n * sizeof(T), idx);
  }

  template <typename T>
  void set_bytes(const T& v, int idx) {
    return get_command_encoder()->setBytes(&v, sizeof(T), idx);
  }

  void set_threadgroup_memory_length(size_t length, int idx) {
    get_command_encoder()->setThreadgroupMemoryLength(length, idx);
  }

  ConcurrentContext start_concurrent() {
    return ConcurrentContext(*this);
  }

  void barrier();
  void end_encoding(bool wait_in_flight = false);
  void wait_event(Event event, uint64_t value);
  void signal_event(Event event, uint64_t value);
  bool needs_commit() const;
  void commit(std::function<void()> completion = nullptr);
  void synchronize();
#ifndef NDEBUG
  void verify_graph(
      const char* primitive_name,
      const std::vector<array>& inputs,
      const std::vector<array>& outputs);
#endif

  MTL::CommandBuffer* get_command_buffer() const {
    return buffer_.get();
  }

 private:
  MTL::ComputeCommandEncoder* get_command_encoder();

  Device& device_;
  bool exiting_{false};

  // Buffer that stores encoded commands.
  NS::SharedPtr<MTL::CommandQueue> queue_;
  NS::SharedPtr<MTL::CommandBuffer> buffer_;
  int buffer_ops_{0};
  size_t buffer_sizes_{0};

  // The residency set and how many of its sets this queue has attached.
  ResidencySets& residency_sets_;
  uint64_t sets_attached_{0};

  // The events hooked to current command buffer.
  std::vector<Event> wait_events_;
  std::vector<std::tuple<Event, uint64_t>> signal_events_;

  // Error from previous commited command buffer.
  Error error_;

  // Encoder for issuing GPU commands.
  // The members are used within a single ComputeCommandEncoder and will be
  // reset after calling end_encoding().
  NS::SharedPtr<MTL::ComputeCommandEncoder> encoder_;
  NS::SharedPtr<MTL::Fence> fence_;
  bool needs_barrier_{false};
  bool concurrent_{false};
  bool wait_in_flight_{false};
  std::vector<array> temporaries_;
  SmallUnorderedSet<MTL::Resource*> prev_inputs_;
  SmallUnorderedSet<MTL::Resource*> prev_outputs_;
  SmallUnorderedSet<MTL::Resource*> next_inputs_;
  SmallUnorderedSet<MTL::Resource*> next_outputs_;
  SmallUnorderedSet<MTL::Resource*> concurrent_outputs_;
  SmallUnorderedSet<const void*> all_inputs_;
  SmallUnorderedSet<const void*> all_outputs_;
#ifndef NDEBUG
  std::vector<void*> registered_data_ptrs_;
#endif

  // Compact open-addressed pointer set reused across commits to deduplicate
  // pending_retained_ without per-node heap allocations. nullptr is the empty
  // sentinel (null array::Data pointers are never inserted).
  class RetainedPtrSet {
   public:
    bool contains(const void* ptr) const noexcept {
      if (count_ == 0) {
        return false;
      }
      const size_t mask = table_.size() - 1;
      size_t idx = hash(ptr) & mask;
      while (true) {
        const void* cur = table_[idx];
        if (cur == ptr) {
          return true;
        }
        if (cur == nullptr) {
          return false;
        }
        idx = (idx + 1) & mask;
      }
    }

    bool has_room(size_t extra) const noexcept {
      if (table_.empty()) {
        return false;
      }
      const size_t limit = table_.size() - (table_.size() >> 2);
      return extra <= limit && count_ <= limit - extra;
    }

    void reserve(size_t extra) {
      if (extra == 0 || has_room(extra)) {
        return;
      }
      const size_t needed = count_ + extra;
      size_t cap = std::max<size_t>(64, table_.size());
      while (needed > cap - (cap >> 2)) {
        cap *= 2;
      }
      std::vector<const void*> next(cap, nullptr);
      const size_t mask = cap - 1;
      for (const void* cur : table_) {
        if (cur != nullptr) {
          size_t idx = hash(cur) & mask;
          while (next[idx] != nullptr) {
            idx = (idx + 1) & mask;
          }
          next[idx] = cur;
        }
      }
      table_.swap(next);
    }

    // Requires has_room(1) (ensured by reserve() beforehand).
    bool insert_reserved(const void* ptr) noexcept {
      const size_t mask = table_.size() - 1;
      size_t idx = hash(ptr) & mask;
      while (true) {
        const void* cur = table_[idx];
        if (cur == ptr) {
          return false;
        }
        if (cur == nullptr) {
          table_[idx] = ptr;
          ++count_;
          return true;
        }
        idx = (idx + 1) & mask;
      }
    }

    void clear() noexcept {
      if (table_.size() > kMaxRetainedCapacity) {
        std::vector<const void*>{}.swap(table_);
      } else if (count_ > 0) {
        std::fill(table_.begin(), table_.end(), nullptr);
      }
      count_ = 0;
    }

   private:
    static constexpr size_t kMaxRetainedCapacity = 4096;

    static size_t hash(const void* ptr) noexcept {
      uintptr_t k = reinterpret_cast<uintptr_t>(ptr);
      k ^= k >> 33;
      k *= 0xff51afd7ed558ccdULL;
      k ^= k >> 33;
      return static_cast<size_t>(k);
    }

    std::vector<const void*> table_;
    size_t count_{0};
  };

  // Array storage and raw buffers retained until the next commit().
  RetainedPtrSet pending_retained_seen_;
  std::vector<std::shared_ptr<array::Data>> pending_retained_;
  std::vector<NS::SharedPtr<MTL::Buffer>> pending_retained_buffers_;

  // A map of prior command encoder outputs to their corresponding fence.
  std::unordered_map<const void*, NS::SharedPtr<MTL::Fence>> prev_ce_outputs_;
  std::mutex outputs_mtx_;
};

class MLX_API Device {
 public:
  Device();
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device();

  MTL::Device* mtl_device() {
    return device_.get();
  };

  const std::string& get_architecture() const {
    return arch_;
  }
  int get_architecture_gen() const {
    return arch_gen_;
  }
  std::tuple<int, int> get_default_max_ops_mb_per_buffer() const {
    return std::make_tuple(max_ops_per_buffer_, max_mb_per_buffer_);
  }

  MTL::Library* get_library(
      const std::string& name,
      const std::string& path = "");

  MTL::Library* get_library(
      const std::string& name,
      const fast::CompileOptions& compile_options,
      const std::function<std::string(void)>& builder);

  MTL::Library* get_library(
      const std::string& name,
      const std::function<std::string(void)>& builder) {
    return get_library(name, {}, builder);
  }

  void clear_library(const std::string& name);

  MTL::ComputePipelineState* get_kernel(
      const std::string& base_name,
      MTL::Library* mtl_lib,
      const std::string& hash_name = "",
      const MTLFCList& func_consts = {},
      const std::vector<MTL::Function*>& linked_functions = {});

  MTL::ComputePipelineState* get_kernel(
      const std::string& base_name,
      const std::string& hash_name = "",
      const MTLFCList& func_consts = {},
      const std::vector<MTL::Function*>& linked_functions = {});

  ResidencySets& residency_sets() {
    return residency_sets_;
  }

 private:
  NS::SharedPtr<MTL::Library> build_library_(
      const std::string& source_string,
      const fast::CompileOptions& compile_options = {});

  NS::SharedPtr<MTL::Function> get_function_(
      const std::string& name,
      MTL::Library* mtl_lib);
  NS::SharedPtr<MTL::Function> get_function_(
      const std::string& name,
      const std::string& specialized_name,
      const MTLFCList& func_consts,
      MTL::Library* mtl_lib);

  NS::SharedPtr<MTL::LinkedFunctions> get_linked_functions_(
      const std::vector<MTL::Function*>& funcs);

  NS::SharedPtr<MTL::ComputePipelineState> get_kernel_(
      const std::string& name,
      const MTL::Function* mtl_function);
  NS::SharedPtr<MTL::ComputePipelineState> get_kernel_(
      const std::string& name,
      const MTL::Function* mtl_function,
      const MTL::LinkedFunctions* linked_functions);

  MTL::ComputePipelineState* get_kernel_(
      const std::string& base_name,
      MTL::Library* mtl_lib,
      const std::string& hash_name,
      const MTLFCList& func_consts = {},
      const std::vector<MTL::Function*>& linked_functions = {});

  NS::SharedPtr<MTL::Device> device_;
  ResidencySets residency_sets_;

  std::shared_mutex kernel_mtx_;
  std::shared_mutex library_mtx_;
  std::unordered_map<std::string, NS::SharedPtr<MTL::Library>> library_map_;
  NS::SharedPtr<MTL::Library> default_library_;
  std::unordered_map<
      MTL::Library*,
      std::unordered_map<std::string, NS::SharedPtr<MTL::ComputePipelineState>>>
      library_kernels_;
  std::string arch_;
  int arch_gen_;
  int max_ops_per_buffer_;
  int max_mb_per_buffer_;
};

MLX_API Device& device(mlx::core::Device);
MLX_API CommandEncoder& get_command_encoder(Stream s);

std::unordered_map<int, CommandEncoder>& get_command_encoders();
std::unordered_map<int, CommandEncoder>& get_global_command_encoders();
NS::SharedPtr<NS::AutoreleasePool> new_scoped_memory_pool();

// Number of GPU cores, or 0 when it is not known.
int gpu_core_count();

} // namespace mlx::core::metal
