// Copyright © 2026 Apple Inc.

#pragma once

#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

namespace jaccl {

class ThreadPool {
 public:
  explicit ThreadPool(size_t threads)
      : slots_(std::make_unique<WorkerSlot[]>(threads)) {
    workers_.reserve(threads);
    for (size_t i = 0; i < threads; i++) {
      workers_.emplace_back([this, i] { worker_loop(static_cast<int>(i)); });
    }
  }

  ~ThreadPool() {
    stop_.store(true, std::memory_order_release);
    for (size_t i = 0; i < workers_.size(); i++) {
      slots_[i].gen.fetch_add(1, std::memory_order_release);
      slots_[i].gen.notify_one();
    }
    for (auto& w : workers_) {
      w.join();
    }
  }

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  template <typename Fn>
  void run_workers(int n_workers, Fn& fn) {
    if (n_workers <= 0) {
      return;
    }
    auto thunk = [](void* ctx, int wid) { (*static_cast<Fn*>(ctx))(wid); };
    task_fn_ = thunk;
    task_ctx_ = &fn;
    done_.store(0, std::memory_order_relaxed);
    for (int i = 0; i < n_workers; i++) {
      slots_[i].gen.fetch_add(1, std::memory_order_seq_cst);
      if (slots_[i].parked.load(std::memory_order_seq_cst)) {
        slots_[i].gen.notify_one();
      }
    }
  }

  void wait_workers(int n_workers) {
    while (done_.load(std::memory_order_acquire) < n_workers) {
      cpu_pause();
    }
  }

  size_t size() const {
    return workers_.size();
  }

 private:
  struct alignas(64) WorkerSlot {
    std::atomic<uint64_t> gen{0};
    std::atomic<bool> parked{false};
  };

  static inline void cpu_pause() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    asm volatile("pause" ::: "memory");
#endif
  }

  void worker_loop(int wid) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    constexpr int SPIN_ITERS = 4096;
    auto& slot = slots_[wid];
    uint64_t my_gen = 0;
    for (;;) {
      uint64_t g = slot.gen.load(std::memory_order_acquire);
      if (g == my_gen) {
        int spins = 0;
        while ((g = slot.gen.load(std::memory_order_acquire)) == my_gen &&
               spins < SPIN_ITERS) {
          cpu_pause();
          spins++;
        }
        if (g == my_gen) {
          slot.parked.store(true, std::memory_order_seq_cst);
          while ((g = slot.gen.load(std::memory_order_seq_cst)) == my_gen) {
            slot.gen.wait(my_gen, std::memory_order_acquire);
          }
          slot.parked.store(false, std::memory_order_relaxed);
        }
      }
      my_gen = g;
      if (stop_.load(std::memory_order_acquire)) {
        return;
      }
      task_fn_(task_ctx_, wid);
      done_.fetch_add(1, std::memory_order_release);
    }
  }

  std::unique_ptr<WorkerSlot[]> slots_;
  std::vector<std::thread> workers_;
  alignas(64) std::atomic<int> done_{0};
  std::atomic<bool> stop_{false};
  void (*task_fn_)(void*, int){nullptr};
  void* task_ctx_{nullptr};
};

// Run fn(lw) for each wire, the first n_wires - 1 on the pool and the last
// inline. Wait for all of them, then rethrow the first failure.
template <std::invocable<int> Fn>
void dispatch_wires(ThreadPool* pool, int n_wires, Fn&& fn) {
  if (n_wires <= 1 || !pool || pool->size() == 0) {
    for (int lw = 0; lw < n_wires; lw++) {
      fn(lw);
    }
    return;
  }

  std::atomic<bool> failed{false};
  std::exception_ptr first_error;
  auto run = [&failed, &first_error, &fn](int lw) {
    try {
      fn(lw);
    } catch (...) {
      if (!failed.exchange(true)) {
        first_error = std::current_exception();
      }
    }
  };

  int n_workers = n_wires - 1;
  pool->run_workers(n_workers, run);
  run(n_wires - 1);
  pool->wait_workers(n_workers);

  if (first_error) {
    std::rethrow_exception(first_error);
  }
}

} // namespace jaccl
