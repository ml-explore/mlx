// Copyright © 2026 Apple Inc.

#pragma once

#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <thread>
#include <vector>

namespace jaccl {

class ThreadPool {
 public:
  explicit ThreadPool(size_t threads) {
    workers_.reserve(threads);
    for (size_t i = 0; i < threads; i++) {
      workers_.emplace_back([this, i] { worker_loop(static_cast<int>(i)); });
    }
  }

  ~ThreadPool() {
    stop_.store(true, std::memory_order_release);
    gen_.fetch_add(1, std::memory_order_release);
    gen_.notify_all();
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
    active_workers_ = n_workers;
    task_fn_ = thunk;
    task_ctx_ = &fn;
    done_.store(0, std::memory_order_relaxed);
    gen_.fetch_add(1, std::memory_order_seq_cst);
    if (parked_.load(std::memory_order_seq_cst) > 0) {
      gen_.notify_all();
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
  static inline void cpu_pause() {
#if defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
    asm volatile("pause" ::: "memory");
#endif
  }

  void worker_loop(int wid) {
    constexpr int SPIN_ITERS = 4096;
    uint64_t my_gen = 0;
    for (;;) {
      uint64_t g = gen_.load(std::memory_order_acquire);
      if (g == my_gen) {
        int spins = 0;
        while ((g = gen_.load(std::memory_order_acquire)) == my_gen &&
               spins < SPIN_ITERS) {
          cpu_pause();
          spins++;
        }
        if (g == my_gen) {
          parked_.fetch_add(1, std::memory_order_seq_cst);
          while ((g = gen_.load(std::memory_order_seq_cst)) == my_gen) {
            gen_.wait(my_gen, std::memory_order_acquire);
          }
          parked_.fetch_sub(1, std::memory_order_relaxed);
        }
      }
      my_gen = g;
      if (stop_.load(std::memory_order_acquire)) {
        return;
      }
      if (wid < active_workers_) {
        task_fn_(task_ctx_, wid);
        done_.fetch_add(1, std::memory_order_release);
      }
    }
  }

  std::vector<std::thread> workers_;
  alignas(64) std::atomic<uint64_t> gen_{0};
  alignas(64) std::atomic<int> done_{0};
  alignas(64) std::atomic<int> parked_{0};
  std::atomic<bool> stop_{false};
  int active_workers_{0};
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
