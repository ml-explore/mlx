// This code was modified from https://github.com/progschj/ThreadPool
// The original License is copied below:
//
// Copyright (c) 2012 Jakob Progsch, Václav Zeman
// This software is provided 'as-is', without any express or implied
// warranty. In no event will the authors be held liable for any damages
// arising from the use of this software.
//
// Permission is granted to anyone to use this software for any purpose,
// including commercial applications, and to alter it and redistribute it
// freely, subject to the following restrictions:
//
//    1. The origin of this software must not be misrepresented; you must not
//    claim that you wrote the original software. If you use this software
//    in a product, an acknowledgment in the product documentation would be
//    appreciated but is not required.
//
//    2. Altered source versions must be plainly marked as such, and must not be
//    misrepresented as being the original software.
//
//    3. This notice may not be removed or altered from any source
//    distribution.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace jaccl {

namespace detail {

inline void cpu_pause() {
#if defined(__aarch64__) || defined(__arm64__)
  asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
  asm volatile("pause" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

} // namespace detail

/**
 * Low-latency fixed-size worker pool for multi-wire collective dispatch.
 *
 * Uses per-worker cache-line-aligned slots with an atomic epoch handshake:
 * - Zero heap allocations and zero mutex acquisitions on the hot path.
 * - Workers spin briefly (SPIN_TIMEOUT) between consecutive dispatches for
 *   sub-microsecond wakeup across back-to-back model layers, then park on a
 *   condition variable so idle CPU utilization drops to 0%.
 */
class ThreadPool {
 public:
  ThreadPool(size_t threads);
  ~ThreadPool();

  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  size_t size() const {
    return workers_.size();
  }

  template <typename TaskFn, typename InlineFn>
  void run_parallel(int n_tasks, TaskFn&& task_fn, InlineFn&& inline_fn) {
    if (n_tasks <= 0 || workers_.empty()) {
      for (int i = 0; i < n_tasks; i++) {
        task_fn(i);
      }
      inline_fn();
      return;
    }

    int active = std::min<int>(n_tasks, static_cast<int>(workers_.size()));
    using FnT = std::remove_reference_t<TaskFn>;
    auto thunk = [](void* ctx, int start, int step, int total) {
      auto* fn = static_cast<FnT*>(ctx);
      for (int i = start; i < total; i += step) {
        (*fn)(i);
      }
    };

    for (int i = 0; i < active; i++) {
      Worker& w = *workers_[i];
      w.thunk = thunk;
      w.ctx = static_cast<void*>(&task_fn);
      w.step = active;
      w.count = n_tasks;
      w.done.store(false, std::memory_order_relaxed);
      uint64_t next_epoch = w.epoch.load(std::memory_order_relaxed) + 1;
      w.epoch.store(next_epoch, std::memory_order_seq_cst);
      if (w.parked.load(std::memory_order_seq_cst)) {
        std::lock_guard<std::mutex> lock(w.park_mutex);
        w.park_cv.notify_one();
      }
    }

    // Ensure all active workers finish before stack-allocated task_fn unwinds,
    // even if inline_fn throws.
    struct JoinGuard {
      std::vector<std::unique_ptr<Worker>>& workers;
      int active;
      ~JoinGuard() {
        for (int i = 0; i < active; i++) {
          Worker& w = *workers[i];
          while (!w.done.load(std::memory_order_acquire)) {
            detail::cpu_pause();
          }
        }
      }
    } guard{workers_, active};

    inline_fn();
  }

 private:
  static constexpr std::chrono::microseconds SPIN_TIMEOUT{500};

  struct alignas(64) Worker {
    std::atomic<uint64_t> epoch{0};
    std::atomic<bool> done{true};
    std::atomic<bool> parked{false};
    std::mutex park_mutex;
    std::condition_variable park_cv;
    void (*thunk)(void*, int, int, int){nullptr};
    void* ctx{nullptr};
    int step{1};
    int count{0};
    std::thread thread;
  };

  void worker_loop(Worker* w, int tid) {
    uint64_t seen_epoch = 0;
    for (;;) {
      uint64_t cur = w->epoch.load(std::memory_order_acquire);
      if (cur == seen_epoch) {
        auto spin_start = std::chrono::steady_clock::now();
        uint32_t iters = 0;
        while ((cur = w->epoch.load(std::memory_order_acquire)) == seen_epoch) {
          if (stop_.load(std::memory_order_acquire)) {
            return;
          }
          detail::cpu_pause();
          if ((++iters & 0xFF) == 0) {
            if (std::chrono::steady_clock::now() - spin_start >= SPIN_TIMEOUT) {
              break;
            }
          }
        }
        if (cur == seen_epoch) {
          // Dekker handshake with run_parallel(): publish parked=true (seq_cst)
          // before re-checking epoch (seq_cst) so no wake-up can be lost.
          w->parked.store(true, std::memory_order_seq_cst);
          cur = w->epoch.load(std::memory_order_seq_cst);
          if (cur == seen_epoch && !stop_.load(std::memory_order_seq_cst)) {
            std::unique_lock<std::mutex> lock(w->park_mutex);
            w->park_cv.wait(lock, [&] {
              cur = w->epoch.load(std::memory_order_acquire);
              return cur != seen_epoch || stop_.load(std::memory_order_acquire);
            });
          }
          w->parked.store(false, std::memory_order_relaxed);
          if (cur == seen_epoch) {
            return;
          }
        }
      }

      seen_epoch = cur;
      w->thunk(w->ctx, tid, w->step, w->count);
      w->done.store(true, std::memory_order_release);
    }
  }

  std::atomic<bool> stop_{false};
  std::vector<std::unique_ptr<Worker>> workers_;
};

inline ThreadPool::ThreadPool(size_t threads) {
  workers_.reserve(threads);
  for (size_t i = 0; i < threads; ++i) {
    auto w = std::make_unique<Worker>();
    Worker* raw = w.get();
    raw->thread = std::thread(
        [this, raw, tid = static_cast<int>(i)] { worker_loop(raw, tid); });
    workers_.push_back(std::move(w));
  }
}

inline ThreadPool::~ThreadPool() {
  stop_.store(true, std::memory_order_seq_cst);
  for (auto& w : workers_) {
    {
      std::lock_guard<std::mutex> lock(w->park_mutex);
      w->park_cv.notify_one();
    }
    if (w->thread.joinable()) {
      w->thread.join();
    }
  }
}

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
      if (!failed.exchange(true, std::memory_order_acq_rel)) {
        first_error = std::current_exception();
      }
    }
  };

  pool->run_parallel(n_wires - 1, run, [&run, n_wires]() { run(n_wires - 1); });

  if (first_error) {
    std::rethrow_exception(first_error);
  }
}

} // namespace jaccl
