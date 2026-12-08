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
#include <concepts>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#endif

namespace jaccl {

class ThreadPool {
 public:
  ThreadPool(size_t);
  template <class F, class... Args>
  auto enqueue(F&& f, Args&&... args)
      -> std::future<typename std::invoke_result_t<F, Args...>>;
  void resize(size_t);
  ~ThreadPool();

 private:
  void stop_and_wait();
  void start_threads(size_t);

  std::vector<std::thread> workers;
  std::queue<std::function<void()>> tasks;
  std::mutex queue_mutex;
  std::condition_variable condition;
  bool stop;
};

inline ThreadPool::ThreadPool(size_t threads) : stop(false) {
  start_threads(threads);
}

template <class F, class... Args>
auto ThreadPool::enqueue(F&& f, Args&&... args)
    -> std::future<typename std::invoke_result_t<F, Args...>> {
  using return_type = typename std::invoke_result_t<F, Args...>;

  auto task = std::make_shared<std::packaged_task<return_type()>>(
      std::bind(std::forward<F>(f), std::forward<Args>(args)...));

  std::future<return_type> res = task->get_future();
  {
    std::unique_lock<std::mutex> lock(queue_mutex);

    if (stop) {
      throw std::runtime_error(
          "[ThreadPool::enqueue] Not allowed on stopped ThreadPool");
    }

    tasks.emplace([task]() { (*task)(); });
  }
  condition.notify_one();
  return res;
}

inline void ThreadPool::resize(size_t threads) {
  if (workers.size() == threads) {
    return;
  }

  if (workers.size() > threads) {
    stop_and_wait();
  }
  start_threads(threads - workers.size());
}

inline ThreadPool::~ThreadPool() {
  stop_and_wait();
}

inline void ThreadPool::stop_and_wait() {
  // Stop the current threads and wait until they finish
  {
    std::unique_lock<std::mutex> lock(queue_mutex);
    stop = true;
  }
  condition.notify_all();
  for (std::thread& worker : workers) {
    worker.join();
  }

  // Reset the member variables so that the threadpool is reusable
  stop = false;
  workers.clear();
}

inline void ThreadPool::start_threads(size_t threads) {
  for (size_t i = 0; i < threads; ++i) {
    workers.emplace_back([this] {
      for (;;) {
        std::function<void()> task;

        {
          std::unique_lock<std::mutex> lock(this->queue_mutex);
          this->condition.wait(
              lock, [this] { return this->stop || !this->tasks.empty(); });
          if (this->stop && this->tasks.empty())
            return;
          task = std::move(this->tasks.front());
          this->tasks.pop();
        }

        task();
      }
    });
  }
}

// Run fn(lw) for each wire, the first n_wires - 1 on the pool and the last
// inline. Wait for all of them, then rethrow the first failure.
template <std::invocable<int> Fn>
void dispatch_wires(ThreadPool* pool, int n_wires, Fn&& fn) {
  if (n_wires <= 1 || !pool) {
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

  std::vector<std::future<void>> futures;
  futures.reserve(n_wires - 1);
  for (int lw = 0; lw < n_wires - 1; lw++) {
    futures.emplace_back(pool->enqueue(run, lw));
  }
  run(n_wires - 1);
  for (auto& f : futures) {
    f.wait();
  }

  if (first_error) {
    std::rethrow_exception(first_error);
  }
}

/**
 * Lazily-started fork-join worker pool for wide memcpy and NEON reductions.
 *
 * Caller runs slice 0 inline; helper threads spawn on the first wide dispatch,
 * pin themselves to QOS_CLASS_USER_INTERACTIVE on macOS so XNU keeps them on
 * P-cores during sustained prefills, and sleep on condition variables with
 * zero spinning between dispatches.
 */
class WidePool {
 public:
  static constexpr size_t MAX_WORKERS = 12;
  static constexpr size_t MIN_PARALLEL_BYTES = 256 * 1024;
  static constexpr size_t MIN_BYTES_PER_WORKER = 64 * 1024;

  explicit WidePool(size_t max_threads)
      : max_threads_(std::clamp<size_t>(max_threads, 1, MAX_WORKERS)) {}

  WidePool(const WidePool&) = delete;
  WidePool& operator=(const WidePool&) = delete;

  ~WidePool() {
    stop();
  }

  static size_t default_threads(int n_wires = 1) {
    size_t hw = std::thread::hardware_concurrency();
    if (hw == 0) {
      hw = 4;
    }
    size_t wires = static_cast<size_t>(std::max(1, n_wires));
    size_t per_wire = hw / (4 * wires);
    size_t min_threads = (wires > 1) ? 2 : 4;
    return std::clamp<size_t>(per_wire, min_threads, MAX_WORKERS);
  }

  void stop() {
    if (workers_.empty()) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& w : workers_) {
      if (w.joinable()) {
        w.join();
      }
    }
    workers_.clear();
    num_helpers_ = 0;
  }

  static std::pair<size_t, size_t>
  worker_range(size_t total, size_t gran, size_t wid, size_t nw) {
    size_t groups = (total + gran - 1) / gran;
    size_t g0 = (groups * wid) / nw;
    size_t g1 = (groups * (wid + 1)) / nw;
    size_t start = std::min(g0 * gran, total);
    size_t end = (wid + 1 == nw) ? total : std::min(g1 * gran, total);
    return {start, end};
  }

  void parallel_copy(char* dst, const char* src, size_t n_bytes) {
    if (n_bytes == 0 || dst == src) {
      return;
    }
    struct Ctx {
      char* dst;
      const char* src;
      size_t len;
      static void run(const void* raw, size_t wid, size_t nw) noexcept {
        auto* c = static_cast<const Ctx*>(raw);
        auto [start, end] = worker_range(c->len, 64, wid, nw);
        if (start < end) {
          std::memcpy(c->dst + start, c->src + start, end - start);
        }
      }
    };
    Ctx ctx{dst, src, n_bytes};
    dispatch(n_bytes, &Ctx::run, &ctx);
  }

  void parallel_copy_multi(
      char* const* dsts,
      const char* const* srcs,
      size_t count,
      size_t slice_bytes) {
    if (slice_bytes == 0 || count == 0) {
      return;
    }
    struct Ctx {
      char* const* dsts;
      const char* const* srcs;
      size_t count;
      size_t slice_bytes;
      static void run(const void* raw, size_t wid, size_t nw) noexcept {
        auto* c = static_cast<const Ctx*>(raw);
        auto [start, end] = worker_range(c->slice_bytes, 64, wid, nw);
        if (start < end) {
          size_t len = end - start;
          for (size_t k = 0; k < c->count; k++) {
            std::memcpy(c->dsts[k] + start, c->srcs[k] + start, len);
          }
        }
      }
    };
    Ctx ctx{dsts, srcs, count, slice_bytes};
    dispatch(slice_bytes * count, &Ctx::run, &ctx);
  }

  template <typename T, typename ReduceOp>
  void parallel_reduce_inplace(
      const T* src,
      T* dst,
      size_t n_elems,
      ReduceOp op) {
    if (n_elems == 0) {
      return;
    }
    struct Ctx {
      const T* src;
      T* dst;
      size_t n_elems;
      ReduceOp op;
      static void run(const void* raw, size_t wid, size_t nw) noexcept {
        auto* c = static_cast<const Ctx*>(raw);
        constexpr size_t gran = (64 / sizeof(T)) > 0 ? (64 / sizeof(T)) : 1;
        auto [start, end] = worker_range(c->n_elems, gran, wid, nw);
        if (start < end) {
          c->op(c->src + start, c->dst + start, end - start);
        }
      }
    };
    Ctx ctx{src, dst, n_elems, op};
    dispatch(n_elems * sizeof(T), &Ctx::run, &ctx);
  }

  template <typename T, typename ReduceOp>
  void parallel_reduce2(
      const T* a,
      const T* b,
      T* dst,
      size_t n_elems,
      ReduceOp op) {
    if (n_elems == 0) {
      return;
    }
    struct Ctx {
      const T* a;
      const T* b;
      T* dst;
      size_t n_elems;
      ReduceOp op;
      static void run(const void* raw, size_t wid, size_t nw) noexcept {
        auto* c = static_cast<const Ctx*>(raw);
        constexpr size_t gran = (64 / sizeof(T)) > 0 ? (64 / sizeof(T)) : 1;
        auto [start, end] = worker_range(c->n_elems, gran, wid, nw);
        if (start < end) {
          c->op(c->a + start, c->b + start, c->dst + start, end - start);
        }
      }
    };
    Ctx ctx{a, b, dst, n_elems, op};
    dispatch(n_elems * sizeof(T), &Ctx::run, &ctx);
  }

  template <typename T, typename ReduceOp>
  void parallel_reduce4(
      const T* a,
      const T* b,
      const T* c,
      const T* d,
      T* dst,
      size_t n_elems,
      ReduceOp op) {
    if (n_elems == 0) {
      return;
    }
    struct Ctx {
      const T* a;
      const T* b;
      const T* c;
      const T* d;
      T* dst;
      size_t n_elems;
      ReduceOp op;
      static void run(const void* raw, size_t wid, size_t nw) noexcept {
        auto* ctx = static_cast<const Ctx*>(raw);
        constexpr size_t gran = (64 / sizeof(T)) > 0 ? (64 / sizeof(T)) : 1;
        auto [start, end] = worker_range(ctx->n_elems, gran, wid, nw);
        if (start < end) {
          ctx->op(
              ctx->a + start,
              ctx->b + start,
              ctx->c + start,
              ctx->d + start,
              ctx->dst + start,
              end - start);
        }
      }
    };
    Ctx ctx{a, b, c, d, dst, n_elems, op};
    dispatch(n_elems * sizeof(T), &Ctx::run, &ctx);
  }

 private:
  using TaskFn = void (*)(const void*, size_t, size_t) noexcept;

  void ensure_started() {
    if (started_) {
      return;
    }
    started_ = true;
    size_t want = max_threads_ - 1;
    workers_.reserve(want);
    for (size_t i = 0; i < want; i++) {
      size_t worker_id = i + 1;
      try {
        workers_.emplace_back([this, worker_id] { helper_loop(worker_id); });
      } catch (...) {
        break;
      }
    }
    num_helpers_ = workers_.size();
  }

  void helper_loop(size_t worker_id) {
#if defined(__APPLE__)
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
    uint64_t seen_gen = 0;
    for (;;) {
      TaskFn func = nullptr;
      const void* ctx = nullptr;
      size_t nw = 1;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_work_.wait(lock, [this, seen_gen] {
          return gen_ != seen_gen || stop_;
        });
        if (stop_) {
          return;
        }
        seen_gen = gen_;
        func = task_fn_;
        ctx = task_ctx_;
        nw = active_workers_;
      }
      if (worker_id < nw) {
        func(ctx, worker_id, nw);
      }
      {
        std::lock_guard<std::mutex> lock(mu_);
        if (--remaining_ == 0) {
          cv_done_.notify_one();
        }
      }
    }
  }

  void dispatch(size_t total_bytes, TaskFn func, const void* ctx) {
    if (max_threads_ <= 1 || total_bytes < MIN_PARALLEL_BYTES) {
      func(ctx, 0, 1);
      return;
    }
    ensure_started();
    size_t avail = 1 + num_helpers_;
    if (avail <= 1) {
      func(ctx, 0, 1);
      return;
    }
    size_t nw = std::min(avail, total_bytes / MIN_BYTES_PER_WORKER);

    {
      std::lock_guard<std::mutex> lock(mu_);
      task_fn_ = func;
      task_ctx_ = ctx;
      active_workers_ = nw;
      remaining_ = num_helpers_;
      gen_++;
    }
    cv_work_.notify_all();

    func(ctx, 0, nw);

    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_done_.wait(lock, [this] { return remaining_ == 0; });
    }
  }

  size_t max_threads_;
  size_t num_helpers_{0};
  bool started_{false};
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  uint64_t gen_{0};
  size_t remaining_{0};
  bool stop_{false};
  TaskFn task_fn_{nullptr};
  const void* task_ctx_{nullptr};
  size_t active_workers_{1};
};

} // namespace jaccl
