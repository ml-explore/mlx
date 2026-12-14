// Copyright © 2023-2026 Apple Inc.

#include <future>
#include <thread>

#include "mlx/allocator.h"
#include "mlx/backend/cpu/eval.h"
#include "mlx/backend/gpu/eval.h"
#include "mlx/compile_impl.h"
#include "mlx/scheduler.h"
#include "mlx/utils.h"

namespace mlx::core {

static constexpr int MAX_ACTIVE_TASKS = 10;

void synchronize(Stream s) {
  if (s.device == mlx::core::Device::cpu) {
    auto p = std::make_shared<std::promise<void>>();
    std::future<void> f = p->get_future();
    scheduler::enqueue(s, [p = std::move(p)]() { p->set_value(); });
    f.wait();
    scheduler::check_error(s);
  } else {
    gpu::synchronize(s);
  }
}

void synchronize(ThreadLocalStream s) {
  synchronize(stream_from_thread_local_stream(s));
}

void synchronize() {
  synchronize(default_stream(default_device()));
}

void clear_streams() {
  detail::compile_clear_cache(detail::compile_cache());
  cpu::clear_streams();
  gpu::clear_streams();
}

namespace scheduler {

struct StreamThread {
  std::mutex mtx;
  std::queue<std::function<void()>> q;
  std::condition_variable cond;
  bool stop;
  // Shared failure record for the current submission generation. Queued tasks,
  // waits, and signals capture this generation at enqueue time; check_error()
  // rotates to a fresh Error without mutating the old one so already-queued
  // signals preserve the original failure while subsequent submissions start
  // clean.
  std::shared_ptr<Error> current_error{std::make_shared<Error>()};
  // Start last: unwinding a joinable thread on allocation failure terminates.
  std::thread thread;

  StreamThread() : stop(false), thread(&StreamThread::thread_fn, this) {}

  ~StreamThread() {
    {
      std::lock_guard<std::mutex> lk(mtx);
      stop = true;
    }
    cond.notify_one();
    thread.join();
  }

  void thread_fn() {
    while (true) {
      std::function<void()> task;
      {
        std::unique_lock<std::mutex> lk(mtx);
        cond.wait(lk, [this] { return !this->q.empty() || this->stop; });
        if (q.empty() && stop) {
          return;
        }
        task = std::move(q.front());
        q.pop();
      }

      task();
    }
  }

  void check_error() {
    Error::Message msg;
    {
      std::lock_guard<std::mutex> lk(mtx);
      if ((msg = current_error->message())) {
        current_error = std::make_shared<Error>();
      }
    }
    if (msg) {
      throw std::runtime_error(*msg);
    }
  }

  void enqueue(std::function<void(std::shared_ptr<Error>)> f) {
    Error::Message err_msg;
    {
      std::lock_guard<std::mutex> lk(mtx);
      if (is_main_thread()) {
        if ((err_msg = current_error->message())) {
          current_error = std::make_shared<Error>();
        }
      }
      if (!err_msg) {
        if (stop) {
          throw std::runtime_error(
              "Cannot enqueue work after stream is stopped.");
        }
        auto gen = current_error;
        q.emplace([f = std::move(f), gen = std::move(gen)]() mutable {
          f(std::move(gen));
        });
      }
    }
    if (err_msg) {
      throw std::runtime_error(*err_msg);
    }
    cond.notify_one();
  }
};

void Scheduler::wait_for_capacity(const std::set<Stream>& open_streams) {
  int n = n_active_tasks_.load();
  if (n <= MAX_ACTIVE_TASKS && !(n > 0 && allocator::over_memory_limit())) {
    return;
  }
  // Commit any open streams
  for (auto& s : open_streams) {
    if (s.device == Device::gpu) {
      gpu::finalize(s);
    }
  }
  // Wait for one task to finish, repeat while memory is above the limit
  do {
    int n_old = n = n_active_tasks_.load();
    while (n_old > 1 && n >= n_old) {
      n_active_tasks_.wait(n);
      n = n_active_tasks_.load();
    }
  } while (n > 0 && allocator::over_memory_limit());
}

Scheduler::Scheduler() {
  is_main_thread();
  gpu::init();
}

Scheduler::~Scheduler() = default;

void Scheduler::enqueue(Stream s, std::function<void()> task) {
  auto& st = get_thread(s);
  st.enqueue([task = std::move(task)](std::shared_ptr<Error> err) mutable {
    try {
      task();
    } catch (const std::exception& error) {
      // Set error on this generation only when no error happened before, to
      // preserve the earliest error.
      if (!err->valid()) {
        err->set_message(std::make_shared<std::string>(error.what()));
      }
    }
  });
}

void Scheduler::wait_event(
    Stream s,
    Event event,
    std::function<void(Event&)> task) {
  assert(s.device == Device::cpu);
  auto& st = get_thread(s);
  st.enqueue([event = std::move(event),
              task = std::move(task)](std::shared_ptr<Error> err) mutable {
    task(event);
    // Poison current generation if the waited event has an error, preserving
    // the earliest error in this generation.
    if (!err->valid()) {
      err->store_if_valid(event.load_error());
    }
  });
}

void Scheduler::signal_event(
    Stream s,
    Event event,
    std::function<void(Event&)> task) {
  assert(s.device == Device::cpu);
  auto& st = get_thread(s);
  st.enqueue([event = std::move(event),
              task = std::move(task)](std::shared_ptr<Error> err) mutable {
    // Snapshot the generation error if one occurred so clearing the stream's
    // error cannot race with downstream event readers.
    if (err->valid()) {
      event.latch_error(*err);
    }
    task(event);
  });
}

void Scheduler::check_error(Stream s) {
  get_thread(s).check_error();
}

StreamThread& Scheduler::get_thread(Stream s) {
  {
    std::shared_lock lock(threads_mtx_);
    auto it = threads_.find(s.index);
    if (it != threads_.end()) {
      return *it->second.get();
    }
  }
  std::unique_lock lock(threads_mtx_);
  auto it = threads_.find(s.index);
  if (it == threads_.end()) {
    it = threads_.emplace(s.index, std::make_unique<StreamThread>()).first;
  }
  return *it->second.get();
}

// Leak the scheduler singleton on all platforms. During static destruction,
// worker threads may still be executing JIT-compiled code that has been
// unmapped, causing SIGSEGV (macOS/Linux) or join() deadlocks (Windows/MSVC
// CRT).
// The OS reclaims all resources at process exit anyway.
Scheduler& scheduler() {
  static Scheduler* scheduler = new Scheduler;
  return *scheduler;
}

} // namespace scheduler
} // namespace mlx::core
