// Copyright © 2023 Apple Inc.

#include "doctest/doctest.h"

#include <atomic>
#include <chrono>
#include <future>
#include <thread>

#include "mlx/config.h"
#include "mlx/event.h"
#include "mlx/fence.h"
#include "mlx/mlx.h"
#include "mlx/scheduler.h"

using namespace mlx::core;

TEST_CASE("test stream management") {
  auto s1 = default_stream(default_device());
  CHECK_EQ(s1.device, default_device());

  auto s2 = new_stream(default_device());
  CHECK_EQ(s2.device, default_device());
  CHECK_NE(s1, s2);

  // Check that default streams have the correct devices
  if (gpu::is_available()) {
    auto s_gpu = default_stream(Device::gpu);
    CHECK_EQ(s_gpu.device, Device::gpu);
  } else {
    CHECK_THROWS_AS(default_stream(Device::gpu), std::invalid_argument);
  }
  auto s_cpu = default_stream(Device::cpu);
  CHECK_EQ(s_cpu.device, Device::cpu);

  s_cpu = new_stream(Device::cpu);
  CHECK_EQ(s_cpu.device, Device::cpu);

  if (gpu::is_available()) {
    auto s_gpu = new_stream(Device::gpu);
    CHECK_EQ(s_gpu.device, Device::gpu);
  } else {
    CHECK_THROWS_AS(new_stream(Device::gpu), std::invalid_argument);
  }
}

TEST_CASE("test default stream in threads") {
  std::set<Stream> thread_streams;
  std::mutex mtx;
  std::vector<std::thread> threads;

  auto all_streams = get_streams();
  size_t num_streams = all_streams.size();

  size_t num_threads = 4;
  for (size_t i = 0; i < num_threads; ++i) {
    threads.emplace_back([&thread_streams, &mtx]() {
      auto s = default_stream(gpu::is_available() ? Device::gpu : Device::cpu);
      {
        std::lock_guard lock(mtx);
        thread_streams.insert(s);
      }
      clear_streams();
    });
  }

  for (auto& t : threads) {
    t.join();
  }
  CHECK_EQ(thread_streams.size(), num_threads);

  all_streams = get_streams();
  CHECK_EQ(all_streams.size() - num_streams, num_threads);

  std::set new_streams(all_streams.begin() + num_streams, all_streams.end());
  CHECK_EQ(new_streams, thread_streams);
}

TEST_CASE("test access stream in other thread") {
  auto main_thread_stream = new_stream(default_device());
  eval(arange(10, main_thread_stream));

  bool error_caught = false;
  std::thread t([&] {
    try {
      eval(arange(10, main_thread_stream));
    } catch (const std::runtime_error&) {
      error_caught = true;
    }
    clear_streams();
  });
  t.join();

  CHECK(error_caught);
}

TEST_CASE("test new stream in threads") {
  std::vector<std::thread> threads;
  for (int i = 0; i < 1; ++i) {
    threads.emplace_back([]() {
      auto s = new_stream(default_device());
      eval(arange(10, s));
      clear_streams();
    });
  }
  for (auto& t : threads) {
    t.join();
  }
}

TEST_CASE("test graph built in another thread evaluates on this thread") {
  if (!metal::is_available()) {
    return;
  }
  auto s = new_thread_unsafe_stream(default_device());
  // Reach the scheduler from this thread first. The core treats the first
  // thread that does so as the main thread, and clear_streams() on that
  // thread also drops the thread unsafe streams.
  eval(ones({1}, float32, s));
  std::vector<array> outs;
  std::thread t([&] {
    random::seed(0);
    auto x = ones({4, 5}, float32, s);
    auto evaluated = ones({4, 5}, float32, s);
    eval(evaluated);
    auto ct = ones({4, 5}, float32, s);
    outs.push_back(fft::rfft(x, 8, 1, fft::FFTNorm::Backward, s));
    outs.push_back(random::categorical(x, -1, 2, std::nullopt, s));
    auto grads = vjp(
                     [&](const std::vector<array>& in) {
                       return std::vector<array>{fast::layer_norm(
                           in[0], std::nullopt, std::nullopt, 1e-5, s)};
                     },
                     {x},
                     {ct})
                     .second;
    outs.insert(outs.end(), grads.begin(), grads.end());
    grads = vjp(
                [&](const std::vector<array>& in) {
                  return std::vector<array>{multiply(in[0], in[1], s)};
                },
                {evaluated, x},
                {ct})
                .second;
    outs.insert(outs.end(), grads.begin(), grads.end());
    auto vg = value_and_grad([&](const std::vector<array>& in) {
      return std::vector<array>{sum(multiply(in[0], in[0], s), false, s)};
    })({evaluated});
    outs.insert(outs.end(), vg.first.begin(), vg.first.end());
    outs.insert(outs.end(), vg.second.begin(), vg.second.end());
    clear_streams();
  });
  t.join();

  CHECK_NOTHROW(eval(outs));
}

TEST_CASE("test thread unsafe stream") {
  auto s = new_thread_unsafe_stream(default_device());
  int expected = sum(arange(10, s)).item<int>();

  int actual = 0;
  std::thread t([&] {
    actual = sum(arange(10, s)).item<int>();
    clear_streams();
  });
  t.join();

  CHECK_EQ(expected, actual);
}

TEST_CASE("test eval does not create default stream") {
  auto s = new_thread_unsafe_stream(default_device());
  size_t num_streams = get_streams().size();

  std::thread t([&] {
    async_eval(arange(10, s));
    eval(arange(10, s));
  });
  t.join();

  CHECK_EQ(get_streams().size(), num_streams);
}

TEST_CASE("test compile does not create default stream") {
  auto s = new_thread_unsafe_stream(default_device());
  size_t num_streams = get_streams().size();

  std::function<std::vector<array>(const std::vector<array>&)> fun =
      [s](const std::vector<array>& inputs) {
        return std::vector<array>{abs(inputs[0], s)};
      };
  auto cfun = compile(fun);

  std::thread t([&] { eval(cfun({array({-1, 2})})); });
  t.join();

  CHECK_EQ(get_streams().size(), num_streams);
}

TEST_CASE("test thread local stream") {
  auto s = new_thread_local_stream(default_device());
  int result = sum(arange(10, s)).item<int>();

  std::atomic<int> finished = 0;
  std::vector<std::thread> threads;
  int num_threads = 4;
  for (int i = 0; i < 4; ++i) {
    threads.emplace_back([&]() {
      int r = sum(arange(10, s)).item<int>();
      CHECK_EQ(result, r);
      finished += 1;
      clear_streams();
    });
  }

  for (auto& t : threads) {
    t.join();
  }
  CHECK_EQ(finished, num_threads);
}

TEST_CASE("test get streams") {
  // Initialize default CPU stream before querying
  default_stream(Device::cpu);
  auto streams = get_streams();

  // At least the default CPU stream exists
  CHECK(streams.size() >= 1);

  // All default streams should be in the list
  auto s_cpu = default_stream(Device::cpu);
  bool found_cpu = false;
  for (auto& s : streams) {
    if (s == s_cpu) {
      found_cpu = true;
    }
  }
  CHECK(found_cpu);

  // New streams show up
  auto s_new = new_stream(Device::cpu);
  streams = get_streams();
  bool found_new = false;
  for (auto& s : streams) {
    if (s == s_new) {
      found_new = true;
    }
  }
  CHECK(found_new);
}

TEST_CASE("test asynchronous launch") {
  auto s1 = default_stream(Device::cpu);
  auto s2 = new_stream(Device::cpu);

  // Make sure streams execute asynchronously
  int x = 1;
  auto p1 = std::make_shared<std::promise<void>>();
  auto p2 = std::make_shared<std::promise<void>>();
  auto f1 = p1->get_future().share();
  auto f2 = p2->get_future().share();
  auto fn1 = [&x, p = std::move(p1)]() {
    x++;
    p->set_value();
  };
  auto fn2 = [&x, p = std::move(p2), f = std::move(f1)]() {
    f.wait();
    x *= 5;
    p->set_value();
  };

  // fn2 is launched first and is waiting on fn1 but since
  // they are on different streams there is no deadlock.
  scheduler::enqueue(s2, std::move(fn2));
  scheduler::enqueue(s1, std::move(fn1));

  f2.wait();

  CHECK_EQ(x, 10);
}

TEST_CASE("test stream placement") {
  auto s1 = default_stream(Device::cpu);
  auto s2 = new_stream(Device::cpu);

  {
    // Wait on stream 1
    auto p = std::make_shared<std::promise<void>>();
    auto f = p->get_future().share();
    scheduler::enqueue(s1, [f = std::move(f)]() { f.wait(); });

    // Do some work on stream 2
    auto x = zeros({100}, float32, s2);
    auto y = ones({100}, float32, s2);
    auto z = add(x, y, s2);
    eval(z);
    p->set_value();
  }

  {
    // Wait on stream 1
    auto p = std::make_shared<std::promise<void>>();
    auto f = p->get_future().share();
    scheduler::enqueue(s1, [f = std::move(f)]() { f.wait(); });

    // Do some work on stream 2
    auto fn = [&s2](array a) { return add(a, add(a, a, s2), s2); };
    auto x = zeros({100}, s2);

    // The whole vjp computation should happen
    // on the second stream otherwise this will hang.
    auto [out, dout] = vjp(fn, x, ones({100}, s2));

    // The whole jvp computation should happen on the
    // second stream.
    std::tie(out, dout) = jvp(fn, x, ones({100}, s2));
    eval(out, dout);

    p->set_value();
  }
}

TEST_CASE("test scheduler races") {
  auto x = zeros({1});
  auto y = zeros({100});
  eval(x, y);
  auto a = exp(x);
  eval(a);
  a = exp(x);
  for (int i = 0; i < 10000; ++i) {
    y = exp(y);
  }
  eval(a, y);
}

TEST_CASE("test eval reads the task count while cpu tasks complete") {
  auto s = new_stream(Device::cpu);
  auto y = zeros({100}, s);
  for (int i = 0; i < 1000; ++i) {
    y = exp(y, s);
  }
  eval(y);
  CHECK_EQ(y.size(), 100);
}

TEST_CASE("test wait for capacity blocks until a task completes") {
  auto s = default_stream(default_device());
  synchronize(s);
  for (int i = 0; i < 11; ++i) {
    scheduler::notify_new_task(s);
  }
  std::atomic<bool> returned{false};
  std::thread waiter([&returned] {
    scheduler::wait_for_capacity({});
    returned = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  CHECK_FALSE(returned);
  scheduler::notify_task_completion(s);
  waiter.join();
  CHECK(returned);
  for (int i = 0; i < 10; ++i) {
    scheduler::notify_task_completion(s);
  }
}

TEST_CASE("test wait for capacity returns when under the limit") {
  synchronize(default_stream(default_device()));
  scheduler::wait_for_capacity({});
}

// The fence orders work between two streams. Check that the consumer sees the
// producer result for every combination of producer and consumer device.
TEST_CASE("test cross stream fence ordering") {
  if (!gpu::is_available()) {
    return;
  }
  std::vector<Device::DeviceType> devices = {Device::cpu, Device::gpu};

  for (auto pd : devices) {
    for (auto cd : devices) {
      auto ps = new_stream(pd);
      auto cs = new_stream(cd);

      array one = full({1}, 1.0f, float32, ps);
      array x = full({64, 64}, 1.0f, float32, ps);
      for (int i = 0; i < 20; ++i) {
        x = add(x, one, ps);
      }

      // The consumer is on the other stream, so eval builds a fence.
      array y = sum(x, cs);
      CHECK_EQ(y.item<float>(), doctest::Approx(64 * 64 * 21.0f));
    }
  }
}

TEST_CASE("test cpu event wait before transitive gpu consumers") {
#ifndef __APPLE__
  return;
#endif
  if (!gpu::is_available()) {
    return;
  }
  auto s_cpu = new_stream(Device::cpu);
  auto s_gpu1 = new_stream(Device::gpu);
  auto s_gpu2 = new_stream(Device::gpu);

  // 1. Gated CPU producer -> GPU1 -> GPU2 via async_eval, plus two CPU waits.
  std::promise<void> gate_promise;
  auto gate_future = gate_promise.get_future().share();
  std::atomic<bool> cpu_released{false};

  Event e1(s_cpu);
  e1.set_value(1);
  scheduler::enqueue(s_cpu, [&, gate_future]() {
    gate_future.wait();
    cpu_released.store(true, std::memory_order_release);
  });
  e1.signal(s_cpu);

  Event e1_b(s_cpu);
  e1_b.set_value(1);
  e1_b.signal(s_cpu);

  e1.wait(s_gpu1);
  e1_b.wait(s_gpu1);
  array a = full({16, 16}, 2.0f, float32, s_gpu1);
  array b = add(a, full({1}, 1.0f, float32, s_gpu1), s_gpu1);
  array c = sum(b, s_gpu2);
  async_eval(c);

  CHECK_FALSE(cpu_released.load(std::memory_order_acquire));
  gate_promise.set_value();
  CHECK_EQ(c.item<float>(), doctest::Approx(16 * 16 * 3.0f));
  CHECK(cpu_released.load(std::memory_order_acquire));

  // 2. MLX_METAL_FAST_SYNCH=1: fast GPU fence created before a gated CPU wait.
  auto fast_guard = config::scoped_update({{"MLX_METAL_FAST_SYNCH", 1}});
  array g1 = full({16, 16}, 1.0f, float32, s_gpu1);
  array g1_out = sum(g1, s_gpu2);

  std::promise<void> fast_gate;
  auto fast_future = fast_gate.get_future().share();
  array c_base = full({16, 16}, 1.0f, float32, s_cpu);
  scheduler::enqueue(s_cpu, [fast_future]() { fast_future.wait(); });
  array c1 = add(c_base, full({1}, 10.0f, float32, s_cpu), s_cpu);
  array g2 = add(c1, full({1}, 2.0f, float32, s_gpu1), s_gpu1);
  array g2_out = sum(g2, s_gpu2);
  async_eval({g1_out, g2_out});
  fast_gate.set_value();
  CHECK_EQ(g1_out.item<float>(), doctest::Approx(16 * 16 * 1.0f));
  CHECK_EQ(g2_out.item<float>(), doctest::Approx(16 * 16 * 13.0f));

  // 3. Real throwing CPU task fails after two dependent GPU buffers are queued.
  std::promise<void> err_gate;
  auto err_future = err_gate.get_future().share();
  Event e_err(s_cpu);
  e_err.set_value(1);
  scheduler::enqueue(s_cpu, [err_future]() {
    err_future.wait();
    throw std::runtime_error("cpu producer failed");
  });
  e_err.signal(s_cpu);

  e_err.wait(s_gpu1);
  array bad_a = full({8, 8}, 1.0f, float32, s_gpu1);
  async_eval(bad_a);
  array bad_b = add(bad_a, full({1}, 1.0f, float32, s_gpu1), s_gpu1);
  async_eval(bad_b);

  err_gate.set_value();
  CHECK_THROWS_AS(bad_a.wait(), std::runtime_error);
  CHECK_THROWS_AS(bad_b.wait(), std::runtime_error);
  try {
    synchronize(s_gpu1);
    FAIL("Expected synchronize(s_gpu1) to throw deferred error");
  } catch (const std::runtime_error& e) {
    CHECK(
        std::string(e.what()).find("cpu producer failed") != std::string::npos);
  }
  CHECK_THROWS_AS(scheduler::check_error(s_cpu), std::runtime_error);
  // Already-failed input synchronously rejects on subsequent eval.
  CHECK_THROWS_AS(
      eval(add(bad_a, full({1}, 2.0f, float32, s_gpu1), s_gpu1)),
      std::runtime_error);
  // Stream remains usable after catching the error.
  array ok = full({4, 4}, 5.0f, float32, s_gpu1);
  CHECK_EQ(sum(ok, s_gpu1).item<float>(), doctest::Approx(16 * 5.0f));

  // 4. clear_streams() on worker thread terminates within a bounded deadline.
  std::promise<void> teardown_gate;
  auto teardown_future = teardown_gate.get_future().share();
  std::promise<void> worker_done_promise;
  auto worker_done_future = worker_done_promise.get_future();
  std::thread worker([&, teardown_future]() {
    auto t_cpu = new_stream(Device::cpu);
    auto t_gpu1 = new_stream(Device::gpu);
    Event te(t_cpu);
    te.set_value(1);
    scheduler::enqueue(t_cpu, [teardown_future]() { teardown_future.wait(); });
    te.signal(t_cpu);
    te.wait(t_gpu1);
    array p = full({16, 16}, 3.0f, float32, t_gpu1);
    async_eval(p);
    clear_streams();
    worker_done_promise.set_value();
  });
  auto status = worker_done_future.wait_for(std::chrono::seconds(5));
  teardown_gate.set_value();
  worker.join();
  CHECK_EQ(status, std::future_status::ready);
  synchronize(s_cpu);
}

TEST_CASE("test cpu scheduler error propagation across generations") {
  auto check_throws_msg = [](auto&& fn, const char* expected) {
    try {
      fn();
      FAIL("Expected std::runtime_error containing: " << expected);
    } catch (const std::runtime_error& e) {
      CHECK(std::string(e.what()).find(expected) != std::string::npos);
    }
  };

  auto s_cpu = new_stream(Device::cpu);

  // 1. Direct producer failure: both event consumers observe the error.
  {
    std::promise<void> gate;
    auto gate_f = gate.get_future().share();
    Event e(s_cpu);
    e.set_value(1);
    scheduler::enqueue(s_cpu, [gate_f]() {
      gate_f.wait();
      throw std::runtime_error("direct failure");
    });
    e.signal(s_cpu);
    gate.set_value();
    check_throws_msg([&]() { e.wait(); }, "direct failure");
    check_throws_msg([&]() { e.wait(); }, "direct failure");
    check_throws_msg(
        [&]() { scheduler::check_error(s_cpu); }, "direct failure");
  }

  // 2. Intervening ordinary task, error cleared after signal.
  {
    std::promise<void> gate;
    auto gate_f = gate.get_future().share();
    Event e(s_cpu);
    e.set_value(1);
    scheduler::enqueue(s_cpu, [gate_f]() {
      gate_f.wait();
      throw std::runtime_error("intervening after signal");
    });
    scheduler::enqueue(s_cpu, []() {});
    e.signal(s_cpu);
    gate.set_value();
    check_throws_msg([&]() { e.wait(); }, "intervening after signal");
    check_throws_msg([&]() { e.wait(); }, "intervening after signal");
    check_throws_msg(
        [&]() { scheduler::check_error(s_cpu); }, "intervening after signal");
  }

  // 3. Intervening task, error cleared before queued signal executes.
  {
    std::promise<void> fail_gate;
    auto fail_gate_f = fail_gate.get_future().share();
    std::promise<void> fail_done;
    auto fail_done_f = fail_done.get_future();
    std::promise<void> sig_gate;
    auto sig_gate_f = sig_gate.get_future().share();

    Event e(s_cpu);
    e.set_value(1);
    scheduler::enqueue(s_cpu, [fail_gate_f]() {
      fail_gate_f.wait();
      throw std::runtime_error("cleared before signal");
    });
    scheduler::enqueue(s_cpu, [&fail_done, sig_gate_f]() {
      fail_done.set_value();
      sig_gate_f.wait();
    });
    e.signal(s_cpu);

    fail_gate.set_value();
    fail_done_f.wait();
    // Consume stream error while e.signal is still queued behind sig_gate.
    check_throws_msg(
        [&]() { scheduler::check_error(s_cpu); }, "cleared before signal");
    sig_gate.set_value();
    check_throws_msg([&]() { e.wait(); }, "cleared before signal");
    check_throws_msg([&]() { e.wait(); }, "cleared before signal");
  }

  // 4. Transitive CPU A -> CPU B error propagation.
  {
    auto s_cpu_b = new_stream(Device::cpu);
    std::promise<void> gate;
    auto gate_f = gate.get_future().share();
    Event e_a(s_cpu);
    e_a.set_value(1);
    Event e_b(s_cpu_b);
    e_b.set_value(1);
    scheduler::enqueue(s_cpu, [gate_f]() {
      gate_f.wait();
      throw std::runtime_error("transitive cpu error");
    });
    e_a.signal(s_cpu);
    e_a.wait(s_cpu_b);
    e_b.signal(s_cpu_b);
    gate.set_value();
    check_throws_msg([&]() { e_b.wait(); }, "transitive cpu error");
    check_throws_msg([&]() { e_b.wait(); }, "transitive cpu error");
    check_throws_msg(
        [&]() { scheduler::check_error(s_cpu); }, "transitive cpu error");
    check_throws_msg(
        [&]() { scheduler::check_error(s_cpu_b); }, "transitive cpu error");
  }

  // 5. Fresh signal after error recovery without an intervening ordinary task.
  {
    Event e_fresh(s_cpu);
    e_fresh.set_value(1);
    e_fresh.signal(s_cpu);
    e_fresh.wait();
    e_fresh.wait();
    synchronize(s_cpu);
  }
}
