// Copyright © 2026 Apple Inc.

#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <dlfcn.h>
#include <objc/runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <memory>
#include <new>
#include <span>
#include <thread>
#include <utility>

#include "doctest/doctest.h"

#include "mlx/backend/metal/device.h"
#include "mlx/mlx.h"

using namespace mlx::core;

namespace {

// Fail one allocation made by this binary or by MLX, which may be a shared
// library.
constinit thread_local long countdown = 0;
constinit thread_local bool fired = false;

const void* image_of(const void* address) {
  Dl_info info{};
  return dladdr(address, &info) ? info.dli_fbase : nullptr;
}

const void* const test_image =
    image_of(reinterpret_cast<const void*>(&image_of));
const void* const mlx_image = image_of(
    reinterpret_cast<const void*>(
        static_cast<void (*)(std::vector<array>)>(&async_eval)));

bool from_test_or_mlx(const void* caller) {
  auto image = image_of(caller);
  return image && (image == test_image || image == mlx_image);
}

void* allocate(std::size_t n, const void* caller) {
  if (countdown > 0 && from_test_or_mlx(caller) && --countdown == 0) {
    fired = true;
    throw std::bad_alloc();
  }
  if (auto* p = std::malloc(n ? n : 1)) {
    return p;
  }
  throw std::bad_alloc();
}

} // namespace

void* operator new(std::size_t n) {
  return allocate(n, __builtin_return_address(0));
}
void* operator new[](std::size_t n) {
  return allocate(n, __builtin_return_address(0));
}
void operator delete(void* p) noexcept {
  std::free(p);
}
void operator delete[](void* p) noexcept {
  std::free(p);
}
void operator delete(void* p, std::size_t) noexcept {
  std::free(p);
}
void operator delete[](void* p, std::size_t) noexcept {
  std::free(p);
}

namespace {

array decode_step(array& cache, const array& w, int pos) {
  auto kv = ones({1, 4, 1, 64});
  cache = slice_update(cache, kv, {0, 0, pos, 0}, {1, 4, pos + 1, 64});
  return matmul(cache, w);
}

} // namespace

namespace {

// Record fences each compute encoder waits on, without allocating. Also count
// all fence waits and barriers.
struct FenceWait {
  id encoder;
  id fence;
};
constinit thread_local std::array<FenceWait, 256> fence_waits{};
constinit thread_local std::size_t n_fence_waits = 0;
constinit thread_local int n_fence_updates = 0;
constinit thread_local int n_waits_on_own_fence = 0;
constinit thread_local int n_waits_and_barriers = 0;
constinit IMP original_wait = nullptr;
constinit IMP original_update = nullptr;
constinit IMP original_end = nullptr;
constinit IMP original_barrier = nullptr;

void recording_wait(id self, SEL sel, id fence) {
  ++n_waits_and_barriers;
  if (n_fence_waits < fence_waits.size()) {
    fence_waits[n_fence_waits++] = {self, fence};
  }
  reinterpret_cast<void (*)(id, SEL, id)>(original_wait)(self, sel, fence);
}

void recording_update(id self, SEL sel, id fence) {
  ++n_fence_updates;
  auto waits = std::span(fence_waits.data(), n_fence_waits);
  if (std::ranges::any_of(waits, [&](const FenceWait& w) {
        return w.encoder == self && w.fence == fence;
      })) {
    ++n_waits_on_own_fence;
  }
  reinterpret_cast<void (*)(id, SEL, id)>(original_update)(self, sel, fence);
}

void recording_end(id self, SEL sel) {
  auto removed = std::ranges::remove_if(
      std::span(fence_waits.data(), n_fence_waits),
      [self](const FenceWait& w) { return w.encoder == self; });
  n_fence_waits -= removed.size();
  reinterpret_cast<void (*)(id, SEL)>(original_end)(self, sel);
}

void recording_barrier(id self, SEL sel, MTL::BarrierScope scope) {
  ++n_waits_and_barriers;
  reinterpret_cast<void (*)(id, SEL, MTL::BarrierScope)>(original_barrier)(
      self, sel, scope);
}

struct RecordingFences {
  Method wait;
  Method update;
  Method end;
  Method barrier;
  RecordingFences() {
    auto queue = NS::TransferPtr(
        metal::device(Device::gpu).mtl_device()->newCommandQueue());
    auto* encoder = queue->commandBuffer()->computeCommandEncoder(
        MTL::DispatchTypeConcurrent);
    auto cls = object_getClass(reinterpret_cast<id>(encoder));
    encoder->endEncoding();
    // Find all methods before swapping any, so a failure leaves none swapped.
    wait = find(cls, "waitForFence:");
    update = find(cls, "updateFence:");
    end = find(cls, "endEncoding");
    barrier = find(cls, "memoryBarrierWithScope:");
    original_wait =
        method_setImplementation(wait, reinterpret_cast<IMP>(&recording_wait));
    original_update = method_setImplementation(
        update, reinterpret_cast<IMP>(&recording_update));
    original_end =
        method_setImplementation(end, reinterpret_cast<IMP>(&recording_end));
    original_barrier = method_setImplementation(
        barrier, reinterpret_cast<IMP>(&recording_barrier));
  }
  ~RecordingFences() {
    method_setImplementation(wait, original_wait);
    method_setImplementation(update, original_update);
    method_setImplementation(end, original_end);
    method_setImplementation(barrier, original_barrier);
  }
  static Method find(Class cls, const char* name) {
    auto method = class_getInstanceMethod(cls, sel_registerName(name));
    REQUIRE(method);
    return method;
  }
};

} // namespace

TEST_CASE("an allocation failure in async_eval leaves the stream usable") {
  auto w = ones({64, 64});
  RecordingFences recording;
  for (long n = 1;; ++n) {
    CAPTURE(n);
    auto cache = zeros({1, 4, 16, 64});
    eval(cache, w);
    auto out = decode_step(cache, w, 1);

    fired = false;
    bool threw = false;
    countdown = n;
    try {
      async_eval({out, cache});
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    countdown = 0;
    CHECK_EQ(threw, fired);
    CHECK_EQ(sum(out).item<float>(), 4 * 64 * 64);

    auto next = decode_step(cache, w, 2);
    eval(next);
    CHECK_EQ(sum(next).item<float>(), 2 * 4 * 64 * 64);
    if (!fired) {
      break;
    }
  }
  CHECK_GT(n_fence_updates, 0);
  // A retry must not wait on the fence it is about to update.
  CHECK_EQ(n_waits_on_own_fence, 0);
}

TEST_CASE("buffer reuse does not make independent work wait") {
  auto x = ones({1024, 1024});
  auto w = eye(1024);
  eval(x, w);
  RecordingFences recording;
  auto count = [](auto make_outputs) {
    std::vector<array> outputs = make_outputs();
    synchronize();
    n_waits_and_barriers = 0;
    eval(outputs);
    return n_waits_and_barriers;
  };
  // The last op must not reuse the temporary that the other branch reads.
  auto branches = [&] {
    return std::vector{matmul(matmul(x, w), w), matmul(matmul(w, x), w)};
  };
  // The last reader of `t` must not write to it while the other reads it.
  auto readers = [&] {
    auto t = matmul(x, w);
    return std::vector{exp(t), sin(t)};
  };
  // Encode the ops in one encoder, then each op in its own encoder.
  for (int max_ops : {1024, 0}) {
    CAPTURE(max_ops);
    auto config = config::scoped_update(
        {{"MLX_MAX_OPS_PER_BUFFER", max_ops}, {"MLX_MAX_MB_PER_BUFFER", 1024}});
    // Each graph needs one barrier, or two fence waits.
    const int expected = max_ops > 0 ? 1 : 2;
    CHECK_LE(count(branches), expected);
    CHECK_LE(count(readers), expected);
  }
}

namespace {

// Make the next commandBufferWithUnretainedReferences fail once.
enum class Failure { none, throws, returns_nil };
constinit Failure next_buffer_failure = Failure::none;
// Further calls that fail the same way.
constinit int next_buffer_failure_repeats = 0;
constinit IMP original_new_buffer = nullptr;

id failing_new_buffer(id self, SEL sel) {
  auto failure = next_buffer_failure;
  if (next_buffer_failure_repeats > 0) {
    --next_buffer_failure_repeats;
  } else {
    next_buffer_failure = Failure::none;
  }
  if (failure == Failure::throws) {
    throw std::bad_alloc();
  }
  if (failure == Failure::returns_nil) {
    return nil;
  }
  return reinterpret_cast<id (*)(id, SEL)>(original_new_buffer)(self, sel);
}

struct FailingNewBuffer {
  Method method;
  FailingNewBuffer() {
    auto queue = NS::TransferPtr(
        metal::device(Device::gpu).mtl_device()->newCommandQueue());
    method = class_getInstanceMethod(
        object_getClass(reinterpret_cast<id>(queue.get())),
        sel_registerName("commandBufferWithUnretainedReferences"));
    REQUIRE(method);
    original_new_buffer = method_setImplementation(
        method, reinterpret_cast<IMP>(&failing_new_buffer));
  }
  ~FailingNewBuffer() {
    method_setImplementation(method, original_new_buffer);
  }
};

} // namespace

TEST_CASE("failing to make a command buffer leaves the stream usable") {
  auto w = ones({64, 64});
  eval(w);
  FailingNewBuffer failing;

  for (auto failure : {Failure::throws, Failure::returns_nil}) {
    CAPTURE(static_cast<int>(failure));
    auto cache = zeros({1, 4, 16, 64});
    eval(cache);
    auto out = decode_step(cache, w, 1);
    next_buffer_failure = failure;
    CHECK_THROWS(eval(out));
    next_buffer_failure = Failure::none;

    auto next = decode_step(cache, w, 2);
    eval(next);
    CHECK_EQ(sum(next).item<float>(), 2 * 4 * 64 * 64);
  }
}

TEST_CASE("failing to make the first command buffer throws") {
  FailingNewBuffer failing;
  next_buffer_failure = Failure::returns_nil;
  CHECK_THROWS(new_stream(Device::gpu));
  CHECK(next_buffer_failure == Failure::none);
}

TEST_CASE("destroying an encoder whose last commit fails does not terminate") {
  FailingNewBuffer failing;
  // Encoders of other threads are destroyed by clear_streams on that thread.
  std::thread([] {
    auto s = new_stream(Device::gpu);
    eval(exp(ones({16}, s)));
    next_buffer_failure = Failure::throws;
    clear_streams();
  }).join();
  CHECK(next_buffer_failure == Failure::none);
  next_buffer_failure = Failure::none;
}

TEST_CASE("destroying an encoder runs its work without a next buffer") {
  FailingNewBuffer failing;
  bool threw = false;
  bool available = false;
  std::thread([&] {
    auto s = new_stream(Device::gpu);
    auto x = exp(ones({16}, s), s);
    // Fail the commits in async_eval, in its cleanup, then in the destructor.
    next_buffer_failure = Failure::returns_nil;
    next_buffer_failure_repeats = 3;
    try {
      async_eval(x);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    clear_streams();
    available = x.is_available();
  }).join();
  CHECK(threw);
  CHECK(next_buffer_failure == Failure::none);
  CHECK(available);
}

TEST_CASE("freeing a buffer when the cache cannot grow does not terminate") {
  clear_cache();
  auto x = arange(1024.0f);
  eval(x);
  auto before = get_active_memory();
  for (long n = 1;; ++n) {
    CAPTURE(n);
    {
      auto doomed = arange(4096.0f);
      eval(doomed);
      // Make the completion handler release its reference first.
      synchronize();
      fired = false;
      countdown = n;
    }
    countdown = 0;
    CHECK_EQ(get_active_memory(), before);
    auto y = arange(4096.0f);
    CHECK_EQ(sum(y).item<float>(), 4095.0f * 4096 / 2);
    if (!fired) {
      break;
    }
  }
  CHECK_EQ(sum(x).item<float>(), 1023.0f * 1024 / 2);
}

TEST_CASE("an allocation failure in eval keeps Metal events alive") {
  // Commit after every operation, so eval signals and commits often.
  auto ops = config::scoped_update({{"MLX_MAX_OPS_PER_BUFFER", 1}});
  auto x = ones({256});
  eval(x);
  auto step = [&x] { return exp(negative(add(x, x))); };

  for (long n = 1;; ++n) {
    CAPTURE(n);
    auto y = step();
    fired = false;
    countdown = n;
    try {
      eval(y);
    } catch (const std::bad_alloc&) {
    }
    countdown = 0;

    // A command buffer that refers to a freed event fails on the GPU.
    auto z = step();
    CHECK_NOTHROW(eval(z));
    CHECK_NOTHROW(synchronize());
    if (!fired) {
      break;
    }
  }
}

namespace {

bool available_within(const array& a, std::chrono::milliseconds timeout) {
  auto deadline = std::chrono::steady_clock::now() + timeout;
  while (!a.is_available()) {
    if (std::chrono::steady_clock::now() > deadline) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

} // namespace

TEST_CASE("an allocation failure at the end of async_eval signals its event") {
  using namespace std::chrono_literals;
  auto w = ones({64, 64});
  for (long n = 1;; ++n) {
    CAPTURE(n);
    auto cache = zeros({1, 4, 16, 64});
    eval(cache, w);
    auto out = decode_step(cache, w, 1);

    fired = false;
    bool threw = false;
    countdown = n;
    try {
      async_eval({out, cache});
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    countdown = 0;
    CHECK_EQ(threw, fired);
    // An evaluated array whose event is never signaled blocks eval forever.
    for (const auto* a : {&out, &cache}) {
      if (a->status() == array::Status::evaluated) {
        REQUIRE(available_within(*a, 10s));
      }
    }
    eval(out);
    CHECK_EQ(sum(out).item<float>(), 4 * 64 * 64);
    if (!fired) {
      break;
    }
  }
}

TEST_CASE(
    "an allocation failure in async_eval signals the events of all streams") {
  using namespace std::chrono_literals;
  auto s1 = new_stream(Device::gpu);
  auto s2 = new_stream(Device::gpu);
  auto w = ones({64, 64});
  eval(w);
  for (long n = 1;; ++n) {
    CAPTURE(n);
    auto a = matmul(w, w, s1);
    auto b = matmul(w, w, s2);

    fired = false;
    bool threw = false;
    countdown = n;
    try {
      async_eval({a, b});
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    countdown = 0;
    CHECK_EQ(threw, fired);
    for (const auto* x : {&a, &b}) {
      if (x->status() == array::Status::evaluated) {
        REQUIRE(available_within(*x, 10s));
      }
    }
    eval(a, b);
    CHECK_EQ(sum(a).item<float>(), 64 * 64 * 64);
    CHECK_EQ(sum(b).item<float>(), 64 * 64 * 64);
    if (!fired) {
      break;
    }
  }
}

TEST_CASE("retrying a failed eval does not reuse a donated input") {
  for (auto d : {Device::gpu, Device::cpu}) {
    bool on_gpu = d == Device::gpu;
    CAPTURE(on_gpu);
    for (long n = 1;; ++n) {
      CAPTURE(n);
      // Unnamed inputs, so add can write its output into one of them.
      auto a = add(ones({16}, d), ones({16}, d), d);

      fired = false;
      countdown = n;
      try {
        eval(a);
      } catch (const std::bad_alloc&) {
      }
      countdown = 0;
      eval(a);
      CHECK_EQ(sum(a).item<float>(), 32.0f);
      if (!fired) {
        break;
      }
    }
  }
}

namespace {

void scan_eval_for_leaked_tasks(Device device) {
  // A leaked task never completes, so eval would wait for capacity forever.
  std::promise<void> finished;
  auto watchdog = std::thread([done = finished.get_future()]() {
    if (done.wait_for(std::chrono::seconds(120)) != std::future_status::ready) {
      std::fprintf(stderr, "eval still waits for capacity after 120s\n");
      std::_Exit(1);
    }
  });

  // Commit after every operation, so each one counts as an active task.
  auto ops = config::scoped_update({{"MLX_MAX_OPS_PER_BUFFER", 1}});
  StreamContext ctx(device);
  auto x = ones({256});
  eval(x);
  for (int round = 0; round < 3; ++round) {
    for (long n = 1;; ++n) {
      auto y = x;
      for (int i = 0; i < 10; ++i) {
        y = exp(negative(add(y, x)));
      }
      fired = false;
      countdown = n;
      try {
        eval(y);
      } catch (const std::bad_alloc&) {
      }
      countdown = 0;
      if (!fired) {
        break;
      }
    }
  }
  auto y = x;
  for (int i = 0; i < 64; ++i) {
    y = negative(y);
  }
  eval(y);
  finished.set_value();
  watchdog.join();
  CHECK_EQ(sum(y).item<float>(), 256.0f);
}

} // namespace

TEST_CASE("an allocation failure in eval does not leak an active task") {
  SUBCASE("gpu") {
    scan_eval_for_leaked_tasks(Device::gpu);
  }
  SUBCASE("cpu") {
    scan_eval_for_leaked_tasks(Device::cpu);
  }
}

namespace {

constinit thread_local id spin_encoder = nullptr;
constinit thread_local int n_spin_encoders = 0;
constinit thread_local int n_spin_encoders_without_wait = 0;
constinit IMP original_dispatch = nullptr;
constinit IMP original_spin_end = nullptr;

void recording_dispatch(id self, SEL sel, MTL::Size grid, MTL::Size group) {
  if (grid.width == 1 && grid.height == 1 && grid.depth == 1) {
    spin_encoder = self;
  }
  reinterpret_cast<void (*)(id, SEL, MTL::Size, MTL::Size)>(original_dispatch)(
      self, sel, grid, group);
}

void recording_spin_end(id self, SEL sel) {
  if (self == spin_encoder) {
    spin_encoder = nullptr;
    ++n_spin_encoders;
    auto waits = std::span(fence_waits.data(), n_fence_waits);
    if (std::ranges::none_of(
            waits, [self](const FenceWait& w) { return w.encoder == self; })) {
      ++n_spin_encoders_without_wait;
    }
  }
  reinterpret_cast<void (*)(id, SEL)>(original_spin_end)(self, sel);
}

struct RecordingSpins {
  RecordingFences fences;
  Method dispatch;
  Method end;
  RecordingSpins() {
    auto queue = NS::TransferPtr(
        metal::device(Device::gpu).mtl_device()->newCommandQueue());
    auto* encoder = queue->commandBuffer()->computeCommandEncoder(
        MTL::DispatchTypeConcurrent);
    auto cls = object_getClass(reinterpret_cast<id>(encoder));
    encoder->endEncoding();
    dispatch =
        RecordingFences::find(cls, "dispatchThreads:threadsPerThreadgroup:");
    end = RecordingFences::find(cls, "endEncoding");
    original_dispatch = method_setImplementation(
        dispatch, reinterpret_cast<IMP>(&recording_dispatch));
    original_spin_end = method_setImplementation(
        end, reinterpret_cast<IMP>(&recording_spin_end));
  }
  ~RecordingSpins() {
    method_setImplementation(dispatch, original_dispatch);
    method_setImplementation(end, original_spin_end);
  }
};

} // namespace

TEST_CASE("a spin wait retried after a failure still waits for earlier work") {
  auto fast = config::scoped_update({{"MLX_METAL_FAST_SYNCH", 1}});
  RecordingSpins recording;
  for (long n = 1;; ++n) {
    CAPTURE(n);
    auto x = exp(ones({256}, Device::gpu), Device::gpu);
    auto c = exp(ones({256}, Device::cpu), Device::cpu);
    auto y = add(x, c, Device::gpu);

    fired = false;
    countdown = n;
    try {
      eval(y);
    } catch (const std::bad_alloc&) {
    }
    countdown = 0;
    synchronize();
    if (!fired) {
      break;
    }
  }
  CHECK_GT(n_spin_encoders, 0);
  CHECK_EQ(n_spin_encoders_without_wait, 0);
}

namespace {

constinit bool fail_completed_handler = false;
constinit int fail_completed_handler_skip = 0;
constinit int fail_completed_handler_repeats = 1;
constinit bool completed_handler_failed = false;
constinit IMP original_add_completed_handler = nullptr;
std::atomic<uint64_t> completed_handler_calls{0};

void hooked_add_completed_handler(id self, SEL sel, id block) {
  completed_handler_calls.fetch_add(1, std::memory_order_relaxed);
  if (fail_completed_handler) {
    if (fail_completed_handler_skip > 0) {
      --fail_completed_handler_skip;
    } else {
      if (--fail_completed_handler_repeats <= 0) {
        fail_completed_handler = false;
      }
      completed_handler_failed = true;
      throw std::bad_alloc();
    }
  }
  reinterpret_cast<void (*)(id, SEL, id)>(original_add_completed_handler)(
      self, sel, block);
}

struct HookedAddCompletedHandler {
  Method method;
  HookedAddCompletedHandler() {
    auto queue = NS::TransferPtr(
        metal::device(Device::gpu).mtl_device()->newCommandQueue());
    auto* cbuf = queue->commandBufferWithUnretainedReferences();
    method = class_getInstanceMethod(
        object_getClass(reinterpret_cast<id>(cbuf)),
        sel_registerName("addCompletedHandler:"));
    REQUIRE(method);
    original_add_completed_handler = method_setImplementation(
        method, reinterpret_cast<IMP>(&hooked_add_completed_handler));
  }
  ~HookedAddCompletedHandler() {
    fail_completed_handler = false;
    fail_completed_handler_skip = 0;
    fail_completed_handler_repeats = 1;
    method_setImplementation(method, original_add_completed_handler);
  }
};

} // namespace

TEST_CASE("batched array retention attaches completion handlers per commit") {
  auto old_cache_limit = set_cache_limit(0);
  struct CacheLimitGuard {
    size_t prev;
    ~CacheLimitGuard() {
      set_cache_limit(prev);
    }
  } cache_guard{old_cache_limit};
  clear_cache();
  synchronize();

  // Keep all 20 ops inside a single command buffer.
  auto ops = config::scoped_update({{"MLX_MAX_OPS_PER_BUFFER", 64}});
  auto in = full({64, 32}, 2.0f);
  auto w = ones({32, 64});
  eval(in, w);
  synchronize();
  std::weak_ptr<array::Data> weak_in = in.data_shared_ptr();

  HookedAddCompletedHandler hook;
  completed_handler_calls.store(0, std::memory_order_relaxed);

  auto x = matmul(in, w);
  in = array(0.0f);
  for (int i = 0; i < 19; ++i) {
    x = add(x, array(1.0f));
  }
  async_eval(x);

  // One handler for end_encoding() and one for commit(), not one per op.
  CHECK_LE(completed_handler_calls.load(std::memory_order_relaxed), 4);
  CHECK_EQ(sum(x).item<float>(), 64.0f * 64.0f * (64.0f + 19.0f));
  synchronize();
  CHECK(weak_in.expired());
}

TEST_CASE(
    "batched retention retains siblings and orders owned vs unowned release") {
  auto old_cache_limit = set_cache_limit(0);
  struct CacheLimitGuard {
    size_t prev;
    ~CacheLimitGuard() {
      set_cache_limit(prev);
    }
  } cache_guard{old_cache_limit};
  clear_cache();
  synchronize();

  // 1. Unused siblings stay retained while uncommitted and are released on
  //    synchronize().
  {
    auto a = full({64, 64}, 7.0f);
    auto b = full({64, 64}, 3.0f);
    eval(a, b);
    synchronize();
    auto res = divmod(a, b);
    auto q = res[0];
    auto r = res[1];
    res.clear();

    HookedAddCompletedHandler hook;
    completed_handler_failed = false;
    fail_completed_handler_skip = 1;
    fail_completed_handler_repeats = 10;
    fail_completed_handler = true;
    CHECK_THROWS_AS(async_eval(q), std::bad_alloc);
    fail_completed_handler = false;
    fail_completed_handler_repeats = 1;
    CHECK(completed_handler_failed);

    const size_t active = get_active_memory();
    r = array(0.0f);
    // The uncommitted command buffer must still hold the buffer of the unused
    // sibling `r`.
    CHECK_GE(get_active_memory(), active);

    CHECK_EQ(sum(q).item<float>(), 64.0f * 64.0f * 2.0f);
    synchronize();
    CHECK_LT(get_active_memory(), active);
  }

  // 2. MLX-owned retained buffers are freed before commit()'s completion
  //    callback wakes wait_for_capacity(), while unowned buffers with custom
  //    external deleters are released after completion() finishes.
  {
    auto s = default_stream(Device::gpu);
    auto owned_in = full({64, 32}, 2.0f, float32, s);
    eval(owned_in);
    synchronize(s);
    REQUIRE(owned_in.data_shared_ptr()->is_owned());

    std::atomic<bool> completion_ran{false};
    std::atomic<bool> unowned_deleted{false};
    std::atomic<bool> unowned_deleted_after_completion{false};
    auto unowned_buf = allocator::allocator().malloc(64 * 32 * sizeof(float));
    array unowned_in(
        allocator::Data(
            unowned_buf,
            [&](allocator::Buffer b) {
              unowned_deleted_after_completion.store(
                  completion_ran.load(std::memory_order_acquire),
                  std::memory_order_release);
              unowned_deleted.store(true, std::memory_order_release);
              allocator::allocator().free(b);
            }),
        {64, 32},
        float32);
    REQUIRE_FALSE(unowned_in.data_shared_ptr()->is_owned());

    std::weak_ptr<array::Data> weak_owned = owned_in.data_shared_ptr();
    std::weak_ptr<array::Data> weak_unowned = unowned_in.data_shared_ptr();

    auto out = add(owned_in, unowned_in, s);
    auto& enc = metal::get_command_encoder(s);
    enc.reserve_retained(out, false);
    enc.retain_inputs(out);
    out = array(0.0f);
    owned_in = array(0.0f);
    unowned_in = array(0.0f);
    REQUIRE_FALSE(weak_owned.expired());
    REQUIRE_FALSE(weak_unowned.expired());

    std::atomic<bool> owned_expired_in_completion{false};
    std::atomic<bool> unowned_alive_in_completion{false};
    auto cbuf = NS::RetainPtr(enc.get_command_buffer());
    enc.commit([&]() {
      owned_expired_in_completion.store(
          weak_owned.expired(), std::memory_order_release);
      unowned_alive_in_completion.store(
          !weak_unowned.expired(), std::memory_order_release);
      completion_ran.store(true, std::memory_order_release);
    });
    cbuf->waitUntilCompleted();

    CHECK(completion_ran.load(std::memory_order_acquire));
    CHECK(owned_expired_in_completion.load(std::memory_order_acquire));
    CHECK(unowned_alive_in_completion.load(std::memory_order_acquire));
    CHECK(unowned_deleted.load(std::memory_order_acquire));
    CHECK(unowned_deleted_after_completion.load(std::memory_order_acquire));
    CHECK(weak_owned.expired());
    CHECK(weak_unowned.expired());
  }
}

TEST_CASE(
    "failed commit handler registration keeps retained inputs alive for retry") {
  auto old_cache_limit = set_cache_limit(0);
  struct CacheLimitGuard {
    size_t prev;
    ~CacheLimitGuard() {
      set_cache_limit(prev);
    }
  } cache_guard{old_cache_limit};
  clear_cache();
  synchronize();

  auto w = ones({32, 64});
  eval(w);
  synchronize();
  const float expected = 64.0f * 64.0f * 32.0f * 3.0f;

  {
    HookedAddCompletedHandler hook;
    // skip=0 fails end_encoding()'s handler; skip=1 fails commit()'s handler.
    // Repeat failures across eval_impl's cleanup retries so the command buffer
    // stays uncommitted until the explicit retry after async_eval returns.
    for (int skip : {0, 1}) {
      CAPTURE(skip);
      auto in = full({64, 32}, 3.0f);
      eval(in);
      synchronize();
      std::weak_ptr<array::Data> weak_in = in.data_shared_ptr();
      auto out = matmul(in, w);
      in = array(0.0f);
      REQUIRE_FALSE(weak_in.expired());

      completed_handler_failed = false;
      fail_completed_handler_skip = skip;
      fail_completed_handler_repeats = 10;
      fail_completed_handler = true;
      CHECK_THROWS_AS(async_eval(out), std::bad_alloc);
      fail_completed_handler = false;
      fail_completed_handler_repeats = 1;
      CHECK(completed_handler_failed);

      // The encoder must still hold the retained input buffer for the retry.
      CHECK_FALSE(weak_in.expired());

      // Flush the uncommitted work on the same stream and verify exact output.
      CHECK_EQ(sum(out).item<float>(), expected);
      synchronize();
      if (skip == 1) {
        // When only commit()'s handler failed, out's event was already
        // encoded, so flushing the command buffer makes out available too.
        CHECK(out.is_available());
      }
      CHECK(weak_in.expired());
    }
  }

  // Also sweep every operator new site in async_eval with an input whose only
  // owner after detach is the encoder's pending_retained_ list.
  for (long n = 1;; ++n) {
    CAPTURE(n);
    auto in = full({64, 32}, 3.0f);
    eval(in);
    synchronize();
    std::weak_ptr<array::Data> weak_in = in.data_shared_ptr();
    auto out = matmul(in, w);
    in = array(0.0f);
    REQUIRE_FALSE(weak_in.expired());

    fired = false;
    bool threw = false;
    countdown = n;
    try {
      async_eval(out);
    } catch (const std::bad_alloc&) {
      threw = true;
    }
    countdown = 0;
    CHECK_EQ(threw, fired);
    // If eval_impl's cleanup did not already commit and synchronize out, the
    // encoder must still hold the retained input buffer for the retry.
    if (threw && !out.is_available()) {
      CHECK_FALSE(weak_in.expired());
    }

    CHECK_EQ(sum(out).item<float>(), expected);
    synchronize();
    CHECK(weak_in.expired());
    if (!fired) {
      break;
    }
  }
}
