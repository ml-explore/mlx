// Copyright © 2023 Apple Inc.

#include <memory>
#include <stdexcept>
#include <vector>

#include "doctest/doctest.h"

#include "mlx/mlx.h"
#include "mlx/primitives.h"

using namespace mlx::core;

TEST_CASE("test eval") {
  {
    array x(1.0);
    array y(1);
    array z(true);
    eval({x, y, z});
    CHECK_EQ(x.item<float>(), 1.0);
  }

  {
    array x(1.0);
    array y = ones({2, 2});
    array z(true);
    eval({x, y, z});
    CHECK(array_equal(y, array({1.0, 1.0, 1.0, 1.0}, {2, 2})).item<bool>());
  }
}

TEST_CASE("test eval multiple") {
  auto x = ones({10, 10});
  auto y = ones({10, 10});
  eval({x, y});
  CHECK(array_equal(x, y).item<bool>());

  auto a = x + y;
  auto b = x - y;
  eval({a, b});
  CHECK(array_equal(a, full({10, 10}, 2.0f)).item<bool>());
  CHECK(array_equal(b, full({10, 10}, 0.0f)).item<bool>());

  x = ones({10, 10});
  y = ones({10, 10});
  eval(x, y);
  CHECK(array_equal(x, y).item<bool>());

  a = x + y;
  b = x - y;
  eval(a, b);
  CHECK(array_equal(a, full({10, 10}, 2.0f)).item<bool>());
  CHECK(array_equal(b, full({10, 10}, 0.0f)).item<bool>());
}

TEST_CASE("test eval with tracer when not tracing") {
  // Since we are not tracing it doesn't matter that the array flags are
  // tracers they will always be detached.
  auto x = array(1);
  x.set_tracer(true);
  CHECK(!x.is_tracer());
  eval(x);
  CHECK(!x.has_primitive());
  CHECK(x.is_available());

  x = ones({2, 3});
  x.set_tracer(true);
  eval(x);
  CHECK(!x.has_primitive());
  CHECK(x.is_available());
}

TEST_CASE("test eval graph retention when not tracing") {
  // Since we are not tracing it doesn't matter that the array flags are
  // tracers they will always be detached.
  auto x = array(1);
  x.set_tracer(true);
  auto y = array(2);
  auto z = x + y;
  eval(z);
  CHECK(!z.has_primitive());
  CHECK(z.is_available());
  CHECK_EQ(z.item<int>(), 3);

  z.set_tracer(false);
  CHECK_EQ(z.item<int>(), 3);
  CHECK(!z.has_primitive());
  CHECK(z.is_available());

  z = x + y;
  auto a = z + x;
  auto b = a + y;
  eval(b);
  CHECK(!z.has_primitive());
  CHECK(z.is_available());
  CHECK(!a.has_primitive());
  CHECK(a.is_available());
}

namespace {

struct MultiOutDonateRecord {
  std::vector<bool> donatable;
  int eval_calls{0};
  bool should_throw{false};
};

class MultiOutDonateTestPrimitive : public Primitive {
 public:
  MultiOutDonateTestPrimitive(
      Stream stream,
      std::shared_ptr<MultiOutDonateRecord> record)
      : Primitive(stream), record_(std::move(record)) {}

  void eval_cpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    run(inputs, outputs, true);
  }

  void eval_gpu(
      const std::vector<array>& inputs,
      std::vector<array>& outputs) override {
    run(inputs, outputs, false);
  }

  const char* name() const override {
    return "MultiOutDonateTestPrimitive";
  }

 private:
  void run(
      const std::vector<array>& inputs,
      std::vector<array>& outputs,
      bool is_cpu) {
    record_->eval_calls++;
    if (record_->should_throw) {
      throw std::runtime_error("intentional eval failure");
    }
    record_->donatable.resize(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
      bool can_donate = inputs[i].is_donatable();
      record_->donatable[i] = can_donate;
      if (can_donate) {
        outputs[i].copy_shared_buffer(inputs[i]);
      } else {
        outputs[i].set_data(allocator::malloc(outputs[i].nbytes()));
      }
      if (is_cpu) {
        const auto* src = inputs[i].data<float>();
        auto* dst = outputs[i].data<float>();
        for (size_t j = 0; j < outputs[i].size(); ++j) {
          dst[j] = src[j] + 1.0f;
        }
      }
    }
  }

  std::shared_ptr<MultiOutDonateRecord> record_;
};

std::vector<array> make_multiout_donate_op(
    const std::vector<array>& inputs,
    Stream stream,
    std::shared_ptr<MultiOutDonateRecord> record) {
  std::vector<Shape> shapes;
  std::vector<Dtype> dtypes;
  shapes.reserve(inputs.size());
  dtypes.reserve(inputs.size());
  for (const auto& in : inputs) {
    shapes.push_back(in.shape());
    dtypes.push_back(in.dtype());
  }
  auto prim = std::make_shared<MultiOutDonateTestPrimitive>(
      stream, std::move(record));
  return array::make_arrays(std::move(shapes), dtypes, prim, inputs);
}

} // namespace

TEST_CASE("test multi-output primitive input donation") {
  auto cpu_stream = default_stream(Device::cpu);

  // 1. Zero external aliases for N = 2 and N = 5 outputs
  for (int n : {2, 5}) {
    std::vector<array> inputs;
    std::vector<const void*> orig_ptrs;
    for (int i = 0; i < n; ++i) {
      inputs.push_back(full({16}, static_cast<float>(i + 1), float32, Device::cpu));
    }
    eval(inputs);
    for (const auto& in : inputs) {
      orig_ptrs.push_back(in.data<void>());
    }
    auto rec = std::make_shared<MultiOutDonateRecord>();
    auto outputs = make_multiout_donate_op(inputs, cpu_stream, rec);
    inputs.clear();
    eval(outputs);

    CHECK_EQ(rec->eval_calls, 1);
    REQUIRE_EQ(rec->donatable.size(), static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      CHECK(rec->donatable[i]);
      CHECK_EQ(outputs[i].data<void>(), orig_ptrs[i]);
      CHECK_EQ(outputs[i].data<float>()[0], static_cast<float>(i + 2));
    }
  }

  // 2. External handle alias blocks donation on aliased slot only
  {
    std::vector<array> inputs = {
        full({16}, 1.0f, float32, Device::cpu),
        full({16}, 2.0f, float32, Device::cpu),
        full({16}, 3.0f, float32, Device::cpu),
    };
    eval(inputs);
    std::vector<const void*> orig_ptrs = {
        inputs[0].data<void>(),
        inputs[1].data<void>(),
        inputs[2].data<void>(),
    };
    array keep_alias = inputs[0];
    auto rec = std::make_shared<MultiOutDonateRecord>();
    auto outputs = make_multiout_donate_op(inputs, cpu_stream, rec);
    inputs.clear();
    eval(outputs);

    CHECK_FALSE(rec->donatable[0]);
    CHECK(rec->donatable[1]);
    CHECK(rec->donatable[2]);
    CHECK_NE(outputs[0].data<void>(), orig_ptrs[0]);
    CHECK_EQ(outputs[1].data<void>(), orig_ptrs[1]);
    CHECK_EQ(outputs[2].data<void>(), orig_ptrs[2]);
    CHECK_EQ(keep_alias.data<float>()[0], 1.0f);
  }

  // 3. View alias sharing underlying buffer blocks donation on viewed slot
  {
    std::vector<array> inputs = {
        full({4, 4}, 1.0f, float32, Device::cpu),
        full({4, 4}, 2.0f, float32, Device::cpu),
    };
    eval(inputs);
    array view_alias = transpose(inputs[1], Device::cpu);
    eval(view_alias);
    const void* ptr0 = inputs[0].data<void>();
    const void* ptr1 = inputs[1].data<void>();
    auto rec = std::make_shared<MultiOutDonateRecord>();
    auto outputs = make_multiout_donate_op(inputs, cpu_stream, rec);
    inputs.clear();
    eval(outputs);

    CHECK(rec->donatable[0]);
    CHECK_FALSE(rec->donatable[1]);
    CHECK_EQ(outputs[0].data<void>(), ptr0);
    CHECK_NE(outputs[1].data<void>(), ptr1);
    CHECK_EQ(view_alias.data<float>()[0], 2.0f);
  }

  // 4. Partial evaluation donates once and detaches all siblings atomically
  {
    std::vector<array> inputs = {
        full({16}, 4.0f, float32, Device::cpu),
        full({16}, 5.0f, float32, Device::cpu),
        full({16}, 6.0f, float32, Device::cpu),
    };
    eval(inputs);
    std::vector<const void*> orig_ptrs = {
        inputs[0].data<void>(),
        inputs[1].data<void>(),
        inputs[2].data<void>(),
    };
    auto rec = std::make_shared<MultiOutDonateRecord>();
    auto outputs = make_multiout_donate_op(inputs, cpu_stream, rec);
    inputs.clear();

    eval(outputs[2]);
    CHECK_EQ(rec->eval_calls, 1);
    CHECK(outputs[0].is_available());
    CHECK_FALSE(outputs[0].has_primitive());
    for (int i = 0; i < 3; ++i) {
      CHECK(rec->donatable[i]);
      CHECK_EQ(outputs[i].data<void>(), orig_ptrs[i]);
    }
    eval(outputs[0]);
    CHECK_EQ(rec->eval_calls, 1);
  }

  // 5. Exception safety: failed eval restores sibling inputs for later retry
  {
    std::vector<array> inputs = {
        full({16}, 7.0f, float32, Device::cpu),
        full({16}, 8.0f, float32, Device::cpu),
    };
    eval(inputs);
    const void* ptr0 = inputs[0].data<void>();
    const void* ptr1 = inputs[1].data<void>();
    auto rec = std::make_shared<MultiOutDonateRecord>();
    rec->should_throw = true;
    auto outputs = make_multiout_donate_op(inputs, cpu_stream, rec);
    inputs.clear();

    CHECK_THROWS_AS(eval(outputs), std::runtime_error);
    CHECK_EQ(outputs[0].inputs().size(), 2);
    CHECK_EQ(outputs[1].inputs().size(), 2);

    rec->should_throw = false;
    eval(outputs);
    CHECK_EQ(rec->eval_calls, 2);
    CHECK(rec->donatable[0]);
    CHECK(rec->donatable[1]);
    CHECK_EQ(outputs[0].data<void>(), ptr0);
    CHECK_EQ(outputs[1].data<void>(), ptr1);
  }

  // 6. GPU path check when GPU is the active default device
  if (default_device() == Device::gpu) {
    auto gpu_stream = default_stream(Device::gpu);
    std::vector<array> inputs = {
        full({16}, 1.0f, float32, Device::gpu),
        full({16}, 2.0f, float32, Device::gpu),
    };
    eval(inputs);
    const void* ptr0 = inputs[0].data<void>();
    const void* ptr1 = inputs[1].data<void>();
    auto rec = std::make_shared<MultiOutDonateRecord>();
    auto outputs = make_multiout_donate_op(inputs, gpu_stream, rec);
    inputs.clear();
    eval(outputs);

    CHECK(rec->donatable[0]);
    CHECK(rec->donatable[1]);
    CHECK_EQ(outputs[0].data<void>(), ptr0);
    CHECK_EQ(outputs[1].data<void>(), ptr1);
  }
}
