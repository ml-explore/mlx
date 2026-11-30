// Copyright © 2023-2024 Apple Inc.

// Required for using M_SQRT2 in MSVC.
#define _USE_MATH_DEFINES

#include "doctest/doctest.h"

#include <cmath>
#include <limits>
#include <unordered_set>

#include "mlx/config.h"
#include "mlx/mlx.h"
#include "mlx/primitives.h"

using namespace mlx::core;

std::vector<array> simple_fun(const std::vector<array>& inputs) {
  return std::vector<array>{inputs[0] + inputs[1]};
}

TEST_CASE("test simple compile") {
  auto compfn = compile(simple_fun);
  auto out = compfn({array(1.0f), array(2.0f)})[0];
  CHECK_EQ(out.item<float>(), 3.0f);

  out = compfn({array(1.0f), array(2.0f)})[0];
  CHECK_EQ(out.item<float>(), 3.0f);

  // Change the shapes
  out = compfn({array({1.0f, 2.0f}), array(2.0f)})[0];
  CHECK(array_equal(out, array({3.0f, 4.0f})).item<bool>());

  out = compfn({array(2.0f), array({1.0f, 2.0f})})[0];
  CHECK(array_equal(out, array({3.0f, 4.0f})).item<bool>());

  // Change the types
  out = compfn({array(2, int32), array({1.0f, 2.0f})})[0];
  CHECK(array_equal(out, array({3.0f, 4.0f})).item<bool>());

  out = compfn({array(2.0f), array({1, 2}, int32)})[0];
  CHECK(array_equal(out, array({3.0f, 4.0f})).item<bool>());
}

std::vector<array> grad_fun(const std::vector<array>& inputs) {
  auto loss = [](std::vector<array> ins) { return exp(ins[0] + ins[1]); };
  return grad(loss, {0, 1})(inputs);
}

TEST_CASE("test compile with grad") {
  auto x = array(1.0f);
  auto y = array(1.0f);
  auto grads_expected = grad_fun({x, y});
  auto grads_compile = compile(grad_fun)({x, y});
  CHECK(allclose(grads_compile[0], grads_expected[0]).item<bool>());
  CHECK(allclose(grads_compile[1], grads_expected[1]).item<bool>());
}

TEST_CASE("test compile inputs with primitive") {
  auto [k1, k2] = random::split(random::key(0));
  auto x = random::uniform({5, 5}, k1);
  auto y = random::uniform({5, 5}, k2);
  auto expected = simple_fun({x, y})[0];

  x = random::uniform({5, 5}, k1);
  y = random::uniform({5, 5}, k2);
  auto out = compile(simple_fun)({x, y})[0];
  CHECK(array_equal(expected, out).item<bool>());

  // Same thing twice
  out = compile(simple_fun)({x, y})[0];
  CHECK(array_equal(expected, out).item<bool>());
}

std::vector<array> fun_creats_array(const std::vector<array>& inputs) {
  return {inputs[0] + array(1.0f)};
}

TEST_CASE("test compile with created array") {
  auto cfun = compile(fun_creats_array);
  auto out = cfun({array(2.0f)});
  CHECK_EQ(out[0].item<float>(), 3.0f);

  // Try again
  out = cfun({array(2.0f)});
  CHECK_EQ(out[0].item<float>(), 3.0f);
}

std::vector<array> inner_fun(const std::vector<array>& inputs) {
  return {array(2) * inputs[0]};
}

std::vector<array> outer_fun(const std::vector<array>& inputs) {
  auto x = inputs[0] + inputs[1];
  auto y = compile(inner_fun)({x})[0];
  return {x + y};
}

TEST_CASE("test nested compile") {
  auto cfun = compile(outer_fun);
  auto out = cfun({array(1), array(2)})[0];
  CHECK_EQ(out.item<int>(), 9);

  // Try again
  out = cfun({array(1), array(2)})[0];
  CHECK_EQ(out.item<int>(), 9);
}

TEST_CASE("test enable and disable compile") {
  CHECK_THROWS(compile(nullptr));
  disable_compile();
  compile(nullptr);
  enable_compile();
  CHECK_THROWS(compile(nullptr));
}

std::vector<array> nan_const_fun(const std::vector<array>& inputs) {
  auto nan = array(std::numeric_limits<float>::quiet_NaN());
  return {where(greater(inputs[0], array(0.0f)), inputs[0], nan)};
}

std::vector<array> neg_inf_const_fun(const std::vector<array>& inputs) {
  auto inf = array(-std::numeric_limits<float>::infinity());
  return {where(greater(inputs[0], array(0.0f)), inputs[0], inf)};
}

TEST_CASE("test compile with non-finite constants") {
  // Regression test: baking a non-finite scalar constant (NaN / infinity) into
  // a fused compiled kernel used to stream a bare token (e.g. `nan`) into the
  // generated kernel source, which is not a valid identifier and broke
  // compilation (notably on the Metal backend).
  auto out = compile(nan_const_fun)({array({1.0f, -1.0f})})[0];
  eval(out);
  CHECK_EQ(out.shape(), Shape{2});
  CHECK_EQ(out.data<float>()[0], 1.0f);
  CHECK(std::isnan(out.data<float>()[1]));

  out = compile(neg_inf_const_fun)({array({1.0f, -1.0f})})[0];
  eval(out);
  CHECK_EQ(out.data<float>()[0], 1.0f);
  CHECK(std::isinf(out.data<float>()[1]));
  CHECK_LT(out.data<float>()[1], 0.0f);
}

auto add_scalars(const std::vector<array>&) {
  auto a = array(-1.0f);
  auto b = array(-1.0f);
  return std::vector<array>{abs(a), abs(b)};
};

auto max_scalars(const std::vector<array>&) {
  auto a = array({-1.0f, 2.0f});
  auto b = maximum(a, array(0.0f));
  auto c = maximum(-a, array(0.0f));
  auto d = b + c;
  return std::vector<array>{b, c, d};
};

TEST_CASE("test simplify scalars") {
  set_compile_mode(CompileMode::no_fuse);
  {
    auto cfun = compile(add_scalars);
    auto out = cfun({});
    auto c = out[0];
    auto d = out[1];
    CHECK(c.inputs()[0].id() == d.inputs()[0].id());
  }

  {
    auto a = array({-1.0f, 2.0f});
    auto out = compile(max_scalars)({a});
    auto b = out[0];
    auto c = out[1];
    auto d = out[2];
    CHECK(b.inputs()[1].id() == c.inputs()[1].id());
  }
  set_compile_mode(CompileMode::enabled);
}

auto exp_two(const std::vector<array>& inputs) {
  auto a = inputs[0];
  return std::vector<array>{exp(a) + exp(a)};
};

TEST_CASE("test simplify") {
  set_compile_mode(CompileMode::no_fuse);
  auto a = array({1.0f, 2.0f});
  auto b = compile(exp_two)({a})[0];
  CHECK(b.inputs()[0].id() == b.inputs()[1].id());
  set_compile_mode(CompileMode::enabled);
}

TEST_CASE("test simplify noops") {
  set_compile_mode(CompileMode::no_fuse);
  auto a = array({1.0f, 2.0f});
  auto fun = [](const std::vector<array>& inputs) -> std::vector<array> {
    return {copy(stop_gradient(exp(stop_gradient(inputs[0]))))};
  };
  auto b = compile(fun)({a})[0];
  CHECK(b.inputs()[0].id() == a.id());
  set_compile_mode(CompileMode::enabled);
}

auto add_diff(const std::vector<array>& inputs) {
  auto a = inputs[0];
  return std::vector<array>{cos(a) + sin(a)};
};

TEST_CASE("test no simplify") {
  set_compile_mode(CompileMode::no_fuse);
  auto a = array({1.0f, 2.0f});
  auto b = compile(add_diff)({a})[0];
  CHECK(b.inputs()[0].id() != b.inputs()[1].id());
  set_compile_mode(CompileMode::enabled);
}

auto multi_one(const std::vector<array>&) {
  auto a = array(1.0);
  auto b = array(2.0);
  auto c = divmod(a, b);
  auto d = divmod(a, b);
  auto e = c[0] + d[0];
  auto f = c[1] + d[1];
  return std::vector<array>{e, f};
}

auto multi_two(const std::vector<array>&) {
  auto a = array(1.0);
  auto b = array(1.0);
  return divmod(a, b);
}

auto multi_three(const std::vector<array>&) {
  auto a = array(1.0);
  auto b = array(2.0);
  auto c = divmod(a, b);
  auto d = divmod(a, b);
  auto e = stack({c[0], c[1], d[0], d[1]});
  return std::vector<array>{e};
}

TEST_CASE("test simplify multi output") {
  set_compile_mode(CompileMode::no_fuse);
  {
    auto out = compile(multi_one)({});
    auto e = out[0];
    auto f = out[1];
    CHECK_EQ(e.inputs()[0].id(), e.inputs()[1].id());
    CHECK_EQ(f.inputs()[0].id(), f.inputs()[1].id());
  }

  {
    auto c = compile(multi_two)({});
    CHECK_EQ(c[0].inputs()[0].id(), c[0].inputs()[1].id());
    CHECK_EQ(c[0].inputs()[0].id(), c[1].inputs()[0].id());
    CHECK_EQ(c[1].inputs()[0].id(), c[1].inputs()[1].id());
  }

  // Make sure the output order of multi-output primitives
  // is respected in simplification
  {
    auto e = compile(multi_three)({})[0];
    CHECK_EQ(e.inputs().size(), 4);
    CHECK_EQ(e.inputs().at(0).id(), e.inputs().at(2).id());
    CHECK_EQ(e.inputs().at(1).id(), e.inputs().at(3).id());
    CHECK(array_equal(e, array({0.0f, 1.0f, 0.0f, 1.0f})).item<bool>());
  }
  set_compile_mode(CompileMode::enabled);
}

// No fusion
auto unary_fused_0(const std::vector<array>& inputs) {
  return std::vector<array>{exp(inputs[0])};
}

// All compilable
auto unary_fused_1(const std::vector<array>& inputs) {
  return std::vector<array>{abs(negative(exp(inputs[0])))};
}

auto unary_fused_1_copy(const std::vector<array>& inputs) {
  return std::vector<array>{abs(negative(exp(inputs[0])))};
}

auto unary_fused_1_diff(const std::vector<array>& inputs) {
  return std::vector<array>{abs(exp(negative(inputs[0])))};
}

// Output into un-compilable primitive
auto unary_fused_2(const std::vector<array>& inputs) {
  return std::vector<array>{sum(abs(negative(exp(inputs[0]))), true)};
}

// Input from un-compilable primitive
auto unary_fused_3(const std::vector<array>& inputs) {
  return std::vector<array>{exp(abs(negative(sum(inputs[0], true))))};
}

TEST_CASE("test compile unary fused") {
  // NB: some of these tests are brittle and may need to be
  // updated if we change compile conditions
  {
    auto cfun = compile(unary_fused_0);
    auto x = array(2.0);
    auto out = cfun({x})[0];

    auto& p = out.primitive();
    CHECK_EQ(typeid(p), typeid(Exp));
    CHECK_EQ(out.inputs()[0].id(), x.id());
  }

  {
    auto cfun = compile(unary_fused_1);
    auto x = array(2.0);
    auto out = cfun({x})[0];

    auto& p = out.primitive();
    CHECK_EQ(typeid(p), typeid(Compiled));
    CHECK_EQ(out.inputs()[0].id(), x.id());

    auto expected_out = unary_fused_1({array(2.0)})[0];
    CHECK(allclose(out, expected_out).item<bool>());
  }

  {
    auto cfun = compile(unary_fused_2);
    auto x = array({1.0, 2.0});
    auto out = cfun({x});
    CHECK_EQ(out.size(), 1);

    auto& p = out[0].primitive();
    // NB: this test is brittle, will need to update
    // it if we change compile conditions
    CHECK_EQ(typeid(p), typeid(Reduce));
    auto cout = out[0].inputs()[0];
    auto& cp = cout.primitive();
    CHECK_EQ(typeid(cp), typeid(Compiled));
    CHECK_EQ(cout.inputs()[0].id(), x.id());
  }

  {
    auto cfun = compile(unary_fused_3);
    auto x = array({1.0, 2.0});
    auto out = cfun({x});

    auto& p = out[0].primitive();
    CHECK_EQ(typeid(p), typeid(Compiled));
    auto sout = out[0].inputs()[0];
    CHECK_EQ(out[0].inputs().size(), 1);
    auto& sp = sout.primitive();
    CHECK_EQ(typeid(sp), typeid(Reduce));
    CHECK_EQ(sout.inputs()[0].id(), x.id());
  }

  // Is equivalent works
  {
    auto out1 = compile(unary_fused_1)({array(1.0)});
    auto out2 = compile(unary_fused_1_copy)({array(1.0)});
    CHECK(out1[0].primitive().is_equivalent(out2[0].primitive()));
    auto out3 = compile(unary_fused_1_diff)({array(1.0)});
    CHECK(!out1[0].primitive().is_equivalent(out3[0].primitive()));
  }
}

// All compilable
auto binary_fused_0(const std::vector<array>& inputs) {
  return std::vector<array>{inputs[0] + inputs[1]};
}

// Binary into unary
auto binary_fused_1(const std::vector<array>& inputs) {
  return std::vector<array>{abs(inputs[0] + inputs[1])};
}

// Binary into binary
auto binary_fused_2(const std::vector<array>& inputs) {
  auto x = inputs[0] + inputs[1];
  return std::vector<array>{x + inputs[0]};
}

// Binary into unary into un-compilable
auto binary_fused_3(const std::vector<array>& inputs) {
  return std::vector<array>{sum(abs(inputs[0] + inputs[1]), true)};
}

TEST_CASE("test compile binary fused") {
  {
    auto cfun = compile(binary_fused_0);
    auto x = array(2.0);
    auto y = array(2.0);
    auto out = cfun({x, y})[0];

    auto& p = out.primitive();
    CHECK_EQ(typeid(p), typeid(Add));
    CHECK_EQ(out.inputs()[0].id(), x.id());
  }

  {
    auto cfun = compile(binary_fused_1);
    auto x = array(2.0);
    auto y = array(2.0);
    auto out = cfun({x, y})[0];

    auto& p = out.primitive();
    CHECK_EQ(typeid(p), typeid(Compiled));
    CHECK_EQ(out.inputs()[0].id(), x.id());
    CHECK_EQ(out.inputs()[1].id(), y.id());

    auto expected_out = binary_fused_1({x, y})[0];
    CHECK_EQ(out.item<float>(), expected_out.item<float>());
  }

  {
    auto cfun = compile(binary_fused_2);
    auto x = array(2.0);
    auto y = array(2.0);
    auto out = cfun({x, y})[0];

    auto& p = out.primitive();
    CHECK_EQ(typeid(p), typeid(Compiled));
    CHECK_EQ(out.inputs()[0].id(), x.id());
    CHECK_EQ(out.inputs()[1].id(), y.id());
  }

  {
    auto cfun = compile(binary_fused_3);
    auto x = array({1.0, 2.0});
    auto y = array({1.0, 2.0});
    auto out = cfun({x, y})[0];

    auto& p = out.primitive();
    CHECK_EQ(typeid(p), typeid(Reduce));

    auto cout = out.inputs()[0];
    auto& cp = cout.primitive();
    CHECK_EQ(typeid(cp), typeid(Compiled));
    CHECK_EQ(cout.inputs()[0].id(), x.id());
    CHECK_EQ(cout.inputs()[1].id(), y.id());
  }
}

auto gelu_1(const std::vector<array>& inputs) {
  auto& x = inputs[0];
  auto out = x * (1.0f + erf(x / M_SQRT2)) / 2.0f;
  return std::vector<array>{out};
}

TEST_CASE("test compile gelu") {
  {
    auto cfun = compile(gelu_1);
    auto x = array(1.0);
    auto out = cfun({x})[0];
    auto& p = out.primitive();
    CHECK_EQ(typeid(p), typeid(Compiled));
    CHECK_EQ(out.inputs().size(), 4);
    for (auto& in : out.inputs()) {
      CHECK(in.inputs().empty());
    }
    auto expected_out = gelu_1({x})[0];
    CHECK(allclose(out, expected_out).item<bool>());
  }

  {
    auto cfun = compile(gelu_1);
    auto x = array({1.0, 0.5});
    auto out = cfun({x})[0];
    auto& p = out.primitive();
    CHECK_EQ(typeid(p), typeid(Compiled));
    CHECK_EQ(out.inputs().size(), 4);
    for (auto& in : out.inputs()) {
      CHECK(in.inputs().empty());
    }

    auto expected_out = gelu_1({x})[0];
    CHECK(allclose(out, expected_out).item<bool>());
  }
}

// Uncompilable input outside fused tape
auto unary_with_two_outputs(const std::vector<array>& inputs) {
  auto x = exp(inputs[0]);
  return std::vector<array>{exp(x), sum(x, true)};
}

auto uncompilable_inputs(const std::vector<array>& inputs) {
  auto& x = inputs[0];
  auto& y = inputs[1];
  return std::vector<array>{x * abs(exp(y)), sum(x, true)};
}

auto uncompilable_inputs_order_matters(const std::vector<array>& inputs) {
  auto& x = inputs[0];
  auto& y = inputs[1];
  return std::vector<array>{x / abs(exp(y)), sum(x, true)};
}

TEST_CASE("test compile tape with outside parents") {
  {
    auto cfun = compile(unary_with_two_outputs);
    auto x = array({2.0, 2.0});
    auto out = cfun({x});

    auto& p1 = out[0].primitive();
    CHECK_EQ(typeid(p1), typeid(Exp));
    auto& p2 = out[1].primitive();
    CHECK_EQ(typeid(p2), typeid(Reduce));
  }

  {
    auto cfun = compile(uncompilable_inputs);
    auto x = array({2.0, 2.0});
    auto y = array({1.6, 0.6});
    auto outs = cfun({x, y});

    auto& p1 = outs[0].primitive();
    CHECK_EQ(typeid(p1), typeid(Compiled));
    auto& p2 = outs[1].primitive();
    CHECK_EQ(typeid(p2), typeid(Reduce));
    CHECK_EQ(outs[0].inputs().size(), 2);

    auto expected_outs = uncompilable_inputs({x, y});
    CHECK(allclose(outs[0], expected_outs[0]).item<bool>());
    CHECK(allclose(outs[1], expected_outs[1]).item<bool>());
  }

  {
    auto cfun = compile(uncompilable_inputs_order_matters);
    auto x = array({2.0, 2.0});
    auto y = array({1.6, 0.6});
    auto outs = cfun({x, y});

    auto& p1 = outs[0].primitive();
    CHECK_EQ(typeid(p1), typeid(Compiled));
    auto& p2 = outs[1].primitive();
    CHECK_EQ(typeid(p2), typeid(Reduce));
    CHECK_EQ(outs[0].inputs().size(), 2);

    auto expected_outs = uncompilable_inputs_order_matters({x, y});
    CHECK(allclose(outs[0], expected_outs[0]).item<bool>());
    CHECK(allclose(outs[1], expected_outs[1]).item<bool>());
  }
}

auto compile_across_streams(const std::vector<array>& inputs) {
  auto s2 = new_stream(default_device());
  auto x = exp(abs(inputs[0]));
  auto y = exp(abs(x, s2), s2);
  return std::vector<array>{y};
}

TEST_CASE("test compile across streams") {
  auto cfun = compile(compile_across_streams);
  auto x = array({2.0f});
  auto out = cfun({x})[0];
  auto& p1 = out.primitive();
  CHECK_EQ(typeid(p1), typeid(Compiled));
  CHECK_EQ(out.inputs().size(), 1);
  auto child = out.inputs()[0];
  auto& p2 = child.primitive();
  CHECK_EQ(typeid(p2), typeid(Compiled));
  CHECK_EQ(child.inputs()[0].id(), x.id());
}

auto unary_compile_outputs(const std::vector<array>& inputs) {
  auto x = abs(inputs[0]);
  auto y = square(x);
  return std::vector<array>{x, y};
}

auto binary_compile_outputs(const std::vector<array>& inputs) {
  auto x = inputs[0];
  auto y = inputs[1];
  x = x + y;
  y = x + y;
  return std::vector<array>{x, y};
}

TEST_CASE("test compile internal output") {
  {
    auto cfun = compile(unary_compile_outputs);
    auto x = array({3, -2});
    auto outs = cfun({x});
    auto& p1 = outs[0].primitive();
    CHECK_EQ(typeid(p1), typeid(Compiled));
    auto& p2 = outs[1].primitive();
    CHECK_EQ(typeid(p2), typeid(Compiled));
    CHECK_EQ(outs[0].siblings()[0].id(), outs[1].id());
    auto expected_outs = unary_compile_outputs({x});
    CHECK(array_equal(outs[0], expected_outs[0]).item<bool>());
    CHECK(array_equal(outs[1], expected_outs[1]).item<bool>());
  }

  {
    auto cfun = compile(binary_compile_outputs);
    auto x = array({3, -2});
    auto y = array({1, -1});
    auto outs = cfun({x, y});
    auto& p1 = outs[0].primitive();
    CHECK_EQ(typeid(p1), typeid(Compiled));
    auto& p2 = outs[1].primitive();
    CHECK_EQ(typeid(p2), typeid(Compiled));
    auto expected_outs = binary_compile_outputs({x, y});
    CHECK(array_equal(outs[0], expected_outs[0]).item<bool>());
    CHECK(array_equal(outs[1], expected_outs[1]).item<bool>());
  }
}

auto deep_unary_compile(const std::vector<array>& inputs) {
  auto x = inputs[0];
  for (int i = 0; i < 10; ++i) {
    x = cos(sin(x));
  }
  return std::vector<array>{x};
}

TEST_CASE("test compile deep graph") {
  auto cfun = compile(deep_unary_compile);
  auto x = array({3.0f, -2.0f});
  auto out = cfun({x})[0];
  auto expected_out = deep_unary_compile({x})[0];
  CHECK(allclose(out, expected_out).item<bool>());
}

auto repeat_input_to_compiled(const std::vector<array>& inputs) {
  auto x = abs(exp(inputs[0]));
  auto y = abs(exp(sum(x)));
  return std::vector<array>{x + y};
}

TEST_CASE("test compile repeat input") {
  auto cfun = compile(repeat_input_to_compiled);
  auto x = array({3.0f, -2.0f});
  auto out = cfun({x})[0];
  auto expected_out = repeat_input_to_compiled({x})[0];
  CHECK(allclose(out, expected_out).item<bool>());
}

auto compile_unary_inner(const std::vector<array>& inputs) {
  auto x = inputs[0];
  return std::vector<array>{exp(exp(x))};
}

auto compile_unary_outer(const std::vector<array>& inputs) {
  auto cfun = compile(compile_unary_inner);
  return cfun(cfun(inputs));
}

TEST_CASE("test compile compiled function") {
  auto cfun = compile(compile_unary_outer);
  auto x = array({1.0f});
  auto out = cfun({x})[0];
  auto& p = out.primitive();
  CHECK_EQ(typeid(p), typeid(Compiled));
  CHECK_EQ(out.inputs()[0].id(), x.id());
}

auto grad_unary_compiled(const std::vector<array>& inputs) {
  auto gradfn = value_and_grad(compile(compile_unary_inner));
  auto [out, grad] = gradfn(inputs);
  return std::vector{out[0], grad[0]};
}

TEST_CASE("test transform compiled function") {
  auto cfun = compile(grad_unary_compiled);
  auto x = array(1.0f);
  auto outs = cfun({x});
  auto& p = outs[0].primitive();
  CHECK_EQ(typeid(p), typeid(Compiled));
  CHECK_EQ(outs[0].siblings()[0].id(), outs[1].id());
  CHECK(!outs[0].inputs()[0].has_primitive());
  CHECK(!outs[0].inputs()[1].has_primitive());
}

TEST_CASE("test fusion kernel reuse") {
  auto cfun = compile(gelu_1);
  auto x = array({2.0f, -2.0f});
  auto y = cfun({x})[0];
  auto p = std::dynamic_pointer_cast<Compiled>(y.primitive_ptr());
  eval(y);

  std::string lib_name = p->lib_name();
  CHECK(!lib_name.empty());

  x = astype(reshape(arange(10), {2, 5}), float32);
  auto z = cfun({x})[0];
  auto pz = std::dynamic_pointer_cast<Compiled>(z.primitive_ptr());
  eval(z);

  std::string lib_name_z = pz->lib_name();
  CHECK(!lib_name_z.empty());

  CHECK_EQ(lib_name, lib_name_z);
}

auto add3(const std::vector<array>& xs) {
  return std::vector<array>{xs[0] + xs[0] + xs[0]};
}

TEST_CASE("test fusion types") {
  auto cfun = compile(add3);
  auto x = array({2.0f, -2.0f});
  auto y = cfun({x})[0];
  auto p = std::dynamic_pointer_cast<Compiled>(y.primitive_ptr());
  eval(y);

  std::string lib_name = p->lib_name();
  CHECK(!lib_name.empty());

  x = array({2, -2}, int32);
  auto z = cfun({x})[0];
  auto pz = std::dynamic_pointer_cast<Compiled>(z.primitive_ptr());
  eval(z);

  std::string lib_name_z = pz->lib_name();
  CHECK(!lib_name_z.empty());
}

auto compile_shapeless_not_ok(const std::vector<array>& inputs) {
  auto x = reshape(inputs[0], {2, 2});
  return std::vector<array>{x};
}

auto compile_shapeless_ok(const std::vector<array>& inputs) {
  auto x = inputs[0] + array({2});
  return std::vector<array>{x};
}

TEST_CASE("test shapeless compile") {
  {
    auto cfun = compile(compile_shapeless_not_ok, /* shapeless */ true);
    cfun({array({1, 2, 3, 4})});
    CHECK_THROWS(cfun({array({1, 2, 3, 4, 5})}));
  }

  {
    auto cfun = compile(compile_shapeless_ok, /* shapeless */ true);
    auto out = cfun({array({1, 2})})[0];
    auto out2 = cfun({array({1, 2, 3, 4})})[0];

    // Not making a new constant array since no recompile,
    // hence the ids should be the same
    CHECK_EQ(out.inputs()[1].id(), out2.inputs()[1].id());
    CHECK(array_equal(out2, array({3, 4, 5, 6})).item<bool>());

    // Recompile since type changes
    out2 = cfun({array({1.0, 2.0})})[0];
    CHECK_NE(out.inputs()[1].id(), out2.inputs()[1].id());

    // Recompile since ndim changes
    out2 = cfun({array({1.0, 2.0}, {1, 2})})[0];
    CHECK_NE(out.inputs()[1].id(), out2.inputs()[1].id());
  }

  // Shapeless reduction where reduced axes become size 1 at runtime
  {
    auto sum_axis0 = [](const std::vector<array>& inputs) {
      return std::vector<array>{sum(inputs[0], 0)};
    };
    auto csum = compile(sum_axis0, /* shapeless */ true);
    auto x4 = reshape(arange(32.0f), {4, 8});
    CHECK(array_equal(csum({x4})[0], sum(x4, 0)).item<bool>());

    // Contiguous singleton reduction axis
    auto x1 = reshape(arange(8.0f), {1, 8});
    auto y1 = csum({x1})[0];
    eval(y1);
    CHECK_EQ(y1.shape(), Shape{8});
    CHECK(array_equal(y1, sum(x1, 0)).item<bool>());

    // Non-contiguous (strided) singleton reduction axis
    auto x1_strided =
        slice(reshape(arange(16.0f), {1, 16}), {0, 0}, {1, 16}, {1, 2});
    auto y1_strided = csum({x1_strided})[0];
    eval(y1_strided);
    CHECK_EQ(y1_strided.shape(), Shape{8});
    CHECK(array_equal(y1_strided, sum(x1_strided, 0)).item<bool>());

    // Dtype-changing reductions (bool -> int32 sum, float -0.0f -> bool all)
    auto x_bool4 = ones({4, 4}, bool_);
    auto x_bool1 = array({true, false, true, false}, {1, 4});
    CHECK(array_equal(csum({x_bool4})[0], sum(x_bool4, 0)).item<bool>());
    auto yb = csum({x_bool1})[0];
    eval(yb);
    CHECK_EQ(yb.dtype(), int32);
    CHECK(array_equal(yb, array({1, 0, 1, 0}, int32)).item<bool>());

    auto all_axis0 = [](const std::vector<array>& inputs) {
      return std::vector<array>{all(inputs[0], 0)};
    };
    auto call = compile(all_axis0, /* shapeless */ true);
    auto out_all3 = call({ones({3, 2}, float32)})[0];
    CHECK(array_equal(out_all3, array({true, true})).item<bool>());
    auto x_neg_zero = array({-0.0f, 2.0f}, {1, 2});
    auto yall = call({x_neg_zero})[0];
    eval(yall);
    CHECK_EQ(yall.dtype(), bool_);
    CHECK(array_equal(yall, array({false, true})).item<bool>());
  }
}

auto compile_broadcast_add(const std::vector<array>& inputs) {
  auto b = zeros({8, 8});
  return std::vector<array>{inputs[0] + b};
}

TEST_CASE("test compile strides") {
  {
    auto cfun = compile(compile_broadcast_add);
    auto a = zeros({1, 8, 8});
    auto out = cfun({a})[0];
    eval(out);
    CHECK_EQ(out.strides().size(), 3);
  }
}

TEST_CASE("test compile change streams") {
  auto cfun = compile(simple_fun);
  auto out = cfun({array(1.0f), array(2.0f)})[0];
  CHECK_EQ(out.primitive().stream(), default_stream(default_device()));

  auto s = new_stream(default_device());
  StreamContext sctx(s);
  out = cfun({array(1.0f), array(2.0f)})[0];
  CHECK_EQ(out.primitive().stream(), s);
}

TEST_CASE("test compile lambda") {
  auto fun = [](const std::vector<array>& inputs) {
    return std::vector<array>{abs(inputs[0])};
  };

  auto out = compile(fun)({array(-1)});
  CHECK_EQ(out[0].item<int>(), 1);

  decltype(compile(nullptr)) c_local_fun;
  {
    auto local_fun = [](const std::vector<array>& inputs) {
      return std::vector<array>{abs(inputs[0])};
    };
    c_local_fun = compile(local_fun);
  }

  // This is ok even though local_fun is out of scope
  out = c_local_fun({array(-1)});
  CHECK_EQ(out[0].item<int>(), 1);

  {
    int x = 2;
    auto local_fun = [x](const std::vector<array>& inputs) {
      return std::vector<array>{inputs[0] + x};
    };
    c_local_fun = compile(local_fun);
  }
  // Also ok even though local_fun is out of scope.
  out = c_local_fun({array(0)});
  CHECK_EQ(out[0].item<int>(), 2);

  int x = 2;
  auto fun_with_capture = [&x](const std::vector<array>& inputs) {
    return std::vector<array>{inputs[0] + x};
  };
  auto cfun = compile(fun_with_capture);
  out = cfun({array(0)});
  CHECK_EQ(out[0].item<int>(), 2);

  // Doesn't recompile
  x = 3;
  out = cfun({array(0)});
  CHECK_EQ(out[0].item<int>(), 2);

  // Recompiles
  auto cfun2 = compile(fun_with_capture);
  out = cfun2({array(0)});
  CHECK_EQ(out[0].item<int>(), 3);
}

TEST_CASE("test compile with no-ops") {
  auto fun = [](const std::vector<array>& inputs) {
    return std::vector<array>{abs(stop_gradient(abs(inputs[0])))};
  };
  auto in = array(1.0);
  auto out = compile(fun)({in})[0];
  CHECK_EQ(out.inputs()[0].id(), in.id());
}

TEST_CASE("test compile random bits") {
  auto fun = [](const std::vector<array>& inputs) {
    auto key = inputs[0];
    auto a = random::bits({32, 32}, 4, key);
    auto b = random::bits({32, 32}, 2, key);
    return std::vector<array>{a + b};
  };
  auto in = random::key(0);
  auto expected = fun({in})[0];
  auto out = compile(fun)({in})[0];
  CHECK(array_equal(out, expected).item<bool>());
}

TEST_CASE("test compile throwing first trace does not poison cache") {
  // A nullary function whose first trace raises. Without rolling the cache
  // entry back, the second call with matching (empty) inputs would hit a
  // half-filled entry, skip tracing, and silently return empty outputs.
  bool should_throw = true;
  auto fun = [&should_throw](const std::vector<array>& inputs) {
    if (should_throw) {
      throw std::runtime_error("trace failure");
    }
    return std::vector<array>{array(1.0f) + array(2.0f)};
  };

  auto cfun = compile(fun);

  // First call: the trace raises and must propagate.
  CHECK_THROWS_AS(cfun({}), std::runtime_error);

  // Second call: still raising. It must re-trace and raise again rather than
  // return an empty result from a poisoned cache entry.
  CHECK_THROWS_AS(cfun({}), std::runtime_error);

  // Once the function stops raising, a retry must trace cleanly and succeed.
  should_throw = false;
  auto out = cfun({});
  REQUIRE_EQ(out.size(), 1);
  CHECK_EQ(out[0].item<float>(), 3.0f);
}

// Horizontal fusion tests
// Three siblings that read x and y
auto siblings_with_shared_input(const std::vector<array>& inputs) {
  auto x = inputs[0];
  auto y = inputs[1];
  return std::vector<array>{exp(x) + y, sin(x) * y, cos(x) - y};
}

// The backward of silu: y and dx both read x and compute sigmoid(x)
auto silu_backward(const std::vector<array>& inputs) {
  auto silu = [](const std::vector<array>& in) {
    return std::vector<array>{in[0] * sigmoid(in[0])};
  };
  auto [y, dx] = vjp(silu, {inputs[0]}, {inputs[1]});
  return std::vector<array>{y[0], dx[0]};
}

// tanh(x) and x + z both read x, and a path through cumsum, which is not
// fusable, connects them
auto siblings_with_a_path(const std::vector<array>& inputs) {
  auto x = inputs[0];
  return std::vector<array>{x + cumsum(tanh(x), -1)};
}

// Two siblings read sigmoid(a). One output goes to a matmul, the other is
// returned, so they are at different levels
auto siblings_at_two_levels(const std::vector<array>& inputs) {
  auto s = sigmoid(inputs[0]);
  return std::vector<array>{
      matmul(exp(s * inputs[1]), inputs[3]), log(s * inputs[2])};
}

// The same graph at a different address, so that compile traces it again
auto siblings_at_two_levels_again(const std::vector<array>& inputs) {
  return siblings_at_two_levels(inputs);
}

// RMSNorm that also returns rstd, which has the shape [N, 1]
auto norm_with_rstd(const std::vector<array>& inputs) {
  auto x = inputs[0];
  auto rstd = rsqrt(mean(x * x, -1, true) + 1e-5f);
  return std::vector<array>{x * rstd, rstd};
}

// RMSNorm that returns only the result
auto norm_without_rstd(const std::vector<array>& inputs) {
  return std::vector<array>{norm_with_rstd(inputs)[0]};
}

// Two pairs of siblings: each pair can merge, but after both merges each
// kernel reads an output of the other (cycle between kerenls is not allowed)
auto crossing_siblings(const std::vector<array>& inputs) {
  auto x = exp(inputs[0]);
  auto y = exp(inputs[1]);
  auto p = sin(inputs[1]);
  auto m = cos(inputs[0]);
  return std::vector<array>{x, y, x * p, y * m, cumsum(p, 0), cumsum(m, 0)};
}

// 30 siblings that all read x
auto many_siblings(const std::vector<array>& inputs) {
  std::vector<array> outs;
  for (int i = 0; i < 30; ++i) {
    outs.push_back(sin(inputs[0] + static_cast<float>(i)));
  }
  return outs;
}

// Compare the compiled outputs with the outputs of the function
void check_close(
    const std::vector<array>& outs,
    const std::vector<array>& expected) {
  REQUIRE_EQ(outs.size(), expected.size());
  for (int i = 0; i < outs.size(); ++i) {
    CHECK(allclose(outs[i], expected[i], 1e-5, 1e-5).item<bool>());
  }
}

TEST_CASE("test compile horizontal fusion") {
  // Siblings that read the same inputs become one Compiled primitive, which
  // reads x and y once
  auto x = array({1.0f, 2.0f, 3.0f});
  auto y = array({0.5f, -1.0f, 2.0f});
  auto outs = compile(siblings_with_shared_input)({x, y});
  auto& p = outs[0].primitive();
  CHECK_EQ(typeid(p), typeid(Compiled));
  CHECK_EQ(&outs[1].primitive(), &p);
  CHECK_EQ(&outs[2].primitive(), &p);
  CHECK_EQ(outs[0].inputs().size(), 2);
  check_close(outs, siblings_with_shared_input({x, y}));
}

TEST_CASE("test compile horizontal fusion with a shared producer") {
  // After y and dx merge, sigmoid(x) joins them, so no input of the kernel
  // is computed: they are x, dy and a constant
  auto x = array({-1.0f, 0.5f, 2.0f});
  auto dy = array({1.0f, -2.0f, 0.5f});
  auto outs = compile(silu_backward)({x, dy});
  auto& p = outs[0].primitive();
  CHECK_EQ(typeid(p), typeid(Compiled));
  CHECK_EQ(&outs[1].primitive(), &p);
  for (auto& in : outs[0].inputs()) {
    CHECK_FALSE(in.has_primitive());
  }
  check_close(outs, silu_backward({x, dy}));
}

TEST_CASE("test compile horizontal fusion checks") {
  // The checks that stop a merge: a path between the groups, different
  // levels, different output shapes and the limit on arrays in one kernel
  // A path through cumsum connects tanh(x) and x + z, so one kernel would
  // need its own output. The large distance lets only is_connected stop it.
  {
    auto x = reshape(arange(8.0f), {2, 4}) / 8.0f;
    auto scoped = config::scoped_update({{"MLX_MAX_FUSE_DISTANCE", 100}});
    auto out = compile(siblings_with_a_path)({x})[0];
    auto& p = out.primitive();
    CHECK_EQ(typeid(p), typeid(Add));
    check_close({out}, siblings_with_a_path({x}));
  }

  // Siblings at different levels merge only if MLX_MAX_FUSE_DISTANCE allows
  // it
  {
    auto a = full({2, 4}, 0.5f);
    auto b = full({2, 4}, 0.2f);
    auto c = full({2, 4}, 0.7f);
    auto w = full({4, 3}, 0.3f);
    auto expected = siblings_at_two_levels({a, b, c, w});

    auto outs = compile(siblings_at_two_levels)({a, b, c, w});
    auto& p = outs[1].primitive();
    CHECK_EQ(typeid(p), typeid(Compiled));
    CHECK(outs[1].siblings().empty());
    check_close(outs, expected);

    {
      auto scoped = config::scoped_update({{"MLX_MAX_FUSE_DISTANCE", 1}});
      outs = compile(siblings_at_two_levels_again)({a, b, c, w});
    }
    REQUIRE_EQ(outs[1].siblings().size(), 1);
    CHECK_EQ(outs[1].inputs().size(), 3);
    check_close(outs, expected);
  }

  // One kernel has one output shape: if rstd is returned, its group and the
  // group of x * rstd stay two kernels
  {
    auto x = reshape(arange(8.0f), {2, 4});
    auto outs = compile(norm_with_rstd)({x});
    CHECK_NE(&outs[0].primitive(), &outs[1].primitive());
    check_close(outs, norm_with_rstd({x}));

    auto out = compile(norm_without_rstd)({x})[0];
    auto& p = out.primitive();
    CHECK_EQ(typeid(p), typeid(Compiled));
    for (auto& in : out.inputs()) {
      if (in.has_primitive()) {
        auto& q = in.primitive();
        CHECK_NE(typeid(q), typeid(Compiled));
      }
    }
    check_close({out}, norm_without_rstd({x}));
  }

  // Merges that are correct one by one must not make two kernels that read
  // the outputs of each other
  {
    auto s = array({0.1f, 0.2f, 0.3f});
    auto t = array({-0.4f, 0.5f, 0.6f});
    auto outs = compile(crossing_siblings)({s, t});
    auto reads = [](const array& a, const array& b) {
      for (auto& in : a.inputs()) {
        if (in.has_primitive() && &in.primitive() == &b.primitive()) {
          return true;
        }
      }
      return false;
    };
    // outs[2] is x * p and outs[3] is y * m
    CHECK_FALSE((reads(outs[2], outs[3]) && reads(outs[3], outs[2])));
    check_close(outs, crossing_siblings({s, t}));
  }

  // A kernel has at most 24 inputs and outputs, so 30 siblings need more
  // than one kernel
  {
    auto x = array({1.0f, 2.0f, 3.0f});
    auto outs = compile(many_siblings)({x});
    std::unordered_set<const Primitive*> kernels;
    for (auto& o : outs) {
      kernels.insert(&o.primitive());
      CHECK_LE(o.inputs().size() + o.siblings().size() + 1, 24);
    }
    CHECK_GT(kernels.size(), 1);
    CHECK_LT(kernels.size(), 30);
    check_close(outs, many_siblings({x}));
  }
}

// Recompute tests.
// A layer with silu. The backward reads sigmoid(h), which can be recomputed
// from h.
auto silu_layer_grad(const std::vector<array>& inputs) {
  auto loss = [](const std::vector<array>& in) {
    auto h = matmul(in[1], in[0]);
    return sum(h * sigmoid(h));
  };
  auto [value, grads] = value_and_grad(loss)(inputs);
  return std::vector<array>{value, grads[0]};
}

// A layer with a mask that gets no gradient. The backward reads the mask as
// float32, which can be recomputed from the bool mask.
auto masked_layer_grad(const std::vector<array>& inputs) {
  auto loss = [](const std::vector<array>& in) {
    auto h = matmul(in[1], in[0]);
    auto y = h * stop_gradient(greater(h, array(0.0f)));
    return sum(matmul(y, in[2]));
  };
  auto [value, grads] = value_and_grad(loss, {0, 2})(inputs);
  return std::vector<array>{value, grads[0], grads[1]};
}

// A linear layer with a float32 weight cast to float16. The backward reads the
// cast weight through a transpose.
auto cast_linear_grad(const std::vector<array>& inputs) {
  auto loss = [](const std::vector<array>& in) {
    auto w = astype(in[0], float16);
    return sum(astype(matmul(in[1], transpose(w)), float32));
  };
  auto [value, grads] = value_and_grad(loss, {0, 1})(inputs);
  return std::vector<array>{value, grads[0], grads[1]};
}

// One step of gradient descent for two parameters. The learning rate is
// computed from the step, and each update reads it through a broadcast.
auto sgd_step(const std::vector<array>& inputs) {
  auto loss = [](const std::vector<array>& in) {
    return sum(sin(in[0])) + sum(cos(in[1]));
  };
  auto grads = grad(loss, {0, 1})(inputs);
  auto lr = 0.1f * exp(-inputs[2]);
  return std::vector<array>{
      inputs[0] - lr * grads[0], inputs[1] - lr * grads[1]};
}

// One step of gradient descent for one parameter
auto sgd_step_one(const std::vector<array>& inputs) {
  auto loss = [](const std::vector<array>& in) { return sum(sin(in[0])); };
  auto g = grad(loss)(inputs)[0];
  auto lr = 0.1f * exp(-inputs[1]);
  return std::vector<array>{inputs[0] - lr * g};
}

// The same graph at a different address, so that compile traces it again
auto sgd_step_one_again(const std::vector<array>& inputs) {
  return sgd_step_one(inputs);
}

// The arrays of the graph that computes `outs`
std::vector<array> graph_arrays(const std::vector<array>& outs) {
  std::vector<array> arrays;
  std::unordered_set<std::uintptr_t> seen;
  std::vector<array> stack = outs;
  while (!stack.empty()) {
    auto a = stack.back();
    stack.pop_back();
    if (!seen.insert(a.id()).second) {
      continue;
    }
    arrays.push_back(a);
    for (auto& in : a.inputs()) {
      stack.push_back(in);
    }
  }
  return arrays;
}

TEST_CASE("test compile recompute") {
  auto scoped = config::scoped_update({{"MLX_COMPILE_RECOMPUTE", 1}});

  // The forward and the backward fuse their own sigmoid(h), so no kernel
  // writes it
  {
    auto w = full({4, 6}, 0.3f);
    auto x = reshape(arange(8.0f), {2, 4}) / 8.0f;
    eval(w, x);
    auto outs = compile(silu_layer_grad)({w, x});
    for (auto& a : graph_arrays(outs)) {
      if (a.has_primitive()) {
        auto& p = a.primitive();
        CHECK_NE(typeid(p), typeid(Sigmoid));
      }
    }
    check_close(outs, silu_layer_grad({w, x}));
  }

  // Keeping the bool mask costs 2 bytes for each element. Keeping the matmul
  // output costs 4, and keeping the float32 mask costs 8. So a kernel writes
  // the bool mask for the backward.
  {
    auto w1 = reshape(arange(24.0f), {4, 6}) / 24.0f - 0.5f;
    auto x = reshape(arange(8.0f), {2, 4}) / 8.0f - 0.5f;
    auto w2 = full({6, 3}, 0.2f);
    eval(w1, x, w2);
    auto outs = compile(masked_layer_grad)({w1, x, w2});
    bool has_mask = false;
    for (auto& a : graph_arrays(outs)) {
      has_mask |= a.has_primitive() && a.dtype() == bool_;
    }
    CHECK(has_mask);
    check_close(outs, masked_layer_grad({w1, x, w2}));
  }

  // A copy of the cast cannot fuse through the transpose. So the backward
  // reads the forward cast, and only one cast reads w.
  {
    auto w = reshape(arange(24.0f), {6, 4}) / 24.0f;
    auto x = astype(reshape(arange(8.0f), {2, 4}) / 8.0f, float16);
    eval(w, x);
    auto outs = compile(cast_linear_grad)({w, x});
    int casts = 0;
    for (auto& a : graph_arrays(outs)) {
      if (a.has_primitive() && a.inputs().size() == 1 &&
          a.inputs()[0].id() == w.id()) {
        auto& p = a.primitive();
        casts += (typeid(p) == typeid(AsType));
      }
    }
    CHECK_EQ(casts, 1);
    check_close(outs, cast_linear_grad({w, x}));
  }

  // A copy of the learning rate would run once for each element of each
  // update. So the update kernels read the learning rate, not the step.
  {
    auto p1 = reshape(arange(8.0f), {2, 4}) / 8.0f;
    auto p2 = array({0.1f, 0.2f, 0.3f});
    auto step = array(3.0f);
    eval(p1);
    auto outs = compile(sgd_step)({p1, p2, step});
    for (auto& o : outs) {
      for (auto& in : o.inputs()) {
        CHECK_NE(in.id(), step.id());
      }
    }
    check_close(outs, sgd_step({p1, p2, step}));
  }

  // After the update reads a copy of broadcast(lr), nothing reads the original
  // broadcast. It is removed, so the update kernel is the same as without
  // recompute.
  {
    auto p = reshape(arange(8.0f), {2, 4}) / 8.0f;
    auto step = array(3.0f);
    eval(p);
    array expected = p;
    {
      auto off = config::scoped_update({{"MLX_COMPILE_RECOMPUTE", 0}});
      expected = compile(sgd_step_one_again)({p, step})[0];
    }
    auto out = compile(sgd_step_one)({p, step})[0];
    auto reads_step = [&](const array& a) {
      for (auto& in : a.inputs()) {
        if (in.id() == step.id()) {
          return true;
        }
      }
      return false;
    };
    CHECK_EQ(out.inputs().size(), expected.inputs().size());
    CHECK_EQ(reads_step(out), reads_step(expected));
    check_close({out}, {expected});
  }
}
