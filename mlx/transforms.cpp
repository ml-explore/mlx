// Copyright © 2023-2024 Apple Inc.

#include <algorithm>
#include <deque>
#include <future>
#include <numeric>
#include <ranges>
#include <set>
#include <sstream>
#include <stack>
#include <unordered_map>

#include "mlx/backend/cpu/eval.h"
#include "mlx/backend/gpu/eval.h"
#include "mlx/fence.h"
#include "mlx/memory.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"
#include "mlx/random_impl.h"
#include "mlx/scheduler.h"
#include "mlx/transforms.h"
#include "mlx/transforms_impl.h"
#include "mlx/utils.h"

namespace mlx::core {

namespace {

#ifndef NDEBUG
// Throw if a primitive did not set the data of each output.
void check_outputs_have_data(const array& arr) {
  for (auto& out : arr.outputs()) {
    if (!out.data_shared_ptr()) {
      std::ostringstream msg;
      msg << "[" << arr.primitive().name() << "] Output with shape "
          << out.shape() << " has no data after eval.";
      throw std::runtime_error(msg.str());
    }
  }
}
#endif

// Get the stream of the first array that has a primitive, else the default.
StreamOrDevice find_stream(const std::vector<array>& arrays) {
  for (auto& a : arrays) {
    if (a.has_primitive()) {
      return a.primitive().stream();
    }
  }
  return std::monostate{};
}

StreamOrDevice find_stream(
    const std::vector<array>& arrays1,
    const std::vector<array>& arrays2) {
  auto s = find_stream(arrays1);
  if (!std::holds_alternative<std::monostate>(s)) {
    return s;
  }
  return find_stream(arrays2);
}

array make_tracer(const array& p, StreamOrDevice fallback_stream) {
  // A computed primal only needs its own identity: share its buffer so the
  // trace adds no node and no stream for it. An active tracer from an enclosing
  // transform still needs the Copy below to link the traces.
  if (!p.is_tracer() && !p.has_primitive() && p.is_available()) {
    array out(p.shape(), p.dtype(), nullptr, {});
    out.copy_shared_buffer(p);
    out.set_status(array::Status::available);
    out.set_tracer(true);
    return out;
  }
  // If the primal is a stale Copy from a previous transform call (not an active
  // tracer), peel it off to prevent copy-chain accumulation when containers
  // feed tracers back.
  auto source = p;
  if (!p.is_tracer() && p.has_primitive() && !p.inputs().empty()) {
    auto& prim = p.primitive();
    if (typeid(prim) == typeid(Copy)) {
      source = p.inputs()[0];
    }
  }
  // Create a tracer copy of a primal for use in vjp/jvp.
  auto s = p.has_primitive() ? StreamOrDevice(p.primitive().stream())
                             : fallback_stream;
  auto out = copy(source, s);
  out.set_tracer(true);
  return out;
}

auto get_inputs(auto& a) {
  size_t count = a.inputs().size();
  if (a.has_primitive()) {
    // For CustomTransforms, trailing inputs are outputs.
    auto& p = a.primitive();
    if (typeid(p) == typeid(CustomTransforms)) {
      count -= a.outputs().size();
    }
  }
  return std::views::take(a.inputs(), count);
}

} // namespace

/* This class is only meant to be used in eval
 * for synchronizing with the main thread. */
class Synchronizer : public Primitive {
 public:
  explicit Synchronizer(Stream stream) : Primitive(stream) {}

  void eval_cpu(const std::vector<array>&, std::vector<array>&) override {}
  void eval_gpu(const std::vector<array>&, std::vector<array>&) override {}

  DEFINE_NAME(Synchronize);
};

// Initialize the static tracing members from transforms_impl.h
//
// These are used to implement the in_tracing() function the returns true if we
// are currently under a function transformation and the retain_graph()
// function which returns true if we are forced to retain the graph during
// evaluation. They are thread_local since a trace belongs to the thread that
// runs it, so that concurrent transforms on different threads do not race on
// shared tracing state.
std::vector<std::pair<char, char>>& detail::InTracing::trace_stack() {
  static thread_local std::vector<std::pair<char, char>> trace_stack_;
  return trace_stack_;
}
int& detail::InTracing::grad_counter() {
  static thread_local int grad_counter_{0};
  return grad_counter_;
}
int& detail::InExportTracing::counter() {
  static thread_local int counter_;
  return counter_;
}
int& detail::RetainGraph::tracing_counter() {
  static thread_local int tracing_counter_{0};
  return tracing_counter_;
}
int& detail::InBackward::counter() {
  static thread_local int counter_{0};
  return counter_;
}

array eval_impl(std::vector<array> outputs, bool async) {
  std::deque<array> tape;

  // Make an effort to choose a good output stream, and only create the default
  // stream when there is no other choice.
  Stream stream = [&outputs]() {
    for (auto& o : outputs) {
      if (o.status() == array::Status::unscheduled && o.has_primitive()) {
        return o.primitive().stream();
      }
    }
    return default_stream(default_device());
  }();

  struct FenceInfo {
    int stream_index;
    bool cross_device;
    uint32_t value{0};
  };
  std::unordered_map<uintptr_t, FenceInfo> needs_fence;

  auto synchronizer = array(
      {}, bool_, std::make_shared<Synchronizer>(stream), std::move(outputs));

  // Stream fences for inter-stream synchronization
  std::unordered_map<uint32_t, Fence> fences;

  // Stream events for synchronization after eval
  std::unordered_map<uint32_t, Event> events;
  {
    auto e = Event{stream};
    e.set_value(1);
    synchronizer.attach_event(e);
    events.emplace(stream.index, std::move(e));
  }

  {
    // Record the degree of each input
    std::unordered_map<std::uintptr_t, int> cache;

    std::stack<std::pair<std::reference_wrapper<array>, int>> dfs;
    dfs.emplace(synchronizer, 0);
    while (!dfs.empty()) {
      auto& [a_ref, idx] = dfs.top();
      auto& a = a_ref.get();

      if (idx < a.inputs().size()) {
        // Add an input, and continue
        auto& in = a.inputs()[idx++];

        if (in.status() == array::Status::unscheduled) {
          if (async && in.is_tracer()) {
            throw std::invalid_argument(
                "[async_eval] Not allowed inside a graph transformation.");
          }
          if (!in.has_primitive()) {
            if (in.is_tracer()) {
              throw std::invalid_argument(
                  "[eval] Attempting to eval an array during function"
                  " transformations like compile or vmap is not allowed.");
            }
            throw std::runtime_error(
                "[eval] Attempting to eval an array without a primitive.\n"
                "If you are compiling a function, make sure all the inputs "
                "and outputs are captured:\n"
                "https://ml-explore.github.io/mlx/build/html/usage/compile.html#pure-functions.\n"
                "If you are not using compile, this may be a bug. "
                "Please file an issue here:\n"
                "https://github.com/ml-explore/mlx/issues.");
          }
          if (a.primitive().stream() != in.primitive().stream()) {
            bool device_switch =
                a.primitive().stream().device != in.primitive().stream().device;
            auto [it, inserted] = needs_fence.emplace(
                in.id(),
                FenceInfo{in.primitive().stream().index, device_switch});
            if (!inserted) {
              it->second.cross_device |= device_switch;
            }
          }
        }

        // All siblings have the same degree
        auto cache_it = cache.find(in.id());
        if (cache_it == cache.end()) {
          dfs.emplace(in, 0);
          cache.insert({in.id(), 1});
          for (auto& s : in.siblings()) {
            cache.insert({s.id(), 1});
          }
        } else {
          cache_it->second++;
          for (auto& s : in.siblings()) {
            cache[s.id()]++;
          }
        }
        continue;
      }
      if ((a.status() != array::Status::unscheduled) && !a.is_tracer() &&
          a.has_primitive()) {
        // If the array is evaluated and is no longer a tracer, detach it
        a.detach();
      }
      dfs.pop();
    }

    // Build the tape in BFS order with a width limit
    int max_width = config::get("MLX_BFS_MAX_WIDTH", 20);
    dfs = std::stack<std::pair<std::reference_wrapper<array>, int>>();
    tape.push_back(synchronizer);
    for (int i = 0; !cache.empty() && (i < tape.size() || !dfs.empty());) {
      auto& a = (i >= tape.size()) ? dfs.top().first.get() : tape[i];
      int j = 0;
      if (i >= tape.size()) {
        j = dfs.top().second;
        dfs.pop();
      } else {
        i++;
      }
      for (; j < a.inputs().size(); ++j) {
        auto& in = a.inputs()[j];
        if (in.status() != array::Status::unscheduled) {
          continue;
        }

        // If the width limit is exceeded, push the array on the stack
        // and go down a level
        if ((tape.size() - i) >= max_width) {
          dfs.emplace(a, j);
          break;
        }

        auto it = cache.find(in.id());
        it->second -= 1;

        if (it->second != 0) {
          for (auto& s : in.siblings()) {
            cache[s.id()] -= 1;
          }
          continue;
        }

        // Remove input and siblings from cache
        cache.erase(it);
        for (auto& s : in.siblings()) {
          cache.erase(s.id());
        }

        tape.push_back(in);
      }
    }
  }

  std::set<Stream> open_streams;
  try {
    while (!tape.empty()) {
      auto arr = std::move(tape.back());
      tape.pop_back();

      auto stream = arr.primitive().stream();
      open_streams.insert(stream);

      if (async) {
        // Lookup corresponding event
        auto e = events.find(stream.index);
        if (e == events.end()) {
          e = events.emplace(stream.index, Event{stream}).first;
        }
        e->second.set_value(1);
        arr.attach_event(e->second);
        for (auto& s : arr.siblings()) {
          s.attach_event(e->second);
        }
      }

      for (auto& in : arr.inputs()) {
        if (auto it = needs_fence.find(in.id()); it != needs_fence.end()) {
          // Use fence to wait within a single eval
          // Get the input array's stream fence and wait on the
          // output arrays stream
          auto& info = it->second;
          fences.at(info.stream_index).wait(stream, in, info.value);
        } else if (in.event().valid()) {
          if (in.event().is_signaled()) {
            in.detach_event();
          } else if (in.event().stream() != stream) {
            // Use event to wait across async eval
            in.event().wait(stream);
          }
        }
      }

      if (arr.primitive().device() == Device::gpu) {
        gpu::eval(arr);
      } else {
        cpu::eval(arr);
      }

#ifndef NDEBUG
      // The synchronizer has no output data.
      if (arr.id() != synchronizer.id()) {
        check_outputs_have_data(arr);
      }
#endif

      scheduler::wait_for_capacity(open_streams);

      auto maybe_update_fence =
          [&fences, &needs_fence, stream](const array& a) {
            if (auto nf = needs_fence.find(a.id()); nf != needs_fence.end()) {
              auto it = fences.find(stream.index);
              if (it == fences.end()) {
                it = fences.emplace(stream.index, Fence{stream}).first;
              }
              nf->second.value =
                  it->second.update(stream, a, nf->second.cross_device);
            }
          };

      arr.set_status(array::Status::evaluated);
      // TODO Maybe always want the fence coherent kernel in the same cbuf
      // as the other kernels?
      maybe_update_fence(arr);
      for (auto& sib : arr.siblings()) {
        sib.set_status(array::Status::evaluated);
        maybe_update_fence(sib);
      }
      if (!arr.is_tracer()) {
        arr.detach();
      }
    }

    // Signal the event in its stream
    for (auto& s : open_streams) {
      if (auto e = events.find(s.index); e != events.end()) {
        e->second.signal(s);
      }
      if (s.device == Device::gpu) {
        gpu::finalize(s);
      }
    }
  } catch (...) {
    // A primitive threw from inside its eval (e.g. argument validation in
    // eval_gpu, or a JIT compile failure), or signaling or finalizing a stream
    // failed. Arrays evaluated earlier in this tape are already marked
    // evaluated, but their kernels sit in pending command buffers that only
    // the finalize step would commit, and events attached during this eval
    // would never be signaled. Left that way, a later read of an affected
    // array returns an unwritten buffer or blocks forever. Signal the events
    // and flush the touched streams, then let the exception propagate.
    for (auto& [idx, e] : events) {
      try {
        auto es = e.stream();
        e.signal(es);
        open_streams.insert(es);
      } catch (...) {
      }
    }
    // Commit GPU streams before the wait.
    for (auto& s : open_streams) {
      if (s.device == Device::gpu) {
        try {
          gpu::finalize(s);
        } catch (...) {
        }
      }
    }
    for (auto& s : open_streams) {
      try {
        synchronize(s);
      } catch (...) {
        // Preserve the original exception.
      }
    }
    throw;
  }

  return synchronizer;
}

void async_eval(std::vector<array> outputs) {
  if (outputs.empty()) {
    return;
  }

  if (std::none_of(outputs.begin(), outputs.end(), [](array& x) {
        return x.status() == array::Status::unscheduled;
      })) {
    return;
  }

  eval_impl(std::move(outputs), true);
}

void eval(std::vector<array> outputs) {
  if (outputs.empty()) {
    return;
  }

  if (std::none_of(outputs.begin(), outputs.end(), [](array& x) {
        return x.status() == array::Status::unscheduled;
      })) {
    for (auto& x : outputs) {
      x.wait();
    }
    return;
  }

  eval_impl(std::move(outputs), false).wait();
}

std::pair<std::vector<array>, std::vector<array>> vjp(
    const std::function<std::vector<array>(const std::vector<array>&)>& fun,
    const std::vector<array>& primals,
    const std::vector<array>& cotans,
    const std::vector<int>& argnums) {
  // Set the global tracing flag.
  detail::InTracing in_tracing{false, true};

  // Make tracers from given primals
  auto fallback_stream = find_stream(primals, cotans);
  std::vector<array> primals_;
  for (auto& p : primals) {
    primals_.push_back(make_tracer(p, fallback_stream));
  }

  // Pass tracer primals through the function
  // Any variables that depend on the primals are marked as tracers
  auto outputs = fun(primals_);

  // Map outputs to passed cotans while ignoring the outputs
  // that have stop_gradient called on them
  int cotan_index = 0;
  std::vector<std::pair<int, int>> output_cotan_pairs;
  for (int i = 0; i < outputs.size(); ++i) {
    auto& out = outputs[i];
    if (out.has_primitive()) {
      if (auto& p = out.primitive(); typeid(p) == typeid(StopGradient)) {
        continue;
      }
    }
    if (cotan_index >= cotans.size()) {
      std::ostringstream msg;
      msg << "[vjp] Number of outputs to compute gradients for ("
          << outputs.size() << ") does not match number of cotangents ("
          << cotans.size() << ").";
      throw std::invalid_argument(msg.str());
    }
    if (out.shape() != cotans[cotan_index].shape()) {
      std::ostringstream msg;
      msg << "[vjp] Output shape " << out.shape()
          << " does not match cotangent shape " << cotans[cotan_index].shape()
          << ".";
      if (outputs.size() == 1 && out.size() == 1) {
        msg << " If you are using grad your function must return a scalar.";
      }
      throw std::invalid_argument(msg.str());
    }
    output_cotan_pairs.emplace_back(i, cotan_index++);
  }

  // Topologically sort the compute graph, add graph nodes
  // to the tape which need a gradient.
  SmallUnorderedSet<std::uintptr_t> cache;
  SmallUnorderedSet<std::uintptr_t> calc_grad;
  for (int i = 0, j = 0; i < primals_.size(); ++i) {
    auto& primal = primals_[i];
    primal.set_tracer(false);
    cache.insert(primal.id());
    if (j < argnums.size() && argnums[j] == i) {
      j++;
      calc_grad.insert(primal.id());
    }
  }

  std::vector<array> tape;

  std::function<void(array&)> recurse;
  recurse = [&](auto& a) {
    // Check if visited and add to cache if not
    if (auto inserted = cache.insert(a.id()); !inserted.second) {
      return;
    }
    a.set_tracer(false);
    for (auto& s : a.siblings()) {
      s.set_tracer(false);
      cache.insert(s.id());
    }

    std::ranges::for_each(get_inputs(a), recurse);

    // Stop grad
    if (a.has_primitive()) {
      if (auto& p = a.primitive(); typeid(p) == typeid(StopGradient)) {
        return;
      }
    }

    // Calculate gradient if any inputs require gradient
    for (auto& input : get_inputs(a)) {
      if (calc_grad.find(input.id()) != calc_grad.end()) {
        tape.push_back(a);
        calc_grad.insert(a.id());
        for (auto& s : a.siblings()) {
          calc_grad.insert(s.id());
        }
        break;
      }
    }
  };

  std::ranges::for_each(outputs, recurse);

  // Run the tape backwards, computing vector-jacobian
  // products for each primitive
  detail::InBackward in_backward;
  std::unordered_map<std::uintptr_t, array> cotan_map;
  for (auto [out_idx, cotan_idx] : output_cotan_pairs) {
    auto& o = outputs[out_idx];
    auto s = o.has_primitive() ? o.primitive().stream()
                               : default_stream(default_device());
    auto cotan = astype(cotans[cotan_idx], o.dtype(), s);
    auto [it, inserted] = cotan_map.try_emplace(o.id(), cotan);
    if (!inserted) {
      it->second = add(it->second, cotan, s);
    }
  }
  for (auto it = tape.rbegin(); it != tape.rend(); ++it) {
    auto& a = *it;

    // Get the arguments whose gradients are needed
    std::vector<int> argnums;
    for (int i = 0; i < a.inputs().size(); ++i) {
      if (calc_grad.find(a.inputs()[i].id()) != calc_grad.end()) {
        argnums.push_back(i);
      }
    }

    // Check if any of the array or its siblings have cotangents,
    // if not, we can skip this primitive
    auto outputs = a.outputs();
    bool has_cotans =
        std::any_of(outputs.cbegin(), outputs.cend(), [&cotan_map](auto& s) {
          return cotan_map.find(s.id()) != cotan_map.end();
        });
    if (!has_cotans) {
      continue;
    }

    auto s = a.primitive().stream();
    std::vector<array> cotangents{};
    for (auto& o : outputs) {
      if (auto cotan_it = cotan_map.find(o.id()); cotan_it != cotan_map.end()) {
        cotangents.push_back(cotan_map.extract(cotan_it).mapped());
      } else {
        cotangents.push_back(zeros_like(o, s));
      }
    }

    std::vector<array> vjps;
    {
      detail::RetainGraph retain;
      vjps = a.primitive().vjp(a.inputs(), cotangents, argnums, outputs);
    }
    // Accumulate the vector-jacobian products for each input
    for (int i = 0; i < argnums.size(); ++i) {
      auto in_id = a.inputs()[argnums[i]].id();
      if (auto cotan_it = cotan_map.find(in_id); cotan_it != cotan_map.end()) {
        cotan_it->second = add(cotan_it->second, vjps[i], s);
      } else {
        cotan_map.insert({in_id, vjps[i]});
      }
    }
  }
  std::vector<array> vjps;
  for (auto arg : argnums) {
    auto& primal = primals_[arg];
    if (auto cotan_it = cotan_map.find(primal.id());
        cotan_it != cotan_map.end()) {
      vjps.push_back(cotan_it->second);
    } else {
      auto s = primal.has_primitive()
          ? StreamOrDevice(primal.primitive().stream())
          : fallback_stream;
      vjps.push_back(zeros_like(primal, s));
    }
  }
  return {outputs, vjps};
}

std::pair<std::vector<array>, std::vector<array>> vjp(
    const std::function<std::vector<array>(const std::vector<array>&)>& fun,
    const std::vector<array>& primals,
    const std::vector<array>& cotans) {
  std::vector<int> argnums(primals.size());
  std::iota(argnums.begin(), argnums.end(), 0);
  return vjp(fun, primals, cotans, argnums);
}

std::pair<array, array> vjp(
    const std::function<array(const array&)>& fun,
    const array& primal,
    const array& cotan) {
  auto vec_fun = [fun](const std::vector<array>& inputs) {
    return std::vector<array>{fun(inputs[0])};
  };
  auto [outputs, vjps] = vjp(vec_fun, {primal}, {cotan});
  return {outputs[0], vjps[0]};
}

std::pair<std::vector<array>, std::vector<array>> jvp(
    const std::function<std::vector<array>(const std::vector<array>&)>& fun,
    const std::vector<array>& primals,
    const std::vector<array>& tangents) {
  // Set the global tracing flag.
  detail::InTracing in_tracing{false, true};

  if (primals.size() != tangents.size()) {
    throw std::invalid_argument(
        "[jvp] Number of inputs does not match number of tangents.");
  }
  for (int i = 0; i < primals.size(); ++i) {
    if (primals[i].shape() != tangents[i].shape()) {
      throw std::invalid_argument(
          "[jvp] Input shape does not match shape of tangent.");
    }
  }

  auto fallback_stream = find_stream(primals, tangents);
  std::vector<array> primals_;
  for (auto& p : primals) {
    primals_.push_back(make_tracer(p, fallback_stream));
  }
  auto outputs = fun(primals_);

  // Topologically sort the compute graph, record outputs
  // in the tape if a gradient is needed.
  SmallUnorderedSet<std::uintptr_t> cache;
  SmallUnorderedSet<std::uintptr_t> calc_grad;
  for (auto& primal : primals_) {
    primal.set_tracer(false);
    calc_grad.insert(primal.id());
    cache.insert(primal.id());
  }

  std::vector<array> tape;

  std::function<void(array&)> recurse;
  recurse = [&](auto& a) {
    // Check if visited and add to cache if not
    if (auto inserted = cache.insert(a.id()); !inserted.second) {
      return;
    }
    a.set_tracer(false);
    for (auto& s : a.siblings()) {
      s.set_tracer(false);
      cache.insert(s.id());
    }

    std::ranges::for_each(get_inputs(a), recurse);

    // Stop grad
    if (a.has_primitive()) {
      if (auto& p = a.primitive(); typeid(p) == typeid(StopGradient)) {
        return;
      }
    }

    // Calculate gradient if any inputs require gradient
    for (auto& input : get_inputs(a)) {
      if (calc_grad.find(input.id()) != calc_grad.end()) {
        tape.push_back(a);
        calc_grad.insert(a.id());
        for (auto& s : a.siblings()) {
          calc_grad.insert(s.id());
        }
        break;
      }
    }
  };

  std::ranges::for_each(outputs, recurse);

  std::unordered_map<std::uintptr_t, array> tan_map;
  for (int i = 0; i < primals_.size(); ++i) {
    tan_map.insert({primals_[i].id(), tangents[i]});
  }

  for (auto& a : tape) {
    // Get the arguments used in the jvp
    std::vector<int> argnums;
    std::vector<array> tangents;
    for (int i = 0; i < a.inputs().size(); ++i) {
      if (auto it = tan_map.find(a.inputs()[i].id()); it != tan_map.end()) {
        argnums.push_back(i);
        tangents.push_back(it->second);
      }
    }

    auto jvps = a.primitive().jvp(a.inputs(), tangents, argnums);
    auto outputs = a.outputs();
    // A primitive's jvp returns one tangent per output, except Depends which
    // returns one per input
    for (int i = 0; i < std::min(jvps.size(), outputs.size()); ++i) {
      tan_map.insert({outputs[i].id(), jvps[i]});
    }
  }

  std::vector<array> jvps;
  for (auto& out : outputs) {
    if (auto it = tan_map.find(out.id()); it != tan_map.end()) {
      jvps.push_back(it->second);
    } else {
      auto s = out.has_primitive() ? out.primitive().stream()
                                   : default_stream(default_device());
      jvps.push_back(zeros_like(out, s));
    }
  }
  return {outputs, jvps};
}

std::pair<array, array> jvp(
    const std::function<array(const array&)>& fun,
    const array& primal,
    const array& tangent) {
  auto vec_fun = [fun](const std::vector<array>& inputs) {
    return std::vector<array>{fun(inputs[0])};
  };
  auto [outputs, jvps] = jvp(vec_fun, {primal}, {tangent});
  return {outputs[0], jvps[0]};
}

ValueAndGradFn value_and_grad(
    const std::function<std::vector<array>(const std::vector<array>&)>& fun,
    const std::vector<int>& argnums) {
  if (argnums.empty()) {
    throw std::invalid_argument("[grad] Must specify at least one argument.");
  }
  return [fun, argnums](const std::vector<array>& inputs) {
    std::set<int> args;
    for (auto& arg : argnums) {
      args.insert(arg < 0 ? arg + inputs.size() : arg);
    }
    if (args.size() != argnums.size()) {
      throw std::invalid_argument(
          "[grad] Repeat argument number not allowed in grad.");
    }
    if (*args.begin() < 0 || *args.rbegin() >= inputs.size()) {
      std::ostringstream msg;
      msg << "[grad] Invalid argument number for function with "
          << inputs.size() << " inputs.";
      throw std::invalid_argument(msg.str());
    }
    std::vector<int> sorted_argnums(args.begin(), args.end());

    auto gfun = [&fun](const std::vector<array>& inputs) {
      auto outputs = fun(inputs);
      for (int i = 1; i < outputs.size(); i++) {
        auto& out = outputs[i];
        auto s = out.has_primitive() ? out.primitive().stream()
                                     : default_stream(default_device());
        outputs[i] = stop_gradient(out, s);
      }
      return outputs;
    };

    // Set the incoming gradient to float32, vjp will cast it to the output type
    auto [outputs, grads] = vjp(gfun, inputs, {array(1.0f)}, sorted_argnums);
    return std::make_pair(outputs, grads);
  };
}

namespace detail {

std::pair<std::vector<array>, std::vector<array>> vmap_trace(
    const std::function<std::vector<array>(const std::vector<array>&)>& fun,
    const std::vector<array>& inputs,
    const std::vector<int>& in_axes) {
  // Set the global tracing flag.
  detail::InTracing in_tracing;

  if (in_axes.size() != inputs.size()) {
    std::stringstream ss;
    ss << "[vmap] The number of in axes (" << in_axes.size()
       << ") must match the number of inputs (" << inputs.size() << ").";
    throw std::invalid_argument(ss.str());
  }

  // Some error checking and get the vmap axis size
  size_t vmap_ax_size;
  for (int i = 0; i < inputs.size(); ++i) {
    if (in_axes[i] != -1) {
      if (inputs[i].ndim() == 0) {
        throw std::invalid_argument(
            "[vmap] Cannot vmap an input with zero dimensions.");
      }
      if (in_axes[i] > inputs[i].ndim()) {
        std::ostringstream msg;
        msg << "[vmap] Axis " << in_axes[i] << " invalid for input with "
            << inputs[i].ndim() << " dimensions.";
        throw std::invalid_argument(msg.str());
      }
      vmap_ax_size = inputs[i].shape(in_axes[i]);
    }
  }
  // Check that all vmapped axes have the same size
  for (int i = 0; i < inputs.size(); ++i) {
    if (in_axes[i] != -1) {
      if (size_t in_ax = inputs[i].shape(in_axes[i]); vmap_ax_size != in_ax) {
        std::ostringstream msg;
        msg << "[vmap] Inconsistent axis sizes: " << in_ax << " and "
            << vmap_ax_size << ".";
        throw std::invalid_argument(msg.str());
      }
    }
  }

  // Run the function on placeholder inputs
  // to get the original graph
  std::vector<array> s_inputs;
  for (int i = 0; i < inputs.size(); ++i) {
    if (in_axes[i] != -1) {
      auto shape = inputs[i].shape();
      shape.erase(shape.begin() + in_axes[i]);
      array in(shape, inputs[i].dtype(), nullptr, {});
      s_inputs.push_back(in);
      s_inputs.back().set_tracer(true);
    } else {
      s_inputs.push_back(inputs[i]);
    }
  }
  return {s_inputs, fun(s_inputs)};
}

std::vector<array> vmap_replace(
    const std::vector<array>& inputs,
    const std::vector<array>& s_inputs,
    const std::vector<array>& s_outputs,
    const std::vector<int>& in_axes,
    const std::vector<int>& out_axes) {
  if (out_axes.size() != s_outputs.size()) {
    std::stringstream msg;
    msg << "[vmap] The number of out axes (" << out_axes.size()
        << ") must match the number of outputs (" << s_outputs.size() << ").";
    throw std::invalid_argument(msg.str());
  }

  int vmap_size = -1;
  for (int i = 0; i < inputs.size(); ++i) {
    if (in_axes[i] >= 0) {
      vmap_size = inputs[i].shape(in_axes[i]);
      break;
    }
  }
  if (vmap_size == -1) {
    throw std::invalid_argument("At least one of in_axes must be non-None.");
  }

  std::unordered_map<std::uintptr_t, std::pair<array, int>> tmap;
  SmallUnorderedSet<std::uintptr_t> needs_vmap;
  SmallUnorderedSet<std::uintptr_t> cache;
  for (int i = 0; i < s_inputs.size(); ++i) {
    auto in = s_inputs[i];
    if (in_axes[i] != -1) {
      tmap.insert({in.id(), {inputs[i], in_axes[i]}});
      needs_vmap.insert(in.id());
      in.set_tracer(false);
    }
    cache.insert(in.id());
  }

  // Topologically sort the graph
  std::vector<array> tape;

  std::function<void(const array&)> recurse;

  recurse = [&](const array& a) {
    auto id = a.id();
    if (cache.find(id) != cache.end()) {
      return;
    }
    cache.insert(id);
    for (auto& s : a.siblings()) {
      cache.insert(s.id());
    }

    // Recurse on inputs
    std::ranges::for_each(get_inputs(a), recurse);

    // If any input needs a vmap, then the outputs also need
    // a vmap
    for (auto& input : get_inputs(a)) {
      if (needs_vmap.find(input.id()) != needs_vmap.end()) {
        tape.push_back(a);
        tape.back().set_tracer(false);
        needs_vmap.insert(a.id());
        for (auto s : a.siblings()) {
          needs_vmap.insert(s.id());
          s.set_tracer(false);
        }
        break;
      }
    }
  };

  for (auto& out : s_outputs) {
    if (out.has_primitive()) {
      recurse(out);
    }
  }

  // Transform each primitive in the graph with
  // its vmap implementation
  for (auto& a : tape) {
    std::vector<array> v_inputs;
    std::vector<int> v_axes;
    for (auto& in : a.inputs()) {
      auto map_it = tmap.find(in.id());
      if (map_it != tmap.end()) {
        v_inputs.push_back(map_it->second.first);
        v_axes.push_back(map_it->second.second);
      } else {
        v_inputs.push_back(in);
        v_axes.push_back(-1);
      }
    }

    auto [v_outputs, v_out_axes] = a.primitive().vmap(v_inputs, v_axes);

    // For each primitive's outputs add its id, the vout id and the vax
    auto outputs = a.outputs();
    for (int i = 0; i < v_outputs.size(); ++i) {
      tmap.insert({outputs[i].id(), {v_outputs[i], v_out_axes[i]}});
    }
  }

  // Populate the outputs and make sure all the output axes are
  // in the right place
  std::vector<array> outputs;
  for (int i = 0; i < s_outputs.size(); ++i) {
    auto& s_out = s_outputs[i];
    StreamOrDevice s =
        s_out.has_primitive() ? s_out.primitive().stream() : StreamOrDevice{};
    if (auto map_it = tmap.find(s_out.id()); map_it != tmap.end()) {
      auto& [out, vdim] = map_it->second;
      if (vdim != out_axes[i]) {
        if (out_axes[i] >= out.ndim()) {
          std::ostringstream msg;
          msg << "[vmap] Axis " << out_axes[i] << " invalid for output with "
              << out.ndim() << " dimensions.";
          throw std::invalid_argument(msg.str());
        }
        out = moveaxis(out, vdim, out_axes[i], s);
      }
      outputs.push_back(out);
    } else {
      // When the output has no input dependencies
      // use the size of the vmapped axis in the inputs to expand the output
      array output = expand_dims(s_outputs[i], out_axes[i], s);
      output = repeat(output, vmap_size, out_axes[i], s);
      outputs.push_back(output);
    }
  }
  return outputs;
}

} // namespace detail

std::function<std::vector<array>(const std::vector<array>&)> vmap(
    const std::function<std::vector<array>(const std::vector<array>&)>& fun,
    const std::vector<int>& in_axes /* = {} */,
    const std::vector<int>& out_axes /* = {} */) {
  auto infer_axes = [](auto axes) {
    return !axes.empty() &&
        std::all_of(axes.begin(), axes.end(), [](int ax) { return ax < 0; });
  };
  if (infer_axes(in_axes) != infer_axes(out_axes)) {
    throw std::invalid_argument(
        "[vmap] Input (or output) axes must be "
        "specified if output (or input) axes are.");
  }
  auto vfun = [fun, in_axes = in_axes, out_axes = out_axes](
                  const std::vector<array>& inputs) mutable {
    if (in_axes.size() == 0) {
      in_axes.resize(inputs.size(), 0);
    }

    auto [trace_inputs, trace_outputs] =
        detail::vmap_trace(fun, inputs, in_axes);

    if (out_axes.size() == 0) {
      out_axes.resize(trace_outputs.size(), 0);
    }

    return detail::vmap_replace(
        inputs, trace_inputs, trace_outputs, in_axes, out_axes);
  };

  return vfun;
}

std::function<array(const array&, const array&)> vmap(
    const std::function<array(const array&, const array&)>& fun,
    int in_axis_a /* = 0 */,
    int in_axis_b /* = 0 */,
    int out_axis /* = 0 */) {
  auto vfun = vmap(
      [fun](const std::vector<array>& inputs) {
        return std::vector<array>{fun(inputs[0], inputs[1])};
      },
      {in_axis_a, in_axis_b},
      {out_axis});
  return [vfun](const array& a, const array& b) { return vfun({a, b})[0]; };
}

std::function<array(const array&)> vmap(
    const std::function<array(const array&)>& fun,
    int in_axis /* = 0 */,
    int out_axis /* = 0 */) {
  auto vfun = vmap(
      [fun](const std::vector<array>& inputs) {
        return std::vector<array>{fun(inputs[0])};
      },
      {in_axis},
      {out_axis});
  return [vfun](const array& a) { return vfun({a})[0]; };
}

namespace {

using CustomVjp = std::function<std::vector<array>(
    const std::vector<array>&,
    const std::vector<array>&,
    const std::vector<array>&)>;
using CustomJvp = std::function<std::vector<array>(
    const std::vector<array>&,
    const std::vector<array>&,
    const std::vector<int>&)>;
using CustomVmap =
    std::function<std::pair<std::vector<array>, std::vector<int>>(
        const std::vector<array>&,
        const std::vector<int>&)>;
using ArraysFun = std::function<std::vector<array>(const std::vector<array>&)>;
using ArgnumsVjp = std::function<std::vector<array>(
    const std::vector<array>&,
    const std::vector<array>&,
    const std::vector<int>&,
    const std::vector<array>&)>;

// Wrap `outputs`, the result of `fun(inputs)`, in a CustomTransforms primitive.
// Transforms that are not passed are derived from `fun`.
std::vector<array> make_custom_transforms(
    const ArraysFun& fun,
    std::vector<array> inputs,
    std::vector<array> outputs,
    ArgnumsVjp fun_vjp,
    const std::optional<CustomJvp>& fun_jvp,
    const std::optional<CustomVmap>& fun_vmap,
    bool synchronize_vjps) {
  StreamOrDevice s = find_stream(outputs);
  for (auto& out : outputs) {
    out = stop_gradient(out, s);
  }

  // Prepare the inputs to the primitive
  // We also add the outputs to the primitive so that it can "run" the forward
  // pass.
  inputs.insert(inputs.end(), outputs.begin(), outputs.end());

  // Make the output info
  std::vector<Shape> shapes;
  std::vector<Dtype> dtypes;
  for (const auto& out : outputs) {
    shapes.emplace_back(out.shape());
    dtypes.emplace_back(out.dtype());
  }

  return array::make_arrays(
      std::move(shapes),
      dtypes,
      std::make_shared<CustomTransforms>(
          to_stream(s),
          outputs.size(),

          std::move(fun_vjp),

          // We use the passed jvp function or compute it from the primals
          // and tangents. Only the requested primals are differentiated, the
          // others are closed over.
          fun_jvp.value_or([fun](auto primals, auto tangents, auto argnums) {
            auto partial = [&](const std::vector<array>& active) {
              auto inputs = primals;
              for (int i = 0; i < argnums.size(); i++) {
                inputs[argnums[i]] = active[i];
              }
              return fun(inputs);
            };
            std::vector<array> active;
            for (auto i : argnums) {
              active.push_back(primals[i]);
            }
            return jvp(partial, active, tangents).second;
          }),

          // Same as above, we use the passed vmap function or we compute it
          // from `fun`. The output axes is selected to be all 0s which again
          // may be suboptimal but the only thing we can do without any
          // information for `fun`.
          fun_vmap.value_or(
              [fun, out_size = outputs.size()](auto inputs, auto in_axes)
                  -> std::pair<std::vector<array>, std::vector<int>> {
                std::vector<int> out_axes(out_size, 0);
                return {vmap(fun, in_axes, out_axes)(inputs), out_axes};
              }),
          synchronize_vjps),
      inputs);
}

ArraysFun custom_function_impl(
    ArraysFun fun,
    std::optional<CustomVjp> fun_vjp,
    std::optional<CustomJvp> fun_jvp,
    std::optional<CustomVmap> fun_vmap) {
  if (!fun_vjp.has_value() && !fun_jvp.has_value() && !fun_vmap.has_value()) {
    return fun;
  }

  // We use the passed vjp function or compute it from the inputs and passed
  // cotangents. Note that this may be less efficient than using `fun`
  // directly because we may not be able to fully reuse the outputs of the
  // forward pass.
  ArgnumsVjp vjp_fun;
  if (fun_vjp) {
    vjp_fun = [fun_vjp = std::move(*fun_vjp)](
                  const std::vector<array>& primals,
                  const std::vector<array>& cotangents,
                  const std::vector<int>& argnums,
                  const std::vector<array>& outputs) {
      auto all_vjps = fun_vjp(primals, cotangents, outputs);
      std::vector<array> vjps;
      vjps.reserve(argnums.size());
      for (auto arg : argnums) {
        vjps.push_back(all_vjps[arg]);
      }
      return vjps;
    };
  } else {
    vjp_fun = [fun](
                  const std::vector<array>& primals,
                  const std::vector<array>& cotangents,
                  const std::vector<int>& argnums,
                  const std::vector<array>&) {
      return vjp(fun, primals, cotangents, argnums).second;
    };
  }

  return [fun = std::move(fun),
          vjp_fun = std::move(vjp_fun),
          fun_jvp = std::move(fun_jvp),
          fun_vmap = std::move(fun_vmap)](const std::vector<array>& args) {
    return make_custom_transforms(
        fun, args, fun(args), vjp_fun, fun_jvp, fun_vmap, false);
  };
}

// The part of a checkpointed function's graph that is built from its
// arguments. This part is recomputed for the gradient. Every other array it
// reads, for instance an array captured by a closure, is a capture. Captures
// are inputs of the CustomTransforms node so that enclosing transforms can
// propagate cotangents, tangents and batch axes to them.
//
// `record` stores the structure of the region on the first call. `replace`
// walks a graph with that structure and swaps the arrays it reads, which
// moves the first call onto the original arguments and makes every
// recomputation read the inputs of the transform that recomputes it.
class CheckpointRegion {
 public:
  // Returns the captures of the graph from `args` to `outputs`. `args` must
  // be arrays that `fun` did not see before so that depending on them means
  // being built inside `fun`.
  std::vector<array> record(
      const std::vector<array>& args,
      const std::vector<array>& outputs);

  // Replaces the arguments and the captures read by `outputs`, which must
  // have the recorded structure on top of `args`, with `new_args` and
  // `new_captures`. Pass an empty vector to keep the arrays of a kind.
  void replace(
      const std::vector<array>& args,
      const std::vector<array>& new_args,
      const std::vector<array>& new_captures,
      std::vector<array>& outputs) const;

 private:
  enum class Kind : uint8_t { Node, Seen, Arg, Capture };

  struct Slot {
    Kind kind;
    int position; // The sibling position of the array for Node and Seen
    int index; // Node, argument or capture index
  };

  struct Node {
    const std::type_info* primitive;
    int first_slot;
    int num_slots;
  };

  std::vector<Slot> outputs_;
  std::vector<Node> nodes_;
  std::vector<Slot> slots_;
};

int num_graph_inputs(const array& a) {
  return a.has_primitive() ? std::ranges::size(get_inputs(a)) : 0;
}

// Whether each array in the graph of `outputs` is in `args` or depends on
// them, by id. The walk is iterative because the arrays that do not depend on
// `args` can have arbitrarily deep graphs.
std::unordered_map<std::uintptr_t, bool> depends_on(
    const std::vector<array>& args,
    const std::vector<array>& outputs) {
  std::unordered_map<std::uintptr_t, bool> dependent;
  for (auto& a : args) {
    dependent.insert({a.id(), true});
  }
  std::vector<std::pair<const array*, int>> stack;
  for (auto& out : outputs) {
    if (!dependent.contains(out.id())) {
      stack.emplace_back(&out, 0);
    }
  }
  while (!stack.empty()) {
    auto [a, i] = stack.back();
    auto& inputs = a->inputs();
    int n = num_graph_inputs(*a);
    while (i < n && dependent.contains(inputs[i].id())) {
      i++;
    }
    if (i < n) {
      stack.back().second = i + 1;
      stack.emplace_back(&inputs[i], 0);
      continue;
    }
    stack.pop_back();
    bool d = std::any_of(inputs.begin(), inputs.begin() + n, [&](auto& in) {
      return dependent.at(in.id());
    });
    dependent.insert({a->id(), d});
    for (auto& s : a->siblings()) {
      dependent.insert({s.id(), d});
    }
  }
  return dependent;
}

std::vector<array> CheckpointRegion::record(
    const std::vector<array>& args,
    const std::vector<array>& outputs) {
  auto dependent = depends_on(args, outputs);
  std::unordered_map<std::uintptr_t, int> arg_index;
  std::unordered_map<std::uintptr_t, int> node_index;
  std::unordered_map<std::uintptr_t, int> capture_index;
  std::vector<array> captures;
  for (int i = 0; i < args.size(); i++) {
    arg_index.insert({args[i].id(), i});
  }

  // The nodes whose inputs are still to be recorded, with the first slot,
  // the number of slots and the next input of each. The walk is iterative
  // because the region can be arbitrarily deep.
  struct Frame {
    const array* a;
    int first;
    int n;
    int k;
  };
  std::vector<Frame> stack;

  // The slot of `a`. A new node is numbered now and its inputs are recorded
  // before those of any node below it on the stack.
  auto slot_of = [&](const array& a) -> Slot {
    if (auto it = arg_index.find(a.id()); it != arg_index.end()) {
      return {Kind::Arg, 0, it->second};
    }
    if (!dependent.at(a.id())) {
      auto [it, inserted] = capture_index.insert({a.id(), captures.size()});
      if (inserted) {
        captures.push_back(a);
      }
      return {Kind::Capture, 0, it->second};
    }
    int position = a.sibling_position();
    if (auto it = node_index.find(a.id()); it != node_index.end()) {
      return {Kind::Seen, position, it->second};
    }
    int index = nodes_.size();
    for (auto& o : a.outputs()) {
      node_index.insert({o.id(), index});
    }
    int first = slots_.size();
    int n = num_graph_inputs(a);
    nodes_.push_back({&typeid(a.primitive()), first, n});
    slots_.resize(first + n);
    stack.push_back({&a, first, n, 0});
    return {Kind::Node, position, index};
  };

  for (auto& out : outputs) {
    outputs_.push_back(slot_of(out));
    while (!stack.empty()) {
      auto& f = stack.back();
      if (f.k == f.n) {
        stack.pop_back();
        continue;
      }
      int k = f.k++;
      int first = f.first;
      auto& in = f.a->inputs()[k];
      auto slot = slot_of(in);
      slots_[first + k] = slot;
    }
  }
  return captures;
}

void CheckpointRegion::replace(
    const std::vector<array>& args,
    const std::vector<array>& new_args,
    const std::vector<array>& new_captures,
    std::vector<array>& outputs) const {
  auto mismatch = []() {
    throw std::runtime_error(
        "[checkpoint] The function built a different graph when it was "
        "recomputed. A checkpointed function must perform the same "
        "operations every time it is called with the same inputs.");
  };

  // The array that replaces `old` in `slot` or `old` itself.
  auto replacement = [&](const Slot& slot, const array& old) -> const array& {
    auto& values = (slot.kind == Kind::Arg) ? new_args : new_captures;
    if ((slot.kind != Kind::Arg && slot.kind != Kind::Capture) ||
        values.empty()) {
      return old;
    }
    auto& value = values[slot.index];
    if (old.shape() != value.shape() || old.dtype() != value.dtype()) {
      mismatch();
    }
    return value;
  };

  // Checks `a` against `slot` and returns whether it is a node whose inputs
  // must be walked.
  std::vector<array> nodes;
  auto check = [&](const Slot& slot, const array& a) {
    switch (slot.kind) {
      case Kind::Capture:
        return false;
      case Kind::Arg:
        if (a.id() != args[slot.index].id()) {
          mismatch();
        }
        return false;
      case Kind::Seen:
        if (slot.index >= nodes.size() ||
            a.sibling_position() != slot.position || !a.has_primitive() ||
            a.primitive_id() != nodes[slot.index].primitive_id()) {
          mismatch();
        }
        return false;
      case Kind::Node:
        break;
    }
    auto& node = nodes_[slot.index];
    if (slot.index != nodes.size() || !a.has_primitive() ||
        typeid(a.primitive()) != *node.primitive ||
        a.sibling_position() != slot.position ||
        num_graph_inputs(a) != node.num_slots) {
      mismatch();
    }
    nodes.push_back(a);
    return true;
  };

  if (outputs.size() != outputs_.size()) {
    mismatch();
  }

  // The nodes whose inputs are still to be walked, with the index of each
  // node and its next input. Only argument and capture slots are replaced and
  // they have no inputs, so each one is replaced as soon as it is checked.
  // The walk is iterative because the region can be arbitrarily deep.
  struct Frame {
    array a;
    int index;
    int k;
  };
  std::vector<Frame> stack;
  for (int i = 0; i < outputs.size(); i++) {
    if (check(outputs_[i], outputs[i])) {
      stack.push_back({outputs[i], outputs_[i].index, 0});
    }
    while (!stack.empty()) {
      auto& f = stack.back();
      auto& node = nodes_[f.index];
      if (f.k == node.num_slots) {
        stack.pop_back();
        continue;
      }
      int k = f.k++;
      auto& s = slots_[node.first_slot + k];
      auto in = f.a.inputs()[k];
      if (check(s, in)) {
        stack.push_back({std::move(in), s.index, 0});
        continue;
      }
      auto& value = replacement(s, in);
      if (value.id() != in.id()) {
        for (auto o : f.a.outputs()) {
          o.inputs()[k] = value;
        }
      }
    }
    outputs[i] = replacement(outputs_[i], outputs[i]);
  }
}

// Runs `fun` on all but the last input with the default random key set to
// the last input, then restores the key, so that a recomputation draws the
// same random numbers as the first call without consuming any.
ArraysFun with_random_key(ArraysFun fun) {
  return [fun = std::move(fun)](const std::vector<array>& inputs) {
    using random::detail::DefaultKey;
    auto saved = DefaultKey::get();
    DefaultKey::set(inputs.back());
    try {
      auto outputs = fun({inputs.begin(), inputs.end() - 1});
      DefaultKey::set(std::move(saved));
      return outputs;
    } catch (...) {
      DefaultKey::set(std::move(saved));
      throw;
    }
  };
}

ArgnumsVjp checkpoint_vjp(ArraysFun fun) {
  return [fun = std::move(fun)](
             const std::vector<array>& primals,
             const std::vector<array>& cotangents,
             const std::vector<int>& argnums,
             const std::vector<array>& outputs) -> std::vector<array> {
    // Do not recompute before the outputs and the cotangents are available.
    // Each primal waits on its own and the dependencies are not
    // differentiated, so a primal only carries the tangents it had.
    StreamOrDevice s = find_stream(outputs);
    std::vector<array> dependencies;
    for (auto& a : outputs) {
      dependencies.push_back(stop_gradient(a, s));
    }
    for (auto& a : cotangents) {
      dependencies.push_back(stop_gradient(a, s));
    }
    std::vector<array> delayed;
    for (auto& p : primals) {
      delayed.push_back(depends({p}, dependencies)[0]);
    }
    auto [__, vjps] = vjp(fun, delayed, cotangents, argnums);
    return vjps;
  };
}

} // namespace

std::function<std::vector<array>(const std::vector<array>&)> custom_function(
    std::function<std::vector<array>(const std::vector<array>&)> fun,
    std::optional<std::function<std::vector<array>(
        const std::vector<array>&,
        const std::vector<array>&,
        const std::vector<array>&)>> fun_vjp /* = std::nullopt */,
    std::optional<std::function<std::vector<array>(
        const std::vector<array>&,
        const std::vector<array>&,
        const std::vector<int>&)>> fun_jvp /* = std::nullopt */,
    std::optional<std::function<std::pair<std::vector<array>, std::vector<int>>(
        const std::vector<array>&,
        const std::vector<int>&)>> fun_vmap /* = std::nullopt */) {
  return custom_function_impl(
      std::move(fun),
      std::move(fun_vjp),
      std::move(fun_jvp),
      std::move(fun_vmap));
}

std::function<std::vector<array>(const std::vector<array>&)> custom_vjp(
    std::function<std::vector<array>(const std::vector<array>&)> fun,
    std::function<std::vector<array>(
        const std::vector<array>&,
        const std::vector<array>&,
        const std::vector<array>&)> fun_vjp) {
  return custom_function(fun, fun_vjp, std::nullopt, std::nullopt);
}

std::function<std::vector<array>(const std::vector<array>&)> checkpoint(
    std::function<std::vector<array>(const std::vector<array>&)> fun) {
  return [fun = std::move(fun)](const std::vector<array>& args) {
    // Outside of a transform the vjp of the result can never be taken.
    if (!detail::in_tracing()) {
      return make_custom_transforms(
          fun,
          args,
          fun(args),
          checkpoint_vjp(fun),
          std::nullopt,
          std::nullopt,
          true);
    }

    // The default random key is the last argument, so the random arrays are
    // recomputed from it like any array built from the arguments.
    using random::detail::DefaultKey;
    auto all_args = args;
    all_args.push_back(DefaultKey::get());
    auto keyed_fun = with_random_key(fun);

    // Trace `fun` on fresh copies of the arguments so that the arrays built
    // from them are exactly the arrays `fun` builds from its arguments. The
    // copies only delimit the region, the graph is then moved onto the
    // arguments.
    auto fallback_stream = find_stream(args);
    std::vector<array> tracers;
    for (auto& a : all_args) {
      tracers.push_back(make_tracer(a, fallback_stream));
    }
    DefaultKey::set(tracers.back());
    auto outputs = fun({tracers.begin(), tracers.end() - 1});
    if (DefaultKey::get().id() == tracers.back().id()) {
      DefaultKey::set(all_args.back());
    }
    auto region = std::make_shared<CheckpointRegion>();
    auto captures = region->record(tracers, outputs);
    region->replace(tracers, all_args, {}, outputs);
    if (captures.empty()) {
      return make_custom_transforms(
          keyed_fun,
          std::move(all_args),
          std::move(outputs),
          checkpoint_vjp(keyed_fun),
          std::nullopt,
          std::nullopt,
          true);
    }

    // The transforms see the captures as additional inputs.
    ArraysFun recompute = [keyed_fun, region, num_args = all_args.size()](
                              const std::vector<array>& inputs) {
      std::vector<array> args(inputs.begin(), inputs.begin() + num_args);
      std::vector<array> captures(inputs.begin() + num_args, inputs.end());
      auto outputs = keyed_fun(args);
      region->replace(args, {}, captures, outputs);
      return outputs;
    };
    auto inputs = std::move(all_args);
    inputs.insert(inputs.end(), captures.begin(), captures.end());
    return make_custom_transforms(
        recompute,
        std::move(inputs),
        std::move(outputs),
        checkpoint_vjp(recompute),
        std::nullopt,
        std::nullopt,
        true);
  };
}

} // namespace mlx::core
