// Copyright © 2023-2024 Apple Inc.

#include <cstdlib>
#include <functional>
#include <sstream>

#include <fmt/format.h>

#include <TargetConditionals.h>
#if TARGET_OS_OSX
#include <IOKit/IOKitLib.h>
#endif

#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#define MTL_PRIVATE_IMPLEMENTATION

#include "mlx/backend/common/utils.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/event.h"
#include "mlx/backend/metal/metal.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/utils.h"

namespace std {

// Required for putting the pointer in set.
template <typename T>
struct less<NS::SharedPtr<T>> {
  bool operator()(const NS::SharedPtr<T>& lhs, const NS::SharedPtr<T>& rhs)
      const {
    return std::less<T*>{}(lhs.get(), rhs.get());
  }
};

template <typename T>
struct hash<NS::SharedPtr<T>> {
  size_t operator()(const NS::SharedPtr<T>& p) const {
    return std::hash<T*>{}(p.get());
  }
};

} // namespace std

namespace mlx::core::metal {

namespace {

constexpr const char* default_mtllib_path = METAL_PATH;

const std::string& metal_gpu_arch() {
  static std::string gpu_arch_ = []() {
    if (const char* str = std::getenv("MLX_METAL_GPU_ARCH")) {
      return str;
    } else {
      return "";
    }
  }();
  return gpu_arch_;
}

void set_compile_options(
    MTL::CompileOptions* mtl_options,
    const fast::CompileOptions& compile_options) {
  if (__builtin_available(macOS 15, iOS 18, tvOS 18, visionOS 2, *)) {
    switch (compile_options.math_mode) {
      case fast::MathMode::Safe:
        mtl_options->setMathMode(MTL::MathModeSafe);
        break;
      case fast::MathMode::Relaxed:
        mtl_options->setMathMode(MTL::MathModeRelaxed);
        break;
      case fast::MathMode::Fast:
        mtl_options->setMathMode(MTL::MathModeFast);
        break;
      default:
        throw std::invalid_argument("[metal::Device] Invalid math mode.");
    }
  } else {
    if (compile_options.math_mode == fast::MathMode::Relaxed) {
      throw std::runtime_error(
          "[metal::Device] Metal math mode `relaxed` requires macOS 15, "
          "iOS 18, tvOS 18, or visionOS 2.");
    }
    mtl_options->setFastMathEnabled(
        compile_options.math_mode == fast::MathMode::Fast);
  }
}

auto get_metal_version() {
  auto get_metal_version_ = []() {
    if (__builtin_available(macOS 27, iOS 27, tvOS 27, visionOS 27, *)) {
      // TODO: Use MTL::LanguageVersion4_1 after metal-cpp_27 is released.
      return static_cast<MTL::LanguageVersion>((4 << 16) + 1);
    } else if (__builtin_available(macOS 26, iOS 26, tvOS 26, visionOS 26, *)) {
      return MTL::LanguageVersion4_0;
    } else if (__builtin_available(macOS 15, iOS 18, tvOS 18, visionOS 2, *)) {
      return MTL::LanguageVersion3_2;
    } else {
      return MTL::LanguageVersion3_1;
    }
  };
  static auto metal_version_ = get_metal_version_();
  return metal_version_;
}

NS::SharedPtr<MTL::Device> load_device() {
  auto pool = new_scoped_memory_pool();
  auto devices = NS::TransferPtr(MTL::CopyAllDevices());
  // In headless, sandboxed, or virtualized macOS sessions CopyAllDevices()
  // returns an empty NSArray. Indexing object(0) on an empty array raises
  // an unrecoverable NSRangeException, so guard the access and fall back to
  // CreateSystemDefaultDevice (which can also return null).
  MTL::Device* first = nullptr;
  if (devices && devices->count() > 0) {
    first = static_cast<MTL::Device*>(devices->object(0));
  }
  auto device = first ? NS::RetainPtr(first)
                      : NS::TransferPtr(MTL::CreateSystemDefaultDevice());
  if (!device) {
    throw std::runtime_error(
        "[metal::load_device] No Metal device available. This typically "
        "occurs in headless, sandboxed, or virtualized macOS sessions "
        "where the GPU is not accessible.");
  }
  return device;
}

std::pair<MTL::Library*, NS::Error*> load_library_from_path(
    MTL::Device* device,
    const char* path) {
  auto library = NS::String::string(path, NS::UTF8StringEncoding);
  NS::Error* error;
  auto lib = device->newLibrary(library, &error);

  return std::make_pair(lib, error);
}

#ifdef SWIFTPM_BUNDLE
MTL::Library* try_load_bundle(
    MTL::Device* device,
    NS::URL* url,
    const std::string& lib_name) {
  std::string bundle_path = std::string(url->fileSystemRepresentation()) + "/" +
      SWIFTPM_BUNDLE + ".bundle";
  auto bundle = NS::Bundle::alloc()->init(
      NS::String::string(bundle_path.c_str(), NS::UTF8StringEncoding));
  if (bundle != nullptr) {
    std::string resource_path =
        std::string(bundle->resourceURL()->fileSystemRepresentation()) + "/" +
        lib_name + ".metallib";
    auto [lib, error] = load_library_from_path(device, resource_path.c_str());
    if (lib) {
      return lib;
    }
  }
  return nullptr;
}

MTL::Library* try_load_framework(
    MTL::Device* device,
    NS::URL* url,
    const std::string& lib_name) {
  std::string resource_path = std::string(url->fileSystemRepresentation()) +
      "/" + lib_name + ".metallib";
  auto [lib, error] = load_library_from_path(device, resource_path.c_str());
  if (lib) {
    return lib;
  }
  return nullptr;
}
#endif

// Firstly, search for the metallib in the same path as this binary
std::pair<MTL::Library*, NS::Error*> load_colocated_library(
    MTL::Device* device,
    const std::string& relative_path) {
  auto path = current_binary_dir() / relative_path;
  if (!path.has_extension()) {
    path.replace_extension(".metallib");
  }

  return load_library_from_path(device, path.c_str());
}

std::pair<MTL::Library*, NS::Error*> load_swiftpm_library(
    MTL::Device* device,
    const std::string& lib_name) {
#ifdef SWIFTPM_BUNDLE
  MTL::Library* library =
      try_load_bundle(device, NS::Bundle::mainBundle()->bundleURL(), lib_name);
  if (library != nullptr) {
    return {library, nullptr};
  }
  auto bundles = NS::Bundle::allBundles();
  for (int i = 0, c = (int)bundles->count(); i < c; i++) {
    auto bundle = reinterpret_cast<NS::Bundle*>(bundles->object(i));
    library = try_load_bundle(device, bundle->resourceURL(), lib_name);
    if (library != nullptr) {
      return {library, nullptr};
    }
  }
  // if SWIFTPM_BUNDLE is a framework identifier, try loading from that
  auto frameworks = NS::Bundle::allFrameworks();
  for (int i = 0, c = (int)frameworks->count(); i < c; i++) {
    const auto bundle = reinterpret_cast<NS::Bundle*>(frameworks->object(i));
    const auto identifier = bundle->bundleIdentifier();
    if (identifier != nullptr &&
        !strcmp(identifier->utf8String(), SWIFTPM_BUNDLE)) {
      library = try_load_framework(device, bundle->resourceURL(), lib_name);
      if (library != nullptr) {
        return {library, nullptr};
      }
    }
  }
#endif
  return {nullptr, nullptr};
}

MTL::Library* load_default_library(MTL::Device* device) {
  // Check override path before automatic lookup
  if (!get_metallib_path().empty()) {
    auto [lib, error] =
        load_library_from_path(device, get_metallib_path().c_str());
    if (!lib) {
      throw std::runtime_error(
          fmt::format(
              "Can not load metallib from specified location \"{}\": {}.",
              get_metallib_path(),
              error->localizedDescription()->utf8String()));
    }
    return lib;
  }

  NS::Error* error[6];
  MTL::Library* lib;
  // First try the colocated mlx.metallib
  std::tie(lib, error[0]) = load_colocated_library(device, "mlx");
  if (lib) {
    return lib;
  }

  std::tie(lib, error[1]) = load_colocated_library(device, "Resources/mlx");
  if (lib) {
    return lib;
  }

#ifdef SWIFTPM_BUNDLE
  // `swift test` with the default Swift Build build system nests resource
  // bundles inside the .xctest and runs tests via the toolchain's
  // swiftpm-testing-helper, so the running binary is the toolchain helper:
  // neither Bundle.main nor Bundle.allBundles names the test bundle, and the
  // SwiftPM bundle search below cannot reach it. In that layout the metallib
  // sits at a fixed offset from the binary.
  std::tie(lib, error[5]) = load_colocated_library(
      device,
      std::string("../Resources/") + SWIFTPM_BUNDLE +
          ".bundle/Contents/Resources/default");
  if (lib) {
    return lib;
  }
#endif

  // Then try default.metallib in a SwiftPM bundle if we have one
  std::tie(lib, error[2]) = load_swiftpm_library(device, "default");
  if (lib) {
    return lib;
  }

  // Try lo load resources from Framework resources if SwiftPM wrapped as a
  // dynamic framework.
  std::tie(lib, error[3]) = load_colocated_library(device, "Resources/default");
  if (lib) {
    return lib;
  }

  // Finally try default_mtllib_path
  std::tie(lib, error[4]) = load_library_from_path(device, default_mtllib_path);
  if (!lib) {
    std::ostringstream msg;
    msg << "Failed to load the default metallib. ";
    for (int i = 0; i < 6; i++) {
      if (error[i] != nullptr) {
        msg << error[i]->localizedDescription()->utf8String() << " ";
      }
    }
    throw std::runtime_error(msg.str());
  }
  return lib;
}

MTL::Library* load_library(
    MTL::Device* device,
    const std::string& lib_name,
    const std::string& lib_path) {
  // We have been given a path that ends in metallib so try to load it
  if (lib_path.size() > 9 &&
      std::equal(lib_path.end() - 9, lib_path.end(), ".metallib")) {
    auto [lib, error] = load_library_from_path(device, lib_path.c_str());
    if (!lib) {
      std::ostringstream msg;
      msg << "Failed to load the metallib from <" << lib_path << "> with error "
          << error->localizedDescription()->utf8String();
      throw std::runtime_error(msg.str());
    }
    return lib;
  }

  // We have been given a path so try to load from lib_path / lib_name.metallib
  if (lib_path.size() > 0) {
    std::string full_path = lib_path + "/" + lib_name + ".metallib";
    auto [lib, error] = load_library_from_path(device, full_path.c_str());
    if (!lib) {
      std::ostringstream msg;
      msg << "Failed to load the metallib from <" << full_path
          << "> with error " << error->localizedDescription()->utf8String();
      throw std::runtime_error(msg.str());
    }
    return lib;
  }

  // Try to load the colocated library
  {
    auto [lib, error] = load_colocated_library(device, lib_name);
    if (lib) {
      return lib;
    }
  }

  // Try to load the library from swiftpm
  {
    auto [lib, error] = load_swiftpm_library(device, lib_name);
    if (lib) {
      return lib;
    }
  }

  std::ostringstream msg;
  msg << "Failed to load the metallib " << lib_name << ".metallib. "
      << "We attempted to load it from <" << current_binary_dir() << "/"
      << lib_name << ".metallib>";
#ifdef SWIFTPM_BUNDLE
  msg << " and from the Swift PM bundle.";
#endif
  throw std::runtime_error(msg.str());
}

} // namespace

struct CommandEncoder::Done {
  NS::SharedPtr<MTL::Fence> fence;
  std::vector<array> temporaries;
  SmallUnorderedSet<const void*> all_outputs;
  // Fences waited on, kept until completion so they are not released early.
  SmallUnorderedSet<NS::SharedPtr<MTL::Fence>, 0> waiting_on;
};

CommandEncoder::CommandEncoder(
    Device& d,
    int index,
    ResidencySets& residency_sets)
    : device_(d), residency_sets_(residency_sets) {
  auto pool = new_scoped_memory_pool();
  queue_ = NS::TransferPtr(device_.mtl_device()->newCommandQueue());
  if (!queue_) {
    throw std::runtime_error(
        "[metal::CommandEncoder] Failed to make new command queue.");
  }
  // Sets created later are attached in commit().
  residency_sets_.attach_new_sets(queue_.get(), sets_attached_);
  debug_set_stream_queue_label(queue_.get(), index);
  buffer_ = NS::RetainPtr(queue_->commandBufferWithUnretainedReferences());
  if (!buffer_) {
    throw std::runtime_error(
        "[metal::CommandEncoder] Unable to make a command buffer.");
  }
}

CommandEncoder::~CommandEncoder() {
  exiting_ = true;
  bool committed_in_dtor = false;
  if (!has_deferred_commits()) {
    try {
      synchronize();
      committed_in_dtor = true;
    } catch (...) {
      // No next buffer is needed here when nothing is deferred.
      if (!encoder_ && buffer_ && !has_deferred_commits()) {
        buffer_->commit();
        buffer_->waitUntilCompleted();
        committed_in_dtor = true;
      }
    }
  }
  if (commit_worker_.joinable()) {
    {
      std::lock_guard lk(commit_mtx_);
      commit_worker_stop_.store(true, std::memory_order_release);
    }
    commit_cv_.notify_all();
    commit_worker_.join();
  }
  auto pool = new_scoped_memory_pool();
  if (!committed_in_dtor) {
    {
      std::lock_guard lk(state_->outputs_mtx);
      for (auto& done : pending_dones_) {
        for (auto& o : done->all_outputs) {
          if (auto it = state_->prev_ce_outputs.find(o);
              it != state_->prev_ce_outputs.end() &&
              it->second == done->fence) {
            state_->prev_ce_outputs.erase(it);
          }
        }
      }
    }
    pending_dones_.clear();
    if (!signal_events_.empty()) {
      if (!state_->error.valid()) {
        state_->error.set_message(std::make_shared<std::string>(
            "[METAL] Command encoder destroyed before committing."));
      }
      for (auto& [event, value] : signal_events_) {
        event.cast<EventImpl>().latch_error(state_->error);
        event.cast<EventImpl>().signal(value);
      }
    }
  }
  cpu_wait_events_.clear();
  wait_events_.clear();
  signal_events_.clear();
  buffer_.reset();
  queue_.reset();
}

void CommandEncoder::set_buffer(
    const MTL::Buffer* buf,
    int idx,
    int64_t offset /* = 0 */) {
  // Record as both input and output to ensure synchronization between command
  // buffers
  all_inputs_.insert((void*)buf);
  all_outputs_.insert((void*)buf);
  get_command_encoder()->setBuffer(buf, offset, idx);
}

void CommandEncoder::set_input_array(
    const array& a,
    int idx,
    int64_t offset /* = 0 */) {
  if (all_inputs_.insert(a.buffer().ptr()).second) {
    buffer_sizes_ += a.data_size();
  }
#ifndef NDEBUG
  if (a.data_shared_ptr()->is_owned()) {
    registered_data_ptrs_.push_back(a.buffer().raw_ptr());
  }
#endif

  auto r_buf = static_cast<MTL::Resource*>(const_cast<void*>(a.buffer().ptr()));
  next_inputs_.insert(r_buf);
  needs_barrier_ =
      needs_barrier_ | (prev_outputs_.find(r_buf) != prev_outputs_.end());
  auto a_buf = static_cast<const MTL::Buffer*>(a.buffer().ptr());
  get_command_encoder()->setBuffer(a_buf, a.offset() + offset, idx);
}

void CommandEncoder::set_output_array(
    array& a,
    int idx,
    int64_t offset /* = 0 */) {
  // Add barriers before adding the output to the output set
  set_input_array(a, idx, offset);
  register_output_array(a);
}

void CommandEncoder::register_output_array(const array& a) {
  all_outputs_.insert(a.buffer().ptr());
#ifndef NDEBUG
  if (a.data_shared_ptr()->is_owned()) {
    registered_data_ptrs_.push_back(a.buffer().raw_ptr());
  }
#endif

  auto buf = static_cast<MTL::Resource*>(const_cast<void*>(a.buffer().ptr()));
  if (concurrent_) {
    concurrent_outputs_.insert(buf);
  } else {
    next_outputs_.insert(buf);
    needs_barrier_ =
        needs_barrier_ | (prev_inputs_.find(buf) != prev_inputs_.end());
  }
}

void CommandEncoder::add_temporary(array arr) {
  temporaries_.push_back(std::move(arr));
}

void CommandEncoder::add_temporaries(std::vector<array> arrays) {
  temporaries_.insert(
      temporaries_.end(),
      std::make_move_iterator(arrays.begin()),
      std::make_move_iterator(arrays.end()));
}

void CommandEncoder::maybeInsertBarrier() {
  if (needs_barrier_) {
    get_command_encoder()->memoryBarrier(MTL::BarrierScopeBuffers);
    needs_barrier_ = false;
    // Preserve the hash tables' buckets for reuse across barrier epochs.
    prev_inputs_.swap(next_inputs_);
    prev_outputs_.swap(next_outputs_);
  } else {
    prev_inputs_.insert(next_inputs_.begin(), next_inputs_.end());
    prev_outputs_.insert(next_outputs_.begin(), next_outputs_.end());
  }
  next_inputs_.clear();
  next_outputs_.clear();
}

void CommandEncoder::dispatch_threadgroups(
    MTL::Size grid_dims,
    MTL::Size group_dims) {
  maybeInsertBarrier();
  buffer_ops_++;
  get_command_encoder()->dispatchThreadgroups(grid_dims, group_dims);
}

void CommandEncoder::dispatch_threads(
    MTL::Size grid_dims,
    MTL::Size group_dims) {
  maybeInsertBarrier();
  buffer_ops_++;
  get_command_encoder()->dispatchThreads(grid_dims, group_dims);
}

void CommandEncoder::barrier() {
  get_command_encoder()->memoryBarrier(MTL::BarrierScopeBuffers);
}

void CommandEncoder::end_encoding(bool wait_in_flight) {
  // Each command encoder has a unique fence. We also store a map of
  // all previous outputs of command encoders to their corresponding fence.
  // - The command encoder records its inputs and outputs.
  // - Wait on a fence if any inputs in the encoder are outputs of a previous
  //   encoder.
  // - Update the map of outputs to include this command encoder's outputs.
  // - Always signal this command encoders fence.
  // - Add a completion handler for this command encoder that removes outputs
  //   from the map to limit the growth of the map and avoid unnecessary waits
  // - Temporaries are a special case as they do not cross command encoder
  //   boundaries. These can be removed early from the encoders inputs and
  //   outputs since they don't need synchronization.
  if (!encoder_) {
    return;
  }

  // Remove temporaries from inputs and outputs.
  for (auto& t : temporaries_) {
    all_outputs_.erase(t.buffer().ptr());
    all_inputs_.erase(t.buffer().ptr());
  }

  // Allocate before encoding, so a retry can redo the work.
  auto done = std::make_shared<Done>();
  pending_dones_.push_back(done);
  buffer_->addCompletedHandler([state = state_, done](MTL::CommandBuffer*) {
    std::lock_guard lk(state->outputs_mtx);
    for (auto& o : done->all_outputs) {
      if (auto it = state->prev_ce_outputs.find(o);
          it != state->prev_ce_outputs.end()) {
        if (it->second == done->fence) {
          state->prev_ce_outputs.erase(it);
        }
      }
    }
  });
  {
    std::lock_guard lk(state_->outputs_mtx);
    // A failed earlier attempt may have mapped outputs to fence_ already.
    for (auto& in : all_inputs_) {
      if (auto it = state_->prev_ce_outputs.find(in);
          it != state_->prev_ce_outputs.end() && it->second != fence_) {
        done->waiting_on.insert(it->second);
      }
    }
    // A spin wait must start after all earlier encoders, as it might block
    // earlier operations to be finished.
    // See https://github.com/ml-explore/mlx/pull/4689
    if (wait_in_flight) {
      for (auto& [_, fence] : state_->prev_ce_outputs) {
        if (fence != fence_) {
          done->waiting_on.insert(fence);
        }
      }
    }
    for (auto& out : all_outputs_) {
      state_->prev_ce_outputs[out] = fence_;
    }
  }

  for (auto& fence : done->waiting_on) {
    encoder_->waitForFence(fence.get());
  }
  encoder_->updateFence(fence_.get());
  done->fence = std::move(fence_);
  done->temporaries = std::move(temporaries_);
  done->all_outputs = std::move(all_outputs_);

  encoder_->endEncoding();
  encoder_.reset();
  needs_barrier_ = false;
  concurrent_ = false;
  prev_inputs_.clear();
  next_inputs_.clear();
  prev_outputs_.clear();
  next_outputs_.clear();
  concurrent_outputs_.clear();
  all_inputs_.clear();
#ifndef NDEBUG
  registered_data_ptrs_.clear();
#endif
}

bool CommandEncoder::has_deferred_commits() const {
  return !cpu_wait_events_.empty() ||
      has_pending_commits_.load(std::memory_order_acquire);
}

void CommandEncoder::signal_event(Event event, uint64_t value) {
  end_encoding();
  auto& impl = event.cast<EventImpl>();
  if (has_deferred_commits()) {
    impl.set_deferred(value);
  }
  // The command buffer does not retain the event, so hold it before encoding.
  auto* mtl_event = impl.mtl_event();
  signal_events_.push_back({std::move(event), value});
  buffer_->encodeSignalEvent(mtl_event, value);
}

void CommandEncoder::wait_event(Event event, uint64_t value) {
  end_encoding();
  auto& impl = event.cast<EventImpl>();
  auto* mtl_event = impl.mtl_event();
  // Read signaledValue() before load_error() so any error latched prior to
  // signal(value) is guaranteed to be observed on the already-signaled path.
  bool signaled = mtl_event->signaledValue() >= value;
  bool has_err = event.load_error() != nullptr;
  if (has_err ||
      (!signaled &&
       (event.stream().device == mlx::core::Device::cpu ||
        impl.is_deferred(value)))) {
    // Flush prior GPU work so producers waiting on it cannot deadlock, then
    // wait for the event on the host before committing subsequent GPU work.
    if (buffer_ops_ > 0 || !signal_events_.empty() ||
        wait_events_.size() > cpu_wait_events_.size()) {
      auto pool = new_scoped_memory_pool();
      commit();
    }
    cpu_wait_events_.emplace_back(event, value);
    wait_events_.push_back(std::move(event));
    return;
  }
  wait_events_.push_back(std::move(event));
  buffer_->encodeWait(mtl_event, value);
}

bool CommandEncoder::needs_commit() const {
  auto [max_ops, max_mb] = device_.get_default_max_ops_mb_per_buffer();
  max_ops = env::max_ops_per_buffer(max_ops);
  max_mb = env::max_mb_per_buffer(max_mb);
  return (buffer_ops_ > max_ops) || ((buffer_sizes_ >> 20) > max_mb);
}

void CommandEncoder::commit(std::function<void()> completion) {
  // Metal locks a command buffer's residency at commit time, so attach any
  // sets created since the last commit first.
  residency_sets_.attach_new_sets(queue_.get(), sets_attached_);
  // Make the next buffer first, so buffer_ never points at a committed one.
  auto next = NS::RetainPtr(queue_->commandBufferWithUnretainedReferences());
  if (!next) {
    throw std::runtime_error(
        "[metal::CommandEncoder] Unable to make a command buffer.");
  }
  struct CommitDone {
    std::shared_ptr<EncoderState> state;
    std::vector<Event> wait_events;
    std::vector<std::tuple<Event, uint64_t>> signal_events;
    std::function<void()> completion;
  };
  // Allocate before the events move, so a failure keeps them alive. With only
  // done captured, std::function keeps the handler inline.
  auto done = std::make_shared<CommitDone>(state_);
  buffer_->addCompletedHandler([done](MTL::CommandBuffer* cbuf) {
    auto& [state, wait_events, signal_events, completion] = *done;
    auto& error = state->error;
    if (completion) {
      completion();
    }
    // If any of the waited event has error in it, poison the encoder.
    for (auto& event : wait_events) {
      if (error.store_if_valid(event.load_error())) {
        break;
      }
    }
    // Set error only when no error happended before, to preserve the
    // earliest error.
    bool has_error = error.valid();
    if (!has_error && cbuf->status() == MTL::CommandBufferStatusError) {
      error.set_message(std::make_shared<std::string>(fmt::format(
          "[METAL] Command buffer execution failed: {}.",
          cbuf->error()->localizedDescription()->utf8String())));
      has_error = true;
    }
    // Poison all the signaled events when error happened.
    if (has_error) {
      for (auto& [event, value] : signal_events) {
        event.cast<EventImpl>().latch_error(error);
      }
    }
    // Metal won't signal the events for us on error, manually signal them
    // to avoid infinite waiting.
    if (cbuf->status() == MTL::CommandBufferStatusError) {
      for (auto& [event, value] : signal_events) {
        event.cast<EventImpl>().signal(value);
      }
    }
  });
  auto cancel_current_buffer = [&]() {
    if (completion) {
      completion();
    }
    {
      std::lock_guard lk(state_->outputs_mtx);
      for (auto& d : pending_dones_) {
        for (auto& o : d->all_outputs) {
          if (auto it = state_->prev_ce_outputs.find(o);
              it != state_->prev_ce_outputs.end() && it->second == d->fence) {
            state_->prev_ce_outputs.erase(it);
          }
        }
      }
    }
    pending_dones_.clear();
    if (!state_->error.valid()) {
      state_->error.set_message(std::make_shared<std::string>(
          "[METAL] Dependent command buffer cancelled after "
          "deferred failure."));
    }
    for (auto& [event, value] : signal_events_) {
      event.cast<EventImpl>().latch_error(state_->error);
      event.cast<EventImpl>().signal(value);
    }
    cpu_wait_events_.clear();
    wait_events_.clear();
    signal_events_.clear();
  };
  bool has_work = !pending_dones_.empty() || !signal_events_.empty() ||
      !wait_events_.empty() || buffer_ops_ > 0;
  // Read has_pending_commits_ before deferred_failed_: worker always sets
  // deferred_failed_ before clearing has_pending_commits_, so both false
  // guarantees no deferred failure is in flight (zero RMW on GPU-only path).
  if (cpu_wait_events_.empty() &&
      !has_pending_commits_.load(std::memory_order_acquire) &&
      !deferred_failed_.load(std::memory_order_acquire)) {
    pending_dones_.clear();
    done->wait_events = std::move(wait_events_);
    done->signal_events = std::move(signal_events_);
    done->completion = std::move(completion);
    buffer_->commit();
  } else {
    auto shared_completion = completion
        ? std::make_shared<std::function<void()>>(std::move(completion))
        : nullptr;
    std::function<void()> handler_cb;
    std::function<void()> cancel_cb;
    if (shared_completion) {
      handler_cb = [shared_completion]() { (*shared_completion)(); };
      cancel_cb = [shared_completion]() { (*shared_completion)(); };
    }
    auto sig_events = signal_events_;
    bool notify_worker = false;
    bool cancel_cur = false;
    bool commit_direct = false;
    {
      std::lock_guard lk(commit_mtx_);
      bool failed = deferred_failed_.load(std::memory_order_acquire);
      if (failed && commit_queue_.empty()) {
        deferred_failed_.store(false, std::memory_order_release);
      }
      if (failed && has_work) {
        cancel_cur = true;
      } else if (
          cpu_wait_events_.empty() && commit_queue_.empty() &&
          !has_pending_commits_.load(std::memory_order_relaxed)) {
        commit_direct = true;
      } else {
        if (!commit_worker_.joinable()) {
          commit_worker_ = std::thread([this]() { run_commit_worker(); });
        }
        DeferredCommit item{
            buffer_,
            std::move(cpu_wait_events_),
            std::move(sig_events),
            std::move(pending_dones_),
            std::move(cancel_cb)};
        try {
          commit_queue_.push(std::move(item));
        } catch (...) {
          cpu_wait_events_ = std::move(item.cpu_waits);
          pending_dones_ = std::move(item.dones);
          throw;
        }
        done->completion = std::move(handler_cb);
        done->wait_events = std::move(wait_events_);
        done->signal_events = std::move(signal_events_);
        has_pending_commits_.store(true, std::memory_order_release);
        notify_worker = true;
      }
    }
    if (cancel_cur) {
      if (cancel_cb) {
        completion = std::move(cancel_cb);
      }
      cancel_current_buffer();
    } else if (commit_direct) {
      pending_dones_.clear();
      done->wait_events = std::move(wait_events_);
      done->signal_events = std::move(signal_events_);
      done->completion = std::move(handler_cb);
      buffer_->commit();
    } else if (notify_worker) {
      commit_cv_.notify_one();
    }
  }
  buffer_ = std::move(next);
  buffer_ops_ = 0;
  buffer_sizes_ = 0;
}

void CommandEncoder::run_commit_worker() {
  auto outer_pool = new_scoped_memory_pool();
  auto cancel_item = [this](DeferredCommit& item) {
    if (item.completion) {
      item.completion();
    }
    {
      std::lock_guard lk(state_->outputs_mtx);
      for (auto& done : item.dones) {
        for (auto& o : done->all_outputs) {
          if (auto it = state_->prev_ce_outputs.find(o);
              it != state_->prev_ce_outputs.end()) {
            if (it->second == done->fence) {
              state_->prev_ce_outputs.erase(it);
            }
          }
        }
      }
    }
    if (!state_->error.valid()) {
      state_->error.set_message(std::make_shared<std::string>(
          "[METAL] Deferred command buffer cancelled before commit."));
    }
    for (auto& [event, value] : item.signal_events) {
      event.cast<EventImpl>().latch_error(state_->error);
      event.cast<EventImpl>().signal(value);
    }
    item.cbuf.reset();
  };
  bool queue_poisoned = false;
  auto abandon_remaining = [&](std::unique_lock<std::mutex>& lk) {
    auto pool = new_scoped_memory_pool();
    std::vector<DeferredCommit> leftover;
    while (!commit_queue_.empty()) {
      leftover.push_back(std::move(commit_queue_.front()));
      commit_queue_.pop();
    }
    deferred_failed_.store(true, std::memory_order_release);
    has_pending_commits_.store(false, std::memory_order_release);
    queue_poisoned = false;
    commit_cv_.notify_all();
    lk.unlock();
    for (auto& leftover_item : leftover) {
      cancel_item(leftover_item);
    }
  };
  while (true) {
    auto pool = new_scoped_memory_pool();
    DeferredCommit item;
    {
      std::unique_lock lk(commit_mtx_);
      commit_cv_.wait(lk, [this]() {
        return commit_worker_stop_.load(std::memory_order_acquire) ||
            !commit_queue_.empty();
      });
      if (commit_worker_stop_.load(std::memory_order_acquire)) {
        abandon_remaining(lk);
        return;
      }
      item = std::move(commit_queue_.front());
      commit_queue_.pop();
    }
    bool cancelled = queue_poisoned;
    for (auto& [event, value] : item.cpu_waits) {
      if (cancelled) {
        break;
      }
      while (true) {
        if (auto* err = event.load_error(); err != nullptr) {
          state_->error.store_if_valid(err);
          cancelled = true;
          break;
        }
        if (commit_worker_stop_.load(std::memory_order_acquire)) {
          cancelled = true;
          break;
        }
        if (event.cast<EventImpl>().wait(value, /*timeout_ms=*/10)) {
          if (auto* err = event.load_error(); err != nullptr) {
            state_->error.store_if_valid(err);
            cancelled = true;
          }
          break;
        }
      }
    }
    if (!cancelled) {
      item.cbuf->commit();
      item.cbuf.reset();
    } else {
      queue_poisoned = true;
      deferred_failed_.store(true, std::memory_order_release);
      cancel_item(item);
    }
    {
      std::unique_lock lk(commit_mtx_);
      if (commit_worker_stop_.load(std::memory_order_acquire)) {
        abandon_remaining(lk);
        return;
      }
      if (commit_queue_.empty()) {
        queue_poisoned = false;
        has_pending_commits_.store(false, std::memory_order_release);
        commit_cv_.notify_all();
      }
    }
  }
}

void CommandEncoder::synchronize() {
  auto pool = new_scoped_memory_pool();
  auto cbuf = buffer_; // retained
  end_encoding();
  commit();
  if (has_pending_commits_.load(std::memory_order_acquire)) {
    std::unique_lock lk(commit_mtx_);
    commit_cv_.wait(lk, [this]() {
      return !has_pending_commits_.load(std::memory_order_acquire) ||
          commit_worker_stop_.load(std::memory_order_acquire);
    });
    if (commit_queue_.empty()) {
      deferred_failed_.store(false, std::memory_order_release);
    }
  } else if (deferred_failed_.load(std::memory_order_acquire)) {
    std::lock_guard lk(commit_mtx_);
    if (commit_queue_.empty()) {
      deferred_failed_.store(false, std::memory_order_release);
    }
  }
  if (cbuf->status() != MTL::CommandBufferStatusNotEnqueued) {
    cbuf->waitUntilCompleted();
  }

  if (!exiting_) {
    state_->error.check();
  }
}

#ifndef NDEBUG
void CommandEncoder::verify_graph(
    const char* primitive_name,
    const std::vector<array>& inputs,
    const std::vector<array>& outputs) {
  if (exiting_) {
    return;
  }
  if (allocator::allocator().has_invalid_memory(registered_data_ptrs_)) {
    throw std::runtime_error(
        fmt::format(
            "There are invalid memory registered when calling {}::eval_gpu, "
            "which is a bug that corrupts the graph, and usually caused by "
            "temporary arrays not registered with \"add_temporary\" method.",
            primitive_name));
  }
  for (const auto& temp : temporaries_) {
    auto pred = [&temp](auto& arr) {
      return arr.data_shared_ptr() == temp.data_shared_ptr();
    };
    if (std::find_if(inputs.begin(), inputs.end(), pred) != inputs.end()) {
      throw std::runtime_error(
          fmt::format(
              "An input of array is registered as temporary when calling "
              "{}::eval_gpu, which is a bug that corrupts the graph.",
              primitive_name));
    }
    if (std::find_if(outputs.begin(), outputs.end(), pred) != outputs.end()) {
      throw std::runtime_error(
          fmt::format(
              "A output of array is registered as temporary when calling "
              "{}::eval_gpu, which is a bug that corrupts the graph.",
              primitive_name));
    }
  }
}
#endif

MTL::ComputeCommandEncoder* CommandEncoder::get_command_encoder() {
  if (!encoder_) {
    state_->error.check();
    encoder_ = NS::RetainPtr(
        buffer_->computeCommandEncoder(MTL::DispatchTypeConcurrent));
    fence_ = NS::TransferPtr(device_.mtl_device()->newFence());
  }
  return encoder_.get();
}

Device::Device() : device_(load_device()), residency_sets_(device_.get()) {
  auto pool = new_scoped_memory_pool();
  default_library_ = NS::TransferPtr(load_default_library(device_.get()));
  arch_ = metal_gpu_arch();
  if (arch_.empty()) {
    arch_ = std::string(device_->architecture()->name()->utf8String());
  }
  int ag_tens = 0;
  int ag_ones = 0;
  if (arch_.size() >= 3) {
    ag_tens = arch_[arch_.size() - 3] - '0';
    ag_ones = arch_[arch_.size() - 2] - '0';
    ag_tens = (ag_tens < 10 && ag_tens >= 0) ? ag_tens : 0;
    ag_ones = (ag_ones < 10 && ag_ones >= 0) ? ag_ones : 0;
  }
  arch_gen_ = ag_tens * 10 + ag_ones;
  auto arch = arch_.back();
  switch (arch) {
    case 'p': // phone
      max_ops_per_buffer_ = 20;
      max_mb_per_buffer_ = 40;
      break;
    case 'g': // base, pro
      max_ops_per_buffer_ = 40;
      max_mb_per_buffer_ = 40;
      break;
    case 's': // max
      max_ops_per_buffer_ = 50;
      max_mb_per_buffer_ = 50;
      break;
    case 'd': // ultra
      max_ops_per_buffer_ = 50;
      max_mb_per_buffer_ = 50;
      break;
    default: // default to medium
      max_ops_per_buffer_ = 40;
      max_mb_per_buffer_ = 40;
      break;
  }
}

Device::~Device() = default;

MTL::Library* Device::get_library(
    const std::string& name,
    const std::string& path /* = "" */) {
  {
    std::shared_lock rlock(library_mtx_);
    if (auto it = library_map_.find(name); it != library_map_.end()) {
      return it->second.get();
    }
  }

  std::unique_lock wlock(library_mtx_);
  if (auto it = library_map_.find(name); it != library_map_.end()) {
    return it->second.get();
  }

  auto new_lib = load_library(device_.get(), name, path.c_str());
  library_map_.insert({name, NS::TransferPtr(new_lib)});
  return new_lib;
}

NS::SharedPtr<MTL::Library> Device::build_library_(
    const std::string& source_string,
    const fast::CompileOptions& compile_options) {
  auto pool = new_scoped_memory_pool();

  auto ns_code =
      NS::String::string(source_string.c_str(), NS::ASCIIStringEncoding);

  NS::Error* error = nullptr;
  auto options = MTL::CompileOptions::alloc()->init()->autorelease();
  set_compile_options(options, compile_options);
  options->setLanguageVersion(get_metal_version());
#ifndef NDEBUG
  if (options->languageVersion() >= MTL::LanguageVersion3_2) {
    options->setEnableLogging(true);
  }
#endif
  auto mtl_lib = NS::TransferPtr(device_->newLibrary(ns_code, options, &error));

  // Throw error if unable to compile library
  if (!mtl_lib) {
    std::ostringstream msg;
    msg << "[metal::Device] Unable to build metal library from source\n";
    if (error) {
      msg << error->localizedDescription()->utf8String() << "\n";
    }
    throw std::runtime_error(msg.str());
  }

  return mtl_lib;
}

NS::SharedPtr<MTL::Function> Device::get_function_(
    const std::string& name,
    MTL::Library* mtl_lib) {
  auto pool = new_scoped_memory_pool();
  // Pull kernel from library
  auto ns_name = NS::String::string(name.c_str(), NS::ASCIIStringEncoding);
  return NS::TransferPtr(mtl_lib->newFunction(ns_name));
}

NS::SharedPtr<MTL::Function> Device::get_function_(
    const std::string& name,
    const std::string& specialized_name,
    const MTLFCList& func_consts,
    MTL::Library* mtl_lib) {
  if (func_consts.empty() && (specialized_name == name)) {
    return get_function_(name, mtl_lib);
  }

  auto pool = new_scoped_memory_pool();

  // Prepare function constants
  auto mtl_func_consts =
      MTL::FunctionConstantValues::alloc()->init()->autorelease();

  for (auto [value, type, index] : func_consts) {
    mtl_func_consts->setConstantValue(value, type, index);
  }

  // Prepare function desc
  auto desc = MTL::FunctionDescriptor::functionDescriptor();
  desc->setName(NS::String::string(name.c_str(), NS::ASCIIStringEncoding));
  desc->setSpecializedName(
      NS::String::string(specialized_name.c_str(), NS::ASCIIStringEncoding));
  desc->setConstantValues(mtl_func_consts);

  // Pull kernel from library
  NS::Error* error = nullptr;
  auto mtl_function = NS::TransferPtr(mtl_lib->newFunction(desc, &error));

  // Throw error if unable to build metal function
  if (!mtl_function) {
    std::ostringstream msg;
    msg << "[metal::Device] Unable to load function " << name << "\n";
    if (error) {
      msg << error->localizedDescription()->utf8String() << "\n";
    }
    throw std::runtime_error(msg.str());
  }

  return mtl_function;
}

NS::SharedPtr<MTL::ComputePipelineState> Device::get_kernel_(
    const std::string& name,
    const MTL::Function* mtl_function) {
  // Compile kernel to compute pipeline
  NS::Error* error = nullptr;
  NS::SharedPtr<MTL::ComputePipelineState> kernel;

  if (mtl_function) {
    kernel =
        NS::TransferPtr(device_->newComputePipelineState(mtl_function, &error));
  }

  // Throw error if unable to compile metal function
  if (!mtl_function || !kernel) {
    std::ostringstream msg;
    msg << "[metal::Device] Unable to load kernel " << name << "\n";
    if (error) {
      msg << error->localizedDescription()->utf8String() << "\n";
    }
    throw std::runtime_error(msg.str());
  }

  return kernel;
}

NS::SharedPtr<MTL::ComputePipelineState> Device::get_kernel_(
    const std::string& name,
    const MTL::Function* mtl_function,
    const MTL::LinkedFunctions* linked_functions) {
  // Check inputs
  if (!linked_functions) {
    return get_kernel_(name, mtl_function);
  }

  if (!mtl_function) {
    std::ostringstream msg;
    msg << "[metal::Device] Unable to load kernel " << name << "\n";
    throw std::runtime_error(msg.str());
  }

  auto pool = new_scoped_memory_pool();

  // Prepare compute pipeline state descriptor
  auto desc = MTL::ComputePipelineDescriptor::alloc()->init()->autorelease();
  desc->setComputeFunction(mtl_function);
  desc->setLinkedFunctions(linked_functions);

  // Compile kernel to compute pipeline
  NS::Error* error = nullptr;
  auto kernel = NS::TransferPtr(device_->newComputePipelineState(
      desc, MTL::PipelineOptionNone, nullptr, &error));

  // Throw error if unable to compile metal function
  if (!kernel) {
    std::ostringstream msg;
    msg << "[metal::Device] Unable to load kernel " << name << "\n";
    if (error) {
      msg << error->localizedDescription()->utf8String() << "\n";
    }
    throw std::runtime_error(msg.str());
  }

  return kernel;
}

MTL::Library* Device::get_library(
    const std::string& name,
    const fast::CompileOptions& compile_options,
    const std::function<std::string(void)>& builder) {
  {
    std::shared_lock rlock(library_mtx_);
    if (auto it = library_map_.find(name); it != library_map_.end()) {
      return it->second.get();
    }
  }

  std::unique_lock wlock(library_mtx_);
  if (auto it = library_map_.find(name); it != library_map_.end()) {
    return it->second.get();
  }

  if (!config::get("MLX_METAL_RUNTIME_COMPILE", 1)) {
    throw std::runtime_error(
        "[metal::Device] Library " + name +
        " is not loaded and runtime compilation is disabled.");
  }

  auto mtl_lib = build_library_(builder(), compile_options);
  library_map_.insert({name, mtl_lib});
  return mtl_lib.get();
}

void Device::clear_library(const std::string& name) {
  std::unique_lock wlock(library_mtx_);
  if (auto it = library_map_.find(name); it != library_map_.end()) {
    library_kernels_.erase(it->second.get());
    library_map_.erase(it);
  }
}

NS::SharedPtr<MTL::LinkedFunctions> Device::get_linked_functions_(
    const std::vector<MTL::Function*>& funcs) {
  if (funcs.empty()) {
    return nullptr;
  }

  auto pool = new_scoped_memory_pool();
  auto lfuncs = NS::TransferPtr(MTL::LinkedFunctions::linkedFunctions());
  NS::Array* funcs_arr = NS::Array::array(
      reinterpret_cast<const NS::Object* const*>(funcs.data()), funcs.size());
  lfuncs->setPrivateFunctions(funcs_arr);
  return lfuncs;
}

MTL::ComputePipelineState* Device::get_kernel_(
    const std::string& base_name,
    MTL::Library* mtl_lib,
    const std::string& hash_name,
    const MTLFCList& func_consts /* = {} */,
    const std::vector<MTL::Function*>& linked_functions /* = {} */) {
  // Single writer allowed
  std::unique_lock wlock(kernel_mtx_);

  // Try loading again to avoid loading twice
  auto& kernel_map_ = library_kernels_[mtl_lib];
  if (auto it = kernel_map_.find(hash_name); it != kernel_map_.end()) {
    return it->second.get();
  }

  auto pool = new_scoped_memory_pool();

  // Pull kernel from library
  auto mtl_function = get_function_(base_name, hash_name, func_consts, mtl_lib);

  // Compile kernel to compute pipeline
  auto mtl_linked_funcs = get_linked_functions_(linked_functions);
  auto kernel =
      get_kernel_(hash_name, mtl_function.get(), mtl_linked_funcs.get());

  // Add kernel to cache
  kernel_map_.insert({hash_name, kernel});

  return kernel.get();
}

MTL::ComputePipelineState* Device::get_kernel(
    const std::string& base_name,
    MTL::Library* mtl_lib,
    const std::string& hash_name /* = "" */,
    const MTLFCList& func_consts /* = {} */,
    const std::vector<MTL::Function*>& linked_functions /* = {} */) {
  const auto& kname = hash_name.empty() ? base_name : hash_name;
  {
    // Multiple readers allowed
    std::shared_lock lock(kernel_mtx_);

    // Look for cached kernel
    auto library_it = library_kernels_.find(mtl_lib);
    if (library_it != library_kernels_.end()) {
      auto kernel_it = library_it->second.find(kname);
      if (kernel_it != library_it->second.end()) {
        return kernel_it->second.get();
      }
    }
  }
  return get_kernel_(base_name, mtl_lib, kname, func_consts, linked_functions);
}

MTL::ComputePipelineState* Device::get_kernel(
    const std::string& base_name,
    const std::string& hash_name /*  = "" */,
    const MTLFCList& func_consts /*  = {} */,
    const std::vector<MTL::Function*>& linked_functions /*  = {} */) {
  return get_kernel(
      base_name,
      default_library_.get(),
      hash_name,
      func_consts,
      linked_functions);
}

Device& device(mlx::core::Device) {
  // Leak singleton device intentionally, to avoid cases where a compute kernel
  // returns and tries to access the object after it has been freed by the main
  // thread teardown.
  static Device* metal_device = new Device;
  return *metal_device;
}

CommandEncoder& get_command_encoder(Stream s) {
  auto& encoders = get_command_encoders();
  auto it = encoders.find(s.index);
  if (it == encoders.end()) {
    auto& global_encoders = get_global_command_encoders();
    it = global_encoders.find(s.index);
    if (it == global_encoders.end()) {
      throw std::runtime_error(
          fmt::format(
              "There is no Stream(gpu, {}) in current thread.", s.index));
    }
  }
  return it->second;
}

std::unordered_map<int, CommandEncoder>& get_command_encoders() {
  if (is_main_thread()) {
    static auto* encoders = new std::unordered_map<int, CommandEncoder>();
    return *encoders;
  } else {
    static thread_local std::unordered_map<int, CommandEncoder> encoders;
    return encoders;
  }
}

std::unordered_map<int, CommandEncoder>& get_global_command_encoders() {
  static std::unordered_map<int, CommandEncoder> encoders;
  return encoders;
}

NS::SharedPtr<NS::AutoreleasePool> new_scoped_memory_pool() {
  return NS::TransferPtr(NS::AutoreleasePool::alloc()->init());
}

bool is_nax_available() {
#ifdef MLX_METAL_NO_NAX
  return false;
#else
  auto _check_nax = []() {
    bool can_use_nax = false;
    if (__builtin_available(
            macOS 26.2, iOS 26.2, tvOS 26.2, visionOS 26.2, *)) {
      can_use_nax = true;
    }
    auto& d = metal::device(mlx::core::Device::gpu);
    auto arch = d.get_architecture().back();
    auto gen = d.get_architecture_gen();
    can_use_nax &= gen >= (arch == 'p' ? 18 : 17);
    return can_use_nax;
  };
  static bool is_nax_available_ = _check_nax();
  return is_nax_available_;
#endif
}

int gpu_core_count() {
  static int count = []() {
    int count = 0;
#if TARGET_OS_OSX
    io_iterator_t it;
    if (IOServiceGetMatchingServices(
            kIOMainPortDefault, IOServiceMatching("AGXAccelerator"), &it) !=
        KERN_SUCCESS) {
      return count;
    }
    while (io_object_t entry = IOIteratorNext(it)) {
      CFTypeRef prop = IORegistryEntryCreateCFProperty(
          entry, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
      if (prop) {
        if (CFGetTypeID(prop) == CFNumberGetTypeID()) {
          CFNumberGetValue(
              static_cast<CFNumberRef>(prop), kCFNumberIntType, &count);
        }
        CFRelease(prop);
      }
      IOObjectRelease(entry);
      if (count > 0) {
        break;
      }
    }
    IOObjectRelease(it);
#endif // TARGET_OS_OSX
    return count;
  }();
  return count;
}

} // namespace mlx::core::metal
