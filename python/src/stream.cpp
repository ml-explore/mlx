// Copyright © 2023-2024 Apple Inc.

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>

#include <sstream>
#include <vector>

#include "mlx/stream.h"
#include "mlx/utils.h"
#include "python/src/random.h"

namespace mx = mlx::core;
namespace nb = nanobind;
using namespace nb::literals;

// Create a StreamContext on enter and delete it on exit. The contexts are
// stacked, so the same object can be entered more than once.
class PyStreamContext {
 public:
  PyStreamContext(mx::StreamOrDevice s) {
    if (std::holds_alternative<std::monostate>(s)) {
      throw std::runtime_error(
          "[StreamContext] Invalid argument, please specify a stream or device.");
    }
    _s = s;
  }

  void enter() {
    _contexts.push_back(new mx::StreamContext(_s));
  }

  void exit() {
    if (_contexts.empty()) {
      return;
    }
    auto* inner = _contexts.back();
    _contexts.pop_back();
    // the destructor can throw, inner is freed regardless.
    delete inner;
  }

  // ~StreamContext throws when destroyed on a different thread, which Python
  // cannot control
  ~PyStreamContext() {
    while (!_contexts.empty()) {
      try {
        exit();
      } catch (...) {
      }
    }
  }

 private:
  mx::StreamOrDevice _s;
  std::vector<mx::StreamContext*> _contexts;
};

void init_stream(nb::module_& m) {
  nb::class_<mx::Stream>(
      m,
      "Stream",
      R"pbdoc(
      A stream for running operations on a given device.
      )pbdoc")
      .def_ro("device", &mx::Stream::device)
      .def(
          "__repr__",
          [](const mx::Stream& s) {
            std::ostringstream os;
            os << s;
            return os.str();
          })
      .def(
          "__eq__",
          [](const mx::Stream& s, const nb::object& other) {
            return nb::isinstance<mx::Stream>(other) &&
                s == nb::cast<mx::Stream>(other);
          })
      .freeze();

  nb::class_<mx::ThreadLocalStream>(
      m,
      "ThreadLocalStream",
      R"pbdoc(
      A stream that will be unique per thread and can be used to run operations on a given device.
      )pbdoc")
      .def_ro("device", &mx::ThreadLocalStream::device)
      .def(
          "__repr__",
          [](const mx::ThreadLocalStream& s) {
            std::ostringstream os;
            os << "ThreadLocalStream(" << s.device << ", " << s.index << ")";
            return os.str();
          })
      .def(
          "__eq__",
          [](const mx::ThreadLocalStream& s, const nb::object& other) {
            return nb::isinstance<mx::ThreadLocalStream>(other) &&
                s == nb::cast<mx::ThreadLocalStream>(other);
          })
      .freeze();

  nb::implicitly_convertible<mx::Device::DeviceType, mx::Device>();

  m.def(
      "default_stream",
      &mx::default_stream,
      "device"_a,
      nb::sig("def default_stream(device: Device | DeviceType) -> Stream"),
      R"pbdoc(Get the device's default stream.)pbdoc");
  m.def(
      "set_default_stream",
      &mx::set_default_stream,
      "stream"_a,
      R"pbdoc(
        Set the default stream.

        This will make the given stream the default for the
        streams device. It will not change the default device.

        Args:
          stream (stream): Stream to make the default.
      )pbdoc");
  m.def(
      "new_stream",
      &mx::new_stream,
      "device"_a,
      nb::sig("def new_stream(device: Device | DeviceType) -> Stream"),
      R"pbdoc(
        Make a new stream on the given device.

        The stream can only be used on the thread where it was created on, using
        it in any other thread would result in errors.
      )pbdoc");
  m.def(
      "new_thread_unsafe_stream",
      &mx::new_thread_unsafe_stream,
      "device"_a,
      nb::sig(
          "def new_thread_unsafe_stream(device: Device | DeviceType) -> Stream"),
      R"pbdoc(
        Make a new stream that can be used in any thread.

        Unlike :func:`new_stream` which can only work on the thread of creation,
        streams created by this API can be passed to and evaluated anywhere, but
        note that currently all nodes in a graph must be evaluated in sequence
        and it is user's responsibilty to ensure there is no race condition.
      )pbdoc");
  m.def(
      "new_thread_local_stream",
      &mx::new_thread_local_stream,
      "device"_a,
      nb::sig(
          "def new_thread_local_stream(device: Device | DeviceType) -> ThreadLocalStream"),
      R"pbdoc(Make a new stream that will be unique per thread.)pbdoc");
  m.def(
      "clear_streams",
      []() {
        reset_random_state();
        nb::gil_scoped_release nogil;
        mx::clear_streams();
      },
      R"pbdoc(Destroy all streams created in current thread.)pbdoc");

  nb::class_<PyStreamContext>(m, "StreamContext", R"pbdoc(
        A context manager for setting the current device and stream.

        See :func:`stream` for usage.

        Args:
            s: The stream or device to set as the default.
  )pbdoc")
      .def(nb::init<mx::StreamOrDevice>(), "s"_a)
      .def("__enter__", [](PyStreamContext& scm) { scm.enter(); })
      .def(
          "__exit__",
          [](PyStreamContext& scm,
             const std::optional<nb::type_object>& exc_type,
             const std::optional<nb::object>& exc_value,
             const std::optional<nb::object>& traceback) { scm.exit(); },
          "exc_type"_a = nb::none(),
          "exc_value"_a = nb::none(),
          "traceback"_a = nb::none())
      .freeze();
  m.def(
      "stream",
      [](mx::StreamOrDevice s) { return PyStreamContext(s); },
      "s"_a,
      R"pbdoc(
        Create a context manager to set the default device and stream.

        Args:
            s: The :obj:`Stream` or :obj:`Device` to set as the default.

        Returns:
            A context manager that sets the default device and stream.

        Example:

        .. code-block::python

          import mlx.core as mx

          # Create a context manager for the default device and stream.
          with mx.stream(mx.cpu):
              # Operations here will use mx.cpu by default.
              pass
      )pbdoc");
  m.def(
      "synchronize",
      [](mx::StreamOrDevice s) {
        nb::gil_scoped_release nogil;
        if (std::holds_alternative<std::monostate>(s)) {
          mx::synchronize();
        } else {
          mx::synchronize(mx::to_stream(s));
        }
      },
      "stream"_a = nb::none(),
      R"pbdoc(
      Synchronize with the given stream.

      Args:
        stream (Stream, optional): Stream to synchronize. If device is
           provided the default stream for that device is used. If ``None``
           then the default stream of the default device is used.
           Default: ``None``.
      )pbdoc");
  m.def(
      "set_stream_budget",
      &mx::set_stream_budget,
      "stream"_a,
      "budget_ms"_a,
      "period_ms"_a,
      R"pbdoc(
      Limit the GPU time of a stream.

      The stream can use ``budget_ms`` of GPU time in each window of
      ``period_ms`` for load balancing between different streams. If the
      stream exhausts budget, thread will sleep until budget refreshes.

      While the thread sleeps, :func:`eval` and :func:`async_eval` do not
      return, and work on other streams in the same thread also waits,
      including streams that don't have a limit. To keep other work running,
      use a separate thread for each stream that has a budget. A budget of 0
      pauses the stream until a different thread changes or clears the budget.

      If a stream waits on other streams more than once per command buffer,
      its GPU time becomes just an estimate. Because this estimate can be
      significantly lower than the actual time, the system may not enforce
      the budget limit strictly enough, and the stream usage may end up exceeding
      its budget limit.

      .. note::

        This is an experimental API and may change in future versions.

      Args:
        stream (Stream): The GPU stream to limit.
        budget_ms (float): The GPU time in each window, in milliseconds. It
          must not be more than ``period_ms``.
        period_ms (float): The length of a window, in milliseconds.
      )pbdoc");
  m.def(
      "clear_stream_budget",
      &mx::clear_stream_budget,
      "stream"_a,
      R"pbdoc(
      Remove the GPU time limit of a stream.

      .. note::

        This is an experimental API and may change in future versions.

      Args:
        stream (Stream): The GPU stream.
      )pbdoc");
  m.def(
      "reset_stream_budget",
      &mx::reset_stream_budget,
      "stream"_a,
      R"pbdoc(
      Start a new budget window of a stream now.

      .. note::

        This is an experimental API and may change in future versions.

      Args:
        stream (Stream): The GPU stream.
      )pbdoc");
  m.def(
      "get_stream_usage",
      &mx::get_stream_usage,
      "stream"_a,
      R"pbdoc(
      Get the GPU time that a stream has used, in milliseconds.

      The usage is the total time since the stream was made, with or without a
      budget. The usage is updated after the GPU finishes the work, so it can
      be lower than the real value just after :func:`eval` returns.

      .. note::

        This is an experimental API and may change in future versions.

      Args:
        stream (Stream): The GPU stream.

      Returns:
        float: The GPU time in milliseconds.
      )pbdoc");
}
