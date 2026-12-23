# Copyright © 2023-2024 Apple Inc.

import gc
import inspect
import io
import math
import queue
import threading
from functools import partial, wraps
from io import StringIO
from itertools import product

import mlx.core as mx
import mlx_tests
import numpy as np


class TestCompile(mlx_tests.MLXTestCase):
    def test_simple_compile(self):
        def fun(x, y):
            return x + y

        compiled_fn = mx.compile(fun)
        compiled_fn = mx.compile(fun)
        x = mx.array(1.0)
        y = mx.array(1.0)
        out = compiled_fn(x, y)
        self.assertEqual(out.item(), 2.0)

        # Try again
        out = compiled_fn(x, y)
        self.assertEqual(out.item(), 2.0)

        # Change sizes
        x = mx.array([1.0, 2.0])
        out = compiled_fn(x, y)
        self.assertTrue(mx.array_equal(out, mx.array([2.0, 3.0])))

        y = mx.array([1.0, 2.0])
        out = compiled_fn(x, y)
        self.assertTrue(mx.array_equal(out, mx.array([2.0, 4.0])))

        # Change types
        x = mx.array([1, 2], mx.int32)
        y = mx.array([1, 2], mx.int32)
        out = compiled_fn(x, y)
        self.assertEqual(out.dtype, mx.int32)
        self.assertTrue(mx.array_equal(out, mx.array([2, 4])))

    def test_compile_sigmoid_matches_eager(self):
        # Regression test: `Sigmoid` spelled an unqualified `metal::exp`, which
        # the prebuilt metallib (-fno-fast-math) resolves to the precise
        # implementation but a runtime-compiled kernel resolves to the fast
        # approximation -- so a fused compiled chain returned a different, less
        # accurate sigmoid than the eager primitive. `Exp` in the same header
        # already spells `metal::precise::exp`.
        x = mx.linspace(-12, 12, 4001)

        for dtype in (mx.float32, mx.bfloat16):
            xd = x.astype(dtype)
            expected = mx.sigmoid(xd)
            fused = mx.compile(lambda a: mx.sigmoid(a) * 1.0)(xd)
            mx.eval(expected, fused)
            self.assertTrue(mx.array_equal(fused, expected))

    def test_compile_nonfinite_constants(self):
        # Regression test: a non-finite scalar constant (NaN / infinity) baked
        # into a fused compiled kernel used to stream a bare token (e.g. `nan`)
        # into the generated kernel source, which is not a valid identifier and
        # broke compilation (notably on the Metal backend).
        x = mx.array([1.0, -1.0])

        for dtype in (mx.float32, mx.float16, mx.bfloat16):
            xd = x.astype(dtype)

            nan_fn = mx.compile(
                lambda a: mx.where(a > 0, a, mx.array(float("nan"), dtype=a.dtype))
            )
            out = nan_fn(xd)
            mx.eval(out)
            self.assertEqual(out[0].item(), 1.0)
            self.assertTrue(math.isnan(out[1].item()))

            neg_inf_fn = mx.compile(
                lambda a: mx.where(a > 0, a, mx.array(float("-inf"), dtype=a.dtype))
            )
            out = neg_inf_fn(xd)
            mx.eval(out)
            self.assertEqual(out[0].item(), 1.0)
            self.assertEqual(out[1].item(), float("-inf"))

    def test_compile_float_constant_precision(self):
        x = mx.ones((4,), dtype=mx.float32)
        for constant in (1 / 3, 128**-0.5, 0.7071067811865476):

            def fun(x, constant=constant):
                return (x * x) * constant

            self.assertTrue(mx.array_equal(mx.compile(fun)(x), fun(x)))

    def test_compile_constants_do_not_collide(self):
        x = mx.array([1.0, 2.0, 3.0])
        f1 = mx.compile(lambda x: x * 1.0 + 23.0)
        f2 = mx.compile(lambda x: x * 12.0 + 3.0)
        self.assertTrue(mx.array_equal(f1(x), mx.array([24.0, 25.0, 26.0])))
        self.assertTrue(mx.array_equal(f2(x), mx.array([15.0, 27.0, 39.0])))

    def test_compile_tuple_output_in_thread(self):
        @mx.compile
        def fun(x):
            return x + 1, x * 2

        results = []
        errors = []

        def worker():
            try:
                x = mx.array([1.0])
                y, z = fun(x)
                mx.eval(y, z)
                results.append((y.item(), z.item()))
            except Exception as e:
                errors.append(e)
            mx.clear_streams()

        for _ in range(3):
            thread = threading.Thread(target=worker)
            thread.start()
            thread.join()
            gc.collect()

        if errors:
            raise errors[0]
        self.assertEqual(results, [(2.0, 2.0)] * 3)

    def test_compile_release_on_another_thread(self):
        # A function traced on one thread but released on another must still
        # drop its cache entry, otherwise a later compile of the same id gets
        # handed the dead function's tape instead of being traced again.
        traces = []

        def fun(x):
            traces.append(1)
            return x + 1

        holder = {}
        traced = threading.Event()
        released = threading.Event()
        errors = []

        def worker():
            try:
                holder["fn"] = mx.compile(fun)
                mx.eval(holder["fn"](mx.array([1.0])))
                traced.set()
                self.assertTrue(released.wait(10))
                # The same callable, so the same id.
                fn = mx.compile(fun)
                mx.eval(fn(mx.array([1.0])))
            except Exception as e:
                errors.append(e)
            finally:
                traced.set()
            mx.clear_streams()

        # The tracing thread has to outlive the release, on exit it would tear
        # down its cache anyway.
        thread = threading.Thread(target=worker)
        thread.start()
        self.assertTrue(traced.wait(10))
        holder.clear()
        gc.collect()
        released.set()
        thread.join()

        if errors:
            raise errors[0]
        self.assertEqual(len(traces), 2)

    def test_compile_release_after_calls_from_several_threads(self):
        # Regression test: releasing a compiled function must erase its cache
        # entries on all threads that called it, not only the last one.
        scale = [1.0]

        def fun(x):
            return x * scale[0]

        jobs = queue.Queue()
        results = queue.Queue()

        # Keep the worker alive. A thread deletes its cache when it exits.
        def worker():
            while (job := jobs.get()) is not None:
                try:
                    results.put(job())
                except Exception as e:
                    results.put(e)
            mx.clear_streams()

        def on_worker(job):
            jobs.put(job)
            return results.get(timeout=10)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        # Cache entries match on the default stream, so make the worker's first.
        x = mx.array(1.0)
        on_worker(lambda: (x + 1).item())

        fn = mx.compile(fun)
        self.assertEqual(on_worker(lambda: fn(x).item()), 1.0)
        self.assertEqual(fn(x).item(), 1.0)
        del fn
        gc.collect()

        # Same function, so same id, but a new value to trace.
        scale[0] = 2.0
        fn = mx.compile(fun)
        self.assertEqual(on_worker(lambda: fn(x).item()), 2.0)
        self.assertEqual(fn(x).item(), 2.0)

        jobs.put(None)
        thread.join()

    def test_compile_grad(self):
        def loss_fn(x):
            return mx.exp(x).sum()

        grad_fn = mx.grad(loss_fn)

        x = mx.array([0.5, -0.5, 1.2])
        dfdx = grad_fn(x)
        compile_grad_fn = mx.compile(grad_fn)
        c_dfdx = grad_fn(x)

        self.assertTrue(mx.allclose(c_dfdx, dfdx))

        # Run it again without calling compile
        c_dfdx = compile_grad_fn(x)
        self.assertTrue(mx.allclose(c_dfdx, dfdx))

        # Run it again with calling compile
        c_dfdx = mx.compile(grad_fn)(x)
        self.assertTrue(mx.allclose(c_dfdx, dfdx))

        # Value and grad
        def loss_fn(x):
            return mx.exp(x).sum(), mx.sin(x)

        val_and_grad_fn = mx.value_and_grad(loss_fn)
        (loss, val), dfdx = val_and_grad_fn(x)
        (c_loss, c_val), c_dfdx = mx.compile(val_and_grad_fn)(x)

        self.assertTrue(mx.allclose(c_dfdx, dfdx))
        self.assertTrue(mx.allclose(c_loss, loss))
        self.assertTrue(mx.allclose(c_val, val))

    def test_compile_inputs_with_primitives(self):
        x = mx.array([1, 2, 3])
        y = mx.array([1, 2, 3])
        for _ in range(5):
            x = x + y
            y = y + 1

        def fun(x, y):
            return x * y

        out = fun(x, y)

        x = mx.array([1, 2, 3])
        y = mx.array([1, 2, 3])
        for _ in range(5):
            x = x + y
            y = y + 1

        c_out = mx.compile(fun)(x, y)
        self.assertTrue(mx.array_equal(out, c_out))

        # Try again
        c_out = mx.compile(fun)(x, y)
        self.assertTrue(mx.array_equal(out, c_out))

    def test_compile_with_closure(self):
        x = mx.array(1)

        def closure(y):
            return x + y

        compiled = mx.compile(closure)
        out = compiled(mx.array(1))
        self.assertEqual(out.item(), 2)

        # Try again
        out = compiled(mx.array(1))
        self.assertEqual(out.item(), 2)

        # Change the shape of the enclosed variable
        x = mx.array([1, 2])
        out = compiled(mx.array(1))

        # We still get the original input (closures are not updated)
        self.assertEqual(out.item(), 2)

        # Try with a tree of enclosed variables
        x = {"a": mx.array(1), "b": mx.array(2)}

        def closure(y):
            return x["a"] + y + x["b"]

        compiled = mx.compile(closure)
        out = compiled(mx.array(1))
        self.assertEqual(out.item(), 4)

        # Change the shape of one input
        x["a"] = mx.array([4, 5])
        out = compiled(mx.array(1))
        self.assertEqual(out.item(), 4)

        x["b"] = mx.array([-6, -8])
        out = compiled(mx.array(1))
        self.assertEqual(out.item(), 4)

        # Enclosed variable is not evaluated yet
        x = mx.array(1)
        x = x + x

        def closure(y):
            return x + y

        compiled = mx.compile(closure)
        out = compiled(mx.array(2))
        self.assertEqual(out.item(), 4)

        # And again
        out = compiled(mx.array(2))
        self.assertEqual(out.item(), 4)

    def test_function_creates_array(self):
        def fun(x):
            return x + mx.array(1)

        cfun = mx.compile(fun)
        out = cfun(mx.array(3))
        self.assertEqual(out.item(), 4)

        # And again
        out = cfun(mx.array(3))
        self.assertEqual(out.item(), 4)

    def test_enable_disable(self):
        def fun(x):
            y = x + 1
            z = x + 1
            return y + z

        def count_prims(outputs):
            buf = io.StringIO()
            mx.export_to_dot(buf, outputs)
            buf.seek(0)
            return len([line for line in buf.read().split() if "label" in line])

        x = mx.array(1.0)
        cfun = mx.compile(fun)
        n_compiled = count_prims(cfun(x))

        # Check disabled
        mx.disable_compile()
        n_uncompiled = count_prims(cfun(x))
        self.assertTrue(n_compiled < n_uncompiled)

        # Check renabled
        mx.enable_compile()
        n_enable_compiled = count_prims(cfun(x))
        self.assertEqual(n_compiled, n_enable_compiled)

    def test_compile_two_input_grad(self):
        def loss(w, x):
            y = x * w
            return (y * mx.exp(y)).sum()

        x = mx.array([1.0, 0.5, 2.0, -0.5])
        w = mx.array([-1.0, 0.3, 1.0, -0.9])

        expected_grad = mx.grad(loss)(w, x)
        compiled_grad = mx.compile(mx.grad(loss))(w, x)
        self.assertTrue(mx.allclose(expected_grad, compiled_grad))

    def test_vmap_compiled(self):
        def simple_unary(x):
            return -mx.exp(x)

        x = mx.array([[1.0, 2.0], [2.0, 3.0]])

        expected_out = mx.vmap(simple_unary)(x)
        out = mx.vmap(mx.compile(simple_unary))(x)
        self.assertTrue(mx.allclose(expected_out, out))

        def simple_binary(x, y):
            return mx.abs(mx.exp(x + y) + y)

        x = mx.array([[1.0, -3.0], [0.5, -0.5]])
        y = mx.array([[2.0, -1.0], [0.25, -0.25]])

        expected_out = mx.vmap(simple_binary)(x, y)
        out = mx.vmap(mx.compile(simple_binary))(x, y)
        self.assertTrue(mx.allclose(expected_out, out))

        expected_out = mx.vmap(simple_binary, in_axes=(0, 1))(x, y)
        out = mx.vmap(mx.compile(simple_binary), in_axes=(0, 1))(x, y)
        self.assertTrue(mx.allclose(expected_out, out))

        y = mx.array([0.25, -0.25])
        expected_out = mx.vmap(simple_binary, in_axes=(0, None))(x, y)
        out = mx.vmap(mx.compile(simple_binary), in_axes=(0, None))(x, y)
        self.assertTrue(mx.allclose(expected_out, out))

        def simple_unary_outer(x):
            x = mx.abs(x)

            @mx.compile
            def simple_unary_inner(z):
                return -mx.exp(x)

            return simple_unary_inner(x)

        expected_out = -mx.exp(mx.abs(x))
        out = mx.vmap(simple_unary_outer)(x)
        self.assertTrue(mx.allclose(expected_out, out))

    def test_vjp_vjp_compiled(self):
        def simple_unary(x):
            return -mx.exp(x)

        x = mx.array([[1.0, 2.0], [2.0, 3.0]])
        y = mx.array([[1.0, 1.0], [1.0, 1.0]])

        expected_out, expected_vjp_out = mx.vjp(simple_unary, (x,), (y,))
        out, vjp_out = mx.vjp(mx.compile(simple_unary), (x,), (y,))
        self.assertTrue(mx.allclose(expected_vjp_out[0], vjp_out[0]))
        self.assertTrue(mx.allclose(expected_out[0], out[0]))

        expected_out, expected_jvp_out = mx.jvp(simple_unary, (x,), (y,))
        out, jvp_out = mx.jvp(mx.compile(simple_unary), (x,), (y,))
        self.assertTrue(mx.allclose(expected_jvp_out[0], jvp_out[0]))
        self.assertTrue(mx.allclose(expected_out[0], out[0]))

        def simple_binary(x, y):
            return mx.abs(mx.exp(x + y) + y)

        x = mx.array([[1.0, -3.0], [0.5, -0.5]])
        y = mx.array([[2.0, -1.0], [0.25, -0.25]])
        cotans = mx.ones_like(x)

        expected_out, expected_vjp_out = mx.vjp(simple_binary, (x, y), (cotans,))
        out, vjp_out = mx.vjp(mx.compile(simple_binary), (x, y), (cotans,))
        self.assertTrue(mx.allclose(expected_out[0], out[0]))
        self.assertTrue(mx.allclose(expected_vjp_out[0], vjp_out[0]))
        self.assertTrue(mx.allclose(expected_vjp_out[1], vjp_out[1]))

        tans = (mx.ones_like(x), mx.ones_like(y))
        expected_out, expected_jvp_out = mx.jvp(simple_binary, (x, y), tans)
        out, jvp_out = mx.jvp(mx.compile(simple_binary), (x, y), tans)
        self.assertTrue(mx.allclose(expected_jvp_out[0], jvp_out[0]))
        self.assertTrue(mx.allclose(expected_out[0], out[0]))

    def test_transform_over_eval_compiled(self):
        def outer(x):
            y = mx.exp(mx.abs(x))
            mx.eval(y)
            return y.sum()

        x = mx.array([2.0, -1.0, 0.5])
        dfdx = mx.grad(outer)(x)

        @mx.compile
        def simple_unary(x):
            return mx.exp(mx.abs(x))

        def outer(x):
            y = simple_unary(x)
            mx.eval(y)
            return y.sum()

        cdfdx = mx.grad(outer)(x)
        self.assertTrue(mx.allclose(dfdx, cdfdx))

    def test_compile_capture(self):
        # Test update captured state outside compiled function
        state = {"y": mx.array(2)}

        @partial(mx.compile, inputs=state)
        def test_state(x):
            x = x + state["y"]
            return x

        test_state(mx.array(1))
        # Check the state is unchanged
        self.assertEqual(state["y"], 2)

        # Check the updated state is used
        state["y"] = mx.array(3)
        out = test_state(mx.array(1))
        self.assertEqual(out.item(), 4)

        # Capture list
        state = [mx.array(2)]

        @partial(mx.compile, inputs=state)
        def test_state(x):
            x = x + state[0]
            return x

        out = test_state(mx.array(1))
        self.assertEqual(out.item(), 3)
        state[0] = mx.array(3)
        out = test_state(mx.array(1))
        self.assertEqual(out.item(), 4)

        # Capture tuple of list
        state = ([mx.array(2)],)

        @partial(mx.compile, inputs=state)
        def test_state(x):
            x = x + state[0][0]
            return x

        out = test_state(mx.array(1))
        self.assertEqual(out.item(), 3)
        state[0][0] = mx.array(3)
        out = test_state(mx.array(1))
        self.assertEqual(out.item(), 4)

        # Test state updated inside compiled function
        state = {}

        @partial(mx.compile, outputs=state)
        def test_state(x):
            state["y"] = x + 3
            return mx.abs(x)

        test_state(mx.array(-1))
        self.assertEqual(state["y"].item(), 2)

        # Test state changed inside compiled function
        # triggers recompile
        state = {}

        @partial(mx.compile, inputs=state, outputs=state)
        def test_state(x):
            y = state.get("y", mx.array(0))
            state["y"] = x + y
            return x + 2 * y

        test_state(mx.array(1))
        self.assertEqual(state["y"].item(), 1)
        test_state(mx.array(1))
        self.assertEqual(state["y"].item(), 2)

    def test_compile_rng(self):
        @partial(mx.compile, inputs=mx.random.state, outputs=mx.random.state)
        def fun():
            return mx.random.uniform(shape=(10, 10))

        self.assertFalse(mx.allclose(fun(), fun(), 1e-2, 1e-2))

    def test_compile_rng_across_threads(self):
        # A function compiled with inputs/outputs=mx.random.state on one thread
        # must still use (and advance/seed) the calling thread's RNG state when
        # invoked from another thread, whether captured directly or nested.

        # The state sentinel is a single global object shared across threads.
        state_from_thread = {}

        def grab():
            state_from_thread["s"] = mx.random.state
            mx.clear_streams()

        t = threading.Thread(target=grab)
        t.start()
        t.join()
        self.assertIs(mx.random.state, state_from_thread["s"])

        direct = partial(mx.compile, inputs=mx.random.state, outputs=mx.random.state)(
            lambda: mx.random.uniform(shape=(10, 10))
        )

        nested_state = [{"unused": mx.array(0.0)}, mx.random.state]
        nested = partial(mx.compile, inputs=nested_state, outputs=nested_state)(
            lambda: mx.random.uniform(shape=(10, 10))
        )

        for fun in (direct, nested):
            results = {}

            def worker():
                with mx.stream(mx.cpu):
                    a = fun()
                    b = fun()
                    results["advances"] = not bool(mx.allclose(a, b, 1e-2, 1e-2).item())
                    mx.random.seed(42)
                    c = fun()
                    mx.random.seed(42)
                    d = fun()
                    results["seed_reproducible"] = bool(mx.allclose(c, d).item())
                    mx.random.seed(1234)
                    e = fun()
                    results["seed_changes"] = not bool(
                        mx.allclose(c, e, 1e-2, 1e-2).item()
                    )
                mx.clear_streams()

            t = threading.Thread(target=worker)
            t.start()
            t.join()

            self.assertTrue(results["advances"])
            self.assertTrue(results["seed_reproducible"])
            self.assertTrue(results["seed_changes"])

    def test_compile_state_capture_with_rng_updates_in_place(self):
        # Capturing mx.random.state alongside other state via outputs= must not
        # break in-place updates of the other captured containers.
        counter = {"v": mx.array(0.0)}
        state = [counter, mx.random.state]

        @partial(mx.compile, inputs=state, outputs=state)
        def step():
            counter["v"] = counter["v"] + 1.0
            return mx.random.uniform(shape=(2,))

        for _ in range(3):
            step()
        mx.eval(counter["v"])
        self.assertEqual(counter["v"].item(), 3.0)

    def test_compile_kwargs(self):
        @mx.compile
        def fun(x, y, z):
            return x + y + z

        x = mx.array(1)
        y = mx.array(2)
        z = mx.array(3)
        out = fun(x, y=y, z=z)
        self.assertEqual(out.item(), 6)

    def test_shapeless_compile(self):
        y = 1

        @partial(mx.compile, shapeless=True)
        def fun(x):
            return x + y

        x = mx.array([1, 2])
        self.assertTrue(mx.array_equal(fun(x), mx.array([2, 3])))

        # The function is not recompiled, so the change
        # to y should not be reflected in the output
        y = 2
        x = mx.array([1, 2, 3])
        self.assertTrue(mx.array_equal(fun(x), mx.array([2, 3, 4])))

        # Type change recompiles
        x = mx.array([1.0, 2.0, 3.0])
        self.assertTrue(mx.array_equal(fun(x), mx.array([3.0, 4.0, 5.0])))

        # Dim change recompiles
        x = mx.array([[1, 2, 3]])
        self.assertTrue(mx.array_equal(fun(x), mx.array([[3, 4, 5]])))

    def test_shapeless_compile_with_broadcasts(self):
        x = mx.ones((2, 2))
        y = mx.array([2, 2])

        def fun(x, y):
            return x * y

        cfun = mx.compile(fun, shapeless=True)
        self.assertTrue(mx.array_equal(cfun(x, y), fun(x, y)))
        self.assertTrue(mx.array_equal(cfun(y, x), fun(y, x)))
        y = mx.array([[3]])
        self.assertTrue(mx.array_equal(cfun(x, y), fun(x, y)))
        self.assertTrue(mx.array_equal(cfun(y, x), fun(y, x)))

    def test_shapeless_compile_with_reduction(self):
        # Test shapeless compile with a reduction
        z = 1

        @partial(mx.compile, shapeless=True)
        def fun(x, y):
            return x + y.sum(0, keepdims=True) + z

        x = mx.ones((2, 2), mx.int32)
        y = mx.ones((2, 2), mx.int32)
        self.assertTrue(mx.array_equal(fun(x, y), mx.full(shape=(2, 2), vals=4)))
        x = mx.ones((3, 3), mx.int32)
        y = mx.ones((3, 3), mx.int32)
        z = 2
        self.assertTrue(mx.array_equal(fun(x, y), mx.full(shape=(3, 3), vals=5)))

        x1 = mx.array([[1, 2], [3, 4], [5, 6]])
        x2 = mx.array([[1, 2]])

        def fun(x):
            return x * x.sum(-1, keepdims=True)

        cfun = mx.compile(fun, shapeless=True)
        mx.eval(cfun(x1))
        self.assertTrue(mx.array_equal(fun(x2), cfun(x2)))

        def fun(x):
            return x * x.sum(-1, keepdims=False)

        cfun = mx.compile(fun, shapeless=True)
        self.assertTrue(mx.array_equal(fun(x2), cfun(x2)))

        # Reduced axis becoming size 1 at runtime (including CPU backend,
        # non-contiguous views, and dtype-changing reductions)
        for dev in [mx.cpu, mx.default_device()]:
            with mx.stream(dev):
                csum0 = mx.compile(lambda x: x.sum(axis=0), shapeless=True)
                mx.eval(csum0(mx.ones((4, 8))))
                out1 = csum0(mx.arange(8, dtype=mx.float32).reshape(1, 8))
                mx.eval(out1)
                self.assertEqual(out1.shape, (8,))
                self.assertTrue(mx.array_equal(out1, mx.arange(8, dtype=mx.float32)))

                # Strided singleton input
                s_in = mx.arange(16, dtype=mx.float32).reshape(1, 16)[:, ::2]
                out_s = csum0(s_in)
                mx.eval(out_s)
                self.assertTrue(mx.array_equal(out_s, s_in.sum(axis=0)))

                # Bool -> int32 sum and float (-0.0) -> bool all
                mx.eval(csum0(mx.ones((3, 4), dtype=mx.bool_)))
                b_in = mx.array([[True, False, True, False]])
                out_b = csum0(b_in)
                mx.eval(out_b)
                self.assertEqual(out_b.dtype, mx.int32)
                self.assertTrue(mx.array_equal(out_b, b_in.sum(axis=0)))

                call0 = mx.compile(lambda x: mx.all(x, axis=0), shapeless=True)
                mx.eval(call0(mx.ones((3, 2), dtype=mx.float32)))
                nz = mx.array([[-0.0, 1.5]], dtype=mx.float32)
                out_all = call0(nz)
                mx.eval(out_all)
                self.assertEqual(out_all.dtype, mx.bool_)
                self.assertTrue(mx.array_equal(out_all, mx.array([False, True])))

    def test_shapeless_compile_scan(self):
        ops = (mx.cumsum, mx.cumprod, mx.cummin, mx.cummax, mx.logcumsumexp)
        for op, axis, reverse, inclusive in product(
            ops, (0, 1, -1), (False, True), (False, True)
        ):
            with self.subTest(
                op=op.__name__, axis=axis, reverse=reverse, inclusive=inclusive
            ):
                scan = partial(op, axis=axis, reverse=reverse, inclusive=inclusive)
                trace_count = 0

                def fun(x):
                    nonlocal trace_count
                    trace_count += 1
                    return scan(x)

                cfun = mx.compile(fun, shapeless=True)
                for shape in ((3, 4), (5, 7), (1, 2), (2, 1)):
                    with self.subTest(shape=shape):
                        x = mx.arange(math.prod(shape), dtype=mx.float32)
                        x = ((x % 7 - 3) / 4).reshape(shape)
                        expected = scan(x)
                        actual = cfun(x)
                        self.assertEqual(actual.shape, x.shape)
                        self.assertEqualArray(actual, expected, atol=1e-6, rtol=1e-6)
                        self.assertEqual(trace_count, 1)

    def test_shapeless_compile_unflatten(self):
        for axis, shape, transposed in product(
            (0, 1, -1), ((2, -1), (-1, 2), (2, -1, 2), (-1,)), (False, True)
        ):
            with self.subTest(axis=axis, shape=shape, transposed=transposed):
                trace_count = 0

                def fun(x):
                    nonlocal trace_count
                    trace_count += 1
                    return mx.unflatten(x, axis, shape)

                cfun = mx.compile(fun, shapeless=True)
                for n in (8, 12, 4, 0, 8):
                    input_shape = [3, 3, 3]
                    input_shape[axis] = n
                    x = mx.arange(math.prod(input_shape)).reshape(input_shape)
                    if transposed:
                        x = mx.contiguous(x.T).T
                    expected = mx.unflatten(x, axis, shape)
                    actual = cfun(x)
                    self.assertEqual(actual.shape, expected.shape)
                    self.assertTrue(mx.array_equal(actual, expected))
                    self.assertEqual(trace_count, 1)

    def test_shapeless_compile_unflatten_invalid_shape(self):
        for shape, invalid_sizes in (
            ((2, -1), (3, 9)),
            ((2, 4), (4, 12)),
            ((8,), (4, 12)),
        ):
            with self.subTest(shape=shape):

                def fun(x):
                    return mx.unflatten(x, 0, shape)

                cfun = mx.compile(fun, shapeless=True)
                mx.eval(cfun(mx.arange(8)))
                for n in invalid_sizes:
                    with self.assertRaises(ValueError):
                        cfun(mx.arange(n))
                self.assertTrue(mx.array_equal(cfun(mx.arange(8)), fun(mx.arange(8))))

        for shape in ((0, -1), (-1, 0), (-1, -1)):
            with self.subTest(shape=shape):
                with self.assertRaises(ValueError):
                    mx.unflatten(mx.array([]), 0, shape)

    def test_shapeless_compile_unflatten_inferred_axes(self):
        def fun(x):
            return mx.unflatten(x, 0, (2, -1)), mx.unflatten(x, 0, (-1, 4))

        cfun = mx.compile(fun, shapeless=True)
        for n in (8, 12, 4):
            x = mx.arange(n)
            for actual, expected in zip(cfun(x), fun(x)):
                self.assertEqual(actual.shape, expected.shape)
                self.assertTrue(mx.array_equal(actual, expected))

    def test_shapeless_compile_unflatten_transforms(self):
        def fun(x):
            return mx.unflatten(x, 0, (2, -1))

        grad = mx.compile(mx.grad(lambda x: mx.sum(mx.square(fun(x)))), shapeless=True)
        jvp = mx.compile(lambda x, t: mx.jvp(fun, [x], [t]), shapeless=True)
        vmap = mx.compile(mx.vmap(fun), shapeless=True)
        for n in (8, 12, 4):
            x = mx.arange(n, dtype=mx.float32)
            self.assertTrue(mx.array_equal(grad(x), 2 * x))
            primal, tangent = jvp(x, mx.ones_like(x))
            self.assertTrue(mx.array_equal(primal[0], fun(x)))
            self.assertTrue(mx.array_equal(tangent[0], mx.ones((2, n // 2))))
            batched = mx.stack([x, x + 1])
            actual = vmap(batched)
            expected = mx.stack([fun(x), fun(x + 1)])
            self.assertEqual(actual.shape, expected.shape)
            self.assertTrue(mx.array_equal(actual, expected))

    def test_shapeless_compile_gather(self):
        x = mx.zeros((1, 1, 32))

        def fun(x):
            return x[:, -1, :]

        self.assertEqual(mx.compile(fun, shapeless=True)(x).shape, (1, 32))

    def test_shapeless_compile_full_like(self):
        x_shape = (1, 1, 32)
        x = mx.zeros((x_shape))

        def zeros_fun(x):
            return mx.zeros_like(x)

        def ones_fun(x):
            return mx.ones_like(x)

        compiled_zero_like = mx.compile(zeros_fun, shapeless=True)
        compiled_ones_like = mx.compile(ones_fun, shapeless=True)

        self.assertEqual(compiled_zero_like(x).shape, x_shape)
        self.assertEqual(compiled_ones_like(x).shape, x_shape)

        y_shape = (2, 2, 16)
        y = mx.zeros(y_shape)

        self.assertEqual(compiled_zero_like(y).shape, y_shape)
        self.assertEqual(compiled_ones_like(y).shape, y_shape)

    def test_shapeless_compile_gather_qmm(self):
        K, N, num_experts = 64, 32, 4

        w = mx.random.normal((num_experts, N, K))
        qw, s, b = mx.quantize(w)
        mx.eval(qw, s, b)

        idx = mx.array([0, 1, 2, 3])
        x4 = mx.ones((num_experts, 4, K))
        x8 = mx.ones((num_experts, 8, K))

        def fn(x):
            return mx.gather_qmm(
                x, qw, s, b, lhs_indices=idx, rhs_indices=idx, transpose=True
            )

        cfn = mx.compile(fn, shapeless=True)

        self.assertEqual(cfn(x4).shape, fn(x4).shape)
        self.assertEqual(cfn(x8).shape, fn(x8).shape)

    def test_shapeless_compile_gather_mm(self):
        K, N, num_experts = 64, 32, 4

        idx = mx.array([0, 1, 2, 3])
        b = mx.random.normal((num_experts, K, N))
        mx.eval(b)

        x4 = mx.ones((num_experts, 4, K))
        x8 = mx.ones((num_experts, 8, K))

        def fn(x):
            return mx.gather_mm(x, b, lhs_indices=idx, rhs_indices=idx)

        cfn = mx.compile(fn, shapeless=True)

        self.assertEqual(cfn(x4).shape, fn(x4).shape)
        self.assertEqual(cfn(x8).shape, fn(x8).shape)

    def test_compile_scalar_constant_output(self):
        for shapeless in [False, True]:
            fun = mx.compile(lambda x: (x + 1.0, mx.array(1.0)), shapeless=shapeless)
            out, c = fun(mx.array(3.0))
            self.assertEqual(out.item(), 4.0)
            self.assertEqual(c.item(), 1.0)

        s = mx.array(7.0)
        out, c = mx.compile(lambda x: (x + 7.0, s))(mx.array([1.0, 2.0]))
        self.assertEqual(out.tolist(), [8.0, 9.0])
        self.assertEqual(c.item(), 7.0)

        # The gradient is the seed constant of the backward pass
        fun = mx.compile(mx.value_and_grad(lambda x: x + 1.0))
        value, grad = fun(mx.array(2.0))
        self.assertEqual(value.item(), 3.0)
        self.assertEqual(grad.item(), 1.0)

    def test_compile_container_sizes_in_cache_key(self):
        def fun(a, *rest):
            if len(rest) == 1:
                return a[0] * 10 + rest[0]
            return a[0] * 10 + rest[0] * 100 + rest[1]

        x, y, z = mx.array([1.0]), mx.array([2.0]), mx.array([3.0])
        cfun = mx.compile(fun)
        for _ in range(2):
            self.assertEqual(cfun([x], y, z).item(), fun([x], y, z).item())
        self.assertEqual(cfun([x, y], z).item(), fun([x, y], z).item())

        def fun(*args):
            if len(args) == 1:
                return args[0]["a"] + args[0]["b"]
            return args[0]["a"] * 10 + args[2]

        cfun = mx.compile(fun)
        for _ in range(2):
            self.assertEqual(
                cfun({"a": x}, "b", y).item(), fun({"a": x}, "b", y).item()
            )
        self.assertEqual(cfun({"a": x, "b": y}).item(), fun({"a": x, "b": y}).item())

    def test_compile_tuple_list_in_cache_key(self):
        x = mx.array([1.0])
        cfun = mx.compile(lambda t: type(t)(e * 2 for e in t))
        for _ in range(2):
            self.assertIsInstance(cfun([x]), list)
        out = cfun((x,))
        self.assertIsInstance(out, tuple)
        self.assertEqual(out[0].item(), 2.0)

    def test_compile_with_constant(self):
        # Test float
        @partial(mx.compile)
        def fun(x, y):
            return x + y

        z = fun(mx.array(1.0), 1.0)
        self.assertEqual(z.item(), 2.0)

        z = fun(mx.array(1.0), 2.0)
        self.assertEqual(z.item(), 3.0)

        z = fun(mx.array(1.0), y=1.0)
        self.assertEqual(z.item(), 2.0)

        z = fun(mx.array(1.0), y=3.0)
        self.assertEqual(z.item(), 4.0)

        # Test tuple
        @partial(mx.compile)
        def fun(x, y=(1, 2)):
            return x + y[0] + y[1]

        z = fun(mx.array(1))
        self.assertEqual(z.item(), 4)

        z = fun(mx.array(1), (2, 2))
        self.assertEqual(z.item(), 5)

        z = fun(mx.array(1), (2, 1))
        self.assertEqual(z.item(), 4)

        # Test bool
        @partial(mx.compile)
        def fun(x, y):
            if y:
                return x + 1
            else:
                return x + 2

        z = fun(mx.array(1), True)
        self.assertEqual(z.item(), 2)

        z = fun(mx.array(1), False)
        self.assertEqual(z.item(), 3)

        # Test string
        @partial(mx.compile)
        def fun(x, y):
            if y == "one":
                return x + 1
            else:
                return x + 2

        z = fun(mx.array(1), "one")
        self.assertEqual(z.item(), 2)

        z = fun(mx.array(1), "two")
        self.assertEqual(z.item(), 3)

        # Test nested constant
        @partial(mx.compile)
        def fun(x, y):
            if y[0][0] == 1:
                return x + 1
            else:
                return x + 2

        z = fun(mx.array(1), [[1]])
        self.assertEqual(z.item(), 2)

        z = fun(mx.array(1), [[0]])
        self.assertEqual(z.item(), 3)

        @partial(mx.compile)
        def fun(x, a, b):
            for ai in a:
                for bi in b:
                    x = bi * x + ai
            return x

        z = fun(mx.array(1), [1, 1], [2])
        self.assertEqual(z.item(), 7)

        z = fun(mx.array(1), [1], [1, 2])
        self.assertEqual(z.item(), 5)

        counter = [0]

        @partial(mx.compile)
        def fun(x, y):
            counter[0] += 1
            return x + y

        z = fun(mx.array(1), 1)
        self.assertEqual(z.item(), 2)

        z = fun(1, mx.array(1))
        self.assertEqual(z.item(), 2)

        self.assertEqual(counter[0], 2)

        y = 1.0

        @mx.compile
        def fun(x, constant):
            return x + y

        constant1 = "abc"
        out = fun(mx.array(0.0), constant1)
        self.assertEqual(out, mx.array(1.0))

        # new object, same value, no recompilation
        y = 2.0
        constant2 = "abc".encode("utf-8").decode("utf-8")
        out = fun(mx.array(0.0), constant2)
        self.assertEqual(out, mx.array(1.0))

        # same object, new value, recompilation
        constant2 = "xyz"
        out = fun(mx.array(0.0), constant2)
        self.assertEqual(out, mx.array(2.0))

    def test_compile_inf(self):
        @mx.compile
        def fun(x):
            return mx.isinf(x + 2)

        out = fun(mx.array([0.0]))
        self.assertEqual(out.item(), False)

    def test_unsupported_input_types(self):
        class MyClass:
            value = 1

        @mx.compile
        def fun(x, y):
            return x + y.value

        with self.assertRaises(ValueError):
            fun(mx.array(0.0), MyClass())

        with self.assertRaises(ValueError):
            fun(mx.array(0.0), y=MyClass())

    def test_compile_create_list(self):
        @mx.compile
        def fun():
            return [0.1 * mx.zeros((2,)), 0.1 * mx.zeros((2,))]

        out = fun()
        mx.eval(out)

    def test_compile_vjp(self):
        def fun(w):
            w1 = w + w
            w2 = w + w
            return w @ w1 + w2 @ w2

        def step(w):
            out, grad = mx.vjp(fun, (w,), (mx.array([[1.0, 1.0], [1.0, 1.0]]),))
            return out[0], grad[0]

        w = mx.zeros((2, 2))
        mx.eval(w)

        expected = step(w)
        out = mx.compile(step)(w)
        self.assertTrue(mx.allclose(expected[0], out[0]))
        self.assertTrue(mx.allclose(expected[1], out[1]))

        def fun(w1, w2, x):  # noqa: F811
            x = x @ w1
            y = x @ w2
            x = x + y * y
            return (x * x).sum()

        w1 = mx.zeros((4, 4))
        w2 = mx.zeros((4, 4))
        x = mx.zeros((4, 4))

        def step(w1, w2, x):
            loss, gradient = mx.value_and_grad(fun)(w1, w2, x)
            w1 = w1 + gradient
            return loss, w1

        mx.eval(x, w1, w2)
        expected = step(w1, w2, x)
        out = mx.compile(step)(w1, w2, x)

        self.assertTrue(mx.allclose(expected[0], out[0]))
        self.assertTrue(mx.allclose(expected[1], out[1]))

    def test_shapeless_mean(self):
        def mean(x):
            return mx.mean(x, keepdims=True)

        cfun = mx.compile(mean)
        out = cfun(mx.ones((5, 5)))
        self.assertTrue(mx.allclose(out, mx.array(1.0)))

        cmean = mx.compile(mean, shapeless=True)

        x = mx.ones(2)
        out = cmean(x)
        self.assertTrue(mx.allclose(out, mean(x)))

        x = mx.ones(4)
        out = cmean(x)
        self.assertTrue(mx.allclose(out, mean(x)))

        x = mx.ones(7)
        out = cmean(x)
        self.assertTrue(mx.allclose(out, mean(x)))

    def test_compile_broadcast_only(self):
        def fn(a):
            a = mx.broadcast_to(a, (1,))
            return a + a

        out = mx.compile(fn)(mx.array(2.0))
        # Make sure repr can be called
        self.assertTrue(repr(out) is not None)
        self.assertTrue(mx.array_equal(out, mx.array([4.0])))

    def test_compile_with_long_name(self):
        def fn(a, b):
            for _ in range(10):
                a = a - 1.0
                b = b - 1.0
            return a + b

        out = mx.compile(fn)(mx.array(10.0), mx.array(20.0))
        self.assertEqual(out.item(), 10.0)

    def test_compile_multi_output(self):
        def fn(x):
            ys = [x]
            for i in range(5):
                ys.append(ys[-1] + x)
            return ys, mx.sum(ys[-1])

        x = mx.ones(1, dtype=mx.int32)
        y1 = mx.compile(fn)(x)[1]
        y2 = fn(x)[1]
        self.assertEqual(y1.item(), y2.item())
        self.assertEqual(y1.item(), 6)

    def test_inf_constant(self):
        def fn(x):
            return mx.where(mx.isinf(x), 0, 1)

        x = mx.array([0, float("inf"), 1], dtype=mx.bfloat16)
        self.assertTrue(mx.array_equal(mx.compile(fn)(x), fn(x)))

    def test_max_into_equal(self):
        x = mx.random.uniform(shape=(1, 2, 2))
        mx.eval(x)

        def fn():
            maxes = mx.max(x, axis=(1, 2), keepdims=True)
            return x == maxes

        out = mx.compile(fn)()
        expected = fn()
        self.assertTrue(mx.array_equal(expected, out))

    def test_dtypes(self):
        x = mx.array([0, 1, 2, 3])
        dtypes = [mx.bool_, mx.int8, mx.uint8, mx.int16, mx.uint16]
        for dtype in dtypes:
            x = x.astype(dtype)
            mx.eval(x)

            def fn(x):
                return x * 1 + 0

            out = mx.compile(fn)(x)
            expected = fn(x)
            self.assertTrue(mx.array_equal(expected, out))

    def test_compile_without_captured_inputs(self):
        x = mx.array([1, 2, 3]) + 2

        def fn(a):
            y = x + 1
            return a + y

        with self.assertRaises(ValueError):
            y = mx.compile(fn)(x)

        x = mx.array([1.0, 2.0]) + mx.array([1.0, 2.0])
        y = None

        def fn(x):
            nonlocal y
            if y is None:
                y = mx.array([1.0, 2.0])

            y = y + x
            return y

        fn(x)
        with self.assertRaises(ValueError):
            y = mx.compile(fn)(x)

    def test_compile_dynamic_dims(self):
        a = mx.random.uniform(shape=(2,) * 10)
        b = mx.random.uniform(shape=(2,) * 10)
        a = a.T
        mx.eval(a, b)

        def fn(a, b):
            return mx.abs(a + b)

        out = mx.compile(fn)(a, b)
        expected = fn(a, b)
        self.assertTrue(mx.allclose(out, expected))

    def test_compile_many_inputs(self):
        inputs = [mx.ones((2, 2, 2, 2)) for _ in range(20)]
        inputs[0] = inputs[0].T

        @mx.compile
        def fun(*inputs):
            x = inputs[0]
            for y in inputs[1:10]:
                x = x + y
            a = inputs[10]
            for b in inputs[11:]:
                a = a + b
            return x + a

        out = fun(*inputs)
        self.assertTrue(mx.allclose(out, mx.full((2, 2), 20)))

        @mx.compile
        def fun(arrs):
            for _ in range(6):
                arrs = [x + y for x, y in zip(arrs[::2], arrs[1::2])]
            return arrs[0]

        arrs = [mx.array([1.0, 2.0]) for _ in range(64)]
        out = fun(arrs)
        self.assertTrue(mx.allclose(out, mx.array([64.0, 128.0])))

        inputs = [mx.arange(16384).astype(mx.float16) for _ in range(8)]

        def fun(inputs):
            a = inputs[0] + inputs[1]
            b = inputs[2] + inputs[3]
            c = inputs[4] + inputs[5]
            d = inputs[6] + inputs[7]
            return a * b * c * d

        out = mx.compile(fun)(inputs)
        expected = fun(inputs)
        self.assertTrue(mx.allclose(out, expected))

    def test_compile_many_outputs(self):
        @mx.compile
        def fun(arr):
            arrs = [arr] * 64
            first_arrs = None
            for _ in range(6):
                arrs = [x + y for x, y in zip(arrs[::2], arrs[1::2])]
                if first_arrs is None:
                    first_arrs = arrs
            return arrs[0], first_arrs

        out = fun(mx.array([1.0, 2.0]))
        self.assertTrue(mx.allclose(out[0], mx.array([64.0, 128.0])))

    def test_shapeless_compile_matmul(self):
        a = mx.array([0.0, 1.0, 2.0])
        b = mx.array([0.0, 1.0, 2.0])

        fun = mx.compile(lambda a, b: a @ b, shapeless=True)
        self.assertTrue(mx.allclose(fun(a, b), a @ b))

    def test_shapeless_compile_addmm(self):
        def fun(c, a, b):
            return mx.addmm(c, a, b)

        cfun = mx.compile(fun, shapeless=True)

        # First shape
        c = mx.ones((2, 4))
        a = mx.ones((2, 3))
        b = mx.ones((3, 4))
        self.assertTrue(mx.allclose(cfun(c, a, b), fun(c, a, b)))

        # Different shape, same ranks — should not recompile
        c = mx.ones((3, 5))
        a = mx.ones((3, 6))
        b = mx.ones((6, 5))
        self.assertTrue(mx.allclose(cfun(c, a, b), fun(c, a, b)))

        # With alpha and beta
        fun2 = mx.compile(
            lambda c, a, b: mx.addmm(c, a, b, alpha=2.0, beta=3.0), shapeless=True
        )
        c = mx.ones((2, 4))
        a = mx.ones((2, 3))
        b = mx.ones((3, 4))
        expected = 3.0 * c + 2.0 * (a @ b)
        self.assertTrue(mx.allclose(fun2(c, a, b), expected))

    def test_shapeless_compile_slice_update(self):
        def fun(x):
            x[2] = mx.array([3.0])
            return x

        cfun = mx.compile(fun, shapeless=True)

        a = mx.array([0.0, 1.0, 2.0, 3.0])
        self.assertTrue(mx.allclose(cfun(a), fun(a)))

        a = mx.array([0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertTrue(mx.allclose(cfun(a), fun(a)))

    def test_shapeless_compile_with_reshape(self):
        def fun(x):
            return x.reshape(x.shape[0] * x.shape[1], -1)

        compiled_fun = mx.compile(fun, shapeless=True)

        x = mx.zeros(shape=(2, 3, 4))
        out = compiled_fun(x)
        self.assertEqual(out.shape, (6, 4))

        x = mx.zeros(shape=(2, 3, 8))
        out = compiled_fun(x)
        self.assertEqual(out.shape, (6, 8))

        x = mx.zeros(shape=(5, 5, 5))

        with self.assertRaises(ValueError):
            compiled_fun(x)

    def test_compile_shapeless_with_broadcast(self):
        a = mx.array(0.0)
        b = mx.ones((2, 2))

        def fun(a):
            return mx.broadcast_to(a, b.shape)

        cfun = mx.compile(fun, shapeless=True)
        # Works on the first shape
        cfun(a)

        # Fails on a different shape
        with self.assertRaises(ValueError):
            cfun(mx.array(0.0).reshape(1, 1, 1))

        def fun(a, b):
            return mx.broadcast_arrays(a, b)

        cfun = mx.compile(fun, shapeless=True)
        a, b = cfun(a, b)
        self.assertEqual(a.shape, (2, 2))
        self.assertEqual(b.shape, (2, 2))

        # Batched matmul
        a = mx.zeros((2, 1, 4, 2))
        b = mx.zeros((3, 2, 5))

        def fun(a, b):
            return a @ b

        cfun = mx.compile(fun, shapeless=True)
        out = cfun(a, b)
        self.assertEqual(out.shape, (2, 3, 4, 5))

        # Shapeless compile should be preserved over vjp, jvp, vmap
        def fun(args):
            return sum(args).sum()

        a = mx.array(0.0)
        b = mx.ones((2, 2))

        cfun = mx.compile(mx.grad(fun), shapeless=True)
        out = cfun((a, b))

        self.assertEqual(out[0].shape, ())
        self.assertEqual(out[1].shape, (2, 2))

        out = cfun((b, a))

        self.assertEqual(out[0].shape, (2, 2))
        self.assertEqual(out[1].shape, ())

        # Shapeless compile should be preserved over vjp, jvp, vmap
        def fun(args):
            return (args[0] @ args[1]).sum()

        a = mx.zeros((2, 1, 4, 2))
        b = mx.zeros((3, 2, 5))

        cfun = mx.compile(mx.grad(fun), shapeless=True)
        out = cfun((a, b))

        self.assertEqual(out[0].shape, (2, 1, 4, 2))
        self.assertEqual(out[1].shape, (3, 2, 5))

        a = mx.zeros((3, 1, 4, 2))
        b = mx.zeros((2, 2, 5))

        out = cfun((a, b))

        self.assertEqual(out[0].shape, (3, 1, 4, 2))
        self.assertEqual(out[1].shape, (2, 2, 5))

        # Empty tensor broadcast and incompatible broadcast shapes in fused kernels
        cfun = mx.compile(lambda x, y: (x + y) * 2.0, shapeless=True)
        out = cfun(mx.ones((4, 8)), mx.ones((1, 8)))
        mx.eval(out)
        self.assertEqual(out.shape, (4, 8))

        out_empty = cfun(mx.ones((0, 8)), mx.ones((1, 8)))
        mx.eval(out_empty)
        self.assertEqual(out_empty.shape, (0, 8))

        with self.assertRaises(ValueError):
            cfun(mx.ones((2, 8)), mx.ones((5, 8)))
        with self.assertRaises(ValueError):
            cfun(mx.ones((0, 8)), mx.ones((2, 8)))

    def test_shapeless_compile_reduce_after_gather(self):
        # Reductions over dimensions that happen to have size 1 at trace time
        # used to be elided from the graph, so replays with larger dynamic
        # shapes returned stale values (issue #3201)
        buf = mx.array([10.0, 20.0, 30.0, 40.0, 50.0])
        reductions = [
            mx.sum,
            mx.mean,
            mx.prod,
            mx.min,
            mx.max,
            mx.all,
            mx.any,
            mx.argmin,
            mx.argmax,
        ]
        for reduction in reductions:

            def fun(buf, idx):
                return reduction(mx.take(buf, idx, axis=0))

            # Trace with a size-1 reduction and replay with larger sizes
            cfun = mx.compile(fun, shapeless=True)
            for n in [1, 2, 3, 4]:
                idx = mx.arange(n)
                self.assertTrue(
                    mx.array_equal(cfun(buf, idx), fun(buf, idx)),
                    f"{reduction.__name__} failed for n={n}",
                )

            # Replay with size 1 so the reduction is an identity at runtime
            cfun = mx.compile(fun, shapeless=True)
            for n in [2, 1]:
                idx = mx.arange(n)
                self.assertTrue(
                    mx.array_equal(cfun(buf, idx), fun(buf, idx)),
                    f"{reduction.__name__} failed for replay with n={n}",
                )

    def test_leaks(self):
        gc.collect()
        if mx.metal.is_available():
            mem_pre = mx.get_active_memory()
        else:
            mem_pre = 0

        def outer():
            d = {}

            def f(x):
                return d["x"]

            d["f"] = mx.compile(f)
            d["x"] = mx.array([0] * 1000)

        for _ in range(5):
            outer()
            gc.collect()

        if mx.metal.is_available():
            mem_post = mx.get_active_memory()
        else:
            mem_post = 0

        self.assertEqual(mem_pre, mem_post)

    def test_double_constant(self):
        with mx.stream(mx.cpu):
            x = mx.array([1.0], dtype=mx.float64)
            constant = math.nextafter(1.0, 2.0)

            def fun(x):
                return (x * x) * constant

            self.assertTrue(mx.array_equal(fun(x), mx.compile(fun)(x)))

    def test_shared_broadcast(self):
        def fun(x, y, z):
            yy = mx.broadcast_to(y, z.shape)
            return (x + yy * z), yy.sum()

        a = mx.random.normal((10, 10))
        b = mx.array(0.1)
        c = mx.random.normal((10, 10))
        mx.eval(a, b, c)
        fc = mx.compile(fun)
        d = fc(a, b, c)

        s = StringIO()
        mx.export_to_dot(s, a=a, b=b, c=c, d1=d[0], d2=d[1])
        s.seek(0)
        s = s.read()

        self.assertTrue("CompiledBroadcastMultiplyAdd" in s)
        d_hat = fun(a, b, c)
        self.assertTrue(mx.allclose(d[0], d_hat[0]))
        self.assertTrue(mx.allclose(d[1], d_hat[1]))

    def test_compile_large_graph_with_broadcasts(self):
        N = 20
        _as = [mx.array(2 * i, dtype=mx.float32) for i in range(N)]
        _bs = [mx.array(i, dtype=mx.float32) for i in range(N)]
        _c = mx.array(0.0)
        x = mx.random.normal((2, 2))

        def f(x):
            y = 0
            for i in range(N):
                y = y + _as[i] * x * _bs[i] * _c
            return y

        ref = f(x)
        mx.eval(ref)
        f = mx.compile(f)
        for i in range(2):
            y = f(x)
            mx.eval(y)

        self.assertTrue(mx.allclose(y, ref))

    def test_wrap_compiled(self):
        @mx.compile
        def inner():
            pass

        @wraps(inner)
        def wrapper():
            pass

    def test_compiled_preserves_attributes(self):
        def inner(x: mx.array, y: str):
            """
            A useful function.
            """
            pass

        c_inner = mx.compile(inner)
        self.assertEqual(inner.__name__, c_inner.__name__)
        self.assertEqual(inner.__qualname__, c_inner.__qualname__)
        self.assertEqual(inner.__doc__, c_inner.__doc__)
        self.assertEqual(inspect.signature(inner), inspect.signature(c_inner))

    def test_compile_with_none(self):
        @mx.compile
        def fun(x, y):
            if y is None:
                return mx.abs(x - 2.0)
            else:
                return mx.abs(x + y)

        out = fun(mx.array(1.0), None)
        self.assertEqual(out.item(), 1.0)

        out = fun(mx.array(1.0), mx.array(2.0))
        self.assertEqual(out.item(), 3.0)

    def test_compile_changing_outputs(self):
        @mx.compile
        def fun(x, y):
            if y is None:
                return 2 * x
            elif (
                isinstance(x, mx.array)
                and isinstance(y, mx.array)
                and x.dtype == y.dtype == mx.float32
            ):
                return [x + y]
            elif y.dtype == mx.bool_:
                return {"a": x, "b": y * x}
            else:
                return None

        a = fun(mx.array(1.0), mx.array(2.0))
        self.assertTrue(isinstance(a, list))
        self.assertEqual(a[0].item(), 3.0)

        b = fun(mx.array(1.0), mx.array(True))
        self.assertTrue(isinstance(b, dict))
        self.assertEqual(b["a"].item(), 1.0)
        self.assertEqual(b["b"].item(), 1.0)

        c = fun(mx.array(1.0), None)
        self.assertTrue(isinstance(c, mx.array))
        self.assertEqual(c.item(), 2.0)

        d = fun(False, mx.array(1.0))
        self.assertTrue(d is None)

    def test_compile_changing_outputs_with_state(self):
        state = [mx.array(1.0)]

        @partial(mx.compile, inputs=state, outputs=state)
        def fun(y):
            x = state[0]
            if y.dtype == mx.float32:
                state[0] = 2 * y
                return [x, y, x + y]
            elif y.dtype == mx.int32:
                state[0] *= 2
                return x + y

        for i in range(10):
            fun(mx.array(1.0))
            fun(mx.array(1))

        self.assertEqual(state[0].item(), 4)

    def test_outputs_changing(self):
        @mx.compile
        def fun(x):
            x = mx.abs(mx.negative(x))
            y = mx.abs(x)
            return x, y

        @mx.compile
        def fun2(x):
            x = mx.abs(mx.negative(x))
            y = mx.abs(x)
            return y

        a, b = fun(mx.array(-1.0))
        mx.eval(a, b)

        a = fun2(mx.array(-1.0))
        self.assertEqual(a.item(), 1.0)

    def test_multiple_compile_same_capture(self):
        def fun(do_compile):
            t = mx.ones((10,))
            u = (1.0 - t) * 0.0 + t * 3.0

            o = mx.ones((6,))
            b = o[:, None] * u

            c = b * mx.ones_like(u)

            a = mx.ones((6,))
            if do_compile:
                d = mx.compile(lambda x: x @ b)(a)
                e = mx.compile(lambda x: x @ c.T)(d)
            else:
                d = a @ b
                e = d @ c.T
            return e

        out = fun(True)
        mx.eval(out)
        expected = fun(False)
        self.assertTrue(mx.allclose(out, expected))

    def test_compile_types(self):
        from typing import NamedTuple

        class Vector(tuple):
            pass

        class State(NamedTuple):
            a: mx.array
            b: mx.array

        def transform(x: State):
            return State(x.a + 10, x.b * 10)

        def transform_tuple(t):
            return (t[0] + 10, t[1] * 10)

        def transform_vector(t):
            return Vector([t[0] + 10, t[1] * 10])

        _x = State(mx.array(1), mx.array(2))

        compiled_transform = mx.compile(transform)
        compiled_transform_tuple = mx.compile(transform_tuple)
        compiled_transform_vector = mx.compile(transform_vector)

        x_batch_tuple = (mx.array([1, 2, 3]), mx.array([4, 5, 6]))
        out1 = compiled_transform_tuple(x_batch_tuple)

        self.assertTrue(isinstance(out1, tuple))
        self.assertTrue(mx.array_equal(out1[0], mx.array([11, 12, 13])))
        self.assertTrue(mx.array_equal(out1[1], mx.array([40, 50, 60])))

        x_batch = State(mx.array([1, 2, 3]), mx.array([4, 5, 6]))
        out2 = compiled_transform(x_batch)
        self.assertTrue(isinstance(out2, State))
        self.assertTrue(mx.array_equal(out2.a, mx.array([11, 12, 13])))
        self.assertTrue(mx.array_equal(out2.b, mx.array([40, 50, 60])))

        x_batch_vector = Vector([mx.array([1, 2, 3]), mx.array([4, 5, 6])])
        out3 = compiled_transform_vector(x_batch_vector)
        self.assertTrue(isinstance(out3, Vector))
        self.assertTrue(mx.array_equal(out3[0], mx.array([11, 12, 13])))
        self.assertTrue(mx.array_equal(out3[1], mx.array([40, 50, 60])))

    def test_compile_output_with_siblings(self):
        @mx.compile
        def fun(x, y):
            return mx.divmod(mx.abs(x), mx.abs(y))[0]

        out = fun(mx.array(1.0), mx.array(1.0))
        self.assertEqual(out.item(), 1.0)

        # Make sure the following compiles without issue
        def loss_fn(params, x):
            emb, w = params
            return mx.fast.layer_norm(emb[x], w, None, 1e-4).sum()

        emb = mx.zeros((10, 32))
        w = mx.zeros((32,))

        loss_and_grad_fn = mx.value_and_grad(loss_fn)

        x = mx.zeros(shape=(4, 32), dtype=mx.int32)
        mx.eval(x, emb, w)

        @mx.compile
        def step(emb, w, x):
            loss, grads = loss_and_grad_fn((emb, w), x)
            return loss, grads

        loss, grads = step(emb, w, x)
        mx.eval(loss, grads)

    def test_compile_donates_input_buffer(self):
        mx.set_default_device(mx.cpu)

        def fun(x):
            return mx.sin(x) + 1

        compiled_fn = mx.compile(fun)

        input = mx.arange(16, dtype=mx.float32)
        mx.eval(input)
        in_ptr = np.asarray(input, copy=False).__array_interface__["data"][0]

        out = compiled_fn(input)
        del input  # Ensure the reference is dropped
        mx.eval(out)

        self.assertEqual(
            np.asarray(out, copy=False).__array_interface__["data"][0], in_ptr
        )

    def test_compile_negative_strides(self):
        # 1D negative stride with elementwise expression
        @mx.compile
        def f(x):
            return 2.0 * x[::-1]

        x = mx.arange(8, dtype=mx.float32)
        expected = 2.0 * x[::-1]
        self.assertTrue(mx.array_equal(f(x), expected))

        # 1D negative stride with slice update
        def g_eager(x):
            base = mx.zeros_like(x)
            base[::-1] += 2.0 * x[::-1]
            return base

        g_compiled = mx.compile(g_eager)
        expected = g_eager(x)
        self.assertTrue(mx.array_equal(g_compiled(x), expected))

        # 2D negative stride
        @mx.compile
        def h(x):
            return x[::-1] + 1.0

        y = mx.arange(12, dtype=mx.float32).reshape(3, 4)
        expected = y[::-1] + 1.0
        self.assertTrue(mx.array_equal(h(y), expected))

        # Mixed positive and negative strides
        @mx.compile
        def m(x):
            return x[::-1, ::2] * 3.0

        z = mx.arange(24, dtype=mx.float32).reshape(4, 6)
        expected = z[::-1, ::2] * 3.0
        self.assertTrue(mx.array_equal(m(z), expected))

        # 4D negative stride (exercises work_per_thread > 1 path)
        @mx.compile
        def p(x):
            return x + 1.0

        w = mx.arange(120, dtype=mx.float32).reshape(2, 3, 4, 5)
        expected = w[::-1, :, ::-1, :] + 1.0
        self.assertTrue(mx.array_equal(p(w[::-1, :, ::-1, :]), expected))

    def test_compile_abs_unsigned(self):
        # abs has to compile for the wider unsigned types too
        def fun(x):
            return mx.abs(x) + 1

        for dtype in [mx.uint8, mx.uint16, mx.uint32, mx.uint64]:
            x = mx.array([1, 2, 3], dtype)
            self.assertTrue(mx.array_equal(mx.compile(fun)(x), fun(x)))

    def test_compiled_subnormal_bool_cast(self):
        f32_sub = mx.array(np.array([0x00000001] * 4, dtype=np.uint32)).view(mx.float32)
        f16_sub = mx.array(np.array([0x0001] * 4, dtype=np.uint16)).view(mx.float16)
        bf16_sub = mx.array(np.array([0x0001] * 4, dtype=np.uint16)).view(mx.bfloat16)

        # A single-op compile does not fuse; the fused path needs >= 2 ops.
        fn = mx.compile(lambda x: mx.broadcast_to(x, (2, 4)).astype(mx.bool_))
        for sub in (f32_sub, f16_sub, bf16_sub):
            self.assertTrue(mx.all(fn(sub)).item())

    def test_compile_different_log_bases(self):
        # The logs are intermediates, since outputs are not simplified.
        def entropies(p):
            nats = -mx.sum(p * mx.log(p))
            bits = -mx.sum(p * mx.log2(p))
            return mx.stack([nats, bits])

        p = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
        expected = np.array(
            [-(p * np.log(p)).sum(), -(p * np.log2(p)).sum()], dtype=np.float32
        )
        out = mx.compile(entropies)(mx.array(p))
        self.assertTrue(np.allclose(out, expected, atol=1e-5))

    def test_compile_equal_nan(self):
        def fun(x):
            return mx.stack(
                [mx.array_equal(x, x), mx.array_equal(x, x, equal_nan=True)]
            )

        x = mx.array([1.0, float("nan"), 3.0])
        self.assertTrue(mx.array_equal(mx.compile(fun)(x), mx.array([False, True])))

    def test_compile_fused_reduce(self):
        def is_fused(out):
            s = StringIO()
            mx.export_to_dot(s, out)
            return any(
                ("Compiled" in line and line.split('"')[1].endswith(r))
                for line in s.getvalue().splitlines()
                if "label" in line
                for r in ["Sum", "Prod", "Max", "Min", "And", "Or"]
            )

        fusion = mx.default_device() == mx.gpu and mx.metal.is_available()

        def check(fun, *args, fused=True, atol=1e-5, rtol=1e-5):
            mx.eval(args)
            expected = fun(*args)
            out = mx.compile(fun)(*args)
            if fusion:
                self.assertEqual(is_fused(out), fused)
            self.assertEqual(out.shape, expected.shape)
            self.assertEqual(out.dtype, expected.dtype)
            self.assertTrue(
                mx.allclose(out, expected, atol=atol, rtol=rtol, equal_nan=True)
            )

        x = mx.random.normal((33, 47, 65))
        y = mx.random.normal((33, 47, 65))

        # Reduction types and axes
        for op in [mx.sum, mx.prod, mx.max, mx.min]:
            for axis in [None, -1, (1, 2), (0, 1, 2)]:
                check(lambda a, b: op(mx.tanh(a) * b, axis=axis), x, y)
        for op in [mx.all, mx.any]:
            check(lambda a, b: op(a > b, axis=-1), x, y)
            check(lambda a, b: op(a > b), x, y)
        check(lambda a, b: mx.sum(a * b, axis=-1, keepdims=True), x, y)
        check(lambda a, b: mx.mean(a * b, axis=(1, 2)), x, y)

        # Broadcast and scalar inputs
        w = mx.random.normal((65,))
        mu = mx.random.normal((33, 47, 1))
        s = mx.array(2.0)
        check(lambda a, b: mx.sum(a * b, axis=-1), x, w)
        check(lambda a, b: mx.sum(a * b, axis=-1), x, mu)
        check(lambda a, b, c: mx.sum((a - b) * c + 1.0, axis=-1), x, mu, s)
        check(lambda a: mx.var(a, axis=-1), x, atol=1e-4)
        check(lambda a, b: mx.sum(a * b, axis=(1, 2)), x, w)

        # Short, long and split rows
        for shape in [(1000, 3), (1000, 64), (7, 100000), (1 << 20,)]:
            a = mx.random.normal(shape)
            b = mx.random.normal(shape)
            check(lambda a, b: mx.sum(a * b, axis=-1), a, b, atol=1e-3, rtol=1e-4)
            check(lambda a, b: mx.max(mx.abs(a - b), axis=-1), a, b)

        # Column reductions
        check(lambda a, b: mx.sum(a * b, axis=0), x, y)
        check(lambda a, b: mx.sum(a * b, axis=1), x, y)
        check(lambda a, b: mx.max(a * b, axis=(0, 1)), x, y)
        check(lambda a, b: mx.sum(a * b, axis=0), x, w)
        check(lambda a, b: mx.sum(a * b, axis=(0, 1)), x, mu)
        check(lambda a, b: mx.sum(a * b, axis=-1), x.swapaxes(1, 2), y.swapaxes(1, 2))
        for shape in [(100000, 3), (100000, 200), (50, 1000), (3, 64)]:
            a = mx.random.normal(shape)
            b = mx.random.normal(shape)
            check(lambda a, b: mx.sum(a * b, axis=0), a, b, atol=1e-3, rtol=1e-4)
            check(lambda a, b: mx.min(a - b, axis=0), a, b)

        # Interior size-1 axes and 1-element split column outputs
        s1 = mx.random.normal((16, 32, 1, 32))
        s2 = mx.random.normal((16, 32, 1, 32))
        check(
            lambda a, b: mx.sum(a * b, axis=(1, 2, 3)),
            s1,
            s2,
            atol=1e-3,
            rtol=1e-4,
        )
        check(lambda a, b: mx.sum(a * b, axis=0), s1, s2, atol=1e-4, rtol=1e-4)
        c1 = mx.random.normal((100000, 2))[:, :1]
        c2 = mx.random.normal((100000, 2))[:, :1]
        check(lambda a, b: mx.sum(a * b, axis=0), c1, c2, atol=1e-2, rtol=1e-3)
        check(
            lambda a, b: mx.sum(a * b, axis=1),
            mx.random.normal((64, 2, 5)),
            mx.random.normal((64, 2, 1)),
            atol=1e-4,
        )

        # Layouts which use the unfused kernels at run time
        check(lambda a, b: mx.sum(a * b), x, w)
        check(lambda a, b: mx.sum(a * b, axis=-1), x[::-1], y)
        check(lambda a, b: mx.sum(a * b, axis=-1), x[:, :, ::-1], y)
        check(lambda a, b: mx.sum(a * b, axis=0), x[:, :, ::-1], y)
        check(lambda a, b: mx.sum(a * b, axis=0), x[::-1], y)
        check(lambda a, b: mx.sum(a * b, axis=(0, 2)), x, y)
        check(lambda a, b: mx.max(a * b, axis=(0, 2)), x[::-1], y)

        # Non-contiguous inputs which are still fused
        check(lambda a, b: mx.sum(a * b), x.T, y.T)
        check(lambda a, b: mx.sum(a * b, axis=-1), x[:, 3:40, 5:], y[:, 3:40, 5:])

        # Full reduction over broadcast views and non-0D captured constants
        check(
            lambda a: mx.sum(a * 2.0),
            mx.broadcast_to(mx.array([1.0, 2.0]), (100, 2)),
        )
        check(lambda a: mx.sum(a * 2.0), mx.broadcast_to(mx.array(1.0), (1000,)))
        c = mx.array([2.0])
        mx.eval(c)
        check(lambda a: mx.sum(a + c), x.T)

        # Types
        for t in [mx.float16, mx.bfloat16, mx.int32, mx.uint8, mx.bool_]:
            half = t in [mx.float16, mx.bfloat16]
            a = (x if half else x * 4).astype(t)
            b = (y if half else y * 4).astype(t)
            tol = 0.5 if half else 1e-5
            check(lambda a, b: mx.sum(a + b, axis=-1), a, b, atol=tol, rtol=tol)
            check(lambda a, b: mx.max(a * b, axis=-1), a, b, atol=tol, rtol=tol)
            check(lambda a, b: mx.sum(a * b, axis=0), a, b, atol=tol, rtol=tol)
        # CUDA codegen does not support complex casts
        if fusion:
            check(lambda a: mx.sum(mx.abs(a), axis=-1), x.astype(mx.complex64))
            check(
                lambda a: mx.sum(a * 2),
                x.astype(mx.complex64),
                fused=False,
                atol=1e-3,
                rtol=1e-4,
            )

        # Split float16 / bfloat16 sum and prod
        for t in [mx.float16, mx.bfloat16]:
            for shape, axis in [((32768,), -1), ((3, 32768), -1), ((32768, 16), 0)]:
                a = mx.random.uniform(-0.1, 0.1, shape).astype(t)
                b = mx.random.uniform(-0.1, 0.1, shape).astype(t)
                check(
                    lambda a, b: mx.sum(a * b, axis=axis),
                    a,
                    b,
                    atol=0.05,
                    rtol=0.05,
                )
                idx = mx.arange(32768)
                if len(shape) == 2:
                    idx = idx[:, None] if axis == 0 else idx[None, :]
                p1 = mx.where((idx % 4096) == 0, mx.array(1.25, t), mx.array(1.0, t))
                p1 = mx.broadcast_to(p1, shape)
                p2 = mx.where((idx % 8192) == 0, mx.array(-1.0, t), mx.array(1.0, t))
                p2 = mx.broadcast_to(p2, shape)
                check(
                    lambda a, b: mx.prod(a * b, axis=axis),
                    p1,
                    p2,
                    atol=1e-2,
                    rtol=1e-2,
                )

        # 64-bit integer reductions and narrow-to-wide column accumulation
        for t in [mx.int64, mx.uint64]:
            a = mx.random.randint(0, 100, (17, 1000), dtype=mx.int32).astype(t)
            b = mx.random.randint(0, 100, (17, 1000), dtype=mx.int32).astype(t)
            check(lambda a, b: mx.sum(a + b, axis=-1), a, b, atol=0, rtol=0)
            check(lambda a, b: mx.max(a + b, axis=-1), a, b, atol=0, rtol=0)
            check(lambda a, b: mx.sum(a + b, axis=0), a, b, atol=0, rtol=0)
        u8 = mx.random.randint(0, 10, (1000, 17), dtype=mx.uint8)
        check(
            lambda a: mx.sum(a.astype(mx.int64) + 1, axis=0),
            u8,
            atol=0,
            rtol=0,
        )

        # Non-bool all / any on floats (-0.0 is falsy, NaN is truthy)
        fvals = mx.array(
            [[0.0, -0.0, 0.0], [1.0, float("nan"), -2.0], [1.0, -0.0, 3.0]]
        )
        for op in [mx.all, mx.any]:
            check(lambda a: op(a * 1.0, axis=-1), fvals)
            check(lambda a: op(a * 1.0, axis=0), fvals)
            check(lambda a: op(a * 1.0), fvals)

        # Empty arrays
        check(lambda a, b: mx.sum(a * b, axis=-1), x[:, :, :0], y[:, :, :0])
        check(lambda a, b: mx.max(a * b, axis=-1), x[:0], y[:0])
        check(lambda a, b: mx.sum(a * b, axis=0), x[::2, 0, :0], w[:0])

        # NaN propagates
        z = mx.where(x > 2.0, mx.nan, x)
        check(lambda a, b: mx.max(a * b, axis=-1), z, y)

        # Many inputs (balanced binary tree hits the 31-buffer column limit)
        xs = [mx.random.normal((64, 300)) for _ in range(23)]

        def many(*a):
            vals = list(a)
            while len(vals) > 1:
                vals = [
                    vals[i] + vals[i + 1] if i + 1 < len(vals) else vals[i]
                    for i in range(0, len(vals), 2)
                ]
            return vals[0]

        check(lambda *a: mx.sum(many(*a), axis=-1), *xs, atol=1e-4)
        check(lambda *a: mx.sum(many(*a), axis=0), *xs, atol=1e-4)

        # Intermediate outputs are not fused into the reduction
        def fun(a, b):
            c = a * b
            return mx.sum(c, axis=-1), c

        mx.eval(x, y)
        out = mx.compile(fun)(x, y)
        if fusion:
            self.assertFalse(is_fused(out[0]))
        expected = fun(x, y)
        self.assertTrue(mx.allclose(out[0], expected[0], atol=1e-5))
        self.assertTrue(mx.array_equal(out[1], expected[1]))

        # Intermediate output with the same shape as the reduced output
        def fun_same_shape(a, b):
            c = a * b
            return mx.sum(c, axis=-1, keepdims=True), c

        xs1 = x[:, :, :1]
        ys1 = y[:, :, :1]
        mx.eval(xs1, ys1)
        out = mx.compile(fun_same_shape)(xs1, ys1)
        if fusion:
            self.assertFalse(is_fused(out[0]))
        expected = fun_same_shape(xs1, ys1)
        self.assertTrue(mx.allclose(out[0], expected[0], atol=1e-5))
        self.assertTrue(mx.array_equal(out[1], expected[1]))

        # A broadcast alone cannot fuse when its output shape is not in inputs
        check(
            lambda a: mx.sum(mx.broadcast_to(a[:, None], (33, 7)), axis=-1),
            x[:, 0, 0],
            fused=False,
        )
        # Elementwise ops after the broadcast still fuse while broadcast stays out
        check(
            lambda a: mx.sum(mx.broadcast_to(a[:, None], (33, 7)) * 2.0, axis=-1),
            x[:, 0, 0],
            fused=True,
        )

        # Reduction alongside horizontal sibling fusion
        def reduce_with_siblings(a, b):
            s = mx.sigmoid(a)
            return mx.sum(a * s, axis=-1), b * s, (a + b) * s

        for distance in [0, 100]:
            with mx.config.scoped_update(MLX_MAX_FUSE_DISTANCE=distance):
                out = mx.compile(lambda a, b: reduce_with_siblings(a, b))(x, y)
            expected = reduce_with_siblings(x, y)
            for o, e in zip(out, expected):
                self.assertTrue(mx.allclose(o, e, atol=1e-4, rtol=1e-4))

        if fusion:
            with mx.config.scoped_update(MLX_DISABLE_REDUCE_FUSION=1):
                out = mx.compile(lambda a, b: mx.sum(a * b, axis=-1))(x, y)
                self.assertFalse(is_fused(out))
            with mx.config.scoped_update(MLX_DISABLE_REDUCE_FUSION=0):
                out = mx.compile(lambda a, b: mx.sum(a * b, axis=-1))(x, y)
                self.assertTrue(is_fused(out))

    def test_compile_fused_reduce_shapeless(self):
        def fun(a, b):
            return mx.sum(mx.exp(a) * b, axis=-1)

        cfun = mx.compile(fun, shapeless=True)
        for shape in [(4, 8), (16, 3), (2, 1000), (1, 1)]:
            a = mx.random.normal(shape)
            b = mx.random.normal(shape)
            out = cfun(a, b)
            self.assertEqual(out.shape, shape[:1])
            self.assertTrue(mx.allclose(out, fun(a, b), atol=1e-4, rtol=1e-4))

        def fun(a, b):
            return mx.max(a - b, axis=0)

        cfun = mx.compile(fun, shapeless=True)
        for shape in [(4, 8), (16, 3), (1, 5), (1, 1)]:
            a = mx.random.normal(shape)
            b = mx.random.normal(shape[-1:])
            self.assertTrue(mx.allclose(cfun(a, b), fun(a, b)))

    def test_compile_output_through_noop_is_kept(self):
        def fun(x):
            a = x.astype(mx.float32) * 2
            b = mx.stop_gradient(x.astype(mx.float32))
            return a, b

        a, b = mx.compile(fun)(mx.array([1, 2, 3]))
        self.assertTrue(mx.array_equal(a, mx.array([2.0, 4.0, 6.0])))
        self.assertTrue(mx.array_equal(b, mx.array([1.0, 2.0, 3.0])))

    def test_compile_fuse_siblings(self):
        # Graphs where sibling groups merge, and graphs where they must not.
        # tests/compile_tests.cpp checks which kernels are made.
        def shared_input(x, y, w):
            return mx.exp(x) + y, mx.sin(x) * y, mx.cos(x) - y

        def shared_producer(x, y, w):
            out, (dx,) = mx.vjp(lambda x: x * mx.sigmoid(x), [x], [y])
            return out[0], dx

        def with_a_path(x, y, w):
            return x + mx.cumsum(mx.tanh(x), axis=-1)

        def two_levels(x, y, w):
            s = mx.sigmoid(x)
            return mx.exp(s * y) @ w, mx.log(s * y + 1)

        def norm_with_rstd(x, y, w):
            r = mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-5)
            return x * r, r

        def many_siblings(x, y, w):
            return [mx.sin(x + i) for i in range(30)]

        def crossing_siblings(x, y, w):
            # Each pair can merge, but not both: the two kernels would read the
            # outputs of each other
            a, b = mx.exp(x), mx.exp(y)
            p, m = mx.sin(y), mx.cos(x)
            return a, b, a * p, b * m, mx.cumsum(p, axis=-1), mx.cumsum(m, axis=-1)

        x = mx.random.uniform(shape=(4, 8))
        y = mx.random.uniform(shape=(4, 8))
        w = 0.1 * mx.random.normal((8, 8))
        funs = [
            shared_input,
            shared_producer,
            with_a_path,
            two_levels,
            norm_with_rstd,
            many_siblings,
            crossing_siblings,
        ]
        for fun in funs:
            for distance in [0, 100]:
                with self.subTest(fun=fun.__name__, distance=distance):
                    with mx.config.scoped_update(MLX_MAX_FUSE_DISTANCE=distance):
                        out = mx.compile(lambda *args: fun(*args))(x, y, w)
                    out = out if isinstance(out, (list, tuple)) else [out]
                    expected = fun(x, y, w)
                    expected = (
                        expected if isinstance(expected, (list, tuple)) else [expected]
                    )
                    for a, b in zip(out, expected):
                        self.assertTrue(mx.allclose(a, b, atol=1e-5))

    def test_compile_fuse_siblings_shapeless(self):
        # Merged siblings give correct outputs when the input shape changes
        def fun(x, y):
            return mx.exp(x) + y, mx.sin(x) * y

        cfun = mx.compile(fun, shapeless=True)
        for shape in [(4,), (3, 5)]:
            x = mx.random.uniform(shape=shape)
            y = mx.random.uniform(shape=shape)
            for a, b in zip(cfun(x, y), fun(x, y)):
                self.assertEqual(a.shape, shape)
                self.assertTrue(mx.allclose(a, b))

    def test_compile_fuse_siblings_grad(self):
        # Gradients through merged siblings: the backward of a gated MLP has a
        # group for each branch
        def loss(wg, wu, x):
            g = x @ wg
            return (g * mx.sigmoid(g) * (x @ wu)).sum()

        wg = mx.random.normal((8, 16))
        wu = mx.random.normal((8, 16))
        x = mx.random.normal((4, 8))
        mx.eval(wg, wu, x)
        grad_fn = mx.grad(loss, argnums=(0, 1))
        expected = grad_fn(wg, wu, x)
        out = mx.compile(grad_fn)(wg, wu, x)
        for a, b in zip(out, expected):
            self.assertTrue(mx.allclose(a, b, atol=1e-5))

    def test_compile_recompute(self):
        # A training step gives the same results when the backward recomputes
        # forward values. tests/compile_tests.cpp checks what is recomputed.
        def train_step(w1, w2, x, step):
            def loss(w1, w2):
                h = x @ w1
                return ((h * mx.sigmoid(h)) @ w2).square().mean()

            value, (g1, g2) = mx.value_and_grad(loss, argnums=(0, 1))(w1, w2)
            lr = 0.1 * mx.exp(-step)
            return value, w1 - lr * g1, w2 - lr * g2

        w1 = 0.1 * mx.random.normal((8, 16))
        w2 = 0.1 * mx.random.normal((16, 8))
        x = mx.random.normal((4, 8))
        step = mx.array(3.0)
        expected = train_step(w1, w2, x, step)
        with mx.config.scoped_update(MLX_COMPILE_RECOMPUTE=1):
            out = mx.compile(train_step)(w1, w2, x, step)
        for a, b in zip(out, expected):
            self.assertTrue(mx.allclose(a, b, atol=1e-5))

    def test_compile_simplify_masked_outer_merge(self):
        x = mx.array([1.0, 2.0])

        # n = 1 exercises the N <= 100 branch; n = 105 exercises N > 100.
        for n in (1, 105):

            def fn(x):
                s = mx.stop_gradient(x)
                out = mx.sin(s) + mx.sin(x)
                for _ in range(n):
                    out = out + mx.sin(s)
                return out

            out = mx.compile(fn)(x)
            buf = io.StringIO()
            mx.export_to_dot(buf, out)
            self.assertEqual(buf.getvalue().count("Sin"), 1)
            self.assertTrue(mx.allclose(out, fn(x)))


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
