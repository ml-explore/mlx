# Copyright © 2023 Apple Inc.

import os
import subprocess
import sys
import textwrap
import unittest

import mlx.core as mx
import mlx_tests


class TestEval(mlx_tests.MLXTestCase):
    def test_eval(self):
        arrs = [mx.ones((2, 2)) for _ in range(4)]
        mx.eval(*arrs)
        for x in arrs:
            self.assertEqual(x.tolist(), [[1, 1], [1, 1]])

    def test_retain_graph(self):
        def fun(x):
            y = 3 * x
            mx.eval(y)
            return 2 * y

        dfun_dx = mx.grad(fun)
        y = dfun_dx(mx.array(1.0))
        self.assertEqual(y.item(), 6.0)

    def test_eval_mixed(self):
        x = mx.array(1) + 1 + 1
        y = 0
        z = "hello"
        state = [x, y, z]
        mx.eval(state)
        self.assertEqual(x.item(), 3)

    def test_async_eval(self):
        x = mx.array(1) + mx.array(1) + mx.array(1)
        mx.async_eval(x)
        self.assertEqual(x.item(), 3)

        # It should be safe to call eval on the array which has been async
        # eval'ed
        x = mx.array(1) + mx.array(1) + mx.array(1)
        self.assertEqual(x.item(), 3)

        x = mx.array([1, 2, 3])
        y = 2 * x
        mx.async_eval(y)
        z = 2 * y
        mx.async_eval(z)
        self.assertTrue(mx.array_equal(y, mx.array([2, 4, 6])))
        self.assertTrue(mx.array_equal(z, mx.array([4, 8, 12])))

    def test_async_eval_twice(self):
        for _ in range(1000):
            x = mx.array(1) + mx.array(1) + mx.array(1)
            mx.async_eval(x)
            y = x + 1
            mx.async_eval(y)
            self.assertEqual(x.item(), 3)
            self.assertEqual(y.item(), 4)

    def test_async_eval_in_trace(self):
        def fun(x):
            y = x + 1.0
            mx.async_eval(y)
            return mx.exp(y)

        # Raises
        with self.assertRaises(ValueError):
            mx.grad(fun)(mx.array(1.0))

        # Also raises
        with self.assertRaises(ValueError):
            mx.vmap(fun)(mx.ones((2, 2)))

    def test_async_eval_into_eval(self):
        x = mx.array(1)
        y = x + 1
        mx.async_eval(y)
        a = y - 10
        b = mx.abs(a)
        self.assertEqual(b.item(), 8)

    def test_async_eval_into_eval_diff_stream(self):
        s = mx.new_stream(mx.cpu)
        x = mx.array(0)
        y = x - 5
        mx.async_eval(y)
        z = mx.abs(y, stream=s)
        self.assertEqual(z.item(), 5)

    def test_eval_slow_fast_multi_stream(self):
        x = mx.ones((8000,))
        y = mx.abs(mx.array(-1.0))
        for _ in range(20):
            x = x + mx.array(1.0)
        z = mx.add(x, y, stream=mx.cpu)
        self.assertTrue(mx.allclose(z, mx.full((8000,), 22.0)))

        # Switch eval order
        x = mx.ones((8000,))
        y = mx.abs(mx.array(-1.0))
        for _ in range(20):
            x = x + mx.array(1.0)
        z = mx.add(y, x, stream=mx.cpu)
        self.assertTrue(mx.allclose(z, mx.full((8000,), 22.0)))

    def test_multi_output_eval_during_transform(self):
        x = mx.random.uniform(shape=(1024,))
        y = mx.ones((1024,))
        mx.eval(x, y)

        def fn(x):
            a, b = mx.divmod(x, x)
            mx.eval(a)
            return a

        _out = mx.vjp(fn, (x,), (y,))
        _out = mx.vjp(fn, (x,), (y,))
        peak_mem = mx.get_peak_memory()
        _out = mx.vjp(fn, (x,), (y,))
        self.assertEqual(peak_mem, mx.get_peak_memory())

    def test_async_eval_with_multiple_streams(self):
        x = mx.array([1.0])
        y = mx.array([1.0])
        a = mx.array([1.0])
        b = mx.array([1.0])

        d = mx.default_device()
        _s2 = mx.new_stream(d)

        for _ in range(50):
            for _ in range(20):
                x = x + y
            mx.async_eval(x)
            mx.eval(a + b)

    def test_donation_for_noops(self):
        def fun(x):
            for _ in range(10):
                x = mx.abs(x)
                x = mx.reshape(x, (-1,))
                x = x.T.T
                x = mx.stop_gradient(x)
                x = mx.abs(x)
            return x

        x = mx.zeros((4096, 4096))
        mx.eval(x)
        pre = mx.get_peak_memory()
        out = fun(x)
        del x
        mx.eval(out)
        post = mx.get_peak_memory()
        self.assertEqual(pre, post)

        def fun(x):
            for _ in range(10):
                x = mx.abs(x)
                x = x[:-1]
                x = mx.abs(x)
            return x

        x = mx.zeros((4096 * 4096,))
        mx.eval(x)
        pre = mx.get_peak_memory()
        out = fun(x)
        del x
        mx.eval(out)
        post = mx.get_peak_memory()
        self.assertEqual(pre, post)

    @unittest.skipIf(not mx.is_available(mx.gpu), "GPU is not available")
    def test_multistream_deadlock(self):
        s1 = mx.default_stream(mx.gpu)
        s2 = mx.new_stream(mx.gpu)

        x = mx.array(1.0)
        x = mx.abs(x, stream=s1)
        for _ in range(1000):
            x = mx.abs(x, stream=s2)
        mx.eval(x)

        s1 = mx.default_stream(mx.gpu)
        s2 = mx.new_stream(mx.gpu)
        old_limit = mx.set_memory_limit(1000)

        x = mx.ones((512, 512), stream=s2)
        for _ in range(80):
            x = mx.abs(x, stream=s1)
        y = mx.abs(x, stream=s2)
        z = mx.abs(y, stream=s2)
        mx.eval(z)
        mx.set_memory_limit(old_limit)

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_eval_exception_does_not_corrupt_state(self):
        # An exception thrown from inside a primitive's eval (here a Metal
        # compile error raised lazily at eval time) must not corrupt arrays
        # evaluated earlier in the same batch: they are already marked
        # evaluated, so their pending command buffers must still be
        # committed before the exception propagates.
        a = mx.full((1024,), 3.0)
        b = a * 2.0  # encoded in the same eval batch as the failing kernel

        kernel = mx.fast.metal_kernel(
            name="test_eval_exception_bad_kernel",
            input_names=["inp"],
            output_names=["out"],
            source="this is not metal code {",
        )
        with self.assertRaises(Exception):
            (y,) = kernel(
                inputs=[b],
                output_shapes=[b.shape],
                output_dtypes=[b.dtype],
                grid=(1, 1, 1),
                threadgroup=(1, 1, 1),
            )
            mx.eval(y)

        self.assertTrue(mx.all(b == 6.0).item())

        # Fresh computations after the failure stay correct.
        x = mx.full((512,), 2.0)
        self.assertEqual((x + 1.0).sum().item(), 512.0 * 3.0)

    @unittest.skipIf(
        mx.cuda.is_available(), "CUDA backend waits cpu stream synchronously"
    )
    def test_async_eval_error_in_synchronize(self):
        a = mx.linalg.inv(mx.array([[1.0, 2.0], [2.0, 4.0]]), stream=mx.cpu)
        mx.async_eval(a)
        with self.assertRaises(RuntimeError):
            mx.synchronize(mx.cpu)

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_eval_exception_after_cross_stream_wait(self):
        # gather_qqmm has no CPU kernel. It fails in eval after the CPU
        # stream waits for x from the GPU.
        x = mx.multiply(
            mx.full((2, 64), 3.0, stream=mx.gpu),
            2.0,
            stream=mx.gpu,
        )
        wq, scales = mx.quantize(
            mx.ones((32, 64), stream=mx.gpu),
            mode="nvfp4",
            stream=mx.gpu,
        )[:2]
        y = mx.gather_qqmm(x, wq, scales, mode="nvfp4", stream=mx.cpu)
        with self.assertRaises(RuntimeError):
            mx.eval(y)

        self.assertTrue(mx.all(x == 6.0).item())
        self.assertEqual((mx.ones((4,), stream=mx.cpu) + 1).sum().item(), 8.0)

    def test_empty_outputs(self):
        # Read each output on the CPU, so an output with no data fails
        def check(outs):
            outs = outs if isinstance(outs, (list, tuple)) else [outs]
            mx.eval(outs)
            for o in outs:
                self.assertTrue(mx.array_equal(o, o, stream=mx.cpu).item())

        z = mx.zeros

        def q(w):
            return mx.quantize(w, 64, 4)

        for s in [mx.cpu, mx.gpu]:
            if not mx.is_available(s):
                continue
            with self.subTest(stream=s), mx.stream(s):
                check(mx.matmul(z((0, 32)), z((32, 16)), stream=s))
                check(mx.matmul(z((0, 32)), z((32,)), stream=s))
                check(mx.addmm(z((0, 16)), z((0, 32)), z((32, 16)), stream=s))
                check(mx.block_masked_mm(z((0, 64)), z((64, 64)), 32, stream=s))
                idx = mx.array([], dtype=mx.uint32)
                check(mx.gather_mm(z((2, 4, 8)), z((2, 8, 5)), idx, idx, stream=s))
                check(mx.pad(z((0, 4)), [(0, 0), (1, 1)], stream=s))
                check(mx.quantize(z((0, 64)), 64, 4, stream=s))
                if s == mx.gpu:
                    check(mx.dequantize(*q(z((0, 64))), 64, 4, stream=s))
                check(mx.quantized_matmul(z((0, 64)), *q(z((32, 64))), stream=s))
                check(mx.conv2d(z((0, 8, 8, 4)), z((2, 3, 3, 4)), stream=s))
                check(mx.conv2d(z((2, 8, 8, 4)), z((0, 3, 3, 4)), stream=s))
                check(mx.fft.rfft(z((0, 8)), stream=s))
                check(mx.softmax(z((4, 0)), axis=-1, stream=s))
                check(mx.fast.rms_norm(z((0, 4)), z((4,)), 1e-5, stream=s))
                check(
                    mx.fast.rope(
                        z((0, 4, 8)),
                        8,
                        traditional=False,
                        base=1e4,
                        scale=1.0,
                        offset=0,
                        stream=s,
                    )
                )
                qkv = z((0, 2, 4, 64))
                check(
                    mx.fast.scaled_dot_product_attention(
                        qkv, qkv, qkv, scale=1.0, stream=s
                    )
                )
                keys = z((0, 2), mx.uint32)
                check(mx.vmap(lambda k: mx.random.uniform(shape=(3,), key=k))(keys))
                idx = mx.array([0, 1])
                check(z((4, 0)).at[idx].add(z((2, 0))))
                a = z((4, 4))
                a[a > 1] = z((0,))
                check(a)

                # Compiled kernel with empty output
                f = mx.compile(lambda a, b: mx.exp(a) * b)
                check(f(z((17, 0)), z((0,))))

                # Empty input with non-empty output must give zeros
                out = mx.conv2d(z((2, 8, 8, 0)), z((2, 3, 3, 0)), stream=s)
                self.assertTrue(mx.array_equal(out, z((2, 6, 6, 2))))
                out = mx.segmented_mm(
                    z((4, 0)), z((0, 5)), mx.array([[0, 0]], dtype=mx.uint32)
                )
                self.assertTrue(mx.array_equal(out, z((1, 4, 5))))
                o = mx.ones
                out = mx.quantized_matmul(o((4, 0)), *q(o((32, 0))), stream=s)
                self.assertTrue(mx.array_equal(out, z((4, 32))))

                # Gradient of a weight with an empty input is zero
                w = mx.ones((4,))
                g = mx.grad(lambda w: mx.fast.rms_norm(z((0, 4)), w, 1e-5).sum())(w)
                self.assertTrue(mx.array_equal(g, z((4,))))

    def test_empty_lu(self):
        p, lower, upper = mx.linalg.lu(mx.zeros((2, 3, 0)), stream=mx.cpu)
        self.assertTrue(mx.array_equal(p, mx.array([[0, 1, 2], [0, 1, 2]])))
        self.assertEqual(lower.shape, (2, 3, 0))
        self.assertEqual(upper.shape, (2, 0, 0))

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_gpu_output_read_on_other_stream_lifetime(self):
        # The Metal debug layer fails if x is released before the command
        # buffer that writes it completes.
        code = textwrap.dedent(
            """
            import mlx.core as mx

            mx.set_cache_limit(0)
            s = mx.new_stream(mx.gpu)
            for stream in [mx.cpu, s]:
                for _ in range(20):
                    x = mx.ones((8000,)) + 1
                    y = mx.add(x, 1, stream=stream)
                    mx.eval(y + 1)
                    # x is freed by the consumer, before eval returns.
                    x = mx.ones((8000,)) + 1
                    y = mx.sum(x, stream=stream)
                    del x
                    mx.eval(y + 1)
            """
        )
        env = dict(os.environ, MTL_DEBUG_LAYER="1", MTL_DEBUG_LAYER_ERROR_MODE="assert")
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_custom_kernel_empty_and_nonempty_outputs(self):
        kernel = mx.fast.metal_kernel(
            name="empty_and_nonempty",
            input_names=["a"],
            output_names=["out0", "out1"],
            source="uint e = thread_position_in_grid.x; out1[e] = a[e];",
        )
        a = mx.ones((4,))
        out0, out1 = kernel(
            inputs=[a],
            grid=(4, 1, 1),
            threadgroup=(4, 1, 1),
            output_shapes=[(0,), (4,)],
            output_dtypes=[mx.float32, mx.float32],
            init_value=0,
        )
        mx.eval(out0, out1)
        self.assertTrue(mx.array_equal(out0, out0, stream=mx.cpu))
        self.assertTrue(mx.array_equal(out1, a))


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
