# Copyright © 2026 Apple Inc.

import os
import queue
import subprocess
import sys
import threading
import time
import unittest

import mlx.core as mx
import mlx_tests

DEADLOCK_SCRIPT = """
import mlx.core as mx

a = mx.new_stream(mx.gpu)
b = mx.new_stream(mx.gpu)
mx.set_stream_budget(b, 2.0, 20.0)
x = mx.ones((256, 256))
mx.eval(x)
y = mx.add(x, 1, stream=a)  # 1 op on A; its signal stays in A's open buffer
z = y
for _ in range(300):
    z = mx.add(z, 1, stream=b)  # B commits buffers that wait for A's signal
mx.eval(z)
assert z[0, 0].item() == 302.0
print("ok")
"""


class TestStreamBudget(mlx_tests.MLXTestCase):
    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_arguments(self):
        s_cpu = mx.new_stream(mx.cpu)
        with self.assertRaises(ValueError):
            mx.set_stream_budget(s_cpu, 1.0, 10.0)
        with self.assertRaises(ValueError):
            mx.clear_stream_budget(s_cpu)
        with self.assertRaises(ValueError):
            mx.reset_stream_budget(s_cpu)
        with self.assertRaises(ValueError):
            mx.get_stream_usage(s_cpu)

        s = mx.new_stream(mx.gpu)
        invalid = [
            (-1.0, 10.0),
            (float("inf"), 10.0),
            (float("nan"), 10.0),
            (1.0, 0.0),
            (1.0, -1.0),
            (1.0, float("inf")),
            (1.0, float("nan")),
            (20.0, 10.0),
        ]
        for budget_ms, period_ms in invalid:
            with self.assertRaises(ValueError):
                mx.set_stream_budget(s, budget_ms, period_ms)

        mx.set_stream_budget(s, 0.0, 10.0)
        mx.set_stream_budget(s, 10, 10)
        mx.reset_stream_budget(s)
        mx.clear_stream_budget(s)
        mx.reset_stream_budget(s)
        self.assertEqual(mx.get_stream_usage(s), 0.0)

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_usage(self):
        s = mx.new_stream(mx.gpu)
        self.assertEqual(mx.get_stream_usage(s), 0.0)
        x = mx.full((512, 512), 1.0)
        mx.eval(x)
        mx.eval(mx.matmul(x, x, stream=s))
        time.sleep(0.5)
        self.assertGreater(mx.get_stream_usage(s), 0.0)

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_pause(self):
        # A paused stream must not stop another stream on another thread.
        q, go = queue.Queue(), threading.Event()
        paused_done, other_done = threading.Event(), threading.Event()
        results = []
        x = mx.full((256, 256), 1.0)
        mx.eval(x)

        def paused_worker():
            s = mx.new_stream(mx.gpu)
            q.put(s)
            go.wait()
            mx.eval(mx.add(x, 1, stream=s))
            paused_done.set()

        def other_worker():
            s = mx.new_stream(mx.gpu)
            y = x
            for _ in range(10):
                y = mx.add(y, 1, stream=s)
                mx.eval(y)
            results.append(y[0, 0].item())
            other_done.set()

        paused = threading.Thread(target=paused_worker, daemon=True)
        other = threading.Thread(target=other_worker, daemon=True)
        paused.start()
        s = q.get(timeout=10)
        mx.set_stream_budget(s, 0.0, 10.0)
        try:
            go.set()
            self.assertFalse(paused_done.wait(0.3))
            other.start()
            self.assertTrue(other_done.wait(30))
            self.assertEqual(results, [11.0])
            self.assertFalse(paused_done.is_set())
        finally:
            mx.clear_stream_budget(s)
        self.assertTrue(paused_done.wait(30))
        paused.join(timeout=10)
        other.join(timeout=10)

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_results(self):
        a = mx.new_stream(mx.gpu)
        b = mx.new_stream(mx.gpu)
        x = mx.random.uniform(shape=(512, 512)) / 1024
        mx.eval(x)

        def run(sa, sb):
            # Each stream uses the outputs of the other stream.
            ya, yb = x, x
            for _ in range(20):
                ya = mx.add(mx.matmul(ya, x, stream=sa), yb, stream=sa)
                yb = mx.add(mx.matmul(yb, x, stream=sb), ya, stream=sb)
            return ya, yb

        expected = run(mx.gpu, mx.gpu)
        mx.eval(expected)
        mx.set_stream_budget(a, 0.1, 2.0)
        mx.set_stream_budget(b, 0.1, 2.0)
        out = run(a, b)
        mx.eval(out)
        for o, e in zip(out, expected):
            self.assertTrue(mx.allclose(o, e))
        out = run(a, b)
        mx.async_eval(out)
        for o, e in zip(out, expected):
            self.assertTrue(mx.allclose(o, e))

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_no_deadlock(self):
        for fast_synch in ("0", "1"):
            with self.subTest(fast_synch=fast_synch):
                result = subprocess.run(
                    [sys.executable, "-c", DEADLOCK_SCRIPT],
                    env={**os.environ, "MLX_METAL_FAST_SYNCH": fast_synch},
                    timeout=60,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.strip(), "ok")


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
