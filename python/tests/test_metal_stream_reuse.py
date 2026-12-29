# Copyright © 2026 Apple Inc.

import unittest
from mmap import PAGESIZE

import mlx.core as mx
import mlx_tests
import numpy as np


@unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
class TestMetalStreamReuse(mlx_tests.MLXTestCase):
    def setUp(self):
        super().setUp()
        mx.set_default_device(mx.gpu)
        self.streams = [mx.default_stream(mx.gpu)]

    def tearDown(self):
        for stream in self.streams:
            mx.synchronize(stream)
        super().tearDown()

    def test_matmul_chain_peak_memory(self):
        weight = mx.eye(256)
        mx.eval(weight)
        for max_ops, depth in ((1024, 24), (1024, 96), (1, 24), (1, 96)):
            with mx.config.scoped_update(
                MLX_MAX_OPS_PER_BUFFER=max_ops, MLX_MAX_MB_PER_BUFFER=1024
            ):
                with self.subTest(max_ops=max_ops, depth=depth):
                    hidden = mx.ones((256, 256))
                    hidden = mx.contiguous(hidden)
                    mx.eval(hidden)
                    mx.synchronize()
                    before = mx.get_active_memory()
                    mx.reset_peak_memory()
                    for _ in range(depth):
                        hidden = hidden @ weight
                    mx.eval(hidden)
                    peak = mx.get_peak_memory() - before
                    mx.synchronize()
                    self.assertLessEqual(peak, 4 * hidden.nbytes)
                    self.assertTrue(mx.all(hidden == 1))

    def test_retained_arrays_and_views(self):
        weight = mx.eye(64) * 0.5
        hidden = mx.arange(64 * 64, dtype=mx.float32).reshape(64, 64)
        original = np.array(hidden)
        saved = []
        for i in range(12):
            hidden = hidden @ weight
            if i % 3 == 0:
                saved.append((hidden, hidden[:, ::2], i + 1))
        mx.eval(hidden, saved)
        for value, view, depth in saved:
            expected = original * 0.5**depth
            np.testing.assert_array_equal(np.array(value), expected)
            np.testing.assert_array_equal(np.array(view), expected[:, ::2])
        np.testing.assert_array_equal(np.array(hidden), original * 0.5**12)

    def test_shapeless_mean_after_scalar_reductions(self):
        def fun(x):
            total = mx.sum(x)
            squares = mx.sum(x * x)
            return mx.mean(x + total + squares)

        compiled = mx.compile(fun, shapeless=True)
        # Keep the scalar GPU writes in the same command buffer.
        with mx.config.scoped_update(
            MLX_MAX_OPS_PER_BUFFER=1024, MLX_MAX_MB_PER_BUFFER=1024
        ):
            for length in (16, 128, 1024):
                with self.subTest(length=length):
                    x = mx.arange(length, dtype=mx.float32)
                    mx.eval(x)
                    mx.synchronize()
                    values = np.arange(length, dtype=np.float64)
                    expected = np.mean(
                        values + np.sum(values) + np.sum(values * values)
                    )
                    actual = compiled(x).item()
                    np.testing.assert_allclose(actual, expected, rtol=1e-6)

    def test_compiled_donates_input_from_completed_command_buffer(self):
        compiled = mx.compile(lambda x: mx.sin(x) + 1)
        x = mx.arange(256, dtype=mx.float32)
        mx.eval(x)
        mx.synchronize()
        ptr = np.asarray(x, copy=False).__array_interface__["data"][0]
        out = compiled(x)
        del x
        mx.eval(out)
        self.assertEqual(
            np.asarray(out, copy=False).__array_interface__["data"][0], ptr
        )

    def test_donated_input_can_be_donated_again(self):
        x = mx.array(np.arange(1024, dtype=np.float32))
        ptr = np.asarray(x, copy=False).__array_interface__["data"][0]
        out = mx.sin(mx.exp(x))
        del x
        mx.eval(out)
        self.assertEqual(
            np.asarray(out, copy=False).__array_interface__["data"][0], ptr
        )

    def test_reuse_limits_buffer_capacity(self):
        x = mx.arange(8 * PAGESIZE // 4, dtype=mx.float32)
        mx.eval(x)
        with mx.config.scoped_update(
            MLX_MAX_OPS_PER_BUFFER=1024, MLX_MAX_MB_PER_BUFFER=1024
        ):
            out = x + mx.sum(mx.arange(12 * PAGESIZE // 4, dtype=mx.float32))
            mx.eval(out)
        self.assertLess(mx.get_array_buffer_size(out), out.nbytes + 2 * PAGESIZE)

    def test_reuse_matches_rounded_capacity(self):
        x = mx.arange(3 * PAGESIZE // 8, dtype=mx.float32)
        mx.eval(x)
        mx.synchronize()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        with mx.config.scoped_update(
            MLX_MAX_OPS_PER_BUFFER=1024, MLX_MAX_MB_PER_BUFFER=1024
        ):
            out = x + mx.sum(mx.arange(5 * PAGESIZE // 16, dtype=mx.float32))
            mx.eval(out)
        self.assertLess(mx.get_peak_memory() - before, 4 * PAGESIZE)

    def test_short_command_buffers(self):
        with mx.config.scoped_update(MLX_MAX_OPS_PER_BUFFER=1, MLX_MAX_MB_PER_BUFFER=1):
            weight = mx.eye(256) * 0.5
            hidden = mx.arange(256 * 256, dtype=mx.float32).reshape(256, 256)
            expected = np.array(hidden) * 0.5**24
            for _ in range(24):
                hidden = hidden @ weight
            mx.eval(hidden)
            np.testing.assert_array_equal(np.array(hidden), expected)

    def test_output_survives_command_buffer_completion(self):
        weight = mx.eye(128)
        source = mx.arange(128 * 128, dtype=mx.float32).reshape(128, 128)
        expected = np.array(source)
        saved = source @ weight
        mx.eval(saved)
        mx.synchronize()
        for _ in range(8):
            replacement = mx.ones((128, 128)) @ weight
            mx.eval(replacement)
        np.testing.assert_array_equal(np.array(saved), expected)

    def test_storage_released_after_last_array(self):
        weight = mx.eye(128)
        mx.eval(weight)
        mx.synchronize()
        before = mx.get_active_memory()
        hidden = mx.ones((128, 128))
        for _ in range(24):
            hidden = hidden @ weight
        mx.eval(hidden)
        mx.synchronize()
        self.assertGreaterEqual(mx.get_active_memory(), before + hidden.nbytes)
        del hidden
        mx.synchronize()
        self.assertEqual(mx.get_active_memory(), before)

    def test_encoder_output_used_on_another_stream(self):
        first = mx.new_stream(mx.gpu)
        second = mx.new_stream(mx.gpu)
        self.streams.extend((first, second))
        weight = mx.eye(256)
        source = mx.arange(256 * 256, dtype=mx.float32).reshape(256, 256)
        expected = np.array(source)
        with mx.stream(first):
            source = source @ weight
            mx.async_eval(source)
        with mx.stream(second):
            delayed = mx.ones((256, 256))
            for _ in range(24):
                delayed = delayed @ weight
            result = source + delayed
            mx.async_eval(result)
        del source
        with mx.stream(first):
            replacement = mx.full((256, 256), 99.0) @ weight
            mx.async_eval(replacement)
        mx.eval(result, replacement)
        np.testing.assert_array_equal(np.array(result), expected + 1)
        self.assertTrue(mx.all(replacement == 99))

    def test_fenced_intermediate_cannot_be_donated_on_another_stream(self):
        for consumer in (mx.gpu, mx.cpu):
            with self.subTest(consumer=consumer):
                first = mx.new_stream(mx.gpu)
                second = mx.new_stream(consumer)
                self.streams.extend((first, second))
                with mx.stream(first):
                    source = mx.arange(256 * 256, dtype=mx.float32).reshape(256, 256)
                    delayed = mx.ones((256, 256))
                    weight = mx.eye(256)
                    for _ in range(24):
                        delayed = delayed @ weight
                    result = source + delayed
                changed = mx.negative(source, stream=second)
                del source
                # Encode the reader on first before second tries to donate source.
                mx.eval(changed, result)
                expected = np.arange(256 * 256, dtype=np.float32).reshape(256, 256)
                np.testing.assert_array_equal(np.array(result), expected + 1)
                np.testing.assert_array_equal(np.array(changed), -expected)

    def test_fenced_view_of_pending_input(self):
        first = mx.new_stream(mx.gpu)
        second = mx.new_stream(mx.gpu)
        self.streams.extend((first, second))
        weight = mx.eye(1024)
        mx.eval(weight)
        expected = np.arange(1024 * 1024, dtype=np.float32).reshape(1024, 1024) * 2
        # The view is fenced in a later command buffer than the read of source.
        with mx.config.scoped_update(MLX_MAX_OPS_PER_BUFFER=1):
            with mx.stream(first):
                source = (
                    mx.arange(1024 * 1024, dtype=mx.float32).reshape(1024, 1024) * 2
                )
                delayed = mx.ones((1024, 1024))
                for _ in range(24):
                    delayed = delayed @ weight
                result = delayed + source
                view = mx.depends(source, result).reshape(-1)
            changed = mx.negative(view, stream=second)
            del source, view
            mx.eval(changed, result)
        np.testing.assert_array_equal(np.array(result), expected + 1)
        np.testing.assert_array_equal(np.array(changed), -expected.reshape(-1))

    def test_fenced_output_can_be_donated_on_another_stream(self):
        for consumer in (mx.gpu, mx.cpu):
            with self.subTest(consumer=consumer):
                first = mx.new_stream(mx.gpu)
                second = mx.new_stream(consumer)
                self.streams.extend((first, second))
                x = mx.ones((1024, 1024))
                mx.eval(x)
                mx.synchronize()
                before = mx.get_active_memory()
                mx.reset_peak_memory()
                y = x
                for _ in range(2):
                    y = mx.negative(mx.sin(y, stream=first), stream=second)
                with mx.config.scoped_update(MLX_METAL_FAST_SYNCH=0):
                    mx.eval(y)
                self.assertLess(mx.get_peak_memory() - before, 1.5 * y.nbytes)

    def test_earlier_eval_input_cannot_be_donated_on_another_stream(self):
        first = mx.new_stream(mx.gpu)
        second = mx.new_stream(mx.gpu)
        self.streams.extend((first, second))
        weight = mx.eye(1024)
        mx.eval(weight)
        with mx.stream(first):
            source = mx.arange(1024 * 1024, dtype=mx.float32).reshape(1024, 1024) * 2
            mx.eval(source)
        expected = np.array(source)
        with mx.stream(first):
            delayed = mx.ones((1024, 1024))
            for _ in range(24):
                delayed = delayed @ weight
            result = delayed + source
        changed = mx.negative(source, stream=second)
        del source
        # Encode the reader on first before second tries to donate source.
        mx.eval(changed, result)
        np.testing.assert_array_equal(np.array(result), expected + 1)
        np.testing.assert_array_equal(np.array(changed), -expected)

    def test_fenced_input_read_in_later_command_buffer(self):
        first = mx.new_stream(mx.gpu)
        second = mx.new_stream(mx.gpu)
        self.streams.extend((first, second))
        weight = mx.eye(1024)
        mx.eval(weight)
        expected = np.arange(1024 * 1024, dtype=np.float32).reshape(1024, 1024) * 2
        with mx.config.scoped_update(MLX_MAX_OPS_PER_BUFFER=1, MLX_METAL_FAST_SYNCH=0):
            with mx.stream(first):
                source = (
                    mx.arange(1024 * 1024, dtype=mx.float32).reshape(1024, 1024) * 2
                )
                # Read source first, so that the delay comes after its fence.
                delayed = source * 0 + 1
                for _ in range(24):
                    delayed = delayed @ weight
                result = delayed + source
            changed = mx.negative(source, stream=second)
            del source
            mx.eval(changed, result)
        np.testing.assert_array_equal(np.array(result), expected + 1)
        np.testing.assert_array_equal(np.array(changed), -expected)

    def test_reuse_with_concurrent_copies(self):
        weight = mx.eye(256)
        hidden = mx.arange(256 * 256, dtype=mx.float32).reshape(256, 256)
        expected = np.array(hidden)
        for _ in range(24):
            hidden = hidden @ weight
            hidden = mx.concatenate((hidden[:128], hidden[128:]))
        mx.eval(hidden)
        np.testing.assert_array_equal(np.array(hidden), expected)

    def test_other_stream_cannot_overwrite_pending_input(self):
        for consumer in (mx.gpu, mx.cpu):
            with self.subTest(consumer=consumer):
                first = mx.new_stream(mx.gpu)
                self.streams.append(first)
                source = mx.arange(1024 * 1024, dtype=mx.float32).reshape(1024, 1024)
                expected = np.array(source)
                weight = mx.eye(1024)
                mx.eval(weight)
                with mx.stream(first):
                    delayed = mx.ones((1024, 1024))
                    for _ in range(24):
                        delayed = delayed @ weight
                    result = delayed + source
                    mx.async_eval(result)
                other = mx.new_stream(consumer)
                self.streams.append(other)
                changed = mx.negative(source, stream=other)
                del source
                mx.async_eval(changed)
                mx.eval(result, changed)
                np.testing.assert_array_equal(np.array(result), expected + 1)
                np.testing.assert_array_equal(np.array(changed), -expected)

    def test_other_stream_cannot_reuse_pending_buffer(self):
        first = mx.new_stream(mx.gpu)
        second = mx.new_stream(mx.gpu)
        self.streams.extend((first, second))
        source = mx.arange(1024 * 1024, dtype=mx.float32).reshape(1024, 1024)
        expected = np.array(source) + 1
        weight = mx.eye(1024)
        mx.eval(weight)
        with mx.stream(first):
            delayed = mx.ones((1024, 1024))
            for _ in range(24):
                delayed = delayed @ weight
            result = delayed + source
            mx.async_eval(result)
        del source
        replacement = mx.contiguous(
            mx.full((1024, 1024), 99.0, stream=second), stream=second
        )
        mx.eval(replacement, result)
        np.testing.assert_array_equal(np.array(result), expected)
        self.assertTrue(mx.all(replacement == 99))

    def test_exported_buffer_is_not_reused(self):
        weight = mx.eye(256)
        source = mx.ones((256, 256)) @ weight
        mx.eval(source)
        mx.synchronize()
        before = mx.get_active_memory()
        capsule = source.__dlpack__()
        replacement = mx.full((256, 256), 99.0) @ weight
        mx.eval(replacement)
        self.assertTrue(mx.all(source == 1))
        del capsule, replacement, source
        mx.synchronize()
        self.assertLess(mx.get_active_memory(), before)

    def test_async_outputs_survive_cache_clear(self):
        previous = mx.set_cache_limit(0)
        try:
            weight = mx.eye(256) * 0.5
            hidden = mx.ones((256, 256))
            for _ in range(24):
                hidden = hidden @ weight
            mx.async_eval(hidden)
            mx.clear_cache()
            mx.eval(hidden)
            self.assertTrue(mx.all(hidden == 0.5**24))
        finally:
            mx.set_cache_limit(previous)


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
