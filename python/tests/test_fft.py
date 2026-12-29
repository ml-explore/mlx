# Copyright © 2023 Apple Inc.

import itertools
import os
import unittest
import warnings

import mlx.core as mx
import mlx_tests
import numpy as np

try:
    import torch

    has_torch = True
except ImportError:
    has_torch = False


class TestFFT(mlx_tests.MLXTestCase):
    def check_mx_np(self, op_mx, op_np, a_np, atol=1e-5, rtol=1e-6, **kwargs):
        out_np = op_np(a_np, **kwargs)
        a_mx = mx.array(a_np)
        out_mx = op_mx(a_mx, **kwargs)
        np.testing.assert_allclose(out_np, out_mx, atol=atol, rtol=rtol)

    def test_fft(self):
        r = np.random.rand(100).astype(np.float32)
        i = np.random.rand(100).astype(np.float32)
        a_np = r + 1j * i
        self.check_mx_np(mx.fft.fft, np.fft.fft, a_np)

        # Check with slicing and padding
        r = np.random.rand(100).astype(np.float32)
        i = np.random.rand(100).astype(np.float32)
        a_np = r + 1j * i
        self.check_mx_np(mx.fft.fft, np.fft.fft, a_np, n=80)
        self.check_mx_np(mx.fft.fft, np.fft.fft, a_np, n=120)

        # Check different axes
        r = np.random.rand(100, 100).astype(np.float32)
        i = np.random.rand(100, 100).astype(np.float32)
        a_np = r + 1j * i
        self.check_mx_np(mx.fft.fft, np.fft.fft, a_np, axis=0)
        self.check_mx_np(mx.fft.fft, np.fft.fft, a_np, axis=1)

        # Check real fft
        a_np = np.random.rand(100).astype(np.float32)
        self.check_mx_np(mx.fft.rfft, np.fft.rfft, a_np)
        self.check_mx_np(mx.fft.rfft, np.fft.rfft, a_np, n=80)
        self.check_mx_np(mx.fft.rfft, np.fft.rfft, a_np, n=120)

        # Check real inverse
        r = np.random.rand(100, 100).astype(np.float32)
        i = np.random.rand(100, 100).astype(np.float32)
        a_np = r + 1j * i
        self.check_mx_np(mx.fft.ifft, np.fft.ifft, a_np)
        self.check_mx_np(mx.fft.ifft, np.fft.ifft, a_np, n=80)
        self.check_mx_np(mx.fft.ifft, np.fft.ifft, a_np, n=120)

        x = np.fft.rfft(np.real(a_np))
        self.check_mx_np(mx.fft.irfft, np.fft.irfft, x)

        # Real transforms of size one
        a_np = np.arange(1, 5, dtype=np.float32).reshape(4, 1)
        self.check_mx_np(mx.fft.rfft, np.fft.rfft, a_np)
        x = np.fft.rfft(a_np)
        self.check_mx_np(mx.fft.irfft, np.fft.irfft, x, n=1)
        self.check_mx_np(mx.fft.rfft2, np.fft.rfft2, a_np)
        x = np.fft.rfft2(a_np)
        self.check_mx_np(mx.fft.irfft2, np.fft.irfft2, x, s=(4, 1))

    def test_fftn(self):
        r = np.random.randn(8, 8, 8).astype(np.float32)
        i = np.random.randn(8, 8, 8).astype(np.float32)
        a = r + 1j * i

        axes = [None, (1, 2), (2, 1), (0, 2)]
        shapes = [None, (10, 5), (5, 10)]
        ops = [
            "fft2",
            "ifft2",
            "rfft2",
            "irfft2",
            "fftn",
            "ifftn",
            "rfftn",
            "irfftn",
        ]

        for op, ax, s in itertools.product(ops, axes, shapes):
            if ax is None and s is not None:
                continue
            x = a
            if op in ["rfft2", "rfftn"]:
                x = r
            elif op == "irfft2":
                x = np.ascontiguousarray(np.fft.rfft2(r, axes=ax, s=s))
            elif op == "irfftn":
                x = np.ascontiguousarray(np.fft.rfftn(r, axes=ax, s=s))
            mx_op = getattr(mx.fft, op)
            np_op = getattr(np.fft, op)
            self.check_mx_np(mx_op, np_op, x, axes=ax, s=s)

        # Explicitly exercise transposed layouts and axes that are not
        # physically last in memory order.
        xt = np.transpose(a, (1, 2, 0))
        self.check_mx_np(mx.fft.fftn, np.fft.fftn, xt, axes=(2, 0))
        self.check_mx_np(mx.fft.ifftn, np.fft.ifftn, xt, axes=(2, 0))

        rt = np.transpose(r, (1, 2, 0))
        self.check_mx_np(mx.fft.rfftn, np.fft.rfftn, rt, axes=(2, 0))
        irfft_in = np.ascontiguousarray(np.fft.rfftn(rt, axes=(2, 0)))
        self.check_mx_np(mx.fft.irfftn, np.fft.irfftn, irfft_in, axes=(2, 0))

    def test_fft_norm(self):
        norms = ["backward", "ortho", "forward"]

        r = np.random.randn(8, 6).astype(np.float32)
        i = np.random.randn(8, 6).astype(np.float32)
        c = r + 1j * i

        for norm in norms:
            self.check_mx_np(mx.fft.fft, np.fft.fft, c, axis=1, norm=norm)
            self.check_mx_np(mx.fft.ifft, np.fft.ifft, c, axis=1, norm=norm)
            self.check_mx_np(mx.fft.rfft, np.fft.rfft, r, axis=1, norm=norm)

            cr = np.fft.rfft(r, axis=1)
            self.check_mx_np(mx.fft.irfft, np.fft.irfft, cr, axis=1, norm=norm)

            self.check_mx_np(mx.fft.fft2, np.fft.fft2, c, axes=(0, 1), norm=norm)
            self.check_mx_np(mx.fft.ifft2, np.fft.ifft2, c, axes=(0, 1), norm=norm)
            self.check_mx_np(mx.fft.fftn, np.fft.fftn, c, axes=(0, 1), norm=norm)
            self.check_mx_np(mx.fft.ifftn, np.fft.ifftn, c, axes=(0, 1), norm=norm)

            self.check_mx_np(mx.fft.rfft2, np.fft.rfft2, r, axes=(0, 1), norm=norm)
            self.check_mx_np(mx.fft.rfftn, np.fft.rfftn, r, axes=(0, 1), norm=norm)

            cr2 = np.fft.rfft2(r, axes=(0, 1))
            self.check_mx_np(mx.fft.irfft2, np.fft.irfft2, cr2, axes=(0, 1), norm=norm)
            self.check_mx_np(mx.fft.irfftn, np.fft.irfftn, cr2, axes=(0, 1), norm=norm)

    def _run_ffts(self, shape, atol=1e-4, rtol=1e-4, axis=-1):
        np.random.seed(9)

        r = np.random.rand(*shape).astype(np.float32)
        i = np.random.rand(*shape).astype(np.float32)
        a_np = r + 1j * i
        kwargs = {"atol": atol, "rtol": rtol, "axis": axis}
        self.check_mx_np(mx.fft.fft, np.fft.fft, a_np, **kwargs)
        self.check_mx_np(mx.fft.ifft, np.fft.ifft, a_np, **kwargs)

        self.check_mx_np(mx.fft.rfft, np.fft.rfft, r, **kwargs)

        ia_np = np.fft.rfft(r, axis=axis)
        self.check_mx_np(mx.fft.irfft, np.fft.irfft, ia_np, n=shape[axis], **kwargs)
        self.check_mx_np(mx.fft.irfft, np.fft.irfft, ia_np, **kwargs)

    def test_fft_strided_axis(self):
        # The FFT axis is not contiguous in memory
        for n in (8, 28, 364, 2048, 4096, 17, 102):
            atol = 1e-4 if n < 1025 else 1e-3
            self._run_ffts((n, 5), atol=atol, axis=0)
            self._run_ffts((2, n, 3), atol=atol, axis=1)

    def test_fft_strided_thread_limit(self):
        # Batching these sizes must not exceed the threadgroup thread limit
        for n in (866, 915, 1016, 1330, 2037):
            with self.subTest(n=n):
                self._run_ffts((n, 7), atol=1e-3, axis=0)

                # Cropping the last axis also gives a non contiguous input
                r = np.random.rand(7, n + 10).astype(np.float32)
                c = r + 1j * np.random.rand(7, n + 10).astype(np.float32)
                kwargs = {"n": n, "axis": -1, "atol": 1e-3, "rtol": 1e-4}
                self.check_mx_np(mx.fft.fft, np.fft.fft, c, **kwargs)
                self.check_mx_np(mx.fft.rfft, np.fft.rfft, r, **kwargs)

    def test_fft_strided_layouts(self):
        # Transposed, strided and reversed inputs
        np.random.seed(0)
        r = np.random.rand(34, 6, 3)
        i = np.random.rand(34, 6, 3)
        c = r + 1j * i
        c = c.astype(np.complex64)
        transposes = [
            (2, 0, 1),
            (1, 0, 2),
        ]
        for tpose in transposes:
            for op, x in (("fft", c), ("rfft", r), ("irfft", c)):
                with self.subTest(op=op, tpose=tpose):
                    in_np = x.transpose(tpose)
                    out_np = getattr(np.fft, op)(in_np, axis=1)
                    in_mx = mx.array(x).transpose(tpose)
                    out_mx = getattr(mx.fft, op)(in_mx, axis=1)
                    np.testing.assert_allclose(out_np, out_mx, atol=1e-4, rtol=1e-4)

        # Zero strides along the FFT axis
        x = np.random.rand(1, 6).astype(np.complex64)
        out_np = np.fft.fft(np.broadcast_to(x, (17, 6)), axis=0)
        out_mx = mx.fft.fft(mx.broadcast_to(mx.array(x), (17, 6)), axis=0)
        np.testing.assert_allclose(out_np, out_mx, atol=1e-4, rtol=1e-4)

    def test_fft_shared_mem(self):
        nums = np.concatenate(
            [
                # small radix
                np.arange(2, 14),
                # powers of 2
                [2**k for k in range(4, 13)],
                # stockham
                [3 * 3 * 3, 3 * 11, 11 * 13 * 2, 7 * 4 * 13 * 11, 13 * 13 * 11],
                # rader
                [17, 23, 29, 17 * 8 * 3, 23 * 2, 1153, 1982],
                # bluestein
                [47, 83, 17 * 17],
                # large stockham
                [3159, 3645, 3969, 4004],
            ]
        )
        for batch_size in (1, 3, 32):
            for num in nums:
                atol = 1e-4 if num < 1025 else 1e-3
                self._run_ffts((batch_size, num), atol=atol)

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_batched_bluestein_twiddle_table(self):
        for batch, n in ((1023, 1031), (1024, 1031), (1024, 1531)):
            with self.subTest(batch=batch, n=n), mx.stream(mx.gpu):
                index = mx.arange(n, dtype=mx.float32)
                base = mx.cos(index * 0.017) + 0.25 * mx.sin(index * 0.031)
                base = base + 1j * (
                    mx.sin(index * 0.023) - 0.125 * mx.cos(index * 0.047)
                )
                scale_index = mx.arange(batch, dtype=mx.float32)
                scales = (0.75 + 0.25 * mx.cos(scale_index * 0.013)) * (
                    mx.cos(scale_index * 0.019) + 1j * mx.sin(scale_index * 0.019)
                )
                signal = scales[:, None] * base[None, :]

                for transform, atol in ((mx.fft.fft, 1e-3), (mx.fft.ifft, 1e-4)):
                    expected = scales[:, None] * transform(base)[None, :]
                    output = transform(signal)
                    mx.eval(expected, output)
                    self.assertTrue(
                        mx.allclose(output, expected, atol=atol, rtol=1e-4).item()
                    )

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_fft_partial_threadgroup_bounds(self):
        # When the batch does not fill the last threadgroup, the GPU FFT must
        # not read or write past the end of its input or output buffers.
        # Allocating and freeing a buffer of the output size right before the
        # FFT lets the output reuse it, with `victim` placed right behind it.
        # Clearing the cache first keeps buffers left by earlier tests from
        # changing that placement.
        rng = np.random.default_rng(0)
        cases = (
            (mx.fft.fft, (5, 41), -1),
            (mx.fft.ifft, (5, 41), -1),
            (mx.fft.fft, (41, 5), 0),
            (mx.fft.ifft, (41, 5), 0),
        )
        expected = np.arange(1000, 1441, dtype=np.int32)
        for transform, shape, axis in cases:
            with (
                self.subTest(transform=transform.__name__, shape=shape, axis=axis),
                mx.stream(mx.gpu),
            ):
                x_np = (
                    rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
                ).astype(np.complex64)
                x = mx.array(x_np)
                mx.eval(x)
                outputs = []
                for _ in range(10):
                    mx.clear_cache()
                    hole = mx.zeros(shape, mx.complex64)
                    mx.eval(hole)
                    victim = mx.array(expected)
                    mx.eval(victim)
                    del hole
                    y = transform(x, axis=axis)
                    mx.eval(y)
                    outputs.append(y)
                    np.testing.assert_array_equal(np.array(victim), expected)
                np_transform = getattr(np.fft, transform.__name__)
                np.testing.assert_allclose(
                    np.array(outputs[-1]),
                    np_transform(x_np, axis=axis),
                    atol=1e-3,
                    rtol=1e-4,
                )

    @unittest.skip("Too slow for CI but useful for local testing.")
    def test_fft_exhaustive(self):
        nums = range(2, 4097)
        for batch_size in (1, 3, 32):
            for num in nums:
                print(num)
                atol = 1e-4 if num < 1025 else 1e-3
                self._run_ffts((batch_size, num), atol=atol)

    @unittest.skipIf(
        mx.cuda.is_available() and "CI" in os.environ, "not enough RAM in CI"
    )
    def test_fft_big_powers_of_two(self):
        # TODO: improve precision on big powers of two on GPU
        for k in range(12, 17):
            self._run_ffts((3, 2**k), atol=1e-3)

        for k in range(17, 20):
            self._run_ffts((3, 2**k), atol=1e-2)

        # Past 2**20 the four step plan has to grow n2 to keep both factors
        # inside threadgroup memory
        for k in range(20, 25):
            self._run_ffts((1, 2**k), atol=1e-2, rtol=1e-3)

    @unittest.skipIf(
        not mx.metal.is_available(), "the size limit is specific to the Metal FFT plan"
    )
    def test_fft_too_large(self):
        # Larger than the four step plan can decompose, so it has to throw
        # rather than run a kernel that silently returns the wrong answer.
        # CUDA hands this to cuFFT instead and has no such limit.
        with self.assertRaises(RuntimeError):
            mx.eval(mx.fft.fft(mx.zeros(2**25)))

    def test_fft_large_numbers(self):
        numbers = [
            1037,  # prime > 2048
            18247,  # medium size prime factors
            1259 * 11,  # large prime factors
            7883,  # large prime
            3**8,  # large stockham decomposable
            3109,  # bluestein
            4006,  # large rader
        ]
        for large_num in numbers:
            self._run_ffts((1, large_num), atol=1e-3)

    def test_fft_contiguity(self):
        r = np.random.rand(4, 8).astype(np.float32)
        i = np.random.rand(4, 8).astype(np.float32)
        a_np = r + 1j * i
        a_mx = mx.array(a_np)

        # non-contiguous in the FFT dim
        out_mx = mx.fft.fft(a_mx[:, ::2])
        out_np = np.fft.fft(a_np[:, ::2])
        np.testing.assert_allclose(out_np, out_mx, atol=1e-5, rtol=1e-5)

        # non-contiguous not in the FFT dim
        out_mx = mx.fft.fft(a_mx[::2])
        out_np = np.fft.fft(a_np[::2])
        np.testing.assert_allclose(out_np, out_mx, atol=1e-5, rtol=1e-5)

        out_mx = mx.broadcast_to(mx.reshape(mx.transpose(a_mx), (4, 8, 1)), (4, 8, 16))
        out_np = np.broadcast_to(np.reshape(np.transpose(a_np), (4, 8, 1)), (4, 8, 16))
        np.testing.assert_allclose(out_np, out_mx, atol=1e-5, rtol=1e-5)

        out2_mx = mx.fft.fft(mx.abs(out_mx) + 4)
        out2_np = np.fft.fft(np.abs(out_np) + 4)
        np.testing.assert_allclose(out2_mx, out2_np, atol=1e-5, rtol=1e-5)

        b_np = np.array([[0, 1, 2, 3]])
        out_mx = mx.abs(mx.fft.fft(mx.tile(mx.reshape(mx.array(b_np), (1, 4)), (4, 1))))
        out_np = np.abs(np.fft.fft(np.tile(np.reshape(np.array(b_np), (1, 4)), (4, 1))))
        np.testing.assert_allclose(out_mx, out_np, atol=1e-5, rtol=1e-5)

    def test_fftn_size_one_axes(self):
        shapes = [(4, 1, 8), (1, 8), (8, 1), (1, 1, 8), (2, 1, 3, 1), (1, 1, 1)]
        for shape in shapes:
            r = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 1
            c = r + 1j * r
            for axes in [tuple(range(len(shape))), tuple(reversed(range(len(shape))))]:
                sizes = tuple(shape[axis] for axis in axes)
                for op in ["fftn", "ifftn", "rfftn", "irfftn"]:
                    with self.subTest(shape=shape, axes=axes, op=op):
                        x = r if op == "rfftn" else c
                        if op == "irfftn":
                            x = np.fft.rfftn(r, axes=axes)
                        self.check_mx_np(
                            getattr(mx.fft, op),
                            getattr(np.fft, op),
                            x,
                            axes=axes,
                            s=sizes,
                        )

    def test_fftn_many_axes(self):
        # Each step of a 4+ axis transform needs its own temporary.
        for shape in [(8, 6, 10, 12), (4, 6, 8, 5, 6), (3, 4, 5, 4, 3, 4)]:
            r = np.random.randn(*shape).astype(np.float32)
            c = r + 1j * np.random.randn(*shape).astype(np.float32)
            for op in ["fftn", "ifftn", "rfftn", "irfftn"]:
                with self.subTest(shape=shape, op=op):
                    x = r if op == "rfftn" else c
                    kwargs = {"axes": tuple(range(len(shape)))}
                    if op == "irfftn":
                        x = np.fft.rfftn(r)
                        kwargs["s"] = shape
                    self.check_mx_np(
                        getattr(mx.fft, op),
                        getattr(np.fft, op),
                        x,
                        atol=1e-4,
                        rtol=1e-5,
                        **kwargs,
                    )

    def test_fft_into_ifft(self):
        n_fft = 8193
        mx.random.seed(0)

        segment = mx.random.normal(shape=[1, n_fft]) + 1j * mx.random.normal(
            shape=(1, n_fft)
        )
        segment = mx.fft.fft(segment, n=n_fft)
        r = mx.fft.ifft(segment, n=n_fft)
        r_np = np.fft.ifft(segment, n=n_fft)
        self.assertTrue(np.allclose(r, r_np, atol=1e-5, rtol=1e-5))

    def test_irfft_edge_bins(self):
        np.random.seed(0)

        for n in (364, 365, 34, 17, 94, 47):
            for batch in (1, 3):
                with self.subTest(n=n, batch=batch):
                    shape = (batch, n // 2 + 1)
                    r = np.random.rand(*shape)
                    i = np.random.rand(*shape)
                    a_np = r + 1j * i
                    a_np = a_np.astype(np.complex64)
                    self.check_mx_np(mx.fft.irfft, np.fft.irfft, a_np, n=n)

    def test_irfft_batching(self):
        np.random.seed(0)

        batch = 4
        for n in (32, 17, 94, 47):
            with self.subTest(n=n, batch=batch):
                shape = (batch, n // 2 + 1)
                r = np.random.rand(*shape)
                i = np.random.rand(*shape)
                a_np = r + 1j * i
                a_np[1, :] *= 1e-4  # Weaken one signal
                a_np[2, :] *= 0
                a_np = a_np.astype(np.complex64)
                self.check_mx_np(mx.fft.irfft, np.fft.irfft, a_np[1:2, :], n=n)

                out_np = np.fft.irfft(a_np, n=n)
                a_mx = mx.array(a_np)
                out_mx = mx.fft.irfft(a_mx, n=n)
                np.testing.assert_allclose(out_np, out_mx, atol=1e-5, rtol=1e-6)
                np.testing.assert_allclose(
                    out_np[1:2, :], out_mx[1:2, :], atol=1e-5, rtol=1e-6
                )

    def test_fft_throws(self):
        x = mx.array(3.0)
        with self.assertRaises(ValueError):
            mx.fft.irfftn(x)
        with self.assertRaises(ValueError):
            mx.fft.fft(mx.array([1.0]), norm="invalid")

    def test_hfft(self):
        # Test NumPy parity for all norms
        for norm in ["backward", "ortho", "forward"]:
            r = np.random.rand(100).astype(np.float32)
            i = np.random.rand(100).astype(np.float32)
            a_np = r + 1j * i
            self.check_mx_np(mx.fft.hfft, np.fft.hfft, a_np, norm=norm)

            # Check truncation
            self.check_mx_np(mx.fft.hfft, np.fft.hfft, a_np, n=80, norm=norm)
            self.check_mx_np(mx.fft.hfft, np.fft.hfft, a_np, n=120, norm=norm)

        # Check length and axis behaviour
        r = np.random.rand(4, 8).astype(np.float32)
        i = np.random.rand(4, 8).astype(np.float32)
        a_np = r + 1j * i

        self.check_mx_np(mx.fft.hfft, np.fft.hfft, a_np, axis=0)
        self.check_mx_np(mx.fft.hfft, np.fft.hfft, a_np, axis=1)

        # Odd and even n
        self.check_mx_np(mx.fft.hfft, np.fft.hfft, a_np, n=7)
        self.check_mx_np(mx.fft.hfft, np.fft.hfft, a_np, n=8)

        # Check zero padding behaviour
        self.check_mx_np(mx.fft.hfft, np.fft.hfft, a_np, n=19)

        # Check the output shape
        out = mx.fft.hfft(mx.array(a_np), n=7)
        self.assertEqual(out.shape, (4, 7))

        out = mx.fft.hfft(mx.array(a_np), n=8)
        self.assertEqual(out.shape, (4, 8))

        # Check that the output is real
        out = mx.fft.hfft(mx.array(a_np))
        self.assertEqual(out.dtype, mx.float32)

    def test_ihfft(self):
        # Check round trip (real x -> ihfft -> hfft) across all norms
        for norm in ["backward", "ortho", "forward"]:
            x = np.random.rand(4, 8).astype(np.float32)
            spectrum = np.fft.ihfft(x, norm=norm).astype(np.complex64)
            x_mx = mx.array(x)
            x_ihfft = mx.fft.ihfft(x_mx, norm=norm)
            x_hfft = mx.fft.hfft(x_ihfft, norm=norm)
            self.assertTrue(np.allclose(x, x_hfft, atol=1e-5, rtol=1e-5))
            self.assertTrue(np.allclose(spectrum, x_ihfft, atol=1e-5, rtol=1e-5))

        # Check axis behaviour for ihfft
        x = np.random.rand(4, 8).astype(np.float32)
        self.check_mx_np(mx.fft.ihfft, np.fft.ihfft, x, axis=0)
        self.check_mx_np(mx.fft.ihfft, np.fft.ihfft, x, axis=1)

        # Check odd and even n for ihfft
        self.check_mx_np(mx.fft.ihfft, np.fft.ihfft, x, n=7)
        self.check_mx_np(mx.fft.ihfft, np.fft.ihfft, x, n=8)

        # Check zero padding behaviour for ihfft
        self.check_mx_np(mx.fft.ihfft, np.fft.ihfft, x, n=19)

        # Check the output shape for ihfft
        out = mx.fft.ihfft(mx.array(x), n=7)
        self.assertEqual(out.shape, (4, 4))

        out = mx.fft.ihfft(mx.array(x), n=8)
        self.assertEqual(out.shape, (4, 5))

        # Check that the output is complex
        out = mx.fft.ihfft(mx.array(x))
        self.assertEqual(out.dtype, mx.complex64)

    def test_fftfreq(self):
        for n, d in [(1, 1.0), (4, 0.5), (5, 0.25), (8, -0.5), (6, 1.0)]:
            out = mx.fft.fftfreq(n, d=d)
            expected = np.fft.fftfreq(n, d=d).astype(np.float32)
            self.assertEqual(out.dtype, mx.float32)
            np.testing.assert_allclose(out, expected, atol=0.0, rtol=0.0)

        with self.assertRaises(ValueError):
            mx.fft.fftfreq(0)

        with self.assertRaises(ValueError):
            mx.fft.fftfreq(-1)

        # Test default d=1.0
        out = mx.fft.fftfreq(8)
        expected = np.fft.fftfreq(8).astype(np.float32)
        np.testing.assert_allclose(out, expected, atol=0.0, rtol=0.0)

        with self.assertRaises(ValueError):
            mx.fft.fftfreq(4, d=0.0)

        # Test dtype argument
        out = mx.fft.fftfreq(8, d=1.0, dtype=mx.float16)
        expected = np.fft.fftfreq(8, d=1.0).astype(np.float16)
        self.assertEqual(out.dtype, mx.float16)
        np.testing.assert_allclose(out, expected, atol=0.0, rtol=0.0)

    def test_rfftfreq(self):
        for n, d in [(1, 1.0), (4, 0.5), (5, 0.25), (8, -0.5), (6, 1.0)]:
            out = mx.fft.rfftfreq(n, d=d)
            expected = np.fft.rfftfreq(n, d=d).astype(np.float32)
            self.assertEqual(out.dtype, mx.float32)
            np.testing.assert_allclose(out, expected, atol=0.0, rtol=0.0)

        # Test default d=1.0
        out = mx.fft.rfftfreq(8)
        expected = np.fft.rfftfreq(8).astype(np.float32)
        np.testing.assert_allclose(out, expected, atol=0.0, rtol=0.0)

        with self.assertRaises(ValueError):
            mx.fft.rfftfreq(0)

        with self.assertRaises(ValueError):
            mx.fft.rfftfreq(-1)

        with self.assertRaises(ValueError):
            mx.fft.rfftfreq(4, d=0.0)

        # Test dtype argument
        out = mx.fft.rfftfreq(7, d=0.3, dtype=mx.float16)
        expected = np.fft.rfftfreq(7, d=0.3).astype(np.float16)
        self.assertEqual(out.dtype, mx.float16)
        np.testing.assert_allclose(out, expected, atol=0.0, rtol=0.0)

    def test_fftshift(self):
        # Test 1D arrays
        r = np.random.rand(100).astype(np.float32)
        self.check_mx_np(mx.fft.fftshift, np.fft.fftshift, r)

        # Test with specific axis
        r = np.random.rand(4, 6).astype(np.float32)
        self.check_mx_np(mx.fft.fftshift, np.fft.fftshift, r, axes=0)
        self.check_mx_np(mx.fft.fftshift, np.fft.fftshift, r, axes=1)
        self.check_mx_np(mx.fft.fftshift, np.fft.fftshift, r, axes=[0])
        self.check_mx_np(mx.fft.fftshift, np.fft.fftshift, r, axes=[1])
        self.check_mx_np(mx.fft.fftshift, np.fft.fftshift, r, axes=[0, 1])

        # Test with negative axes
        self.check_mx_np(mx.fft.fftshift, np.fft.fftshift, r, axes=-1)
        self.check_mx_np(mx.fft.fftshift, np.fft.fftshift, r, axes=[-1])

        # Test with odd lengths
        r = np.random.rand(5, 7).astype(np.float32)
        self.check_mx_np(mx.fft.fftshift, np.fft.fftshift, r)
        self.check_mx_np(mx.fft.fftshift, np.fft.fftshift, r, axes=[0])

        # Test with complex input
        r = np.random.rand(8, 8).astype(np.float32)
        i = np.random.rand(8, 8).astype(np.float32)
        c = r + 1j * i
        self.check_mx_np(mx.fft.fftshift, np.fft.fftshift, c)

    def test_ifftshift(self):
        # Test 1D arrays
        r = np.random.rand(100).astype(np.float32)
        self.check_mx_np(mx.fft.ifftshift, np.fft.ifftshift, r)

        # Test with specific axis
        r = np.random.rand(4, 6).astype(np.float32)
        self.check_mx_np(mx.fft.ifftshift, np.fft.ifftshift, r, axes=0)
        self.check_mx_np(mx.fft.ifftshift, np.fft.ifftshift, r, axes=1)
        self.check_mx_np(mx.fft.ifftshift, np.fft.ifftshift, r, axes=[0])
        self.check_mx_np(mx.fft.ifftshift, np.fft.ifftshift, r, axes=[1])
        self.check_mx_np(mx.fft.ifftshift, np.fft.ifftshift, r, axes=[0, 1])

        # Test with negative axes
        self.check_mx_np(mx.fft.ifftshift, np.fft.ifftshift, r, axes=-1)
        self.check_mx_np(mx.fft.ifftshift, np.fft.ifftshift, r, axes=[-1])

        # Test with odd lengths
        r = np.random.rand(5, 7).astype(np.float32)
        self.check_mx_np(mx.fft.ifftshift, np.fft.ifftshift, r)
        self.check_mx_np(mx.fft.ifftshift, np.fft.ifftshift, r, axes=[0])

        # Test with complex input
        r = np.random.rand(8, 8).astype(np.float32)
        i = np.random.rand(8, 8).astype(np.float32)
        c = r + 1j * i
        self.check_mx_np(mx.fft.ifftshift, np.fft.ifftshift, c)

    def test_fftshift_errors(self):
        # Test invalid axes
        x = mx.array(np.random.rand(4, 4).astype(np.float32))
        with self.assertRaises(IndexError):
            mx.fft.fftshift(x, axes=[2])
        with self.assertRaises(IndexError):
            mx.fft.fftshift(x, axes=[-3])

        # Test empty array
        x = mx.array([])
        self.assertTrue(mx.array_equal(mx.fft.fftshift(x), x))

    @unittest.skipIf(not has_torch, "requires PyTorch")
    def test_fft_grads(self):
        real = [True, False]
        inverse = [True, False]
        axes = [
            (-1,),
            (-2, -1),
        ]
        shapes = [
            (4, 4),
            (2, 4),
            (2, 7),
            (7, 7),
        ]

        mxffts = {
            (True, True): mx.fft.irfftn,
            (True, False): mx.fft.rfftn,
            (False, True): mx.fft.ifftn,
            (False, False): mx.fft.fftn,
        }
        tffts = {
            (True, True): torch.fft.irfftn,
            (True, False): torch.fft.rfftn,
            (False, True): torch.fft.ifftn,
            (False, False): torch.fft.fftn,
        }

        for r, i, ax, sh in itertools.product(real, inverse, axes, shapes):

            def f(x):
                y = mxffts[r, i](x)
                return (mx.abs(y) ** 2).sum()

            def g(x):
                y = tffts[r, i](x)
                return (torch.abs(y) ** 2).sum()

            if r and not i:
                x = mx.random.normal(sh)
            else:
                x = mx.random.normal((*sh, 2)).view(mx.complex64).squeeze()
            mx.eval(x)
            x_torch = torch.tensor(x, device="cpu")
            fx = f(x)
            gx = g(x_torch)
            self.assertLess((fx - gx).abs().max() / gx.abs().mean(), 1e-4)

            dfdx = mx.grad(f)(x)
            dgdx = torch.func.grad(g)(x_torch)
            self.assertLess((dfdx - dgdx).abs().max() / dgdx.abs().mean(), 1e-4)

    def make_ffts(self):
        mxffts = {
            (True, True): mx.fft.irfftn,
            (True, False): mx.fft.rfftn,
            (False, True): mx.fft.ifftn,
            (False, False): mx.fft.fftn,
        }
        shape = (3, 8, 6)
        r = np.random.rand(*shape).astype(np.float32)
        i = np.random.rand(*shape).astype(np.float32)
        for (real, inverse), fftn in mxffts.items():
            a_np = r if real and not inverse else r + 1j * i
            for axes in [(-1,), (0,), (-2, -1), (-1, -2), (0, 1)]:
                yield fftn, a_np, axes

    def test_fft_vmap(self):
        for fftn, a_np, axes in self.make_ffts():
            a = mx.array(a_np)

            def f(x):
                return fftn(x, axes=axes)

            expected = mx.stack([f(a[i]) for i in range(a.shape[0])])
            out = mx.vmap(f)(a)
            self.assertEqual(tuple(out.shape), tuple(expected.shape))
            np.testing.assert_allclose(out, expected, atol=1e-5, rtol=1e-5)

    def test_fft_vmap_explicit_size(self):
        # An inverse real transform to an odd length is not recoverable from
        # the input shape.
        shape = (3, 8, 6)
        a = mx.array(np.random.rand(*shape) + 1j * np.random.rand(*shape))
        for n in [10, 11, 12, 13]:
            for fftn, axes in [
                (mx.fft.irfftn, (-1,)),
                (mx.fft.irfftn, (-2, -1)),
                (mx.fft.ifftn, (-1,)),
            ]:
                s_arg = [shape[-2], n] if len(axes) == 2 else [n]

                def f(x):
                    return fftn(x, s=s_arg, axes=axes)

                expected = mx.stack([f(a[i]) for i in range(a.shape[0])])
                out = mx.vmap(f)(a)
                self.assertEqual(tuple(out.shape), tuple(expected.shape))
                np.testing.assert_allclose(out, expected, atol=1e-5, rtol=1e-5)

    def test_fft_jvp(self):
        # The fft is linear so the jvp is the fft of the tangent
        for fftn, a_np, axes in self.make_ffts():
            a = mx.array(a_np)
            t = mx.array(np.random.rand(*a_np.shape).astype(a_np.dtype))

            def f(x):
                return fftn(x, axes=axes)

            expected = f(t)
            out = mx.jvp(f, [a], [t])[1][0]
            self.assertEqual(tuple(out.shape), tuple(expected.shape))
            np.testing.assert_allclose(out, expected, atol=1e-5, rtol=1e-5)

        # Check that the hfft JVP preserves odd output lengths
        a = mx.array(np.random.rand(3) + 1j * np.random.rand(3))
        t = mx.array(np.random.rand(3) + 1j * np.random.rand(3))
        for norm in ["backward", "forward"]:

            def f(x):
                return mx.fft.hfft(x, n=5, norm=norm)

            primal, tangent = mx.jvp(f, [a], [t])
            self.assertEqual(primal[0].shape, (5,))
            self.assertEqual(tangent[0].shape, (5,))
            np.testing.assert_allclose(tangent[0], f(t), atol=1e-5, rtol=1e-5)

    @unittest.skipIf(not has_torch, "requires PyTorch")
    def test_stft(self):
        def check(x_np, win_np, n_fft, hop, win_len, center, pad_mode, norm, one):
            win_mx = None if win_np is None else mx.array(win_np)
            win_pt = None if win_np is None else torch.tensor(win_np)
            z_mx = mx.fft.stft(
                mx.array(x_np),
                n_fft=n_fft,
                hop_length=hop,
                win_length=win_len,
                window=win_mx,
                center=center,
                pad_mode=pad_mode,
                norm=norm,
                onesided=one,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                z_pt = torch.stft(
                    torch.tensor(x_np),
                    n_fft=n_fft,
                    hop_length=hop,
                    win_length=win_len,
                    window=win_pt,
                    center=center,
                    pad_mode="replicate" if pad_mode == "edge" else pad_mode,
                    normalized=(norm == "ortho"),
                    onesided=one,
                    return_complex=True,
                )
            np.testing.assert_allclose(
                np.array(z_mx), z_pt.numpy(), atol=1e-4, rtol=1e-4
            )

        np.random.seed(0)
        x = np.random.randn(16000).astype(np.float32)
        han = np.hanning(400).astype(np.float32)
        h256 = np.hanning(256).astype(np.float32)
        check(x, han, 400, 160, 400, True, "reflect", "backward", True)
        check(x, han, 512, 128, 400, False, "constant", "backward", True)
        check(x, han, 400, 160, 400, True, "edge", "backward", True)
        check(x, han, 400, 160, 400, True, "reflect", "ortho", True)
        check(x, h256, 256, 64, 256, True, "reflect", "backward", False)
        check(x, None, 256, 64, 256, True, "reflect", "backward", True)
        xb = np.random.randn(2, 16000).astype(np.float32)
        check(xb, h256, 256, 64, 256, True, "reflect", "backward", True)

    @unittest.skipIf(not has_torch, "requires PyTorch")
    def test_istft(self):
        def check(x_np, win_np, n_fft, hop, center, norm, one, length):
            win_mx = None if win_np is None else mx.array(win_np)
            win_pt = None if win_np is None else torch.tensor(win_np)
            z = mx.fft.stft(
                mx.array(x_np),
                n_fft=n_fft,
                hop_length=hop,
                window=win_mx,
                center=center,
                norm=norm,
                onesided=one,
            )
            y_mx = mx.fft.istft(
                z,
                n_fft=n_fft,
                hop_length=hop,
                window=win_mx,
                center=center,
                norm=norm,
                onesided=one,
                length=length,
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                y_pt = torch.istft(
                    torch.tensor(np.array(z)),
                    n_fft=n_fft,
                    hop_length=hop,
                    window=win_pt,
                    center=center,
                    normalized=(norm == "ortho"),
                    onesided=one,
                    length=length,
                )
            np.testing.assert_allclose(
                np.array(y_mx), y_pt.numpy(), atol=1e-4, rtol=1e-4
            )

        np.random.seed(0)
        x = np.random.randn(16000).astype(np.float32)
        win = np.hanning(512).astype(np.float32)
        check(x, win, 512, 128, True, "backward", True, 16000)
        # n_fft not divisible by hop, no explicit length (length must still match)
        check(x, win, 512, 160, True, "backward", True, None)
        # center=False needs an edge-nonzero window for torch's NOLA check
        check(x, None, 512, 160, False, "backward", True, None)
        check(x, win, 512, 128, True, "ortho", True, 16000)
        check(x, None, 512, 256, True, "backward", False, 16000)
        # odd n_fft (passed explicitly, since onesided inference is even)
        check(
            x,
            np.hanning(257).astype(np.float32),
            257,
            64,
            True,
            "backward",
            True,
            16000,
        )
        xb = np.random.randn(2, 16000).astype(np.float32)
        check(xb, win, 512, 128, True, "backward", True, 16000)

        # norm="forward" has no torch.istft flag; check the round-trip directly
        win_mx = mx.array(win)
        z = mx.fft.stft(
            mx.array(x), n_fft=512, hop_length=128, window=win_mx, norm="forward"
        )
        y = mx.fft.istft(z, hop_length=128, window=win_mx, norm="forward", length=16000)
        np.testing.assert_allclose(np.array(y)[1000:-1000], x[1000:-1000], atol=1e-4)

    def test_fft_long_composite(self):
        # Products of supported radices use the four step FFT
        r = np.random.RandomState(0)
        for n in (4116, 4375, 8190, 15015, 22050, 44100, 48000, 177147, 1000000):
            x = (r.randn(3, n) + 1j * r.randn(3, n)).astype(np.complex64)
            half = x[:, : n // 2 + 1]
            for name, a, args in (
                ("fft", x, ()),
                ("ifft", x, ()),
                ("rfft", x.real, ()),
                ("irfft", half, (n,)),
            ):
                with self.subTest(n=n, name=name):
                    out = getattr(mx.fft, name)(mx.array(a), *args)
                    expected = getattr(np.fft, name)(
                        a.astype(np.result_type(a, "d")), *args
                    )
                    scale = np.abs(expected).max()
                    np.testing.assert_allclose(out, expected, rtol=0, atol=5e-6 * scale)
        out = mx.fft.fft(mx.array(x[:, :6000].T), axis=0)
        expected = np.fft.fft(x[:, :6000]).T
        np.testing.assert_allclose(out, expected, rtol=0, atol=1e-3)


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
