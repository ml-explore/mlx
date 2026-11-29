# Copyright © 2026 Apple Inc.

import unittest

import mlx.core as mx
import mlx_tests
import numpy as np

TILE = 128


def decode_e4m3(bits):
    """Reference e4m3 decode in numpy, independent of mx.from_fp8."""
    bits = bits.astype(np.int32)
    sign = np.where(bits & 0x80, -1.0, 1.0)
    exp = (bits >> 3) & 0xF
    man = bits & 0x7
    subnormal = man / 8.0 * 2.0**-6
    normal = (1.0 + man / 8.0) * 2.0 ** (exp - 7.0)
    return (sign * np.where(exp == 0, subnormal, normal)).astype(np.float32)


def block_quantize(w, scale_dtype=mx.float32):
    """Quantize to e4m3 with one scale per [TILE, TILE] tile.

    Returns the packed weight, the tile scales and the dequantized reference.
    """
    w = np.array(w.astype(mx.float32))
    *batch, rows, cols = w.shape
    tr, tc = -(-rows // TILE), -(-cols // TILE)
    padded = np.zeros((*batch, tr * TILE, tc * TILE), dtype=np.float32)
    padded[..., :rows, :cols] = np.abs(w)
    tiles = padded.reshape(*batch, tr, TILE, tc, TILE)
    scales = np.maximum(tiles.max(axis=(-3, -1)) / 448.0, 1e-8)
    scales = mx.array(scales).astype(scale_dtype)
    expanded = np.array(scales.astype(mx.float32))
    expanded = expanded.repeat(TILE, axis=-2).repeat(TILE, axis=-1)
    expanded = expanded[..., :rows, :cols]
    w_q = mx.to_fp8(mx.array(w / expanded))
    w_hat = decode_e4m3(np.array(w_q)) * expanded
    return w_q.view(mx.uint32), scales, mx.array(w_hat)


class TestFp8Block(mlx_tests.MLXTestCase):
    def setUp(self):
        super().setUp()
        mx.random.seed(0)

    def shapes(self, shapes):
        # The GPU kernels need whole tiles along the last dimension.
        if mx.default_device() == mx.gpu:
            return [s for s in shapes if s[-1] % TILE == 0]
        return shapes

    def test_gpu_partial_column_tiles(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("GPU only")
        w = mx.random.normal(shape=(256, 300))
        w_q, scales, _ = block_quantize(w)
        x = mx.random.normal(shape=(2, 300))
        with self.assertRaises(ValueError):
            mx.quantized_matmul(x, w_q, scales, mode="fp8")
        with self.assertRaises(ValueError):
            mx.gather_qmm(
                x, w_q[None], scales[None], rhs_indices=mx.array([0]), mode="fp8"
            )
        # The CPU supports partial tiles
        y = mx.quantized_matmul(x, w_q, scales, mode="fp8", stream=mx.cpu)
        self.assertEqual(y.shape, (2, 256))

    def test_dequantize(self):
        for shape in [(256, 512), (200, 300), (3, 130, 260)]:
            for scale_dtype in [mx.float32, mx.bfloat16]:
                with self.subTest(shape=shape, scale_dtype=scale_dtype):
                    w = mx.random.normal(shape=shape)
                    w_q, scales, w_hat = block_quantize(w, scale_dtype)
                    out = mx.dequantize(w_q, scales, mode="fp8", dtype=mx.float32)
                    self.assertEqual(out.shape, w_hat.shape)
                    self.assertTrue(mx.allclose(out, w_hat, rtol=1e-6, atol=0))
                    # The quantization itself should be reasonable
                    self.assertLess((out - w).abs().max().item(), 0.25)

    def test_validation(self):
        w = mx.random.normal(shape=(256, 512))
        w_q, scales, _ = block_quantize(w)
        x = mx.random.normal(shape=(2, 512))
        with self.assertRaises(ValueError):
            mx.quantized_matmul(x, w_q, scales.astype(mx.float16), mode="fp8")
        with self.assertRaises(ValueError):
            mx.quantized_matmul(x, w_q, scales[:1], mode="fp8")
        with self.assertRaises(ValueError):
            mx.quantized_matmul(x, w_q, scales, mode="fp8", group_size=64)
        with self.assertRaises(ValueError):
            mx.quantized_matmul(x, w_q, scales, scales, mode="fp8")
        with self.assertRaises(ValueError):
            mx.quantize(w, mode="fp8")

    def test_qmm(self):
        # (rows, cols) of w, including partial tiles in both directions.
        shapes = self.shapes(
            [
                (128, 128),
                (256, 512),
                (384, 1024),
                (200, 256),
                (130, 384),
                (1024, 2048),
                (200, 300),
                (130, 132),
            ]
        )
        for (rows, cols), transpose, M, dtype, scale_dtype in (
            (s, t, m, d, sd)
            for s in shapes
            for t in [True, False]
            for m in [1, 2, 7, 33, 64, 200]
            for d in [mx.float32, mx.bfloat16, mx.float16]
            for sd in [mx.float32, mx.bfloat16]
        ):
            with self.subTest(
                shape=(rows, cols),
                transpose=transpose,
                M=M,
                dtype=dtype,
                scale_dtype=scale_dtype,
            ):
                w = mx.random.normal(shape=(rows, cols))
                w_q, scales, w_hat = block_quantize(w, scale_dtype)
                K = cols if transpose else rows
                x = (mx.random.normal(shape=(M, K)) / K**0.5).astype(dtype)
                y_q = mx.quantized_matmul(
                    x, w_q, scales, transpose=transpose, mode="fp8"
                )
                x32 = x.astype(mx.float32)
                y_hat = x32 @ w_hat.T if transpose else x32 @ w_hat
                self.assertEqual(y_q.dtype, dtype)
                self.assertEqual(y_q.shape, y_hat.shape)
                tol = 1e-4 if dtype == mx.float32 else 5e-2
                self.assertLess(
                    (y_q.astype(mx.float32) - y_hat).abs().max().item(), tol
                )

    def test_qmm_batched(self):
        w = mx.random.normal(shape=(3, 256, 384))
        w_q, scales, w_hat = block_quantize(w)
        x = mx.random.normal(shape=(3, 5, 384)) / 384**0.5
        y_q = mx.quantized_matmul(x, w_q, scales, mode="fp8")
        y_hat = x @ w_hat.swapaxes(-1, -2)
        self.assertLess((y_q - y_hat).abs().max().item(), 1e-4)

    def test_gather_qmm(self):
        E = 4
        for (rows, cols), transpose, dtype in (
            (s, t, d)
            for s in self.shapes([(256, 512), (200, 384), (200, 300)])
            for t in [True, False]
            for d in [mx.float32, mx.bfloat16]
        ):
            w = mx.random.normal(shape=(E, rows, cols))
            w_q, scales, w_hat = block_quantize(w)
            K = cols if transpose else rows
            w_ref = w_hat.swapaxes(-1, -2) if transpose else w_hat
            tol = 1e-4 if dtype == mx.float32 else 5e-2

            cases = {
                # MoE decode: one row per token, sorted experts
                "decode_sorted": ((64, 1, K), True),
                # MoE prefill: unsorted experts
                "prefill": ((8, 50, K), False),
                "prefill_large": ((3, 300, K), False),
            }
            for name, (x_shape, sorted_indices) in cases.items():
                with self.subTest(
                    shape=(rows, cols), transpose=transpose, dtype=dtype, case=name
                ):
                    x = (mx.random.normal(shape=x_shape) / K**0.5).astype(dtype)
                    rhs = mx.random.randint(0, E, shape=x_shape[:1]).astype(mx.uint32)
                    if sorted_indices:
                        rhs = mx.sort(rhs)
                    y_q = mx.gather_qmm(
                        x,
                        w_q,
                        scales,
                        rhs_indices=rhs,
                        transpose=transpose,
                        mode="fp8",
                        sorted_indices=sorted_indices,
                    )
                    y_hat = x.astype(mx.float32) @ w_ref[rhs]
                    self.assertEqual(y_q.shape, y_hat.shape)
                    self.assertLess(
                        (y_q.astype(mx.float32) - y_hat).abs().max().item(), tol
                    )

            # lhs and rhs indices
            x = mx.random.normal(shape=(5, 3, K)) / K**0.5
            lhs = mx.array([4, 0, 2, 2], dtype=mx.uint32)
            rhs = mx.array([1, 3, 0, 1], dtype=mx.uint32)
            y_q = mx.gather_qmm(
                x,
                w_q,
                scales,
                lhs_indices=lhs,
                rhs_indices=rhs,
                transpose=transpose,
                mode="fp8",
            )
            y_hat = x[lhs] @ w_ref[rhs]
            self.assertLess((y_q - y_hat).abs().max().item(), 1e-4)

    def test_gather_qmm_sorted_many_tokens(self):
        # One row per (token, expert) pair, sorted by expert, with enough pairs
        # per expert for the kernel that batches the pairs of each expert.
        E, T = 8, 128
        for (rows, cols), transpose, dtype in (
            (s, t, d)
            for s in self.shapes([(256, 512), (200, 384), (384, 256)])
            for t in [True, False]
            for d in [mx.float32, mx.bfloat16]
        ):
            with self.subTest(shape=(rows, cols), transpose=transpose, dtype=dtype):
                w = mx.random.normal(shape=(E, rows, cols))
                w_q, scales, w_hat = block_quantize(w)
                K = cols if transpose else rows
                w_ref = w_hat.swapaxes(-1, -2) if transpose else w_hat
                x = (mx.random.normal(shape=(T, 1, K)) / K**0.5).astype(dtype)
                rhs = mx.sort(mx.random.randint(0, E, shape=(T,))).astype(mx.uint32)
                y_q = mx.gather_qmm(
                    x,
                    w_q,
                    scales,
                    rhs_indices=rhs,
                    transpose=transpose,
                    mode="fp8",
                    sorted_indices=True,
                )
                y_hat = x.astype(mx.float32) @ w_ref[rhs]
                tol = 1e-4 if dtype == mx.float32 else 5e-2
                self.assertLess(
                    (y_q.astype(mx.float32) - y_hat).abs().max().item(), tol
                )

    def test_qmm_vjp(self):
        w = mx.random.normal(shape=(256, 384))
        w_q, scales, w_hat = block_quantize(w)
        x = mx.random.normal(shape=(4, 384)) / 384**0.5
        c = mx.random.normal(shape=(4, 256))

        def fn(x):
            return mx.quantized_matmul(x, w_q, scales, mode="fp8")

        _, vjps = mx.vjp(fn, [x], [c])
        self.assertLess((vjps[0] - c @ w_hat).abs().max().item(), 1e-4)


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
