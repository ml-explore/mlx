# Copyright © 2023-2026 Apple Inc.

import math
import os
import platform
import subprocess
import unittest
from itertools import product

import mlx.core as mx
import mlx_tests


def is_m1_mac():
    if platform.system() != "Darwin":
        return False
    cmd = "sysctl -n machdep.cpu.brand_string"
    cpu = subprocess.check_output(cmd, shell=True).decode().strip()
    return cpu.startswith("Apple M1")


def fp8_block_quantize(w, scale_dtype=mx.float32):
    """Quantize to e4m3 with one scale per [FP8_TILE, FP8_TILE] tile.

    Returns the packed weight, the tile scales and the dequantized reference.
    The reference decodes e4m3 from the bits, independent of mx.from_fp8.
    """
    FP8_TILE = 128
    w = w.astype(mx.float32)
    *batch, rows, cols = w.shape
    tr, tc = -(-rows // FP8_TILE), -(-cols // FP8_TILE)
    pad = [(0, 0)] * len(batch) + [(0, tr * FP8_TILE - rows), (0, tc * FP8_TILE - cols)]
    tiles = mx.pad(mx.abs(w), pad).reshape(*batch, tr, FP8_TILE, tc, FP8_TILE)
    scales = mx.maximum(tiles.max(axis=(-3, -1)) / 448.0, 1e-8).astype(scale_dtype)
    expanded = scales.astype(mx.float32)
    expanded = mx.repeat(mx.repeat(expanded, FP8_TILE, -2), FP8_TILE, -1)
    expanded = expanded[..., :rows, :cols]
    w_q = mx.to_fp8(w / expanded)

    bits = w_q.astype(mx.int32)
    sign = mx.where(bits & 0x80, -1.0, 1.0)
    exp = ((bits >> 3) & 0xF).astype(mx.float32)
    man = (bits & 0x7).astype(mx.float32) / 8.0
    value = mx.where(exp == 0, man * 2.0**-6, (1.0 + man) * 2.0 ** (exp - 7.0))
    return w_q.view(mx.uint32), scales, sign * value * expanded


class TestQuantized(mlx_tests.MLXTestCase):
    def test_quantize_dequantize(self):
        w = mx.random.normal(shape=(128, 512))
        for gs in [32, 64, 128]:
            for b in [1, 2, 3, 5, 6, 4, 8]:
                if b == 1 and mx.cuda.is_available():
                    continue
                with self.subTest(gs=gs, b=b):
                    w_q, scales, biases = mx.quantize(w, group_size=gs, bits=b)
                    w_hat = mx.dequantize(w_q, scales, biases, gs, b)
                    errors = (w - w_hat).abs().reshape(*scales.shape, -1)
                    eps = 1e-6
                    self.assertTrue((errors <= (scales[..., None] + eps).abs()).all())

        # test quantize/dequantize 0s
        a = mx.zeros((256, 512))
        for gs in [32, 64, 128]:
            for b in [1, 2, 3, 4, 5, 6, 8]:
                if b == 1 and mx.cuda.is_available():
                    continue
                w_q, scales, biases = mx.quantize(a, gs, b)
                a_hat = mx.dequantize(w_q, scales, biases, gs, b)
                self.assertTrue(mx.all(a_hat == 0))

        # slices
        if mx.default_device() == mx.gpu:
            w = mx.random.normal(shape=(2, 256, 32))
            quant = {"group_size": 32, "bits": 4}
            wq, scales, biases = mx.quantize(w, **quant)
            wq_s = wq[:, :16, :]
            scales_s = scales[:, :16, :]
            biases_s = biases[:, :16, :]
            dq_cpu = mx.dequantize(wq_s, scales_s, biases_s, **quant, stream=mx.cpu)
            dq_gpu = mx.dequantize(wq_s, scales_s, biases_s, **quant, stream=mx.gpu)
            self.assertTrue(mx.abs(dq_cpu - dq_gpu).max().item() < 1e-6)

    def test_affine_quantize_signed_groups(self):
        for gs, bits in product([32, 64, 128], [1, 2, 3, 4, 5, 6, 8]):
            if bits == 1 and mx.default_device() == mx.gpu and mx.cuda.is_available():
                continue
            n_bins = (1 << bits) - 1
            grid = [i % (n_bins + 1) for i in range(gs)]
            grid[-1] = n_bins
            groups = [
                [v - 2 * n_bins for v in grid],
                [2 * n_bins - v for v in grid],
                [v - (1 << (bits - 1)) for v in grid],
                [-2] * gs,
                [0] * gs,
            ]
            with self.subTest(gs=gs, bits=bits):
                w = mx.array(groups, dtype=mx.float32)
                wq, scales, biases = mx.quantize(w, group_size=gs, bits=bits)
                restored = mx.dequantize(wq, scales, biases, gs, bits)
                # These integer grids have unit spacing in the quantized range.
                self.assertLess(mx.max(mx.abs(w - restored)).item(), 1e-5)

    def test_mxfp4_quantize_dequantize(self):
        lut = mx.array(
            [
                +0.0,
                +0.5,
                +1.0,
                +1.5,
                +2.0,
                +3.0,
                +4.0,
                +6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ]
        )
        w = lut[mx.random.randint(0, 16, shape=(128, 512))]
        w = w.reshape(-1, 32)
        w[:, 0] = 6
        w = (w + 3e-6).astype(mx.bfloat16)

        # Invalid bits / group size
        with self.assertRaises(ValueError):
            mx.quantize(w, bits=3, mode="mxfp4")

        with self.assertRaises(ValueError):
            mx.quantize(w, group_size=64, mode="mxfp4")

        w_q, scales = mx.quantize(w, mode="mxfp4")
        with self.assertRaises(ValueError):
            mx.dequantize(w_q, scales, bits=3, mode="mxfp4")

        with self.assertRaises(ValueError):
            mx.dequantize(w_q, scales, group_size=64, mode="mxfp4")

        # Invalid output type
        with self.assertRaises(ValueError):
            mx.dequantize(
                w_q, scales, group_size=32, bits=4, mode="mxfp4", dtype=mx.int32
            )

        w_hat = mx.dequantize(w_q, scales, mode="mxfp4")
        self.assertTrue(mx.allclose(w, w_hat, rtol=1e-5, atol=1e-5))

        # test quantize/dequantize 0s
        a = mx.zeros((256, 512))
        w_q, scales = mx.quantize(a, mode="mxfp4")
        w_hat = mx.dequantize(w_q, scales, mode="mxfp4")
        self.assertTrue(mx.all(w_hat == 0))

    def test_fp4_quantize_ties_to_even(self):
        ties = mx.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
        expected = mx.array([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0])
        w = mx.zeros((3, 32))
        w[0, :7] = ties
        w[1, :7] = -ties
        w[:2, 7] = 6.0
        # A NaN should not change the group scale
        w[0, 8] = float("nan")
        for mode in ["mxfp4", "nvfp4"]:
            w_q, scales = mx.quantize(w, mode=mode)
            w_hat = mx.dequantize(w_q, scales, mode=mode)
            self.assertTrue(mx.array_equal(w_hat[0, :7], expected))
            self.assertTrue(mx.array_equal(w_hat[1, :7], -expected))
            self.assertEqual(w_q[0, 1].item(), 7)
            # FIXME: The zero group checks fail in the CUDA backend.
            if not mx.cuda.is_available():
                self.assertTrue(mx.all(w_q[:, 2:] == 0))
                self.assertTrue(mx.all(scales[2] == 0))

    def test_mxfp8_quantize_dequantize(self):
        w = 2 * mx.random.uniform(shape=(512, 32)) - 1
        w = w.astype(mx.bfloat16)

        # Invalid bits / group size
        with self.assertRaises(ValueError):
            mx.quantize(w, bits=3, mode="mxfp8")

        with self.assertRaises(ValueError):
            mx.quantize(w, group_size=32, bits=7, mode="mxfp8")
        w_q, scales = mx.quantize(w, group_size=32, mode="mxfp8")

        with self.assertRaises(ValueError):
            mx.dequantize(w_q, scales, group_size=16, mode="mxfp8")

        with self.assertRaises(ValueError):
            mx.dequantize(w_q, scales, bits=4, mode="mxfp8")

        w_hat = mx.dequantize(w_q, scales, mode="mxfp8")

        self.assertTrue(mx.allclose(w, w_hat, rtol=1e-1, atol=1e-1))

        # test quantize/dequantize 0s
        a = mx.zeros((256, 512))
        w_q, scales = mx.quantize(a, mode="mxfp8")
        w_hat = mx.dequantize(w_q, scales, mode="mxfp8")
        self.assertTrue(mx.all(w_hat == 0))

        # test 0xFF scale (E8M0 NaN scale per OCP microscaling spec)
        nan_scales = mx.full(scales.shape, 0xFF, dtype=mx.uint8)
        w_nan = mx.dequantize(w_q, nan_scales, mode="mxfp8")
        self.assertTrue(mx.isnan(w_nan).all().item())

    def test_mxfp8_block_scale_does_not_saturate(self):
        # E4M3 has three mantissa bits, so an in-range element loses at most
        # half a step, 6.25%. More than that means the block scale rounded
        # below amax/448 and the block maximum saturated.
        mx.random.seed(0)
        group_size = 32
        n_blocks = 512

        # Sweep the block magnitude across one binade so both scale rounding
        # directions are covered.
        w = mx.random.normal(shape=(n_blocks, group_size))
        w = w * mx.exp(mx.arange(n_blocks) / n_blocks * math.log(2.0)).reshape(-1, 1)

        w_q, scales = mx.quantize(w, group_size=group_size, mode="mxfp8")
        w_hat = mx.dequantize(w_q, scales, group_size=group_size, mode="mxfp8")

        # Quantization is monotone in |w|, so a block's largest output is the
        # reconstruction of its largest input.
        amax = mx.max(mx.abs(w), axis=1)
        rel = mx.abs(amax - mx.max(mx.abs(w_hat), axis=1)) / amax
        self.assertLess(mx.max(rel).item(), 0.0626)

    def test_nvfp4_quantize_dequantize(self):
        lut = mx.array(
            [
                +0.0,
                +0.5,
                +1.0,
                +1.5,
                +2.0,
                +3.0,
                +4.0,
                +6.0,
                -0.0,
                -0.5,
                -1.0,
                -1.5,
                -2.0,
                -3.0,
                -4.0,
                -6.0,
            ]
        )
        w = lut[mx.random.randint(0, 16, shape=(128, 512))]
        w = w.reshape(-1, 16)
        w[:, 0] = 6
        w = (w + 3e-6).astype(mx.bfloat16)

        # Invalid bits / group size
        with self.assertRaises(ValueError):
            mx.quantize(w, bits=3, mode="nvfp4")

        with self.assertRaises(ValueError):
            mx.quantize(w, group_size=64, mode="nvfp4")

        w_q, scales = mx.quantize(w, mode="nvfp4")

        with self.assertRaises(ValueError):
            mx.dequantize(w_q, scales, bits=3, mode="nvfp4")

        with self.assertRaises(ValueError):
            mx.dequantize(w_q, scales, group_size=32, mode="nvfp4")

        w_hat = mx.dequantize(w_q, scales, mode="nvfp4")
        self.assertTrue(mx.allclose(w, w_hat, rtol=1e-5, atol=1e-5))

        # A scale shared across a 32-value SIMD group instead of computed
        # per 16-value group cannot represent the low-magnitude groups.
        alternating = mx.zeros((64, 16), dtype=mx.bfloat16)
        alternating[::2] = 6 * 2**-9
        alternating[1::2] = 6.0
        w_q, scales = mx.quantize(alternating, mode="nvfp4")
        w_hat = mx.dequantize(w_q, scales, mode="nvfp4", dtype=mx.bfloat16)
        self.assertTrue(mx.allclose(alternating, w_hat, rtol=1e-5, atol=1e-6))

        # test quantize/dequantize 0s
        a = mx.zeros((256, 512))
        w_q, scales = mx.quantize(a, mode="nvfp4")
        w_hat = mx.dequantize(w_q, scales, mode="nvfp4")
        self.assertTrue(mx.all(w_hat == 0))

        # Test nvfp4 quantize/dequantize with tensor-scale global_scale
        global_scale = w.abs().max().astype(mx.float32)

        w_q, scales = mx.quantize(w, mode="nvfp4", global_scale=global_scale)
        w_hat = mx.dequantize(
            w_q, scales, group_size=16, bits=4, mode="nvfp4", global_scale=global_scale
        )
        self.assertTrue(mx.allclose(w, w_hat, rtol=1e-5, atol=1e-5))

    @unittest.skipIf(mx.cuda.is_available(), "1-bit quantization NYI on CUDA")
    def test_1bit_quantize_dequantize(self):
        """Test 1-bit affine quantization."""

        # Symmetric binary weights {-0.5, +0.5} should round-trip perfectly
        # (affine formula gives scale=1.0, bias=-0.5)
        for gs in [32, 64, 128]:
            with self.subTest(gs=gs, case="pack_symmetric_weights"):
                signs = (mx.random.uniform(shape=(128, 512)) > 0.5).astype(mx.float32)
                w = signs * 1.0 - (1 - signs) * 1.0  # {-1.0, +1.0}
                w = w * 0.5  # {-0.5, +0.5}

                w_q, scales, biases = mx.quantize(w, group_size=gs, bits=1)
                w_hat = mx.dequantize(w_q, scales, biases, gs, 1)

                self.assertLess((w - w_hat).abs().max().item(), 1e-5)

        # Asymmetric binary weights {0.1, 0.9} should round-trip perfectly
        # (affine formula gives scale=0.8, bias=0.1)
        for gs in [32, 64, 128]:
            with self.subTest(gs=gs, case="pack_asymmetric_weights"):
                bits = (mx.random.uniform(shape=(128, 512)) > 0.5).astype(mx.float32)
                w = bits * 0.9 + (1 - bits) * 0.1  # {0.1, 0.9}

                w_q, scales, biases = mx.quantize(w, group_size=gs, bits=1)
                w_hat = mx.dequantize(w_q, scales, biases, gs, 1)

                self.assertLess((w - w_hat).abs().max().item(), 1e-5)

        # Verify dequantized values are exactly {bias, bias + scale}
        w = mx.random.normal(shape=(64, 256))
        for gs in [32, 64, 128]:
            with self.subTest(gs=gs, case="dequant_values"):
                w_q, scales, biases = mx.quantize(w, group_size=gs, bits=1)
                w_hat = mx.dequantize(w_q, scales, biases, gs, 1)

                for i in range(scales.shape[0]):
                    for j in range(scales.shape[1]):
                        s = scales[i, j].item()
                        b = biases[i, j].item()
                        row_start = j * gs
                        row_end = row_start + gs
                        vals = w_hat[i, row_start:row_end]
                        mx.eval(vals)
                        for v in vals.tolist():
                            self.assertTrue(
                                abs(v - b) < 1e-5 or abs(v - (b + s)) < 1e-5,
                                f"Value {v} not in {{bias={b}, bias+scale={b + s}}}",
                            )

        # 1-bit quantize/dequantize zeros — scale floors to eps, bias=0
        a = mx.zeros((256, 512))
        for gs in [32, 64, 128]:
            w_q, scales, biases = mx.quantize(a, gs, 1)
            a_hat = mx.dequantize(w_q, scales, biases, gs, 1)
            self.assertLess(a_hat.abs().max().item(), 1e-5)

        # Quantized matmul with symmetric binary weights
        key = mx.random.key(42)
        k1, k2 = mx.random.split(key)
        for gs in [32, 64, 128]:
            with self.subTest(gs=gs, case="quantized_matmul_symmetric"):
                x = mx.random.normal(shape=(4, 256), key=k1)
                signs = (mx.random.uniform(shape=(128, 256), key=k2) > 0.5).astype(
                    mx.float32
                )
                w = signs * 0.3 - (1 - signs) * 0.3  # {-0.3, +0.3}

                w_q, scales, biases = mx.quantize(w, gs, 1)
                w_hat = mx.dequantize(w_q, scales, biases, gs, 1)
                y_q = mx.quantized_matmul(x, w_q, scales, biases, True, gs, 1)
                y_hat = x @ w_hat.T
                self.assertEqual(y_q.shape, y_hat.shape)
                self.assertLess((y_q - y_hat).abs().max().item(), 1e-5)

        # Quantized matmul with asymmetric binary weights
        for gs in [32, 64, 128]:
            with self.subTest(gs=gs, case="quantized_matmul_asymmetric"):
                x = mx.random.normal(shape=(4, 256), key=k1)
                bits = (mx.random.uniform(shape=(128, 256), key=k2) > 0.5).astype(
                    mx.float32
                )
                w = bits * 0.7 + (1 - bits) * 0.1  # {0.1, 0.7}

                w_q, scales, biases = mx.quantize(w, gs, 1)
                w_hat = mx.dequantize(w_q, scales, biases, gs, 1)
                y_q = mx.quantized_matmul(x, w_q, scales, biases, True, gs, 1)
                y_hat = x @ w_hat.T
                self.assertEqual(y_q.shape, y_hat.shape)
                tol = 2e-5 if platform.system() == "Windows" else 1e-5
                self.assertLess((y_q - y_hat).abs().max().item(), tol)

    def test_qqmv(self):
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        tests = product(
            [256, 512, 67],  # M
            [64, 256, 512],  # N
            ["nvfp4", "mxfp8"],  # mode
        )
        for M, N, mode in tests:
            with self.subTest(shape=(M, N), mode=mode):
                x_shape = (1, N)
                w_shape = (M, N)
                has_global_scale = mode == "nvfp4"

                x = mx.random.normal(shape=x_shape, key=k1)
                global_scale_x = mx.max(mx.abs(x)) if has_global_scale else None
                x_hat = mx.dequantize(
                    *mx.quantize(x, mode=mode, global_scale=global_scale_x),
                    mode=mode,
                    dtype=mx.float32,
                    global_scale=global_scale_x,
                )

                w = mx.random.normal(shape=w_shape, key=k2)
                global_scale_w = mx.max(mx.abs(w)) if has_global_scale else None
                w_q, scales = mx.quantize(w, mode=mode, global_scale=global_scale_w)
                w_hat = mx.dequantize(
                    w_q,
                    scales,
                    mode=mode,
                    global_scale=global_scale_w,
                    dtype=mx.float32,
                )
                y_q = mx.qqmm(
                    x,
                    w_q,
                    scales,
                    mode_x=mode,
                    global_scale_x=global_scale_x,
                    global_scale_w=global_scale_w,
                )
                y_hat = x_hat @ mx.swapaxes(w_hat, -1, -2)
                self.assertEqual(y_q.shape, y_hat.shape)
                self.assertLess((y_q - y_hat).abs().max(), 1e-3)

    def test_qqmm(self):
        tol = 5e-2 if mx.cuda.is_available() else 1e-3
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        tests = product(
            [8, 32, 33, 64],  # M
            [128, 256],  # N
            [128, 256],  # K
            ["nvfp4", "mxfp8"],  # mode
        )
        for M, N, K, mode in tests:
            with self.subTest(shape=(M, N, K), mode=mode):
                x_shape = (M, K)
                w_shape = (N, K)

                x = mx.random.normal(shape=x_shape, key=k1)
                global_scale_x = mx.max(mx.abs(x)) if mode == "nvfp4" else None
                x_hat = mx.dequantize(
                    *mx.quantize(x, mode=mode, global_scale=global_scale_x),
                    mode=mode,
                    dtype=mx.float32,
                    global_scale=global_scale_x,
                )

                w = mx.random.normal(shape=w_shape, key=k2)
                global_scale_w = mx.max(mx.abs(w)) if mode == "nvfp4" else None
                w_q, scales = mx.quantize(w, mode=mode, global_scale=global_scale_w)
                w_hat = mx.dequantize(
                    w_q,
                    scales,
                    mode=mode,
                    global_scale=global_scale_w,
                    dtype=mx.float32,
                )
                y_q = mx.qqmm(
                    x,
                    w_q,
                    scales,
                    mode_x=mode,
                    global_scale_x=global_scale_x,
                    global_scale_w=global_scale_w,
                )
                y_hat = x_hat @ mx.swapaxes(w_hat, -1, -2)
                self.assertEqual(y_q.shape, y_hat.shape)
                self.assertLess((y_q - y_hat).abs().max(), tol)

    def test_qqmm_asymmetric(self):
        tol = 5e-2 if mx.cuda.is_available() else 1e-3
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        modes = ["nvfp4", "mxfp4", "mxfp8"]
        M, N, K = 32, 128, 128
        x = mx.random.normal((M, K), key=k1)
        w = mx.random.normal((N, K), key=k2)
        gs_x_val = mx.max(mx.abs(x)).astype(mx.float32)
        gs_w_val = mx.max(mx.abs(w)).astype(mx.float32)

        for mode_x, mode_w in product(modes, modes):
            gs_x_opts = [None, gs_x_val] if mode_x == "nvfp4" else [None]
            gs_w_opts = [None, gs_w_val] if mode_w == "nvfp4" else [None]
            for gs_x, gs_w in product(gs_x_opts, gs_w_opts):
                with self.subTest(
                    mode_x=mode_x,
                    mode_w=mode_w,
                    has_gs_x=gs_x is not None,
                    has_gs_w=gs_w is not None,
                ):
                    x_hat = mx.dequantize(
                        *mx.quantize(x, mode=mode_x, global_scale=gs_x),
                        mode=mode_x,
                        dtype=mx.float32,
                        global_scale=gs_x,
                    )
                    w_q, scales = mx.quantize(w, mode=mode_w, global_scale=gs_w)
                    w_hat = mx.dequantize(
                        w_q,
                        scales,
                        mode=mode_w,
                        dtype=mx.float32,
                        global_scale=gs_w,
                    )
                    y_hat = x_hat @ mx.swapaxes(w_hat, -1, -2)
                    y_q = mx.qqmm(
                        x,
                        w_q,
                        scales,
                        mode_x=mode_x,
                        mode_w=mode_w,
                        global_scale_x=gs_x,
                        global_scale_w=gs_w,
                    )
                    self.assertEqual(y_q.shape, y_hat.shape)
                    self.assertLess((y_q - y_hat).abs().max(), tol)

                    if mx.default_device() != mx.cpu:
                        y_unq = mx.qqmm(
                            x,
                            w,
                            mode_x=mode_x,
                            mode_w=mode_w,
                            global_scale_x=gs_x,
                            global_scale_w=gs_w,
                        )
                        self.assertTrue(mx.array_equal(y_q, y_unq))

        if mx.default_device() != mx.cpu:
            cotan = mx.random.normal((M, N), key=k1)
            cotan_amax = mx.max(mx.abs(cotan)).astype(mx.float32)
            vjp_cases = [
                ("mxfp8", "mxfp4", None, None),
                ("mxfp8", "nvfp4", None, gs_w_val),
                ("nvfp4", "mxfp8", gs_x_val, None),
                ("nvfp4", "nvfp4", gs_x_val, None),
                ("nvfp4", "nvfp4", None, gs_w_val),
            ]
            for mode_x, mode_w, gs_x, gs_w in vjp_cases:
                with self.subTest(
                    vjp=(mode_x, mode_w, gs_x is not None, gs_w is not None)
                ):

                    def fn(a, b):
                        return mx.qqmm(
                            a,
                            b,
                            mode_x=mode_x,
                            mode_w=mode_w,
                            global_scale_x=gs_x,
                            global_scale_w=gs_w,
                        )

                    _, vjps = mx.vjp(fn, [x, w], [cotan])
                    c_gs = cotan_amax if gs_x is not None else None
                    exp_dx = mx.qqmm(
                        cotan,
                        w.T,
                        mode_x=mode_x,
                        mode_w=mode_w,
                        global_scale_x=c_gs,
                        global_scale_w=gs_w,
                    )
                    exp_dw = mx.qqmm(
                        cotan.T,
                        x.T,
                        mode_x=mode_x,
                        mode_w=mode_x,
                        global_scale_x=c_gs,
                        global_scale_w=gs_x,
                    )
                    self.assertTrue(mx.array_equal(vjps[0], exp_dx))
                    self.assertTrue(mx.array_equal(vjps[1], exp_dw))

        # Validation errors
        with self.assertRaises(ValueError):
            mx.qqmm(x, w, mode_x="mxfp8", mode_w="nvfp4", global_scale_x=gs_x_val)
        with self.assertRaises(ValueError):
            mx.qqmm(x, w, mode_x="nvfp4", mode_w="mxfp8", global_scale_w=gs_w_val)
        x_48 = mx.zeros((8, 48))
        w_48, s_48 = mx.quantize(mx.zeros((16, 48)), mode="nvfp4")
        with self.assertRaises(ValueError):
            mx.qqmm(x_48, w_48, s_48, mode_x="mxfp8", mode_w="nvfp4")

    def test_qqmm_unquantized_w(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("Not implemented for CPU")

        key = mx.random.key(0)
        k1, k2, k3 = mx.random.split(key, 3)
        x = mx.random.normal((33, 512), key=k1)
        ws = [
            ("contiguous", mx.random.normal((256, 512), key=k2)),
            ("transposed", mx.random.normal((512, 256), key=k3).T),
        ]
        for mode in ["mxfp8", "nvfp4"]:
            for layout, w in ws:
                with self.subTest(mode=mode, layout=layout):
                    gx = mx.max(mx.abs(x)) if mode == "nvfp4" else None
                    gw = mx.max(mx.abs(w)) if mode == "nvfp4" else None
                    y = mx.qqmm(x, w, mode_x=mode, global_scale_x=gx, global_scale_w=gw)
                    w_q, scales = mx.quantize(w, mode=mode, global_scale=gw)
                    y_q = mx.qqmm(
                        x,
                        w_q,
                        scales,
                        mode_x=mode,
                        global_scale_x=gx,
                        global_scale_w=gw,
                    )
                    self.assertTrue(mx.array_equal(y, y_q))

    def test_qqmm_global_scale_matrix_kernels(self):
        mx.random.seed(0)
        dtype = mx.bfloat16
        for M, N, K in product(
            [32, 64],
            [128, 130],
            [96, 128],
        ):
            with self.subTest(shape=(M, N, K)):
                x = mx.random.normal((M, K)).astype(dtype)
                w = mx.random.normal((N, K)).astype(dtype)
                global_scale_x = mx.max(mx.abs(x)).astype(mx.float32)
                global_scale_w = mx.max(mx.abs(w)).astype(mx.float32)
                x_hat = mx.dequantize(
                    *mx.quantize(x, mode="nvfp4", global_scale=global_scale_x),
                    mode="nvfp4",
                    dtype=dtype,
                    global_scale=global_scale_x,
                )
                w_q, scales = mx.quantize(w, mode="nvfp4", global_scale=global_scale_w)
                w_hat = mx.dequantize(
                    w_q,
                    scales,
                    mode="nvfp4",
                    dtype=dtype,
                    global_scale=global_scale_w,
                )

                expected = x_hat @ mx.swapaxes(w_hat, -1, -2)
                actual = mx.qqmm(
                    x,
                    w_q,
                    scales,
                    mode_x="nvfp4",
                    global_scale_x=global_scale_x,
                    global_scale_w=global_scale_w,
                )
                delta = mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))
                relative_error = delta.max() / mx.maximum(
                    mx.abs(expected.astype(mx.float32)).max(), 1e-20
                )
                tol = 3e-2 if mx.default_device() != mx.cpu else 1e-1
                self.assertLess(relative_error, tol)

    def test_qqmm_matrix_kernels(self):
        mx.random.seed(0)
        dtype = mx.bfloat16
        for M, N, K, mode in product(
            [12, 32, 256],
            [1024],
            [1024],
            ["nvfp4", "mxfp4", "mxfp8"],
        ):
            with self.subTest(shape=(M, N, K), mode=mode):
                x = mx.random.normal((M, K)).astype(dtype)
                w = mx.random.normal((N, K)).astype(dtype)
                x_hat = mx.dequantize(
                    *mx.quantize(x, mode=mode), mode=mode, dtype=mx.float32
                )
                w_q, scales = mx.quantize(w, mode=mode)
                w_hat = mx.dequantize(w_q, scales, mode=mode, dtype=mx.float32)

                expected = x_hat @ mx.swapaxes(w_hat, -1, -2)
                actual = mx.qqmm(x, w_q, scales, mode_x=mode)
                delta = mx.abs(actual.astype(mx.float32) - expected)
                relative_error = delta.max() / mx.abs(expected).max()
                tol = 3e-2 if mx.default_device() == mx.gpu else 4e-2
                self.assertLess(relative_error, tol)

    def test_qqmm_unsupported_mode(self):
        x = mx.zeros((32, 128))
        w = mx.zeros((64, 128))
        with self.assertRaises(ValueError):
            mx.qqmm(x, w, mode_x="affine")
        with self.assertRaises(ValueError):
            mx.qqmm(x, w, mode_x="nvfp4", mode_w="affine")
        with self.assertRaises(ValueError):
            mx.gather_qqmm(x, w, mode_x="affine")
        with self.assertRaises(ValueError):
            mx.gather_qqmm(x, w, mode_x="nvfp4", mode_w="affine")

    def test_qmm(self):
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        dtype = mx.float16 if (mx.default_device() == mx.gpu) else mx.float32
        tests = product(
            [128, 64, 32],  # group_size
            [1, 2, 4, 8],  # bits
            [8, 32, 33, 64],  # M
            [128, 256],  # N
            [128, 256],  # K
            [True, False],  # transposed
        )
        for group_size, bits, M, N, K, transposed in tests:
            if bits == 1 and mx.cuda.is_available():
                continue
            with self.subTest(
                shape=(M, N, K),
                group_size=group_size,
                bits=bits,
                transposed=transposed,
            ):
                x = mx.random.normal(shape=(M, K), key=k1) / K**0.5
                w = (
                    mx.random.normal(shape=(N, K) if transposed else (K, N), key=k2)
                    / K**0.5
                )
                x = x.astype(dtype)
                w = w.astype(dtype)
                w_q, scales, biases = mx.quantize(w, group_size, bits)
                w_hat = mx.dequantize(w_q, scales, biases, group_size, bits)
                y_q = mx.quantized_matmul(
                    x, w_q, scales, biases, transposed, group_size, bits
                )
                y_hat = (x @ w_hat.T) if transposed else (x @ w_hat)
                self.assertEqual(y_q.shape, y_hat.shape)

                tol = 1e-3 if dtype == mx.float32 else 1.5e-3
                self.assertLess((y_q - y_hat).abs().max(), tol)

    def test_qmm_nvfp4_global_scale(self):
        mx.random.seed(0)

        def rel_err(got, expected):
            d = got.astype(mx.float32) - expected.astype(mx.float32)
            num = mx.sqrt(mx.sum(d * d)).item()
            den = max(mx.sqrt(mx.sum(expected.astype(mx.float32) ** 2)).item(), 1e-12)
            return num / den

        # Sweep M values and shapes hitting qmv, qmv_fast (aligned/unaligned/narrow),
        # qmv_wide, qmv_nax/qmv_mma, qmm_splitk_nax, qmm_t_nax (staged/unstaged),
        # qmm_t/qmm_t_splitk (non-NAX), qvm, qvm_splitk, qmm_n, and batched paths.
        gpu_shapes = [
            # (M, N, K, transpose, bx, bw)
            (1, 512, 512, True, (), ()),
            (64, 512, 512, True, (), ()),
            (1024, 512, 512, True, (), ()),
            (1, 515, 512, True, (), ()),  # partial_rows qmv_fast
            (1, 35, 192, True, (), ()),  # generic qmv
            (1, 4096, 1024, True, (), ()),  # narrow qmv_fast
            (8, 2048, 2048, True, (), ()),  # qmv_nax / qmv_mma
            (32, 1024, 2048, True, (), ()),  # qmm_splitk_nax
            (64, 500, 512, True, (), ()),  # unaligned N NAX
            (64, 512, 160, True, (), ()),  # non-NAX K % 64 != 0
            (2, 512, 512, False, (), ()),  # qvm
            (1, 512, 1024, False, (), ()),  # qvm_splitk
            (4, 512, 512, False, (), ()),  # qmm_n
            (64, 512, 512, False, (), ()),
            (1024, 512, 512, False, (), ()),
            (1, 256, 512, True, (2, 3), ()),  # batched x, 2D w
            (64, 256, 512, True, (2, 3), ()),
            (1, 256, 512, True, (2, 3), (2, 3)),  # batched x and w
            (64, 256, 512, True, (2, 3), (2, 3)),
            (1, 256, 512, False, (2, 3), (2, 3)),
            (1, 256, 1024, False, (2, 3), (2, 3)),
            (16, 256, 512, False, (2, 3), (2, 3)),
        ]
        cpu_shapes = [
            (1, 64, 64, True, (), ()),
            (1, 64, 64, False, (), ()),
            (8, 128, 128, True, (), ()),
            (8, 128, 128, False, (), ()),
            (4, 64, 64, True, (2, 3), ()),
            (4, 64, 64, False, (2, 3), (2, 3)),
        ]

        shapes = gpu_shapes if mx.default_device() == mx.gpu else cpu_shapes
        for M, N, K, transpose, bx, bw in shapes:
            for dtype in [mx.float32, mx.float16, mx.bfloat16]:
                with self.subTest(
                    M=M,
                    N=N,
                    K=K,
                    transpose=transpose,
                    bx=bx,
                    bw=bw,
                    dtype=dtype,
                ):
                    wshape = (*bw, N, K) if transpose else (*bw, K, N)
                    w = (mx.random.normal(wshape) * 0.05).astype(dtype)
                    gs = mx.max(mx.abs(w)).astype(mx.float32)
                    w_q, scales = mx.quantize(w, mode="nvfp4", global_scale=gs)
                    w_hat = mx.dequantize(
                        w_q,
                        scales,
                        mode="nvfp4",
                        global_scale=gs,
                        dtype=mx.float32,
                    ).astype(dtype)
                    x = (mx.random.normal((*bx, M, K)) / (K**0.5)).astype(dtype)
                    w_ref = w_hat.swapaxes(-1, -2) if transpose else w_hat
                    expected = mx.matmul(
                        x,
                        w_ref,
                    )

                    out = mx.quantized_matmul(
                        x,
                        w_q,
                        scales,
                        transpose=transpose,
                        mode="nvfp4",
                        global_scale=gs,
                    )
                    self.assertEqual(out.dtype, dtype)
                    self.assertEqual(out.shape, expected.shape)
                    self.assertFalse(mx.any(mx.isnan(out)).item())
                    self.assertFalse(mx.any(mx.isinf(out)).item())

                    if mx.default_device() == mx.cpu and dtype == mx.float32:
                        tol = 1e-5
                    elif mx.cuda.is_available():
                        tol = 3e-2
                    elif dtype == mx.float32:
                        tol = 2e-3
                    elif dtype == mx.float16:
                        tol = 5e-3
                    else:
                        tol = 2e-2
                    self.assertLess(rel_err(out, expected), tol)

        # Verify global_scale actually scales the output (wrong scale fails)
        w = (mx.random.normal((64, 128)) * 0.05).astype(mx.bfloat16)
        gs = mx.max(mx.abs(w)).astype(mx.float32)
        w_q, scales = mx.quantize(w, mode="nvfp4", global_scale=gs)
        x = mx.random.normal((4, 128)).astype(mx.bfloat16)
        out = mx.quantized_matmul(x, w_q, scales, mode="nvfp4", global_scale=gs)
        out_2x = mx.quantized_matmul(
            x, w_q, scales, mode="nvfp4", global_scale=gs * 2.0
        )
        self.assertLess(rel_err(out_2x, out * 2.0), 2e-2)

    @unittest.skipIf(mx.cuda.is_available(), "fp8 block quantization NYI on CUDA")
    def test_qmm_fp8(self):
        mx.random.seed(0)
        # (rows, cols) of w, including partial tiles in both directions.
        shapes = [
            (128, 128),
            (256, 512),
            (384, 1024),
            (1024, 2048),
        ]
        if mx.default_device() == mx.cpu:
            shapes += [
                (200, 256),
                (130, 384),
                (200, 300),
                (130, 132),
            ]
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
                w_q, scales, w_hat = fp8_block_quantize(w, scale_dtype)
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

    def test_qmm_large_dims(self):
        # Regression test for an int16 overflow in the NAX qmm kernels:
        # the per-simdgroup edge sizes were computed as
        # min(SN, short(N - (y_col + tn))), which wraps for distances
        # over 32767 and made store_safe skip a contiguous band of output
        # columns [N - 65536, N - 32768) whenever the M-tile was partial.
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        dtype = mx.float16 if (mx.default_device() == mx.gpu) else mx.float32
        group_size, bits = 64, 4
        K = 128
        tests = [
            (16, 32840),  # unaligned N > 2**15, M < 32: partial M-tile
            (32, 32840),  # M at the small-block dispatch boundary
            (33, 32840),  # unaligned N > 2**15, M % 32 != 0
            (33000, 64),  # M > 2**15: row distance overflows (aligned N)
        ]
        for M, N in tests:
            with self.subTest(shape=(M, N, K)):
                x = mx.random.normal(shape=(M, K), key=k1) / K**0.5
                w = mx.random.normal(shape=(N, K), key=k2) / K**0.5
                x = x.astype(dtype)
                w = w.astype(dtype)
                w_q, scales, biases = mx.quantize(w, group_size, bits)
                w_hat = mx.dequantize(w_q, scales, biases, group_size, bits)
                y_q = mx.quantized_matmul(
                    x, w_q, scales, biases, True, group_size, bits
                )
                y_hat = x @ w_hat.T
                self.assertEqual(y_q.shape, y_hat.shape)
                tol = 1e-3 if dtype == mx.float32 else 1.5e-3
                self.assertLess((y_q - y_hat).abs().max(), tol)

    @unittest.skipIf("CI" in os.environ, "too slow in CI")
    def test_qmm_non_transposed(self):
        # The non-transposed matmul (w is [K, N]) is reachable mainly from the
        # vjp of a quantized linear layer, so it gets much less coverage than
        # the transposed one. Sweep it over transformer-sized K/N and over M
        # values that leave a partial M-tile.
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)

        modes = ["mxfp4", "nvfp4", "mxfp8"]
        if mx.default_device() == mx.gpu:
            dtypes = [mx.float16, mx.bfloat16]
        else:
            dtypes = [mx.float32]

        def check_affine(M, K, N, group_size, bits, dtype, batch=()):
            x = mx.random.normal(shape=(*batch, M, K), key=k1, dtype=dtype) / K**0.5
            w = mx.random.normal(shape=(K, N), key=k2, dtype=dtype) / K**0.5
            w_q, scales, biases = mx.quantize(w, group_size, bits)
            w_hat = mx.dequantize(w_q, scales, biases, group_size, bits)
            y_q = mx.quantized_matmul(x, w_q, scales, biases, False, group_size, bits)
            y_hat = x @ w_hat
            self.assertEqual(y_q.shape, y_hat.shape)
            tol = 1e-3 if dtype == mx.float32 else 1.5e-3
            self.assertLess((y_q - y_hat).abs().max(), tol)

        def check_fp(M, K, N, mode, dtype, batch=()):
            x = mx.random.normal(shape=(*batch, M, K), key=k1, dtype=dtype) / K**0.5
            w = mx.random.normal(shape=(K, N), key=k2, dtype=dtype) / K**0.5
            w_q, scales = mx.quantize(w, mode=mode)
            w_hat = mx.dequantize(w_q, scales, mode=mode)
            y_q = mx.quantized_matmul(x, w_q, scales, None, False, mode=mode)
            y_hat = x @ w_hat
            self.assertEqual(y_q.shape, y_hat.shape)
            tol = 1e-3 if dtype == mx.float32 else 1.5e-3
            self.assertLess((y_q - y_hat).abs().max(), tol)

        for dtype in dtypes:
            # M sweep. 33..63 is the interesting range: a whole simdgroup of the
            # threadgroup's M-tile falls past the end of the matrix.
            for M in [1, 2, 31, 32, 33, 63, 64, 65, 96, 97, 100, 127, 128, 129]:
                for group_size, bits in [(64, 4), (128, 4), (64, 8)]:
                    with self.subTest(
                        M=M, group_size=group_size, bits=bits, dtype=dtype
                    ):
                        check_affine(M, 512, 1024, group_size, bits, dtype)
                for mode in modes:
                    with self.subTest(M=M, mode=mode, dtype=dtype):
                        check_fp(M, 512, 1024, mode, dtype)

            # Transformer-sized K/N, aligned and unaligned M.
            for K, N in [(2048, 2048), (512, 2048), (2048, 512), (11008, 2048)]:
                for M in [100, 256]:
                    with self.subTest(shape=(M, K, N), dtype=dtype):
                        check_affine(M, K, N, 64, 4, dtype)
                for mode in modes:
                    with self.subTest(shape=(M, K, N), mode=mode, dtype=dtype):
                        check_fp(M, 512, 1024, mode, dtype)

            # Batched x, unaligned M.
            for batch in [(2,), (2, 3)]:
                for M in [33, 250]:
                    with self.subTest(batch=batch, M=M, dtype=dtype):
                        check_affine(M, 512, 1024, 64, 4, dtype, batch=batch)
                for mode in modes:
                    with self.subTest(batch=batch, mode=mode, dtype=dtype):
                        check_fp(M, 512, 1024, mode, dtype, batch=batch)

            # M > 2**15 with a partial M-tile, so the per-simdgroup row count is a
            # distance that does not fit in an int16. Same failure mode as the one
            # test_qmm_large_dims covers for the transposed kernel.
            with self.subTest(shape=(33000, 128, 64), dtype=dtype):
                check_affine(33000, 128, 64, 64, 4, dtype)
                check_fp(33000, 128, 64, mode, dtype)

            # K=64 is the single reduction-tile control; K > 64 spans two or more
            # tiles, which exposed the over-advanced scale pointer.
            for M in [8, 33, 65]:
                for K in [64, 128, 256]:
                    for bits in [2, 4, 8]:
                        with self.subTest(M=M, K=K, bits=bits, dtype=dtype):
                            check_affine(M, K, 128, 32, bits, dtype)
                    for mode in modes:
                        with self.subTest(M=M, K=K, mode=mode, dtype=dtype):
                            check_fp(M, K, 128, mode, dtype)

    def test_qmm_small_m_block(self):
        # The batched and fp-mode variants of the small-M block, which the
        # test_qmm_large_dims shapes cannot reach.
        if mx.default_device() == mx.cpu:
            self.skipTest("Covers GPU kernels only")
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        K = 1024
        tests = [
            # mode, group_size, bits, M, N, batch
            ("affine", 64, 4, 14, 8256, (2,)),  # batched w
            ("mxfp4", None, None, 14, 8256, ()),
        ]
        for mode, group_size, bits, M, N, batch in tests:
            dtype = mx.float16 if mode == "affine" else mx.bfloat16
            with self.subTest(
                mode=mode, group_size=group_size, bits=bits, M=M, N=N, batch=batch
            ):
                x = (mx.random.normal(batch + (M, K), key=k1) / K**0.5).astype(dtype)
                w = (mx.random.normal(batch + (N, K), key=k2) / K**0.5).astype(dtype)
                if mode == "affine":
                    wq = mx.quantize(w, group_size=group_size, bits=bits)
                else:
                    wq = mx.quantize(w, mode=mode)
                w_hat = mx.dequantize(*wq, group_size=group_size, bits=bits, mode=mode)
                y_ref = x @ w_hat.swapaxes(-1, -2)
                y = mx.quantized_matmul(
                    x,
                    *wq,
                    transpose=True,
                    group_size=group_size,
                    bits=bits,
                    mode=mode,
                )
                self.assertLess((y_ref - y).abs().max(), 1e-3)

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_qmm_splitk_precision(self):
        # Split-K sums the partitions in float32 and rounds the result to the
        # input type once. Rounding each partition first gives two to three
        # times the error of a single rounding at these shapes.
        if mx.default_device() == mx.cpu:
            self.skipTest("Covers GPU kernels only")
        K, N = 2560, 1024
        # Keep M at or above get_qmv_batch_limit on all devices. Below it the
        # qmv kernel runs, which dequantizes in float32 and not in the input type.
        for mode, dtype, M in product(
            ["affine", "mxfp4"], [mx.bfloat16, mx.float16], [25, 33, 65]
        ):
            with self.subTest(mode=mode, dtype=dtype, M=M):
                k1, k2 = mx.random.split(mx.random.key(0))
                x = mx.random.normal((M, K), key=k1).astype(dtype)
                w = (0.02 * mx.random.normal((N, K), key=k2)).astype(dtype)
                group_size, bits = (64, 4) if mode == "affine" else (None, None)
                wq = mx.quantize(w, group_size=group_size, bits=bits, mode=mode)
                w_hat = mx.dequantize(*wq, group_size=group_size, bits=bits, mode=mode)
                y_ref = x.astype(mx.float32) @ w_hat.astype(mx.float32).T
                y = mx.quantized_matmul(
                    x, *wq, transpose=True, group_size=group_size, bits=bits, mode=mode
                )
                error = (y.astype(mx.float32) - y_ref).abs().mean()
                rounding = (y_ref.astype(dtype).astype(mx.float32) - y_ref).abs().mean()
                self.assertLess(error.item(), 1.1 * rounding.item())

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_qmm_mid_m(self):
        # Mid-size M with narrow outputs, where a single batch routes to the
        # split-K and vector kernels: every split count, both row tilings and
        # the boundaries between the routes.
        if mx.default_device() == mx.cpu:
            self.skipTest("Covers GPU kernels only")
        shapes = [
            (256, 4096),
            (1024, 6144),
            (2560, 1024),
            (4096, 2048),
        ]
        for (K, N), M, bits, group_size, dtype in product(
            shapes,
            [8, 12, 31, 33, 130],
            [2, 3, 4, 5, 6, 8],
            [32, 64, 128],
            [mx.bfloat16, mx.float16, mx.float32],
        ):
            if K % group_size != 0:
                continue
            with self.subTest(
                K=K, N=N, M=M, bits=bits, group_size=group_size, dtype=dtype
            ):
                k1, k2 = mx.random.split(mx.random.key(M * K + N))
                x = mx.random.normal((M, K), key=k1).astype(dtype)
                w = (0.02 * mx.random.normal((N, K), key=k2)).astype(dtype)
                wq = mx.quantize(w, group_size=group_size, bits=bits)
                w_hat = mx.dequantize(*wq, group_size=group_size, bits=bits)
                y_ref = x.astype(mx.float32) @ w_hat.astype(mx.float32).T
                y = mx.quantized_matmul(
                    x, *wq, transpose=True, group_size=group_size, bits=bits
                )
                self.assertEqual(y.shape, (M, N))
                error = (y.astype(mx.float32) - y_ref).abs().mean()
                if dtype == mx.float32:
                    rounding = mx.array(1)
                else:
                    rounding = (
                        (y_ref.astype(dtype).astype(mx.float32) - y_ref).abs().mean()
                    )
                # The split-K and NAX routes round once. The vector kernels
                # (below 16384 outputs, or when K does not split in two) reach
                # ~1.6x the output rounding.
                splits = K % (2 * max(64, group_size)) == 0
                tol = 1.1 if M * N >= 16384 and splits else 2.0
                if error.item() >= tol * rounding.item():
                    # Vector kernels can dequantize weights in float32.
                    qw, scales, biases = wq
                    w_hat = mx.dequantize(
                        qw,
                        scales.astype(mx.float32),
                        biases.astype(mx.float32),
                        group_size=group_size,
                        bits=bits,
                    )
                    y_ref = mx.matmul(x.astype(mx.float32), w_hat.T, stream=mx.cpu)
                    error = (y.astype(mx.float32) - y_ref).abs().mean()
                    rounding = (
                        (y_ref.astype(dtype).astype(mx.float32) - y_ref).abs().mean()
                    )
                    tol = 1.1
                self.assertLess(error.item(), tol * rounding.item())

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_qmm_mid_m_fp(self):
        # Mid-size M for the fp modes: every split count, both row tilings and
        # the boundaries between the vector and split-K routes.
        if mx.default_device() == mx.cpu:
            self.skipTest("Covers GPU kernels only")
        shapes = [
            (256, 4096),
            (1024, 6144),
            (2560, 1024),
            (4096, 2048),
        ]
        for (K, N), M, mode, dtype in product(
            shapes,
            [8, 16, 17, 33, 130],
            ["mxfp4", "mxfp8", "nvfp4"],
            [mx.bfloat16, mx.float16, mx.float32],
        ):
            with self.subTest(K=K, N=N, M=M, mode=mode, dtype=dtype):
                k1, k2 = mx.random.split(mx.random.key(M * K + N))
                x = mx.random.normal((M, K), key=k1).astype(dtype)
                w = (0.02 * mx.random.normal((N, K), key=k2)).astype(dtype)
                wq = mx.quantize(w, mode=mode)
                w_hat = mx.dequantize(*wq, mode=mode)
                y_ref = mx.matmul(
                    x.astype(mx.float32),
                    w_hat.astype(mx.float32).T,
                    stream=mx.cpu,
                )
                y = mx.quantized_matmul(x, *wq, transpose=True, mode=mode)
                self.assertEqual(y.shape, (M, N))
                error = (y.astype(mx.float32) - y_ref).abs().mean()
                if dtype == mx.float32:
                    rounding = mx.array(1)
                else:
                    rounding = (
                        (y_ref.astype(dtype).astype(mx.float32) - y_ref).abs().mean()
                    )
                self.assertLess(error.item(), 1.1 * rounding.item())

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_qmm_fp4_half_loader(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("Covers GPU kernels only")
        mx.random.seed(0)

        def rel_err(got, expected):
            d = mx.abs(got.astype(mx.float32) - expected.astype(mx.float32))
            return d.max() / mx.abs(expected.astype(mx.float32)).max()

        tests = [
            (512, 8192, 1040, ()),  # 64 x 64
            (552, 8224, 1040, ()),  # 64 x 64, M % 64 == 40, N % 64 == 32
            (300, 8192, 1040, (2,)),  # 64 x 64, batched w
            (40, 1040, 1200, ()),  # 32 x 32, N % 32 == 16
            (40, 512, 1024, ()),  # split K
            (40, 528, 1024, ()),  # split K, N % 32 == 16
        ]
        modes = [("nvfp4", 16), ("mxfp4", 32)]
        dtypes = [mx.bfloat16, mx.float16]
        for (M, N, K, batch), (mode, group_size), dtype in product(
            tests, modes, dtypes
        ):
            K -= K % group_size
            with self.subTest(M=M, N=N, K=K, batch=batch, mode=mode, dtype=dtype):
                w = mx.random.normal(batch + (N, K)).astype(dtype)
                w_q, scales = mx.quantize(w, mode=mode)
                w_hat = mx.dequantize(w_q, scales, mode=mode, dtype=dtype)
                x = (mx.random.normal(batch + (M, K)) / K**0.5).astype(dtype)
                out = mx.quantized_matmul(x, w_q, scales, mode=mode)
                self.assertLess(rel_err(out, x @ w_hat.swapaxes(-1, -2)), 3e-2)

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_fp_qmm_few_rows(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("Covers GPU kernels only")
        mx.random.seed(0)
        K = 4224

        def rel_err(got, expected):
            d = mx.abs(got.astype(mx.float32) - expected.astype(mx.float32))
            return d.max() / mx.abs(expected.astype(mx.float32)).max()

        modes = ["nvfp4", "mxfp4", "mxfp8"]
        dtypes = [mx.bfloat16, mx.float16, mx.float32]
        for N, mode, dtype in product([4128, 4112], modes, dtypes):
            tol = 1e-5 if dtype == mx.float32 else 3e-2
            w = mx.random.normal((N, K)).astype(dtype)
            w_q, scales = mx.quantize(w, mode=mode)
            w_hat = mx.dequantize(w_q, scales, mode=mode, dtype=dtype)
            for M in [5, 6, 8, 13, 16, 17]:
                with self.subTest(N=N, mode=mode, dtype=dtype, M=M):
                    x = (mx.random.normal((M, K)) / K**0.5).astype(dtype)
                    out = mx.quantized_matmul(x, w_q, scales, mode=mode)
                    self.assertLess(rel_err(out, x @ w_hat.T), tol)

            # Views at odd offsets must not reach the Metal vector loads
            x = (mx.random.normal((16 * K + 1,)) / K**0.5).astype(dtype)
            s = mx.concatenate([mx.zeros((1,), mx.uint8), scales.reshape(-1)])
            views = {
                "x": (x[1:].reshape(16, K), scales),
                "scales": (x[:-1].reshape(16, K), s[1:].reshape(scales.shape)),
            }
            for name, (xv, sv) in views.items():
                with self.subTest(N=N, mode=mode, dtype=dtype, offset=name):
                    out = mx.quantized_matmul(xv, w_q, sv, mode=mode)
                    self.assertLess(rel_err(out, xv @ w_hat.T), tol)

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_affine_qmm_few_rows(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("Covers GPU kernels only")
        mx.random.seed(0)

        def rel_err(got, expected):
            d = mx.abs(got.astype(mx.float32) - expected.astype(mx.float32))
            return d.max() / mx.abs(expected.astype(mx.float32)).max()

        for (K, N), M, bits, gs, dtype in product(
            [
                (4224, 4128),
                (512, 4096),  # smallest K: one K step per simdgroup
                (1024, 1024),  # smallest N * K on gen 15+
            ],
            [3, 8, 9],
            [2, 3, 4, 5, 6, 8],
            [32, 64, 128],
            [mx.bfloat16, mx.float16, mx.float32],
        ):
            with self.subTest(M=M, N=N, K=K, bits=bits, gs=gs, dtype=dtype):
                tol = 1e-5 if dtype == mx.float32 else 3e-2
                x = (mx.random.normal((M, K)) / K**0.5).astype(dtype)
                w = mx.random.normal((N, K), dtype=dtype)
                w_q, scales, biases = mx.quantize(w, group_size=gs, bits=bits)
                w_hat = mx.dequantize(w_q, scales, biases, group_size=gs, bits=bits)
                y_ref = x @ w_hat.T
                out = mx.quantized_matmul(
                    x,
                    w_q,
                    scales,
                    biases,
                    group_size=gs,
                    bits=bits,
                )
                self.assertLess(rel_err(out, y_ref), tol)

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_qmm_int8(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("Covers GPU kernels only")
        mx.random.seed(0)

        # The int8 route quantizes x to signed 8 bits with one scale per group
        def int8_dequantized(x, group_size):
            xg = x.astype(mx.float32).reshape(*x.shape[:-1], -1, group_size)
            amax = mx.abs(xg).max(axis=-1, keepdims=True)
            inv = mx.where(amax > 0, 127 / amax, 0)
            return (mx.round(xg * inv) * (amax / 127)).reshape(x.shape)

        for B, M, N, bits, group_size, dtype, transpose in product(
            [(), (2,)],
            [8, 64, 256],
            [128, 4096],
            [4, 6, 8],
            [32, 64, 128],
            [mx.float16, mx.bfloat16],
            [True, False],
        ):
            K = 512
            with self.subTest(
                shape=(*B, M, N, K),
                bits=bits,
                group_size=group_size,
                dtype=dtype,
                transpose=transpose,
            ):
                x = mx.random.normal((*B, M, K)).astype(dtype)
                w = mx.random.normal((N, K) if transpose else (K, N)).astype(dtype)
                w_q, scales, biases = mx.quantize(w, group_size=group_size, bits=bits)
                w_hat = mx.dequantize(
                    w_q,
                    scales,
                    biases,
                    group_size=group_size,
                    bits=bits,
                    dtype=mx.float32,
                )
                w_hat = w_hat.T if transpose else w_hat
                # The fp route (no NAX or a small shape) is also in this tolerance
                if transpose and group_size >= 64:
                    expected = int8_dequantized(x, group_size) @ w_hat
                else:
                    expected = x.astype(mx.float32) @ w_hat
                with mx.config.scoped_update(MLX_ENABLE_INT8_QMM=1):
                    actual = mx.quantized_matmul(
                        x,
                        w_q,
                        scales,
                        biases,
                        transpose=transpose,
                        group_size=group_size,
                        bits=bits,
                    )
                    mx.eval(actual)
                delta = mx.abs(actual.astype(mx.float32) - expected)
                relative_error = delta.max() / mx.abs(expected).max()
                self.assertLess(relative_error, 1e-2)

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_qmm_select_kernel(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("Covers GPU kernels only")
        mx.random.seed(0)
        N, K = 576, 640  # aligned for the NAX kernels
        for (mode, bits, gs), dtype, kernel in product(
            [("affine", 4, 64), ("affine", 6, 32), ("mxfp8", 8, 32), ("nvfp4", 4, 16)],
            [mx.bfloat16, mx.float32],
            ["qmv", "qmv_wide", "qmv_mma", "qmm", "qmm_splitk"],
        ):
            if kernel == "qmv_mma" and dtype == mx.float32:
                continue  # not supported with NAX
            quant = dict(group_size=gs, bits=bits, mode=mode)
            x = (mx.random.normal((40, K)) / K**0.5).astype(dtype)
            w_q = mx.quantize(mx.random.normal((N, K), dtype=dtype), **quant)
            y_ref = x @ mx.dequantize(*w_q, **quant).T
            y_max = mx.abs(y_ref).max()

            def qmm(x):
                return mx.quantized_matmul(x, *w_q, **quant, kernel=kernel)

            rows = mx.concatenate([qmm(x[i : i + 1]) for i in range(40)])
            for M in [1, 2, 9, 16, 40]:
                if kernel == "qmv_mma" and M > 16:
                    continue
                with self.subTest(kernel=kernel, M=M, dtype=dtype, **quant):
                    out = qmm(x[:M])
                    tol = 1e-5 if dtype == mx.float32 else 3e-2
                    self.assertLess(mx.abs(out - y_ref[:M]).max() / y_max, tol)
                    # These kernels compute a row in the same way for all M.
                    if kernel in ("qmv", "qmv_wide"):
                        self.assertTrue(mx.array_equal(out, rows[:M]))

            # Slices of a batch give the same rows as a contiguous batch.
            x = x[:32].reshape(8, 4, K)[::2]
            self.assertTrue(mx.array_equal(qmm(x), qmm(mx.contiguous(x))))

        # qmm_splitk splits K for all M, here in 3 parts.
        x = mx.random.normal((128, 576))
        w_q = mx.quantize(mx.random.normal((4096, 576)))
        y_ref = x @ mx.dequantize(*w_q).T
        out = mx.quantized_matmul(x, *w_q, kernel="qmm_splitk")
        self.assertLess(mx.abs(out - y_ref).max() / mx.abs(y_ref).max(), 1e-5)
        y_qmm = mx.quantized_matmul(x, *w_q, kernel="qmm")
        self.assertFalse(mx.array_equal(out, y_qmm))

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_qmm_select_kernel_unsupported_shape(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("Covers GPU kernels only")
        for kernel, x_shape, w_shape, bits in [
            ("qmv_mma", (17, 128), (128, 128), 4),
            ("qmv_mma", (1, 128), (100, 128), 4),
            ("qmv_mma", (1, 192), (128, 192), 4),
            ("qmv_mma", (1, 128), (128, 128), 1),
            ("qmv_mma", (2, 1, 128), (2, 128, 128), 4),
            ("qmm_splitk", (1, 64), (128, 64), 4),
            ("qmm_splitk", (2, 1, 128), (2, 128, 128), 4),
        ]:
            with self.subTest(kernel=kernel, x=x_shape, w=w_shape, bits=bits):
                w_q = mx.quantize(mx.zeros(w_shape), bits=bits)
                out = mx.quantized_matmul(
                    mx.zeros(x_shape), *w_q, bits=bits, kernel=kernel
                )
                with self.assertRaises(RuntimeError):
                    mx.eval(out)

    def test_qmm_select_kernel_invalid(self):
        x = mx.zeros((1, 128))
        w_q = mx.quantize(mx.zeros((128, 128)))
        cases = [
            {"kernel": "gemm"},
            {"kernel": "qmv", "transpose": False},
            {"kernel": "qmv", "stream": mx.cpu},
        ]
        if not mx.metal.is_available():
            cases.append({"kernel": "qmv"})
        for kwargs in cases:
            with self.assertRaises(ValueError):
                mx.quantized_matmul(x, *w_q, **kwargs)

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_qmm_select_kernel_transforms(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("Covers GPU kernels only")
        mx.random.seed(0)
        x = mx.random.normal((40, 512))
        w_q = mx.quantize(mx.random.normal((512, 512)))

        def qmm(x, kernel):
            return mx.quantized_matmul(x, *w_q, kernel=kernel)

        # compile must not merge calls with different kernels
        def diff(x):
            return qmm(x, "qmv") - qmm(x, "qmm")

        self.assertTrue(mx.any(diff(x) != 0))
        self.assertTrue(mx.array_equal(mx.compile(diff)(x), diff(x)))

        # jvp uses the same kernel, vjp needs the other transpose
        _, (jvp,) = mx.jvp(lambda x: qmm(x, "qmv"), (x,), (x,))
        self.assertTrue(mx.array_equal(jvp, qmm(x, "qmv")))
        _, (vjp,) = mx.vjp(lambda x: qmm(x, "qmv"), (x,), (x,))
        _, (expected,) = mx.vjp(lambda x: qmm(x, "auto"), (x,), (x,))
        self.assertTrue(mx.array_equal(vjp, expected))

    def test_qmm_vjp(self):
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)

        bits = 8
        group_size = 64
        M = 64
        N = 1024
        K = 512

        x = mx.random.normal(shape=(2, M, K), key=k1)
        c = mx.ones(shape=(2, M, N))

        transposes = [True, False]
        for transposed in transposes:
            w = mx.random.normal(shape=(N, K) if transposed else (K, N), key=k2)
            w_q, scales, biases = mx.quantize(w, group_size, bits)

            def fn(x):
                return mx.quantized_matmul(
                    x, w_q, scales, biases, transposed, group_size, bits
                )

            _, vjp_out = mx.vjp(fn, primals=(x,), cotangents=(c,))

            expected_out = mx.quantized_matmul(
                c, w_q, scales, biases, not transposed, group_size, bits
            )
            self.assertTrue(mx.allclose(vjp_out[0], expected_out))

    def test_qmm_jvp(self):
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)

        bits = 8
        group_size = 64
        M = 64
        N = 128
        K = 128

        x = mx.random.normal(shape=(2, M, K), key=k1)
        x_tan = mx.ones(shape=(2, M, N))

        transposes = [True, False]
        for transposed in transposes:
            w = mx.random.normal(shape=(N, K) if transposed else (K, N), key=k2)
            w_q, scales, biases = mx.quantize(w, group_size, bits)

            def fn(x):
                return mx.quantized_matmul(
                    x, w_q, scales, biases, transposed, group_size, bits
                )

            _, jvp_out = mx.jvp(fn, primals=(x,), tangents=(x_tan,))

            expected_out = mx.quantized_matmul(
                x_tan, w_q, scales, biases, transposed, group_size, bits
            )
            self.assertTrue(mx.allclose(jvp_out[0], expected_out))

    def test_qmm_shapes(self):
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        group_size = 64
        bits = 4
        w = mx.random.normal(shape=(32, 256), key=k2)
        w_q, scales, biases = mx.quantize(w, group_size, bits)
        w_hat = mx.dequantize(w_q, scales, biases, group_size, bits)
        tol = 2e-2 if mx.cuda.is_available() else 1e-3
        for s in [(3, 256), (2, 1, 7, 256)]:
            x = mx.random.normal(shape=s, key=k1)
            y_q = mx.quantized_matmul(x, w_q, scales, biases, True, group_size, bits)
            y_hat = x @ w_hat.T
            self.assertEqual(y_q.shape, y_hat.shape)
            self.assertLess((y_q - y_hat).abs().max(), tol)

        w = mx.random.normal(shape=(256, 256), key=k2)
        w_q, scales, biases = mx.quantize(w, group_size, bits)
        w_hat = mx.dequantize(w_q, scales, biases, group_size, bits)
        for s in [(3, 256), (2, 1, 7, 256)]:
            x = mx.random.normal(shape=s, key=k1)
            y_q = mx.quantized_matmul(x, w_q, scales, biases, False, group_size, bits)
            y_hat = x @ w_hat
            self.assertEqual(y_q.shape, y_hat.shape)
            self.assertLess((y_q - y_hat).abs().max(), tol)

    def test_qmv(self):
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        tests = product(
            [128, 64, 32],  # group_size
            [2, 3, 4, 5, 6, 8],  # bits
            [256, 512, 67],  # M
            [64, 256],  # N
            [0, 1, 3, 8],  # B
        )
        for group_size, bits, M, N, B in tests:
            if group_size > N:
                continue
            with self.subTest(shape=(B, M, N), group_size=group_size, bits=bits):
                x_shape = (3, 1, N) if B == 0 else (B, 1, N)
                w_shape = (M, N) if B == 0 else (B, M, N)
                x = mx.random.normal(shape=x_shape, key=k1) / N**0.5
                w = mx.random.normal(shape=w_shape, key=k2) / N**0.5
                w_q, scales, biases = mx.quantize(w, group_size, bits)
                w_hat = mx.dequantize(w_q, scales, biases, group_size, bits)
                y_q = mx.quantized_matmul(
                    x, w_q, scales, biases, True, group_size, bits
                )
                y_hat = x @ mx.swapaxes(w_hat, -1, -2)
                self.assertEqual(y_q.shape, y_hat.shape)
                self.assertLess((y_q - y_hat).abs().max(), 1e-3)

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_qmv_affine_bias_sum_precision(self):
        # The bias contributes bias * sum(x), and a sum accumulated in the input
        # type loses the small values: the sum of [1, 1 / denom, -1, 0] cancels
        # to zero.
        for n, k, gs, dtype, sign, bits in product(
            [1, 4, 8, 12],
            [64, 96, 512],
            [32, 64],
            [mx.bfloat16, mx.float16],
            [-1, 1],
            [2, 3, 4, 5, 6, 8],
        ):
            if k % gs:
                continue
            with self.subTest(n=n, k=k, gs=gs, dtype=dtype, sign=sign, bits=bits):
                # 1 / denom is exactly half an ulp at 1.0, so 1 + 1 / denom
                # rounds back to 1 (ties-to-even) in the input type.
                denom = 2048 if dtype == mx.float16 else 256
                x = mx.tile(mx.array([1, 1 / denom, -1, 0], dtype), k // 4)
                x = (sign * x).reshape(1, k)
                # Zero scales and unit biases dequantize to all ones, so the
                # product is exactly sum(x) = sign * k / (4 * denom).
                q = mx.zeros((n, k * bits // 32), mx.uint32)
                scales = mx.zeros((n, k // gs), dtype)
                biases = mx.ones((n, k // gs), dtype)
                y = mx.quantized_matmul(x, q, scales, biases, group_size=gs, bits=bits)
                expected = mx.full((1, n), sign * k / (4 * denom), dtype)
                self.assertTrue(mx.array_equal(y, expected).item())

    def test_qmm_accumulation_precision(self):
        # x repeats [1, eps, -1, 0] and each block of four weights along K is
        # equal, so each block adds eps * w. A sum in the input type loses
        # eps * w next to w. In float32 every partial sum is exact.
        N, K = 128, 256
        for dtype, transpose, gs, bits in product(
            [mx.bfloat16, mx.float16],
            [True, False],
            [32, 64, 128],
            [2, 4, 8],
        ):
            with self.subTest(dtype=dtype, transpose=transpose, gs=gs, bits=bits):
                eps = 1 / 256 if dtype == mx.bfloat16 else 1 / 2048
                x = mx.tile(mx.array([1, eps, -1, 0], dtype), K // 4)
                x = mx.stack([x, -x])
                # All bits set give the code 2**bits - 1, and the bias moves w to v.
                if transpose:
                    rows, cols = N, K
                    v = mx.arange(rows)[:, None] + 3 * mx.arange(cols // gs)
                else:
                    rows, cols = K, N
                    v = mx.arange(rows)[:, None] // 4 + 3 * mx.arange(cols // gs)
                v = v % 8 + 1
                q = mx.full((rows, cols * bits // 32), 0xFFFFFFFF, mx.uint32)
                scales = mx.ones(v.shape, dtype)
                biases = (v - (2**bits - 1)).astype(dtype)
                w = mx.dequantize(q, scales, biases, group_size=gs, bits=bits)
                w = w.astype(mx.float32)
                y_ref = x.astype(mx.float32) @ (w.T if transpose else w)
                y = mx.quantized_matmul(
                    x, q, scales, biases, transpose=transpose, group_size=gs, bits=bits
                )
                self.assertTrue(mx.array_equal(y, y_ref.astype(dtype)).item())

    def test_fp_qmm_accumulation_precision(self):
        # Same construction as test_qmm_accumulation_precision for the
        # floating point modes. Every weight is exact after quantization and
        # every partial sum is exact in float32.
        N, K = 128, 256
        for dtype, transpose, mode in product(
            [mx.bfloat16, mx.float16],
            [True, False],
            ["mxfp4", "nvfp4", "mxfp8"],
        ):
            with self.subTest(dtype=dtype, transpose=transpose, mode=mode):
                eps = 1 / 256 if dtype == mx.bfloat16 else 1 / 2048
                x = mx.tile(mx.array([1, eps, -1, 0], dtype), K // 4)
                x = mx.stack([x, -x])
                if transpose:
                    v = mx.arange(N)[:, None] + 3 * (mx.arange(K)[None] // 4)
                else:
                    v = mx.arange(K)[:, None] // 4 + 3 * mx.arange(N)[None]
                w = (v % 4 + 1).astype(dtype)
                q, scales = mx.quantize(w, mode=mode)
                w = mx.dequantize(q, scales, mode=mode, dtype=mx.float32)
                y_ref = x.astype(mx.float32) @ (w.T if transpose else w)
                y_ref = y_ref.astype(dtype)
                y = mx.quantized_matmul(x, q, scales, transpose=transpose, mode=mode)
                self.assertTrue(mx.array_equal(y, y_ref).item())
                y = mx.gather_qmm(
                    x,
                    q[None],
                    scales[None],
                    rhs_indices=mx.array([0], mx.uint32),
                    transpose=transpose,
                    mode=mode,
                )
                self.assertTrue(mx.array_equal(y, y_ref[None]).item())

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_qmv_fast_unaligned_n(self):
        # Output sizes that are not a multiple of 8 with an aligned input size.
        # "vector" is one input row, "batched" two weight batches, and "rows"
        # is M = 3, which reaches this kernel only on GPUs before gen 15, since
        # later ones route M >= 2 to qmv_wide.
        for n, k, bits, gs, dtype, layout in product(
            [1, 3, 5, 12, 17],
            [512, 1024],
            [2, 3, 4, 5, 6, 8],
            [64],
            [mx.float32, mx.bfloat16],
            ["vector", "batched", "rows"],
        ):
            with self.subTest(n=n, k=k, bits=bits, gs=gs, dtype=dtype, layout=layout):
                key = mx.random.key(n * 7 + k + bits)
                if layout == "batched":
                    w_shape, x_shape = (2, n, k), (2, 1, k)
                elif layout == "rows":
                    w_shape, x_shape = (n, k), (3, k)
                else:
                    w_shape, x_shape = (n, k), (1, k)
                w = mx.random.normal(w_shape, key=key) / k**0.5
                x = mx.random.normal(x_shape, key=mx.random.split(key)[0])
                x = (x / k**0.5).astype(dtype)
                q, s, b = mx.quantize(w.astype(dtype), group_size=gs, bits=bits)
                w_hat = mx.dequantize(q, s, b, group_size=gs, bits=bits)
                y_hat = x.astype(mx.float32) @ mx.swapaxes(
                    w_hat.astype(mx.float32), -1, -2
                )
                y = mx.quantized_matmul(x, q, s, b, group_size=gs, bits=bits)
                tol = 1e-3 if dtype == mx.float32 else 1.5e-3
                self.assertEqual(y.shape, y_hat.shape)
                self.assertLess((y - y_hat).abs().max().item(), tol)

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_fp_qmv_fast_unaligned_n(self):
        for n, k, mode, dtype, batched in product(
            [1, 3, 5, 7, 8, 9, 12, 17],
            [256, 512, 544, 1024],
            ["mxfp4", "mxfp8", "nvfp4"],
            [mx.float32, mx.float16, mx.bfloat16],
            [False, True],
        ):
            with self.subTest(n=n, k=k, mode=mode, dtype=dtype, batched=batched):
                key = mx.random.key(n * 7 + k)
                w_shape = (2, n, k) if batched else (n, k)
                x_shape = (2, 1, k) if batched else (1, k)
                w = mx.random.normal(w_shape, key=key) / k**0.5
                x = mx.random.normal(x_shape, key=mx.random.split(key)[0])
                x = (x / k**0.5).astype(dtype)
                q, s = mx.quantize(w, mode=mode)
                w_hat = mx.dequantize(q, s, mode=mode, dtype=mx.float32)
                expected = x.astype(mx.float32) @ mx.swapaxes(w_hat, -1, -2)
                actual = mx.quantized_matmul(x, q, s, mode=mode)
                self.assertEqual(actual.shape, expected.shape)
                self.assertLess((actual - expected).abs().max().item(), 1e-3)

                # Compare aligned inputs with the existing full-tile kernel.
                alignment = 256 if mode == "mxfp8" else 512
                if k % alignment == 0:
                    padding = [(0, 0)] * q.ndim
                    padding[-2] = (0, (-n) % 8)
                    padded = mx.quantized_matmul(
                        x, mx.pad(q, padding), mx.pad(s, padding), mode=mode
                    )
                    self.assertTrue(mx.array_equal(actual, padded[..., :n]).item())

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_fp_qmv_fast_unaligned_n_global_scale(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("Not implemented for CPU")

        for n, k, m, dtype in product(
            [1, 3, 5, 7, 8, 9, 12, 17],
            [512, 544, 1024],
            [1, 3],
            [mx.float32, mx.float16, mx.bfloat16],
        ):
            with self.subTest(n=n, k=k, m=m, dtype=dtype):
                key = mx.random.key(n * 7 + k)
                w = mx.random.normal((n, k), key=key) / k**0.5
                x = mx.random.normal((m, k), key=mx.random.split(key)[0])
                x = (x / k**0.5).astype(dtype)
                global_scale_x = mx.max(mx.abs(x)).astype(mx.float32)
                global_scale_w = mx.max(mx.abs(w)).astype(mx.float32)
                q, s = mx.quantize(w, mode="nvfp4", global_scale=global_scale_w)
                w_hat = mx.dequantize(
                    q, s, mode="nvfp4", global_scale=global_scale_w, dtype=mx.float32
                )
                x_hat = mx.dequantize(
                    *mx.quantize(x, mode="nvfp4", global_scale=global_scale_x),
                    mode="nvfp4",
                    global_scale=global_scale_x,
                    dtype=dtype,
                )
                expected = x_hat.astype(mx.float32) @ w_hat.T
                actual = mx.qqmm(
                    x,
                    q,
                    s,
                    mode_x="nvfp4",
                    global_scale_x=global_scale_x,
                    global_scale_w=global_scale_w,
                )
                self.assertEqual(actual.shape, expected.shape)
                self.assertLess((actual - expected).abs().max().item(), 1e-3)

                if k % 512 == 0:
                    padded = mx.qqmm(
                        x,
                        mx.pad(q, [(0, (-n) % 8), (0, 0)]),
                        mx.pad(s, [(0, (-n) % 8), (0, 0)]),
                        mode_x="nvfp4",
                        global_scale_x=global_scale_x,
                        global_scale_w=global_scale_w,
                    )
                    self.assertTrue(mx.array_equal(actual, padded[..., :n]).item())

    def test_fp_qmv(self):
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        tol = 2e-2 if mx.cuda.is_available() else 1e-3
        tests = product(
            [256, 512, 67, 5, 7],  # M -- 5, 7 exercise out_vec_size < 8 (#3762)
            [64, 256],  # N
            [0, 1, 3, 8],  # B
        )
        modes = ["mxfp4", "nvfp4", "mxfp8"]
        for M, N, B in tests:
            for mode in modes:
                with self.subTest(shape=(B, M, N), mode=mode):
                    x_shape = (3, 1, N) if B == 0 else (B, 1, N)
                    w_shape = (M, N) if B == 0 else (B, M, N)
                    x = mx.random.normal(shape=x_shape, key=k1)
                    w = mx.random.normal(shape=w_shape, key=k2)
                    w_q, scales = mx.quantize(w, mode=mode)
                    w_hat = mx.dequantize(w_q, scales, mode=mode)
                    y_q = mx.quantized_matmul(
                        x,
                        w_q,
                        scales,
                        transpose=True,
                        mode=mode,
                    )
                    y_hat = x @ mx.swapaxes(w_hat, -1, -2)
                    self.assertEqual(y_q.shape, y_hat.shape)
                    self.assertLess((y_q - y_hat).abs().max(), tol)

        # Test multiple of 16 but not 32
        M = 128
        N = 48
        mode = "nvfp4"
        with self.subTest(shape=(B, M, N), mode=mode):
            x_shape = (1, N)
            w_shape = (M, N)
            x = mx.random.normal(shape=x_shape, key=k1)
            w = mx.random.normal(shape=w_shape, key=k2)
            w_q, scales = mx.quantize(w, mode=mode)
            w_hat = mx.dequantize(w_q, scales, mode=mode)
            y_q = mx.quantized_matmul(
                x,
                w_q,
                scales,
                transpose=True,
                mode=mode,
            )
            y_hat = x @ mx.swapaxes(w_hat, -1, -2)
            self.assertEqual(y_q.shape, y_hat.shape)
            self.assertLess((y_q - y_hat).abs().max(), tol)

    def test_fp_qmv_large_output(self):
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        K = 512
        N = 4096

        for B in [1, 2]:
            with self.subTest(B=B, N=N, K=K):
                x_shape = (1, K) if B == 1 else (B, 1, K)
                w_shape = (N, K) if B == 1 else (B, N, K)
                x = mx.random.normal(shape=x_shape, key=k1) / K**0.5
                w = mx.random.normal(shape=w_shape, key=k2)
                w_q, scales = mx.quantize(w, mode="nvfp4")

                dtypes = (
                    [mx.float16, mx.bfloat16, mx.float32]
                    if mx.default_device() == mx.gpu
                    else [mx.float32]
                )
                for dtype in dtypes:
                    with self.subTest(dtype=dtype):
                        x_t = x.astype(dtype)
                        w_hat = mx.dequantize(w_q, scales, mode="nvfp4", dtype=dtype)
                        y_q = mx.quantized_matmul(
                            x_t,
                            w_q,
                            scales,
                            transpose=True,
                            mode="nvfp4",
                        )
                        y_hat = x_t @ mx.swapaxes(w_hat, -1, -2)
                        self.assertEqual(y_q.shape, y_hat.shape)
                        tol = 1e-2 if dtype == mx.bfloat16 else 1e-3
                        self.assertTrue(mx.allclose(y_q, y_hat, rtol=tol, atol=tol))

    def test_qmv_wide(self):
        tol = 5e-2 if mx.cuda.is_available() else 1e-3
        # M in [2, vector_limit) routes to qmv_wide -- except K in {64, 128}
        # with power-of-2 bits, which stays on qmv_quad. Check both paths
        # against a dequantize-then-matmul reference, with ragged M (token
        # tail) and ragged N (output-tile remainder). B > 1 stacks a distinct
        # weight matrix per slab and exercises the batched variant.
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        # M <= 9 < vector_limit for these shapes (K, N <= 2048), so all stay on
        # the mat-vec path; 7 and 9 also exercise the token-tail guard.
        Ms = [2, 3, 4, 5, 6, 7, 9]
        Ns = [256, 67]  # 67 is a non-multiple of the 4-row output tile
        Bs = [1, 3]

        # Affine: every bit-width and group size.
        for group_size, bits, K in product(
            [32, 64, 128], [2, 3, 4, 5, 6, 8], [128, 512]
        ):
            for M, N, B in product(Ms, Ns, Bs):
                with self.subTest(M=M, N=N, K=K, B=B, group_size=group_size, bits=bits):
                    x_shape = (M, K) if B == 1 else (B, M, K)
                    w_shape = (N, K) if B == 1 else (B, N, K)
                    x = mx.random.normal(shape=x_shape, key=k1)
                    w = mx.random.normal(shape=w_shape, key=k2)
                    w_q, scales, biases = mx.quantize(w, group_size, bits)
                    w_hat = mx.dequantize(w_q, scales, biases, group_size, bits)
                    y_q = mx.quantized_matmul(
                        x, w_q, scales, biases, True, group_size, bits
                    )
                    y_hat = x @ mx.swapaxes(w_hat, -1, -2)
                    self.assertEqual(y_q.shape, y_hat.shape)
                    self.assertLess((y_q - y_hat).abs().max(), tol)

        # FP modes (group_size and bits implied by the mode).
        for mode, K in product(["mxfp4", "nvfp4", "mxfp8"], [128, 512]):
            for M, N, B in product(Ms, Ns, Bs):
                with self.subTest(M=M, N=N, K=K, B=B, mode=mode):
                    x_shape = (M, K) if B == 1 else (B, M, K)
                    w_shape = (N, K) if B == 1 else (B, N, K)
                    x = mx.random.normal(shape=x_shape, key=k1)
                    w = mx.random.normal(shape=w_shape, key=k2)
                    w_q, scales = mx.quantize(w, mode=mode)
                    w_hat = mx.dequantize(w_q, scales, mode=mode)
                    y_q = mx.quantized_matmul(x, w_q, scales, transpose=True, mode=mode)
                    y_hat = x @ mx.swapaxes(w_hat, -1, -2)
                    self.assertEqual(y_q.shape, y_hat.shape)
                    self.assertLess((y_q - y_hat).abs().max(), tol)

        # Tiny shapes (M, K, N): small K and non-multiple output rows.
        tiny = [(2, 32, 10), (4, 32, 7), (3, 64, 5), (5, 64, 3)]
        settings = [(4, 32, "affine"), (6, 32, "affine"), (4, 16, "nvfp4")]
        for M, K, N in tiny:
            for bits, group_size, mode in settings:
                with self.subTest(
                    M=M, K=K, N=N, bits=bits, group_size=group_size, mode=mode
                ):
                    x = mx.random.normal(shape=(M, K), key=k1)
                    w = mx.random.normal(shape=(N, K), key=k2)
                    w_q, *sb = mx.quantize(
                        w, group_size=group_size, bits=bits, mode=mode
                    )
                    w_hat = mx.dequantize(
                        w_q, *sb, group_size=group_size, bits=bits, mode=mode
                    )
                    y_q = mx.quantized_matmul(
                        x,
                        w_q,
                        *sb,
                        transpose=True,
                        group_size=group_size,
                        bits=bits,
                        mode=mode,
                    )
                    y_hat = x @ mx.swapaxes(w_hat, -1, -2)
                    self.assertEqual(y_q.shape, y_hat.shape)
                    self.assertLess((y_q - y_hat).abs().max(), tol)

    def test_qvm(self):
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        tests = product(
            [128, 64, 32],  # group_size
            [2, 3, 4, 5, 6, 8],  # bits
            [32, 128, 256],  # M
            [128, 256, 67],  # N
            [0, 1, 3, 8],  # B
        )
        for group_size, bits, M, N, B in tests:
            with self.subTest(shape=(B, M, N), group_size=group_size, bits=bits):
                if M < group_size:
                    continue
                x_shape = (1, N) if B == 0 else (B, 1, N)
                w_shape = (N, M) if B == 0 else (B, N, M)
                x = mx.random.normal(shape=x_shape, key=k1)
                w = mx.random.normal(shape=w_shape, key=k2)
                w_q, scales, biases = mx.quantize(w, group_size, bits)
                w_hat = mx.dequantize(w_q, scales, biases, group_size, bits)
                y_q = mx.quantized_matmul(
                    x, w_q, scales, biases, False, group_size, bits
                )
                y_hat = x @ w_hat
                self.assertEqual(y_q.shape, y_hat.shape)
                self.assertLess((y_q - y_hat).abs().max(), 1e-3)

    def test_qvm_splitk(self):
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        tests = product(
            [128, 64, 32],  # group_size
            [2, 4, 8],  # bits
            [128],  # M
            [16384],  # N
            [1, 3],  # B
        )
        for group_size, bits, M, N, B in tests:
            with self.subTest(shape=(B, M, N), group_size=group_size, bits=bits):
                x_shape = (1, N) if B == 0 else (B, 1, N)
                w_shape = (N, M) if B == 0 else (B, N, M)
                x = 1e-1 * mx.random.normal(shape=x_shape, key=k1)
                w = 1e-1 * mx.random.normal(shape=w_shape, key=k2)
                w_q, scales, biases = mx.quantize(w, group_size, bits)
                w_hat = mx.dequantize(w_q, scales, biases, group_size, bits)
                y_q = mx.quantized_matmul(
                    x, w_q, scales, biases, False, group_size, bits
                )
                y_hat = x @ w_hat
                self.assertEqual(y_q.shape, y_hat.shape)
                self.assertLess((y_q - y_hat).abs().max(), 2e-3)

        # Test with 1D vector
        group_size = 32
        bits = 8
        N = 2048
        x = 1e-1 * mx.random.normal(shape=(N,), key=k1)
        w = 1e-1 * mx.random.normal(shape=(N, N), key=k2)
        w_q, scales, biases = mx.quantize(w, group_size, bits)
        w_hat = mx.dequantize(w_q, scales, biases, group_size, bits)
        y_q = mx.quantized_matmul(x, w_q, scales, biases, False, group_size, bits)
        y_hat = x @ w_hat
        self.assertEqual(y_q.shape, y_hat.shape)
        self.assertLess((y_q - y_hat).abs().max(), 2e-3)

    def test_qvm_splitk_multi_row(self):
        # Test qvm split_k with M > 1 to ensure the x row stride is correct
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        tests = product(
            [64, 32],  # group_size
            [4, 8],  # bits
            [128],  # out dim (N)
            [2048, 4096],  # in dim (K) >= 1024 to trigger split_k
            [2, 3],  # M (multiple rows)
        )
        for group_size, bits, N, K, M in tests:
            with self.subTest(M=M, K=K, N=N, group_size=group_size, bits=bits):
                x = 1e-1 * mx.random.normal(shape=(M, K), key=k1)
                w = 1e-1 * mx.random.normal(shape=(K, N), key=k2)
                w_q, scales, biases = mx.quantize(w, group_size, bits)
                w_hat = mx.dequantize(w_q, scales, biases, group_size, bits)
                y_q = mx.quantized_matmul(
                    x, w_q, scales, biases, False, group_size, bits
                )
                y_hat = x @ w_hat
                self.assertEqual(y_q.shape, y_hat.shape)
                self.assertLess((y_q - y_hat).abs().max(), 2e-3)

    def test_fp_qvm(self):
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        tests = product(
            [32, 128, 256],  # M
            [128, 256, 67],  # N
            [0, 1, 3, 8],  # B
        )
        # Add a splitk
        tests = list(tests)
        tests.append((128, 16384, 0))
        modes = ["mxfp4", "nvfp4", "mxfp8"]

        for M, N, B in tests:
            for mode in modes:
                with self.subTest(shape=(B, M, N), mode=mode):
                    x_shape = (1, N) if B == 0 else (B, 1, N)
                    w_shape = (N, M) if B == 0 else (B, N, M)
                    x = mx.random.normal(shape=x_shape, key=k1)
                    w = mx.random.normal(shape=w_shape, key=k2)
                    w_q, scales = mx.quantize(w, mode=mode)
                    w_hat = mx.dequantize(w_q, scales, mode=mode)
                    y_q = mx.quantized_matmul(
                        x,
                        w_q,
                        scales,
                        transpose=False,
                        mode=mode,
                    )
                    y_hat = x @ w_hat
                    self.assertEqual(y_q.shape, y_hat.shape)
                    self.assertLess((y_q - y_hat).abs().max(), 2e-3)

    FP_TAIL_TOLS = {mx.float32: 2e-3, mx.float16: 5e-3, mx.bfloat16: 4e-2}

    def _fp_tail_dtypes(self):
        # The half types only run on the GPU
        if mx.default_device() == mx.gpu:
            return [mx.float32, mx.float16, mx.bfloat16]
        return [mx.float32]

    def test_fp_qmm_non_multiple_of_32(self):
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)

        def check(M, K, N, transpose, mode, dtype):
            with self.subTest(
                M=M, K=K, N=N, transpose=transpose, mode=mode, dtype=dtype
            ):
                w_shape = (N, K) if transpose else (K, N)
                x = (mx.random.normal(shape=(M, K), key=k1) / K**0.5).astype(dtype)
                w = mx.random.normal(shape=w_shape, key=k2).astype(dtype)
                w_q, scales = mx.quantize(w, mode=mode)
                w_hat = mx.dequantize(w_q, scales, mode=mode)

                y_q = mx.quantized_matmul(
                    x, w_q, scales, transpose=transpose, mode=mode
                )
                # An unbounded store of the N tail spills onto the next output
                # row and races the threadgroup that owns it, so two identical
                # runs must agree bit for bit.
                y_q2 = mx.quantized_matmul(
                    x, w_q, scales, transpose=transpose, mode=mode
                )
                y_hat = x @ (mx.swapaxes(w_hat, -1, -2) if transpose else w_hat)

                self.assertEqual(y_q.shape, y_hat.shape)
                self.assertTrue(mx.array_equal(y_q, y_q2))
                self.assertLess((y_q - y_hat).abs().max(), self.FP_TAIL_TOLS[dtype])

        # (M, K, N, transpose). M is kept clear of the qmv batch limit
        # (get_qmv_batch_limit caps at 32) so these route to the tiled kernel.
        nvfp4_shapes = [
            (50, 1040, 128, True),  # K % 32 == 16
            (33, 528, 64, True),  # K % 32 == 16, M just over one BM tile
            (50, 512, 1040, False),  # N % 32 == 16
            (50, 1040, 1040, False),  # both dims carry a tail
            (50, 16, 128, True),  # K is a single partial tile
        ]
        control_shapes = [
            (50, 1056, 128, True),  # K % 32 == 0
            (50, 512, 1056, False),  # N % 32 == 0
        ]

        for dtype in self._fp_tail_dtypes():
            for M, K, N, transpose in nvfp4_shapes:
                check(M, K, N, transpose, "nvfp4", dtype)
            for mode in ["mxfp4", "mxfp8"]:
                for M, K, N, transpose in control_shapes:
                    check(M, K, N, transpose, mode, dtype)

    def test_fp_qmm_non_multiple_of_32_vjp(self):
        # The backward of quantized_matmul runs the same kernels with the
        # transpose flipped, so cover both directions at a tail shape.
        key = mx.random.key(0)
        k1, k2, k3 = mx.random.split(key, 3)
        M, K, N = 50, 1040, 128

        for dtype in self._fp_tail_dtypes():
            for transpose in [True, False]:
                with self.subTest(transpose=transpose, dtype=dtype):
                    w_shape = (N, K) if transpose else (K, N)
                    x = (mx.random.normal(shape=(M, K), key=k1) / K**0.5).astype(dtype)
                    w = mx.random.normal(shape=w_shape, key=k2).astype(dtype)
                    w_q, scales = mx.quantize(w, mode="nvfp4")
                    w_hat = mx.dequantize(w_q, scales, mode="nvfp4")
                    cot = (mx.random.normal(shape=(M, N), key=k3) / N**0.5).astype(
                        dtype
                    )

                    def f(x):
                        return mx.quantized_matmul(
                            x, w_q, scales, transpose=transpose, mode="nvfp4"
                        )

                    (out,), (grad,) = mx.vjp(f, (x,), (cot,))
                    tol = self.FP_TAIL_TOLS[dtype]

                    # The forward runs the tail kernel for this transpose; the
                    # backward runs it for the other one, we might as well check both.
                    out_hat = x @ (mx.swapaxes(w_hat, -1, -2) if transpose else w_hat)
                    self.assertEqual(out.shape, out_hat.shape)
                    self.assertLess((out - out_hat).abs().max(), tol)

                    grad_hat = cot @ (
                        w_hat if transpose else mx.swapaxes(w_hat, -1, -2)
                    )
                    self.assertEqual(grad.shape, grad_hat.shape)
                    self.assertLess((grad - grad_hat).abs().max(), tol)

    def test_fp_gather_qmm_non_multiple_of_32(self):
        # Both gather_qmm kernels: the sorted-indices (MoE prefill) kernel and
        # the tiled gather kernel.
        key = mx.random.key(0)
        k1, k2, k3 = mx.random.split(key, 3)
        mode = "nvfp4"
        E = 4

        def check(K, N, transpose, sorted_indices, dtype):
            with self.subTest(
                K=K,
                N=N,
                transpose=transpose,
                sorted_indices=sorted_indices,
                dtype=dtype,
            ):
                w_shape = (E, N, K) if transpose else (E, K, N)
                w = mx.random.normal(shape=w_shape, key=k2).astype(dtype)
                w_q, scales = mx.quantize(w, mode=mode)
                w_hat = mx.dequantize(w_q, scales, mode=mode)

                if sorted_indices:
                    T = 64
                    x = (mx.random.normal(shape=(T, 1, K), key=k1) / K**0.5).astype(
                        dtype
                    )
                    rhs = mx.sort(mx.random.randint(0, E, shape=(T,), key=k3)).astype(
                        mx.uint32
                    )
                    lhs = None
                else:
                    B, M = 8, 50
                    x = (mx.random.normal(shape=(B, M, K), key=k1) / K**0.5).astype(
                        dtype
                    )
                    rhs = mx.random.randint(0, E, shape=(B,), key=k3).astype(mx.uint32)
                    lhs = mx.arange(B, dtype=mx.uint32)

                y_q = mx.gather_qmm(
                    x,
                    w_q,
                    scales,
                    lhs_indices=lhs,
                    rhs_indices=rhs,
                    transpose=transpose,
                    mode=mode,
                    sorted_indices=sorted_indices,
                )
                w_sel = mx.take(w_hat, rhs, axis=0)
                y_hat = x @ (mx.swapaxes(w_sel, -1, -2) if transpose else w_sel)

                self.assertEqual(y_q.shape, y_hat.shape)
                self.assertLess((y_q - y_hat).abs().max(), self.FP_TAIL_TOLS[dtype])

        # (K, N, transpose): transpose puts the tail on K, else on N.
        shapes = [
            (1040, 128, True),  # K % 32 == 16
            (512, 1040, False),  # N % 32 == 16
        ]
        for dtype in self._fp_tail_dtypes():
            for K, N, transpose in shapes:
                for sorted_indices in [True, False]:
                    check(K, N, transpose, sorted_indices, dtype)

    def test_mode_error_cases(self):
        w = mx.random.normal(shape=(256, 256))
        x = mx.random.normal(shape=(1, 256))

        # Invalid mode
        with self.assertRaises(ValueError):
            mx.quantize(w, mode="xyz")

        wq, scales, biases = mx.quantize(w, bits=4, group_size=32)

        with self.assertRaises(ValueError):
            mx.dequantize(wq, scales, biases, bits=4, group_size=32, mode="xyz")

        with self.assertRaises(ValueError):
            mx.quantized_matmul(
                x, wq, scales, biases, bits=4, group_size=32, mode="xyz"
            )

        rhs_indices = mx.array(0)
        with self.assertRaises(ValueError):
            mx.gather_qmm(
                x,
                wq,
                scales,
                biases,
                rhs_indices=rhs_indices,
                bits=4,
                group_size=32,
                mode="xyz",
            )

        # Only quantize floating point types
        with self.assertRaises(ValueError):
            mx.quantize(mx.zeros((128, 128), mx.int32))

        with self.assertRaises(ValueError):
            mx.quantize(mx.zeros((128, 128), mx.int32), mode="mxfp4")

        # Must have bias for affine
        with self.assertRaises(ValueError):
            mx.dequantize(wq, scales, None, bits=4, group_size=32)

        with self.assertRaises(ValueError):
            mx.quantized_matmul(x, wq, scales, None, bits=4, group_size=32)

        with self.assertRaises(ValueError):
            mx.gather_qmm(
                x, wq, scales, None, rhs_indices=rhs_indices, bits=4, group_size=32
            )

        # Must be floating point
        x = mx.zeros(shape=(256,), dtype=mx.int32)
        scales = mx.zeros(scales.shape, dtype=mx.int32)
        biases = mx.zeros(scales.shape, dtype=mx.int32)
        with self.assertRaises(ValueError):
            mx.dequantize(wq, scales, biases, bits=4, group_size=32)

        with self.assertRaises(ValueError):
            mx.quantized_matmul(x, wq, scales, biases, bits=4, group_size=32)

        with self.assertRaises(ValueError):
            mx.gather_qmm(
                x, wq, scales, biases, rhs_indices=rhs_indices, bits=4, group_size=32
            )

    def test_throw(self):
        x = mx.random.normal(shape=(10, 512))
        w = mx.random.normal(shape=(32, 512))
        w_q, scales, biases = mx.quantize(w)

        with self.assertRaises(ValueError):
            mx.quantized_matmul(x, w_q.T, scales, biases)
        with self.assertRaises(ValueError):
            mx.quantized_matmul(x, w_q.T, scales.T, biases)
        with self.assertRaises(ValueError):
            mx.quantized_matmul(x, w_q, scales, biases, False)
        with self.assertRaises(ValueError):
            mx.quantized_matmul(x, w_q, scales.T, biases.T)
        y = mx.quantized_matmul(x, w_q, scales, biases, True)
        mx.eval(y)

    def test_small_matrix(self):
        tol = 3e-2 if mx.cuda.is_available() else 1e-3
        for w_shape in [(8, 256), (1, 8, 256), (3, 8, 256)]:
            with self.subTest(w_shape=w_shape):
                w = mx.random.normal(shape=(w_shape))
                w_q, scales, biases = mx.quantize(w)
                w_hat = mx.dequantize(w_q, scales, biases)

                # Test qmv
                for shape in [(3, 1, 256), (3, 4, 256)]:
                    x = mx.random.normal(shape=shape)
                    y_q = mx.quantized_matmul(x, w_q, scales, biases, transpose=True)
                    y_hat = x @ mx.swapaxes(w_hat, -1, -2)
                    self.assertEqual(y_q.shape, y_hat.shape)
                    self.assertLess((y_q - y_hat).abs().max(), tol)

                # Test qmm_t
                x = mx.random.normal(shape=(3, 10, 256))
                y_q = mx.quantized_matmul(x, w_q, scales, biases, transpose=True)
                y_hat = x @ mx.swapaxes(w_hat, -1, -2)
                self.assertEqual(y_q.shape, y_hat.shape)
                self.assertLess((y_q - y_hat).abs().max(), tol)

                # Test qvm
                x = mx.random.normal(shape=(3, 1, 8))
                y_q = mx.quantized_matmul(x, w_q, scales, biases, transpose=False)
                y_hat = x @ w_hat
                self.assertEqual(y_q.shape, y_hat.shape)
                self.assertLess((y_q - y_hat).abs().max(), tol)

                # Test qmm
                x = mx.random.normal(shape=(3, 10, 8))
                y_q = mx.quantized_matmul(x, w_q, scales, biases, transpose=False)
                y_hat = x @ w_hat
                self.assertEqual(y_q.shape, y_hat.shape)
                self.assertLess((y_q - y_hat).abs().max(), tol)

    def test_non_multiples(self):
        tol = 3e-2 if mx.cuda.is_available() else 1e-3
        w = mx.random.normal(shape=(33, 256))
        w_q, scales, biases = mx.quantize(w)
        w_hat = mx.dequantize(w_q, scales, biases)

        # Test qmv
        x = mx.random.normal(shape=(1, 256))
        y_q = mx.quantized_matmul(x, w_q, scales, biases, transpose=True)
        y_hat = x @ w_hat.T
        self.assertLess((y_q - y_hat).abs().max(), tol)

        # Test qmm_t
        x = mx.random.normal(shape=(10, 256))
        y_q = mx.quantized_matmul(x, w_q, scales, biases, transpose=True)
        y_hat = x @ w_hat.T
        self.assertEqual(y_q.shape, y_hat.shape)
        self.assertLess((y_q - y_hat).abs().max(), tol)

        # Test qvm
        x = mx.random.normal(shape=(1, 33))
        y_q = mx.quantized_matmul(x, w_q, scales, biases, transpose=False)
        y_hat = x @ w_hat
        self.assertEqual(y_q.shape, y_hat.shape)
        self.assertLess((y_q - y_hat).abs().max(), tol)

        # Test qmm
        x = mx.random.normal(shape=(10, 33))
        y_q = mx.quantized_matmul(x, w_q, scales, biases, transpose=False)
        y_hat = x @ w_hat
        self.assertEqual(y_q.shape, y_hat.shape)
        self.assertLess((y_q - y_hat).abs().max(), tol)

        # Smaller than 8
        w = mx.random.normal(shape=(3, 256))
        w_q, scales, biases = mx.quantize(w)
        w_hat = mx.dequantize(w_q, scales, biases)

        # Test qmv
        x = mx.random.normal(shape=(1, 256))
        y_q = mx.quantized_matmul(x, w_q, scales, biases, transpose=True)
        y_hat = x @ w_hat.T
        self.assertLess((y_q - y_hat).abs().max(), tol)

        # Test qmm_t
        x = mx.random.normal(shape=(10, 256))
        y_q = mx.quantized_matmul(x, w_q, scales, biases, transpose=True)
        y_hat = x @ w_hat.T
        self.assertEqual(y_q.shape, y_hat.shape)
        self.assertLess((y_q - y_hat).abs().max(), tol)

        # Test qvm
        x = mx.random.normal(shape=(1, 3))
        y_q = mx.quantized_matmul(x, w_q, scales, biases, transpose=False)
        y_hat = x @ w_hat
        self.assertEqual(y_q.shape, y_hat.shape)
        self.assertLess((y_q - y_hat).abs().max(), tol)

        # Test qmm
        x = mx.random.normal(shape=(10, 3))
        y_q = mx.quantized_matmul(x, w_q, scales, biases, transpose=False)
        y_hat = x @ w_hat
        self.assertEqual(y_q.shape, y_hat.shape)
        self.assertLess((y_q - y_hat).abs().max(), tol)

        # Test with larger than 128 unaligned sizes
        w = mx.random.normal(shape=(99, 256))
        w_q, scales, biases = mx.quantize(w)
        w_hat = mx.dequantize(w_q, scales, biases)
        x = mx.random.normal(shape=(129, 256))
        y_q = mx.quantized_matmul(x, w_q, scales, biases, transpose=True)
        y_hat = x @ w_hat.T
        self.assertEqual(y_q.shape, y_hat.shape)
        self.assertLess((y_q - y_hat).abs().max(), tol)

    def test_qmv_small_non_multiples(self):
        # Test very small K and N dimensions (e.g., [MxK] x [NxK].T = [MxN])
        # Each tuple is (M, K, N) representing input rows, weight cols, weight rows
        test_cases = [
            (1, 32, 3),
            (2, 32, 10),
            (1, 32, 5),
            (4, 32, 7),
        ]

        # Test different quantization settings (bits, group_size, mode)
        quantization_settings = [
            (4, 32, "affine"),
            (6, 32, "affine"),
            (4, 16, "nvfp4"),
        ]

        for M, K, N in test_cases:
            for bits, group_size, mode in quantization_settings:
                # Test without batch dimension
                with self.subTest(
                    M=M,
                    K=K,
                    N=N,
                    batch=None,
                    group_size=group_size,
                    bits=bits,
                    mode=mode,
                ):
                    w = mx.random.normal(shape=(N, K))
                    w_q, *sb = mx.quantize(
                        w,
                        group_size=group_size,
                        bits=bits,
                        mode=mode,
                    )
                    w_hat = mx.dequantize(
                        w_q,
                        *sb,
                        group_size=group_size,
                        bits=bits,
                        mode=mode,
                    )

                    # Test qmv/qmm_t (transpose=True): [MxK] @ [NxK].T = [MxN]
                    x = mx.random.normal(shape=(M, K))
                    y_q = mx.quantized_matmul(
                        x,
                        w_q,
                        *sb,
                        transpose=True,
                        group_size=group_size,
                        bits=bits,
                        mode=mode,
                    )
                    y_hat = x @ mx.swapaxes(w_hat, -1, -2)
                    self.assertEqual(y_q.shape, y_hat.shape)
                    self.assertLess((y_q - y_hat).abs().max(), 1e-3)

    def test_gather_qmm(self):
        def quantize(w, transpose=True, group_size=None, bits=None, mode="affine"):
            if mode == "affine":
                qw, s, b = mx.quantize(w, group_size=group_size, bits=bits, mode=mode)
            else:
                qw, s = mx.quantize(w, group_size=group_size, bits=bits, mode=mode)
                b = None
            w_hat = mx.dequantize(qw, s, b, group_size=group_size, bits=bits, mode=mode)
            if transpose:
                w_hat = w_hat.swapaxes(-1, -2)
            return w_hat, qw, s, b

        def test_shape(
            M,
            N,
            K,
            dtype=mx.float32,
            batch_A=(),
            batch_B=(),
            lhs_indices=None,
            rhs_indices=None,
            transpose=True,
            group_size=None,
            bits=None,
            mode="affine",
            noncontiguous_x=False,
            rtol=1e-5,
            atol=1e-4,
        ):
            with self.subTest(
                M=M,
                N=N,
                K=K,
                dtype=dtype,
                batch_A=batch_A,
                batch_B=batch_B,
                lhs_indices=lhs_indices,
                rhs_indices=rhs_indices,
                transpose=transpose,
                group_size=group_size,
                bits=bits,
                mode=mode,
                noncontiguous_x=noncontiguous_x,
                rtol=rtol,
                atol=atol,
            ):
                x = mx.random.normal(shape=batch_A + (M, K)).astype(dtype)
                w = mx.random.normal(
                    shape=batch_B + ((N, K) if transpose else (K, N))
                ).astype(dtype)
                w_hat, qw, s, b = quantize(w, transpose, group_size, bits, mode=mode)

                if noncontiguous_x:
                    x = mx.concatenate([x, x], axis=-1)[..., : x.shape[-1]]

                if lhs_indices is not None:
                    lhs_indices = mx.array(lhs_indices)
                if rhs_indices is not None:
                    rhs_indices = mx.array(rhs_indices)

                c1 = mx.gather_mm(x, w_hat, lhs_indices, rhs_indices)
                c2 = mx.gather_qmm(
                    x,
                    qw,
                    s,
                    b,
                    lhs_indices,
                    rhs_indices,
                    transpose=transpose,
                    group_size=group_size,
                    bits=bits,
                    mode=mode,
                )
                self.assertTrue(mx.allclose(c1, c2, rtol=rtol, atol=atol))

        inputs = (
            {
                "batch_A": (1,),
                "lhs_indices": (0,),
                "batch_B": (3,),
                "rhs_indices": (2, 1),
            },
            {
                "batch_A": (1,),
                "lhs_indices": None,
                "batch_B": (3,),
                "rhs_indices": (2, 1),
            },
            {
                "batch_A": (2,),
                "lhs_indices": None,
                "batch_B": (3,),
                "rhs_indices": (2, 1),
            },
            {
                "batch_A": (3,),
                "lhs_indices": (0, 2),
                "batch_B": (1,),
                "rhs_indices": (0,),
            },
            {
                "batch_A": (5,),
                "lhs_indices": (0, 2),
                "batch_B": (3,),
                "rhs_indices": (2, 1),
            },
            {
                "batch_A": (4, 2),
                "lhs_indices": (
                    (7, 6),
                    (5, 4),
                    (1, 2),
                ),
                "batch_B": (4, 1),
                "rhs_indices": ((2,), (0,), (1,)),
            },
            {
                "batch_A": (1,),
                "lhs_indices": (0,),
                "batch_B": (3,),
                "rhs_indices": (2, 1),
                "mode": "nvfp4",
            },
            {
                "batch_A": (1,),
                "lhs_indices": (0,),
                "batch_B": (3,),
                "rhs_indices": (2, 1),
                "mode": "mxfp4",
            },
            {
                "batch_A": (1,),
                "lhs_indices": (0,),
                "batch_B": (3,),
                "rhs_indices": (2, 1),
                "mode": "mxfp8",
            },
        )

        for kwargs in inputs:
            test_shape(1, 32, 128, **kwargs)
            test_shape(32, 32, 256, **kwargs)
            test_shape(1, 32, 256, **kwargs)
            test_shape(32, 256, 32, transpose=False, **kwargs)
            test_shape(1, 256, 32, transpose=False, **kwargs)
            test_shape(32, 32, 512, **kwargs)
            test_shape(1, 32, 512, **kwargs)
            test_shape(32, 512, 32, transpose=False, **kwargs)
            test_shape(1, 512, 32, transpose=False, **kwargs)

        # Long K with many gathered vectors uses the nvfp4 gather qmv kernel on
        # the GPU. Low precision outputs need a tolerance of about one ulp.
        on_gpu = mx.default_device() == mx.gpu
        bf16 = dict(dtype=mx.bfloat16 if on_gpu else mx.float32, rtol=1e-2, atol=1e-2)
        f16 = dict(dtype=mx.float16 if on_gpu else mx.float32, rtol=1e-3, atol=1e-3)
        test_shape(
            1,
            32,
            1024,
            batch_A=(1,),
            batch_B=(3,),
            lhs_indices=(0,),
            rhs_indices=(2, 1, 0, 2, 1, 0, 2, 1, 0),
            mode="nvfp4",
            **bf16,
        )
        test_shape(
            1,
            33,
            1024,
            batch_A=(2, 2),
            batch_B=(2,),
            lhs_indices=((0,), (3,)),
            rhs_indices=((1, 0, 1),),
            mode="nvfp4",
            noncontiguous_x=True,
            **f16,
        )
        # K = 1056 leaves one warp lane active in the second reduction step.
        test_shape(
            1,
            32,
            1056,
            batch_A=(1,),
            batch_B=(3,),
            lhs_indices=(0,),
            rhs_indices=(2, 1, 0, 2, 1, 0, 2, 1, 0),
            mode="nvfp4",
        )
        for mode in ("mxfp4", "mxfp8"):
            test_shape(
                1,
                33,
                1024,
                batch_A=(1,),
                batch_B=(3,),
                lhs_indices=(0,),
                rhs_indices=(2, 1, 0, 2, 1, 0, 2, 1, 0),
                mode=mode,
                **bf16,
            )
        for mode in ("nvfp4", "mxfp4", "mxfp8"):
            for K, tol in ((448, 1e-1), (512, 1e-2), (704, 1e-2)):
                test_shape(
                    1,
                    33,
                    K,
                    batch_A=(1,),
                    batch_B=(3,),
                    lhs_indices=(0,),
                    rhs_indices=(2, 1, 0, 2, 1, 0, 2, 1, 0),
                    mode=mode,
                    **{**bf16, "rtol": tol, "atol": tol},
                )

    @unittest.skipIf(mx.cuda.is_available(), "fp8 block quantization NYI on CUDA")
    def test_gather_qmm_fp8(self):
        mx.random.seed(0)
        E = 4
        shapes = [
            (256, 512),
        ]
        if mx.default_device() == mx.cpu:
            shapes += [
                (200, 384),
                (200, 300),
            ]
        for (rows, cols), transpose, dtype in (
            (s, t, d)
            for s in shapes
            for t in [True, False]
            for d in [mx.float32, mx.bfloat16]
        ):
            w = mx.random.normal(shape=(E, rows, cols))
            w_q, scales, w_hat = fp8_block_quantize(w)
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

    def test_gather_qqmm(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("Not implemented for CPU")
            return

        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        batches = (
            {
                "batch_A": (1,),
                "lhs_indices": (0,),
                "batch_B": (3,),
                "rhs_indices": (2, 1),
            },
            {
                "batch_A": (1,),
                "lhs_indices": None,
                "batch_B": (3,),
                "rhs_indices": (2, 1),
            },
            {
                "batch_A": (2,),
                "lhs_indices": None,
                "batch_B": (3,),
                "rhs_indices": (2, 1),
            },
            {
                "batch_A": (3,),
                "lhs_indices": (0, 2),
                "batch_B": (1,),
                "rhs_indices": (0,),
            },
            {
                "batch_A": (5,),
                "lhs_indices": (0, 2),
                "batch_B": (3,),
                "rhs_indices": (2, 1),
            },
        )
        tests = product(
            batches,
            [1, 32],  # M
            [32, 256],  # N
            [32, 256],  # K
            ["nvfp4", "mxfp8"],  # mode
        )

        for batch, M, N, K, mode in tests:
            with self.subTest(shape=(M, N, K), mode=mode, **batch):
                batch_A, lhs_indices, batch_B, rhs_indices = batch.values()
                x_shape = (*batch_A, M, K)
                w_shape = (*batch_B, N, K)

                x = mx.random.normal(shape=x_shape, key=k1)
                global_scale_x = mx.max(mx.abs(x)) if mode == "nvfp4" else None
                x_hat = mx.dequantize(
                    *mx.quantize(x, mode=mode, global_scale=global_scale_x),
                    mode=mode,
                    dtype=mx.float32,
                    global_scale=global_scale_x,
                )

                w = mx.random.normal(shape=w_shape, key=k2)
                global_scale_w = mx.max(mx.abs(w)) if mode == "nvfp4" else None
                w_q, scales = mx.quantize(w, mode=mode, global_scale=global_scale_w)
                w_hat = mx.dequantize(
                    w_q,
                    scales,
                    mode=mode,
                    global_scale=global_scale_w,
                    dtype=mx.float32,
                )

                if lhs_indices is not None:
                    lhs_indices = mx.array(lhs_indices)
                if rhs_indices is not None:
                    rhs_indices = mx.array(rhs_indices)

                y_q = mx.gather_qqmm(
                    x,
                    w_q,
                    scales,
                    lhs_indices,
                    rhs_indices,
                    mode_x=mode,
                    global_scale_x=global_scale_x,
                    global_scale_w=global_scale_w,
                )
                y_hat = mx.gather_mm(
                    x_hat, mx.swapaxes(w_hat, -1, -2), lhs_indices, rhs_indices
                )
                self.assertEqual(y_q.shape, y_hat.shape)
                self.assertLess((y_q - y_hat).abs().max(), 1e-3)

    def test_gather_qqmm_asymmetric(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("Not implemented for CPU")
            return

        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        E, M, N, K = 3, 16, 64, 128
        x = mx.random.normal((2, M, K), key=k1)
        w = mx.random.normal((E, N, K), key=k2)
        lhs_indices = mx.array([0, 1])
        rhs_indices = mx.array([2, 0])
        gs_x_val = mx.max(mx.abs(x)).astype(mx.float32)
        gs_w_val = mx.max(mx.abs(w), axis=(1, 2)).astype(mx.float32)

        cases = [
            ("mxfp8", "mxfp4", None, None),
            ("mxfp4", "mxfp8", None, None),
            ("mxfp8", "nvfp4", None, None),
            ("mxfp8", "nvfp4", None, gs_w_val),
            ("nvfp4", "mxfp8", gs_x_val, None),
            ("nvfp4", "nvfp4", gs_x_val, None),
            ("nvfp4", "nvfp4", None, gs_w_val),
        ]
        for mode_x, mode_w, gs_x, gs_w in cases:
            with self.subTest(
                mode_x=mode_x,
                mode_w=mode_w,
                has_gs_x=gs_x is not None,
                has_gs_w=gs_w is not None,
            ):
                x_hat = mx.dequantize(
                    *mx.quantize(x, mode=mode_x, global_scale=gs_x),
                    mode=mode_x,
                    dtype=mx.float32,
                    global_scale=gs_x,
                )
                if gs_w is not None:
                    qs = [
                        mx.quantize(w[e], mode=mode_w, global_scale=gs_w[e])
                        for e in range(E)
                    ]
                    w_q = mx.stack([q for q, _ in qs])
                    scales = mx.stack([s for _, s in qs])
                    w_hat = mx.stack(
                        [
                            mx.dequantize(
                                q,
                                s,
                                mode=mode_w,
                                dtype=mx.float32,
                                global_scale=gs_w[e],
                            )
                            for e, (q, s) in enumerate(qs)
                        ]
                    )
                else:
                    w_q, scales = mx.quantize(w, mode=mode_w)
                    w_hat = mx.dequantize(w_q, scales, mode=mode_w, dtype=mx.float32)

                y_q = mx.gather_qqmm(
                    x,
                    w_q,
                    scales,
                    lhs_indices,
                    rhs_indices,
                    mode_x=mode_x,
                    mode_w=mode_w,
                    global_scale_x=gs_x,
                    global_scale_w=gs_w,
                )
                y_hat = mx.gather_mm(
                    x_hat, mx.swapaxes(w_hat, -1, -2), lhs_indices, rhs_indices
                )
                self.assertEqual(y_q.shape, y_hat.shape)
                self.assertLess((y_q - y_hat).abs().max(), 1e-3)

    def test_gather_qqmm_global_scale_matrix_paths(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("Not implemented for CPU")

        E, N, K = 3, 64, 256
        w = mx.random.normal((E, N, K), key=mx.random.key(10)).astype(mx.bfloat16)
        global_scale_w = mx.max(mx.abs(w), axis=(1, 2)).astype(mx.float32)
        quantized = [
            mx.quantize(w[e], mode="nvfp4", global_scale=global_scale_w[e])
            for e in range(E)
        ]
        w_q = mx.stack([q for q, _ in quantized])
        scales_w = mx.stack([scales for _, scales in quantized])
        w_hat = mx.stack(
            [
                mx.dequantize(
                    q,
                    scales,
                    mode="nvfp4",
                    dtype=mx.bfloat16,
                    global_scale=global_scale_w[e],
                )
                for e, (q, scales) in enumerate(quantized)
            ]
        )

        def check(x, rhs, lhs=None, sorted_indices=False):
            global_scale_x = mx.max(mx.abs(x)).astype(mx.float32)
            x_hat = mx.dequantize(
                *mx.quantize(x, mode="nvfp4", global_scale=global_scale_x),
                mode="nvfp4",
                dtype=mx.bfloat16,
                global_scale=global_scale_x,
            )
            actual = mx.gather_qqmm(
                x,
                w_q,
                scales_w,
                lhs,
                rhs,
                mode_x="nvfp4",
                global_scale_x=global_scale_x,
                global_scale_w=global_scale_w,
                sorted_indices=sorted_indices,
            )
            expected = mx.gather_mm(
                x_hat,
                mx.swapaxes(w_hat, -1, -2),
                lhs,
                rhs,
                sorted_indices=sorted_indices,
            )
            error = mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))
            scale = mx.maximum(mx.abs(expected.astype(mx.float32)).max(), 1e-20)
            tol = 1e-1 if mx.cuda.is_available() else 3e-2
            self.assertLess(error.max() / scale, tol)

        # Sorted indices select the RHS-grouped matrix kernel.
        x = mx.random.normal((24, 1, K), key=mx.random.key(20)).astype(mx.bfloat16)
        rhs = mx.array([0] * 8 + [1] * 8 + [2] * 8)
        check(x, rhs, sorted_indices=True)

        # A large M selects the gathered matrix kernel.
        x = mx.random.normal((2, 64, K), key=mx.random.key(30)).astype(mx.bfloat16)
        lhs = mx.array([0, 1, 0, 1])
        rhs = mx.array([0, 1, 2, 0])
        check(x, rhs, lhs)

    def test_qmm_fp_type(self):
        indices = mx.array([[2], [0], [1]], dtype=mx.uint32)

        modes = ["mxfp8", "mxfp4"]
        for mode in modes:
            for t in [mx.bfloat16, mx.float16, mx.float32]:
                x = mx.random.normal((32, 256)).astype(t)

                w = mx.random.normal((32, 256))
                wq, s = mx.quantize(w, mode=mode)
                out = mx.quantized_matmul(x, wq, s, mode=mode)
                self.assertEqual(out.dtype, t)

                w = mx.random.normal((4, 32, 256))
                wq, s = mx.quantize(w, mode=mode)

                out = mx.gather_qmm(x, wq, s, rhs_indices=indices, mode=mode)
                self.assertEqual(out.dtype, t)

    def test_gather_matmul_grad(self):
        def quantize(w, transpose=True, group_size=64, bits=4):
            qw, s, b = mx.quantize(w, group_size=group_size, bits=bits)
            w_hat = mx.dequantize(qw, s, b, group_size=group_size, bits=bits)
            if transpose:
                w_hat = w_hat.swapaxes(-1, -2)
            return w_hat, qw, s, b

        lhs_indices = mx.array([[7, 6], [4, 1], [0, 2]], dtype=mx.uint32)
        rhs_indices = mx.array([[2], [0], [1]], dtype=mx.uint32)

        x = mx.random.normal((4, 2, 32, 256))
        w = mx.random.normal((4, 1, 32, 256))
        w_hat, qw, s, b = quantize(w)

        def f_ref(x, w, i1, i2):
            return mx.gather_mm(x, w, i1, i2).sum()

        def f_test(x, qw, s, b, i1, i2):
            return mx.gather_qmm(x, qw, s, b, i1, i2, transpose=True).sum()

        r1 = f_ref(x, w_hat, lhs_indices, rhs_indices)
        r2 = f_test(x, qw, s, b, lhs_indices, rhs_indices)
        self.assertTrue(mx.allclose(r1, r2, atol=1e-4))

        g1 = mx.grad(f_ref)(x, w_hat, lhs_indices, rhs_indices)
        g2 = mx.grad(f_test)(x, qw, s, b, lhs_indices, rhs_indices)
        self.assertTrue(mx.allclose(g1, g2, atol=1e-4))

    def test_gather_qmm_matrix_path(self):
        # Regression test for matrix-size gather_qmm with half precision
        # inputs: on NAX devices the kernel name was built with bk = 32
        # while the kernels are only instantiated with bk = 64, so the
        # kernel lookup failed with "Unable to load kernel".
        key = mx.random.key(0)
        k1, k2 = mx.random.split(key)
        dtype = mx.bfloat16 if (mx.default_device() == mx.gpu) else mx.float32
        E, M, N, K = 4, 64, 512, 512
        lhs_indices = mx.array([0, 1, 2], dtype=mx.uint32)
        rhs_indices = mx.array([0, 2, 3], dtype=mx.uint32)
        for mode in ["affine", "mxfp4"]:
            with self.subTest(mode=mode):
                x = (mx.random.normal(shape=(3, M, K), key=k1) / K**0.5).astype(dtype)
                # Keep w in the same dtype so affine scales do not promote
                # the matmul to float32 (which would skip the NAX route).
                w = mx.random.normal(shape=(E, N, K), key=k2).astype(dtype)
                w_q, *wargs = mx.quantize(w, mode=mode)
                w_hat = mx.dequantize(w_q, *wargs, mode=mode)
                y_q = mx.gather_qmm(
                    x,
                    w_q,
                    *wargs,
                    lhs_indices=lhs_indices,
                    rhs_indices=rhs_indices,
                    transpose=True,
                    mode=mode,
                )
                y_hat = mx.stack(
                    [
                        x[i].astype(mx.float32) @ w_hat[int(rhs_indices[i])].T
                        for i in range(3)
                    ]
                ).astype(dtype)
                self.assertEqual(y_q.shape, y_hat.shape)
                self.assertLess((y_q - y_hat).abs().max(), 1e-1)

    @unittest.skipIf(
        is_m1_mac() and not mx.metal.is_available(),
        "Accelerate bug https://github.com/ml-explore/mlx/pull/3563",
    )
    def test_gather_qmm_sorted(self):
        def quantize(w, transpose=True, group_size=None, mode="affine"):
            if mode == "affine":
                qw, s, b = mx.quantize(w, group_size=group_size, mode=mode)
            else:
                qw, s = mx.quantize(w, mode=mode)
                b = None

            w_hat = mx.dequantize(qw, s, b, group_size=group_size, mode=mode)
            if transpose:
                w_hat = w_hat.swapaxes(-1, -2)
            return w_hat, qw, s, b

        def gather_sort(x, indices):
            N, M = indices.shape
            indices = indices.flatten()
            order = mx.argsort(indices)
            inv_order = mx.argsort(order)
            return x.flatten(0, -3)[order // M], indices[order], inv_order

        def scatter_unsort(x, inv_order, shape=None):
            x = x[inv_order]
            if shape is not None:
                x = mx.unflatten(x, 0, shape)
            return x

        parameters = [
            # L, K, D, E, I, transpose
            (32, 512, 512, 4, 2, True, "affine"),
            (32, 512, 544, 4, 2, True, "mxfp4"),
            (32, 512, 544, 4, 2, True, "nvfp4"),
            (32, 512, 544, 4, 2, True, "mxfp8"),
            (39, 512, 512, 4, 2, True, "affine"),
            (128, 512, 512, 4, 2, True, "affine"),
            (133, 512, 512, 4, 2, True, "affine"),
            (133, 512, 555, 4, 2, True, "affine"),
            (133, 512, 512, 4, 2, True, "affine"),
            (64, 512, 512, 4, 2, False, "affine"),
            (64, 512, 544, 4, 2, False, "mxfp4"),
            (64, 512, 544, 4, 2, False, "nvfp4"),
            (64, 512, 544, 4, 2, False, "mxfp8"),
            (133, 512, 512, 4, 2, False, "affine"),
            (133, 512, 544, 4, 2, False, "affine"),
            (133, 512, 555, 4, 2, False, "affine"),
            (64, 512, 512, 4, 2, False, "affine"),
        ]

        key = mx.random.key(0)
        k1, k2, k3 = mx.random.split(key, 3)
        dtype = mx.float16 if (mx.default_device() == mx.gpu) else mx.float32

        for L, K, D, E, num_indices, transpose, mode in parameters:
            with self.subTest(
                L=L, K=K, D=D, E=E, I=num_indices, transpose=transpose, mode=mode
            ):
                if mode != "affine":
                    group_size = None
                    dtype = (
                        mx.bfloat16 if (mx.default_device() == mx.gpu) else mx.float32
                    )
                else:
                    group_size = 64
                    dtype = (
                        mx.float16 if (mx.default_device() == mx.gpu) else mx.float32
                    )

                K, D = (K, D) if transpose else (D, K)
                ishape = (L, num_indices)
                xshape = (L, 1, 1, K)
                wshape = (E, D, K) if transpose else (E, K, D)

                indices = (mx.random.uniform(shape=ishape, key=k1) * E).astype(
                    mx.uint32
                )
                x = mx.random.normal(xshape, key=k2) / K**0.5
                w = mx.random.normal(wshape, key=k3) / K**0.5

                x = x.astype(dtype)
                w = w.astype(dtype)

                w, *wq = quantize(
                    w, group_size=group_size, mode=mode, transpose=transpose
                )

                y1 = mx.gather_mm(x, w, rhs_indices=indices)
                y2 = mx.gather_qmm(
                    x,
                    *wq,
                    group_size=group_size,
                    mode=mode,
                    transpose=transpose,
                    rhs_indices=indices,
                )
                xs, idx, inv_order = gather_sort(x, indices)
                y3 = mx.gather_mm(xs, w, rhs_indices=idx, sorted_indices=True)

                y4 = mx.gather_qmm(
                    xs,
                    *wq,
                    group_size=group_size,
                    mode=mode,
                    rhs_indices=idx,
                    transpose=transpose,
                    sorted_indices=True,
                )
                y3 = scatter_unsort(y3, inv_order, indices.shape)
                y4 = scatter_unsort(y4, inv_order, indices.shape)

                tol = 1.5e-5 if (dtype == mx.float32) else 1e-3

                self.assertLess((y1 - y2).abs().max(), tol)
                self.assertLess((y1 - y3).abs().max(), tol)
                self.assertLess((y1 - y4).abs().max(), tol)

                self.assertTrue(mx.allclose(y1, y2, atol=tol))
                self.assertTrue(mx.allclose(y1, y3, atol=tol))
                self.assertTrue(mx.allclose(y1, y4, atol=tol))

    @unittest.skipIf(mx.cuda.is_available(), "fp8 block quantization NYI on CUDA")
    def test_gather_qmm_sorted_fp8(self):
        mx.random.seed(0)
        # One row per (token, expert) pair, sorted by expert, with enough pairs
        # per expert for the kernel that batches the pairs of each expert.
        E, T = 8, 128
        shapes = [
            (256, 512),
            (384, 256),
        ]
        if mx.default_device() == mx.cpu:
            shapes += [
                (200, 384),
            ]
        for (rows, cols), transpose, dtype in (
            (s, t, d)
            for s in shapes
            for t in [True, False]
            for d in [mx.float32, mx.bfloat16]
        ):
            with self.subTest(shape=(rows, cols), transpose=transpose, dtype=dtype):
                w = mx.random.normal(shape=(E, rows, cols))
                w_q, scales, w_hat = fp8_block_quantize(w)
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

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_gather_qmm_sorted_nax_large_m(self):
        E, N, K, group_size = 16, 64, 64, 32
        dtype = mx.float16
        mx.random.seed(0)
        w = (mx.random.normal((E, N, K)) * 0.1).astype(dtype)
        w_q, scales, biases = mx.quantize(w, group_size=group_size, bits=4)
        w_hat = mx.dequantize(w_q, scales, biases, group_size=group_size, bits=4)

        for M in (32767, 32768, 32769, 32832):
            with self.subTest(M=M):
                x = (mx.random.normal((M, 1, K)) * 0.1).astype(dtype)
                rhs_indices = (mx.arange(M) * E // M).astype(mx.uint32)
                y_hat = mx.gather_mm(
                    x.astype(mx.float32),
                    mx.swapaxes(w_hat, -1, -2).astype(mx.float32),
                    rhs_indices=rhs_indices,
                    sorted_indices=True,
                )
                mx.eval(y_hat)
                mx.synchronize()

                for value in (-31.0, 47.0):
                    poison = mx.full(y_hat.shape, value, dtype=mx.float16)
                    mx.eval(poison)
                    mx.synchronize()
                    del poison

                    y_q = mx.gather_qmm(
                        x,
                        w_q,
                        scales,
                        biases,
                        rhs_indices=rhs_indices,
                        transpose=True,
                        group_size=group_size,
                        bits=4,
                        sorted_indices=True,
                    )
                    max_error = (y_q.astype(mx.float32) - y_hat).abs().max()
                    self.assertLess(float(max_error.item()), 5e-2)
                    del y_q, max_error

    @unittest.skipIf(mx.cuda.is_available(), "Not implemented for CUDA")
    def test_gather_qmm_sorted_sliced_weight(self):
        E, R, D, N = 8, 64, 256, 64
        dtype = mx.float16 if (mx.default_device() == mx.gpu) else mx.float32
        mx.random.seed(0)
        w = (mx.random.normal((E, 2 * R, D)) * 0.05).astype(dtype)
        qw, s, b = mx.quantize(w, group_size=64, bits=4)
        x = (mx.random.normal((N, 1, D)) * 0.5).astype(dtype)
        indices = mx.sort(mx.random.randint(0, E, (N,)).astype(mx.uint32))

        for sl in (slice(0, R), slice(R, 2 * R)):
            view = (qw[:, sl], s[:, sl], b[:, sl])
            copy = tuple(mx.contiguous(a) for a in view)
            kwargs = dict(
                rhs_indices=indices,
                transpose=True,
                group_size=64,
                bits=4,
                sorted_indices=True,
            )
            self.assertTrue(
                mx.allclose(
                    mx.gather_qmm(x, *view, **kwargs),
                    mx.gather_qmm(x, *copy, **kwargs),
                    atol=1e-4,
                )
            )

    def test_gather_qmm_strided_x_batch(self):
        # x with a 2-D batch whose outer stride is negative, against
        # dequantize + matmul on the CPU.
        mx.random.seed(0)
        w = mx.random.normal((4, 32, 128))
        idx = mx.array([[0, 1], [1, 2], [2, 3], [3, 0]], mx.uint32)
        for M, mode in product((1, 16), ("affine", "mxfp4")):
            with self.subTest(M=M, mode=mode):
                kw = {"mode": mode} if mode != "affine" else {"group_size": 64}
                qw, scales, *biases = mx.quantize(w, **kw)
                biases = biases[0] if biases else None
                x = mx.random.normal((4, 2, M, 128))[::-1]
                out = mx.gather_qmm(
                    x, qw, scales, biases, rhs_indices=idx, transpose=True, **kw
                )
                with mx.stream(mx.cpu):
                    w_hat = mx.dequantize(qw, scales, biases, **kw)
                    ref = x @ w_hat[idx].swapaxes(-1, -2)
                self.assertTrue(mx.allclose(out, ref, atol=1e-4))

    def test_qmm_strided_x_batch(self):
        # quantized_matmul with x in a 2-D batch whose outer stride is negative
        mx.random.seed(0)
        w = mx.random.normal((32, 128))
        for M, mode in product((1, 16), ("affine", "mxfp4")):
            with self.subTest(M=M, mode=mode):
                kw = {"mode": mode} if mode != "affine" else {"group_size": 64}
                qw, scales, *biases = mx.quantize(w, **kw)
                biases = biases[0] if biases else None
                x = mx.random.normal((4, 2, M, 128))[::-1]
                out = mx.quantized_matmul(x, qw, scales, biases, transpose=True, **kw)
                with mx.stream(mx.cpu):
                    w_hat = mx.dequantize(qw, scales, biases, **kw)
                    ref = x @ w_hat.T
                self.assertTrue(mx.allclose(out, ref, atol=1e-4))

    def test_gather_qmm_sorted_unaligned_k(self):
        # Every case in test_gather_qmm_sorted uses K % 64 == 0, so the tail of
        # the K loop is never exercised. When K is not a multiple of the block
        # size the sorted path has to zero the partial tile correctly, otherwise
        # it silently drops the tail contribution for part of the output.
        L, D, E = 128, 256, 4
        key = mx.random.key(0)
        k1, k2, k3 = mx.random.split(key, 3)
        on_gpu = mx.default_device() == mx.gpu

        dtype = mx.float16 if on_gpu else mx.float32

        for mode, group_size in (
            ("affine", 32),
            ("mxfp4", None),
            ("mxfp8", None),
            ("nvfp4", None),
        ):
            for K in (160, 288, 544):
                with self.subTest(mode=mode, K=K):
                    indices = mx.sort(
                        (mx.random.uniform(shape=(L,), key=k1) * E).astype(mx.uint32)
                    )
                    x = (mx.random.normal((L, 1, K), key=k2) / K**0.5).astype(dtype)
                    w = (mx.random.normal((E, D, K), key=k3) / K**0.5).astype(dtype)

                    if mode == "affine":
                        wq = mx.quantize(w, group_size=group_size, mode=mode)
                    else:
                        wq = mx.quantize(w, mode=mode)

                    kwargs = dict(
                        group_size=group_size,
                        mode=mode,
                        transpose=True,
                        rhs_indices=indices,
                    )
                    y_sorted = mx.gather_qmm(x, *wq, sorted_indices=True, **kwargs)
                    y_unsorted = mx.gather_qmm(x, *wq, sorted_indices=False, **kwargs)

                    tol = 1e-3 if on_gpu else 1.5e-5
                    self.assertLess((y_sorted - y_unsorted).abs().max(), tol)

    def test_gather_qmm_sorted_unaligned_k_stays_in_bounds(self):
        # The weights are views of E + 1 experts. The last one has NaN scales,
        # so a read past K of the last row gives NaN.
        E, N, L = 8, 64, 32
        key = mx.random.key(0)
        k1, k2, k3 = mx.random.split(key, 3)
        dtype = mx.bfloat16 if mx.default_device() == mx.gpu else mx.float32
        indices = mx.sort((mx.random.uniform(shape=(L,), key=k1) * E).astype(mx.uint32))
        for mode, group_size in (
            ("affine", 32),
            ("mxfp4", 32),
            ("mxfp8", 32),
            ("nvfp4", 16),
        ):
            for K in (32, 96, 160):
                with self.subTest(mode=mode, K=K):
                    w = mx.random.normal((E + 1, N, K), key=k2) / K**0.5
                    wq, scales, *rest = mx.quantize(
                        w.astype(dtype), group_size=group_size, mode=mode
                    )
                    if scales.dtype == mx.uint8:
                        poison = mx.full(scales[E:].shape, 255, mx.uint8)
                    else:
                        poison = mx.full(scales[E:].shape, float("nan"), dtype)
                    scales = mx.concatenate([scales[:E], poison])
                    biases = rest[0][:E] if mode == "affine" else None
                    x = (mx.random.normal((L, 1, K), key=k3) / K**0.5).astype(dtype)
                    y = mx.gather_qmm(
                        x,
                        wq[:E],
                        scales[:E],
                        biases,
                        rhs_indices=indices,
                        transpose=True,
                        group_size=group_size,
                        mode=mode,
                        sorted_indices=True,
                    )
                    self.assertFalse(mx.isnan(y).any().item())

    @unittest.skipIf(not mx.cuda.is_available(), "CUDA kernel path only")
    def test_gather_qmm_sorted_rhs_cuda(self):
        # Sorted rows with a shared LHS take the sorted-RHS matrix kernel. Row
        # counts cover the 16/32/64-row tiles and a row tail; random routing
        # gives runs of unequal length that cross tile edges.
        mx.random.seed(0)
        shapes = [(64, 4, 2816, 704)] + [
            (rows, 8, 256, 256) for rows in (16, 40, 64, 200, 1000)
        ]
        for rows, experts, n, k in shapes:
            for dtype in (mx.bfloat16, mx.float16):
                x = (mx.random.normal((rows, 1, 1, k)) / k**0.5).astype(dtype)
                w = mx.random.normal((experts, n, k)).astype(dtype)
                indices = mx.sort(mx.random.randint(0, experts, (rows,))).astype(
                    mx.uint32
                )[:, None]
                for mode in ("nvfp4", "mxfp4", "mxfp8"):
                    with self.subTest(rows=rows, dtype=dtype, mode=mode):
                        qw, scales = mx.quantize(w, mode=mode)
                        w_hat = mx.dequantize(qw, scales, mode=mode)
                        reference = mx.gather_mm(
                            x, w_hat.swapaxes(-1, -2), rhs_indices=indices
                        )
                        expected = mx.gather_qmm(
                            x,
                            qw,
                            scales,
                            rhs_indices=indices,
                            transpose=True,
                            mode=mode,
                            sorted_indices=False,
                        )
                        mx.eval(reference, expected)
                        # Successive runs in one CTA reuse its shared memory;
                        # repeat to catch a race between them.
                        for _ in range(3):
                            actual = mx.gather_qmm(
                                x,
                                qw,
                                scales,
                                rhs_indices=indices,
                                transpose=True,
                                mode=mode,
                                sorted_indices=True,
                            )
                            mx.eval(actual)
                            self.assertLess(
                                mx.max(mx.abs(expected - actual)).item(), 1e-2
                            )
                            self.assertTrue(
                                mx.allclose(reference, actual, rtol=2e-2, atol=2e-2)
                            )

        # One x row broadcast over the sorted indices stays on the generic
        # gathered kernel.
        rows, experts, n, k = 16, 4, 256, 256
        x = mx.random.normal((1, 1, k)).astype(mx.bfloat16)
        w = mx.random.normal((experts, n, k)).astype(mx.bfloat16)
        qw, scales = mx.quantize(w, mode="mxfp8")
        indices = mx.repeat(mx.arange(experts), rows // experts).astype(mx.uint32)
        kwargs = dict(rhs_indices=indices, transpose=True, mode="mxfp8")
        expected = mx.gather_qmm(x, qw, scales, sorted_indices=False, **kwargs)
        actual = mx.gather_qmm(x, qw, scales, sorted_indices=True, **kwargs)
        self.assertLess(mx.max(mx.abs(expected - actual)).item(), 1e-3)

    @unittest.skipIf(
        not mx.cuda.is_available() or mx.default_device() != mx.gpu,
        "CUDA kernel path only",
    )
    def test_gather_qmm_n64_cuda(self):
        mx.random.seed(0)
        shapes = [(rows, 8, 704, 256) for rows in (127, 128, 255, 256, 257)]
        shapes += [(1023, 4, 64, 256), (1024, 4, 64, 256)]
        shapes += [(65, 4, 1856, 2688), (65, 4, 2112, 256), (128, 4, 704, 160)]
        shapes += [(16, 4, n, 256) for n in (63, 64, 65, 128, 256)]
        for dtype in (mx.float16, mx.bfloat16):
            for rows, experts, n, k in shapes:
                with self.subTest(dtype=dtype, rows=rows, experts=experts, n=n, k=k):
                    x = (mx.random.normal((rows, 1, k)) / k**0.5).astype(dtype)
                    w = mx.random.normal((experts, n, k)).astype(dtype)
                    wq = mx.quantize(w, mode="nvfp4")
                    indices = (mx.arange(rows) * experts // rows).astype(mx.uint32)
                    kwargs = dict(mode="nvfp4", rhs_indices=indices)
                    expected = mx.gather_qmm(x, *wq, sorted_indices=False, **kwargs)
                    mx.eval(expected)
                    actual = mx.gather_qmm(x, *wq, sorted_indices=True, **kwargs)
                    mx.eval(actual)
                    self.assertEqual(actual.shape, (rows, 1, n))
                    self.assertTrue(mx.allclose(actual, expected, atol=2e-2, rtol=2e-2))

    @unittest.skipIf(
        not mx.cuda.is_available() or mx.default_device() != mx.gpu,
        "CUDA kernel path only",
    )
    def test_gather_qmm_n64_cuda_expert_tiles(self):
        codes = [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15]
        values_by_code = [0.5, 1, 1.5, 2, 3, 4, 6, -0.5, -1, -1.5, -2, -3, -4, -6]
        layouts = [
            [16] * 8,
            [121] + [1] * 7,
            [122] + [1] * 7,
            [130] + [1] * 7,
            [258] + [1] * 7,
            [0, 31, 0, 1, 0, 95, 1, 0],
            [0, 0, 0, 137, 0, 0, 0, 0],
            [1] + [0] * 31 + [528],
            [0, 1, 0, 1, 0, 1, 0, 1],
        ]
        cases = [(n, counts) for n in (64, 704) for counts in layouts]
        cases += [
            (64, [0] * 256 + [4113]),
            (64, [4113] + [0] * 255 + [16]),
            (64, [0] * 4096 + [65553]),
        ]
        for dtype, (n, counts) in product((mx.float16, mx.bfloat16), cases):
            with self.subTest(dtype=dtype, n=n, counts=len(counts)):
                experts = len(counts)
                indices = [e for e, count in enumerate(counts) for _ in range(count)]
                rows = len(indices)
                values = [1 + r % 7 for r in range(rows)]
                x = mx.broadcast_to(
                    mx.array(values, dtype)[:, None, None], (rows, 1, 192)
                )
                packed = [codes[e % len(codes)] * 0x11111111 for e in range(experts)]
                w = mx.broadcast_to(
                    mx.array(packed, mx.uint32)[:, None, None], (experts, n, 24)
                )
                scales = mx.full((experts, n, 12), 56, mx.uint8)
                expected = mx.array(
                    [
                        192 * v * values_by_code[e % len(codes)]
                        for v, e in zip(values, indices)
                    ],
                    dtype,
                )[:, None, None]
                actual = mx.gather_qmm(
                    mx.contiguous(x),
                    mx.contiguous(w),
                    scales,
                    rhs_indices=mx.array(indices, mx.uint32),
                    sorted_indices=True,
                    mode="nvfp4",
                )
                mx.eval(actual)
                self.assertEqual(actual.shape, (rows, 1, n))
                self.assertTrue(
                    mx.array_equal(actual, mx.broadcast_to(expected, actual.shape))
                )

        packed = mx.array([codes[e] * 0x11111111 for e in range(8)], mx.uint32)
        w = mx.contiguous(mx.broadcast_to(packed[:, None, None], (8, 704, 24)))
        scales = mx.full((8, 704, 12), 56, mx.uint8)
        x = mx.ones((137, 1, 192), mx.bfloat16)
        run = mx.compile(
            lambda x, i: mx.gather_qmm(
                x, w, scales, rhs_indices=i, sorted_indices=True, mode="nvfp4"
            )
        )
        with mx.stream(mx.new_stream(mx.gpu)):
            for counts in ([18] + [17] * 7, [130] + [1] * 7, [0] * 7 + [137]):
                indices = [e for e, count in enumerate(counts) for _ in range(count)]
                actual = run(x, mx.array(indices, mx.uint32))
                expected = mx.array([192 * values_by_code[e] for e in indices])
                expected = expected.astype(mx.bfloat16)[:, None, None]
                self.assertTrue(
                    mx.array_equal(actual, mx.broadcast_to(expected, actual.shape))
                )

    @unittest.skipIf(
        not mx.cuda.is_available() or mx.default_device() != mx.gpu,
        "CUDA kernel path only",
    )
    def test_gather_qmm_cuda_large_batch_fallback(self):
        k = 64
        max_grid_z = 65535
        lhs_count = 19
        cases = [
            (max_grid_z, 1, 64),
            (max_grid_z + 1, 1, 64),
            (2 * max_grid_z + 1, 2, 65),
        ]
        for dtype, (rows, m, n) in product((mx.float16, mx.bfloat16), cases):
            with self.subTest(dtype=dtype, rows=rows, m=m, n=n):
                factors = (mx.arange(lhs_count * m).reshape(lhs_count, m) % 7) + 1
                factors = factors.astype(dtype)
                x = mx.contiguous(
                    mx.broadcast_to(factors[:, :, None], (lhs_count, m, k))
                )
                packed = mx.array([0x22222222, 0x44444444], mx.uint32)
                w = mx.contiguous(
                    mx.broadcast_to(packed[:, None, None], (2, n, k // 8))
                )
                scales = mx.full((2, n, k // 16), 56, mx.uint8)
                row = mx.arange(rows)
                lhs = ((row * 5 + 3) % lhs_count).astype(mx.uint32)
                rhs = ((row // 4) % 2).astype(mx.uint32)
                actual = mx.gather_qmm(
                    x,
                    w,
                    scales,
                    lhs_indices=lhs,
                    rhs_indices=rhs,
                    sorted_indices=False,
                    mode="nvfp4",
                )
                expected = factors[lhs] * (rhs[:, None] + 1).astype(dtype) * k
                self.assertTrue(
                    mx.array_equal(
                        actual, mx.broadcast_to(expected[:, :, None], (rows, m, n))
                    )
                )

    def test_gather_qmm_grad(self):
        def gather_qmm_ref(x, w, s, b, lhs, rhs, trans, sort):
            if lhs is not None:
                x = x[lhs]
            if rhs is not None:
                w = w[rhs]
                s = s[rhs]
                b = b[rhs]
            return mx.quantized_matmul(x, w, s, b, transpose=trans)

        def gather_qmm(x, w, s, b, lhs, rhs, trans, sort):
            return mx.gather_qmm(
                x,
                w,
                s,
                b,
                transpose=trans,
                lhs_indices=lhs,
                rhs_indices=rhs,
                sorted_indices=sort,
            )

        key = mx.random.key(0)
        k1, k2, k3, k4 = mx.random.split(key, 4)
        dtype = mx.float32

        x = mx.random.normal((16, 1, 256), key=k1).astype(dtype)
        w, s, b = mx.quantize(mx.random.normal((4, 256, 256), key=k2).astype(dtype))
        indices = mx.sort(mx.random.randint(0, 4, shape=(16,), key=k3))
        cotan = mx.random.normal((16, 1, 256), key=k4).astype(dtype)

        (o1,), (dx1, ds1, db1) = mx.vjp(
            lambda x, s, b: gather_qmm_ref(x, w, s, b, None, indices, True, True),
            [x, s, b],
            [cotan],
        )
        (o2,), (dx2, ds2, db2) = mx.vjp(
            lambda x, s, b: gather_qmm(x, w, s, b, None, indices, True, True),
            [x, s, b],
            [cotan],
        )

        self.assertLess((o1 - o2).abs().max(), 1e-4)
        self.assertTrue(mx.allclose(o1, o2, atol=1e-4))
        self.assertTrue(mx.allclose(dx1, dx2, atol=1e-4))
        tol = 5e-1 if mx.cuda.is_available() else 1e-3
        self.assertTrue(mx.allclose(ds1, ds2, atol=tol))
        self.assertTrue(mx.allclose(db1, db2, atol=tol))

    def test_vjp_scales_biases(self):
        mx.random.seed(0)
        x = mx.random.normal(shape=(2, 2, 512))
        w = mx.random.normal(shape=(512, 512))
        wq, s, b = mx.quantize(w, bits=4, group_size=64)

        def mm(sb, x, wq):
            return mx.quantized_matmul(x, wq, *sb, bits=4, group_size=64).sum()

        params = (s, b)
        dparams = mx.grad(mm)((s, b), x, wq)

        eps = 8e-3
        delta = 5e-1 if mx.cuda.is_available() else 2e-2
        # numerical grad check with a few indices
        indices = [(0, 0), (11, 4), (22, 7)]
        for idx in indices:
            for p in [0, 1]:
                params[p][idx] += eps
                out_up = mm(params, x, wq)
                params[p][idx] -= 2 * eps
                out_down = mm(params, x, wq)
                params[p][idx] += eps
                num_ds = (out_up - out_down) / (2 * eps)
                self.assertAlmostEqual(dparams[p][idx], num_ds, delta=delta)

    def test_fp_vjp_scales_throws(self):
        mx.random.seed(0)
        x = mx.random.normal(shape=(2, 512))
        w = mx.random.normal(shape=(512, 512))
        for mode in ["mxfp4", "mxfp8", "nvfp4"]:
            wq, s = mx.quantize(w, mode=mode)

            def mm(s, x, wq):
                return mx.quantized_matmul(x, wq, s, mode=mode).sum()

            # Should raise
            with self.assertRaises(ValueError):
                mx.grad(mm)(s, x, wq)

            rhs_indices = mx.array(0)
            with self.assertRaises(ValueError):

                def gmm(s, x, wq):
                    return mx.gather_qmm(
                        x,
                        wq,
                        s,
                        rhs_indices=rhs_indices,
                        mode=mode,
                    ).sum()

                _ds = mx.grad(gmm)(s, x, wq)

    def test_gather_qmm_global_scale(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("Not implemented for CPU")

        mx.random.seed(0)
        N, K = 128, 256

        def rel_err(got, expected):
            # Per row
            d = mx.abs(got.astype(mx.float32) - expected.astype(mx.float32))
            scale = mx.abs(expected.astype(mx.float32))
            axes = tuple(range(1, d.ndim))
            return (d.max(axis=axes) / mx.maximum(scale.max(axis=axes), 1e-20)).max()

        def quantize_experts(w):
            """One tensor scale per expert."""
            E = w.shape[0]
            gs = mx.stack([mx.abs(w[e]).max().astype(mx.float32) for e in range(E)])
            qs = [mx.quantize(w[e], mode="nvfp4", global_scale=gs[e]) for e in range(E)]
            w_hat = mx.stack(
                [
                    mx.dequantize(
                        q, sc, mode="nvfp4", global_scale=gs[e], dtype=w.dtype
                    )
                    for e, (q, sc) in enumerate(qs)
                ]
            )
            return (
                mx.stack([q for q, _ in qs]),
                mx.stack([sc for _, sc in qs]),
                gs,
                w_hat,
            )

        tests = product(
            [4, 128, 234],  # E
            [mx.float32, mx.float16, mx.bfloat16],  # dtype
            [True, False],  # transpose
            [(32, 2, False), (1, 2, False), (256, 4, True)],  # M, B, sort
        )
        for E, dtype, transpose, (M, B, sort) in tests:
            with self.subTest(E=E, dtype=dtype, transpose=transpose, M=M, B=B):
                # Each expert has a different scale, so we multiply by a factor
                # to make the experts have different magnitudes.
                factors = mx.array(
                    [[1, 2, 4, 8][e % 4] for e in range(E)], mx.float32
                ).reshape((E, 1, 1))
                wshape = (E, N, K) if transpose else (E, K, N)
                w = (mx.random.normal(wshape) * factors).astype(dtype)
                wq, s, gs, w_hat = quantize_experts(w)
                self.assertEqual(gs.shape, (E,))

                x = mx.random.normal((B, M, K)).astype(dtype)
                indices = mx.random.randint(0, E, (B,))
                if sort:
                    indices = mx.sort(indices)

                wg = w_hat[indices]
                expected = x @ (wg.swapaxes(-1, -2) if transpose else wg)
                kwargs = dict(
                    rhs_indices=indices,
                    transpose=transpose,
                    mode="nvfp4",
                    sorted_indices=sort,
                )

                out = mx.gather_qmm(x, wq, s, global_scale=gs, **kwargs)
                tol = (
                    1e-5 if dtype == mx.float32 and not mx.cuda.is_available() else 3e-2
                )
                self.assertLess(rel_err(out, expected), tol)

                # Each expert uses its own scale, not a neighbour's
                rotated = mx.concatenate([gs[1:], gs[:1]])
                wrong = mx.gather_qmm(x, wq, s, global_scale=rotated, **kwargs)
                self.assertGreater(rel_err(wrong, expected), 0.5)

        # Repeated and out-of-order experts with explicit lhs indices on the
        # M=1 vector path; each output must pick its own expert's scale. The
        # long K is the decode shape that long-K vector kernels take.
        E = 6
        for K in (K, 2048):
            with self.subTest(K=K):
                w = (mx.random.normal((E, N, K)) / K**0.5).astype(mx.bfloat16)
                wq, s, gs, w_hat = quantize_experts(w)
                indices = mx.array([3, 0, 5, 3, 1, 0], mx.uint32)
                x = (mx.random.normal((2, 1, K)) / K**0.5).astype(mx.bfloat16)
                lhs = mx.array([0, 1, 0, 1, 0, 1], mx.uint32)
                expected = x[lhs] @ w_hat[indices].swapaxes(-1, -2)
                out = mx.gather_qmm(
                    x,
                    wq,
                    s,
                    lhs_indices=lhs,
                    rhs_indices=indices,
                    mode="nvfp4",
                    global_scale=gs,
                )
                self.assertLess(rel_err(out, expected), 3e-2)

    def test_quantize_strided(self):
        N = 64
        mode = "nvfp4"
        w = mx.random.normal(shape=(N, N))
        w_q, scales = mx.quantize(w, mode="nvfp4")

        scales = mx.broadcast_to(mx.array(56, mx.uint8), scales.shape)
        w_hat = mx.dequantize(w_q, scales, mode=mode)
        expected = mx.dequantize(w_q, mx.contiguous(scales), mode=mode)
        self.assertTrue(mx.allclose(w_hat, expected))

    def test_quantized_matmul_batched_split_k(self):
        tol = 3e-2 if mx.cuda.is_available() else 1e-3
        K, N = 2048, 512
        w = mx.random.normal(shape=(K, N))
        w_q, scales, biases = mx.quantize(w, group_size=64, bits=4)
        w_hat = mx.dequantize(w_q, scales, biases, group_size=64, bits=4)

        shapes = [
            (2, K),
            (2, 1, K),
            (3, 1, K),
            (2, 1, 1, K),
        ]
        for shape in shapes:
            x = mx.random.normal(shape=shape)
            y_q = mx.quantized_matmul(
                x, w_q, scales, biases, transpose=False, group_size=64, bits=4
            )
            y_hat = x @ w_hat
            self.assertEqual(y_q.shape, y_hat.shape)
            self.assertLess((y_q - y_hat).abs().max(), tol)

    def test_qmv_unaligned_k(self):
        mx.random.seed(0)
        f32_tol = 1e-3 if mx.cuda.is_available() else 1e-4
        dts = ((mx.float32, f32_tol), (mx.float16, 5e-3), (mx.bfloat16, 2e-2))
        ns = (1, 3, 7, 8, 9, 13)
        all_bits = (1, 2, 3, 4, 5, 6, 8)[mx.cuda.is_available() :]
        ks = {1: (192, 1024, 1536), 2: (192, 256, 384, 512, 768)}
        idx = mx.array([[2, 0], [1, 2]], dtype=mx.uint32)

        def check(x_sh, w_sh, gs, bits, dt, tol, gather=False):
            x = (mx.random.normal(x_sh) / x_sh[-1] ** 0.5).astype(dt)
            w = (mx.random.normal(w_sh) / x_sh[-1] ** 0.5).astype(dt)
            wq, s, b = mx.quantize(w, group_size=gs, bits=bits)
            wh = mx.dequantize(wq, s, b, group_size=gs, bits=bits)
            if gather:
                y = mx.gather_qmm(
                    x, wq, s, b, rhs_indices=idx, group_size=gs, bits=bits
                )
                ref = x @ wh[idx].swapaxes(-1, -2)
            else:
                y = mx.quantized_matmul(x, wq, s, b, True, gs, bits)
                ref = x @ wh.swapaxes(-1, -2)
            self.assertLess((y - ref).abs().max(), tol)

        i = 0
        for b in all_bits:
            for gs in (32, 64, 128):
                for K in ks.get(b, (192, 256, 384, 768)):
                    if K % gs == 0:
                        check((1, K), (ns[i % 6], K), gs, b, *dts[(i // 6) % 3])
                        i += 1
        for dt, tol in dts:
            for N in ns:
                check((2, 192), (N, 192), 64, 4, dt, tol)
                check((3, 2, 384), (3, N, 384), 64, 3, dt, tol)
        for K, N, gs, b, (dt, tol) in (
            (192, 13, 64, 4, dts[0]),
            (384, 7, 64, 3, dts[1]),
            (512, 9, 64, 2, dts[2]),
            (1536, 8, 128, 1, dts[2]),
        ):
            if b in all_bits:
                check((2, 1, 2, K), (3, N, K), gs, b, dt, tol, gather=True)

    def test_fp_qmv_unaligned_k(self):
        mx.random.seed(0)
        f32_tol = 1e-3 if mx.cuda.is_available() else 1e-4
        tolerances = {mx.float32: f32_tol, mx.float16: 5e-3, mx.bfloat16: 2e-2}
        idx = mx.array([[2, 0], [1, 2]], dtype=mx.uint32)

        def check(mode, K, N, dtype, use_gs=False, gather=False, M=1, batch=False):
            with self.subTest(
                mode=mode,
                K=K,
                N=N,
                dtype=dtype,
                use_gs=use_gs,
                gather=gather,
                M=M,
                batch=batch,
            ):
                x_sh = (2, 1, M, K) if gather else (3, M, K) if batch else (M, K)
                w_sh = (3, N, K) if gather or batch else (N, K)
                with mx.stream(mx.cpu):
                    x = (mx.random.normal(x_sh) / K**0.5).astype(dtype)
                    w = mx.random.normal(w_sh) / K**0.5
                    gs = None
                    if mode == "fp8":
                        wq, s, wh = fp8_block_quantize(w)
                    else:
                        wq, s, wh, gs = quantize(w.astype(dtype), mode, use_gs, gather)
                    if gather:
                        wh = wh[idx]
                    ref = x.astype(wh.dtype) @ wh.swapaxes(-1, -2)
                if gather:
                    y = mx.gather_qmm(
                        x, wq, s, rhs_indices=idx, mode=mode, global_scale=gs
                    )
                else:
                    y = mx.quantized_matmul(
                        x, wq, s, transpose=True, mode=mode, global_scale=gs
                    )
                self.assertLess(
                    (y.astype(wh.dtype) - ref).abs().max(), tolerances[dtype]
                )

        def quantize(w, mode, use_gs, gather):
            if use_gs and gather:
                gs = mx.max(mx.abs(w), axis=(-2, -1)).astype(mx.float32)
                qs = [
                    mx.quantize(w[e], mode=mode, global_scale=gs[e])
                    for e in range(w.shape[0])
                ]
                wq = mx.stack([q for q, _ in qs])
                s = mx.stack([sc for _, sc in qs])
                wh = mx.stack(
                    [
                        mx.dequantize(
                            q, sc, mode=mode, global_scale=gs[e], dtype=mx.float32
                        ).astype(w.dtype)
                        for e, (q, sc) in enumerate(qs)
                    ]
                )
            else:
                gs = mx.max(mx.abs(w)).astype(mx.float32) if use_gs else None
                wq, s = mx.quantize(w, mode=mode, global_scale=gs)
                wh = mx.dequantize(
                    wq, s, mode=mode, global_scale=gs, dtype=mx.float32
                ).astype(w.dtype)
            return wq, s, wh, gs

        for mode, K, N, dtype, use_gs in (
            ("mxfp4", 192, 1, mx.float32, False),
            ("mxfp4", 256, 3, mx.float32, False),
            ("mxfp4", 384, 7, mx.float32, False),
            ("mxfp4", 768, 8, mx.float32, False),
            ("mxfp8", 192, 9, mx.float32, False),
            ("mxfp8", 384, 13, mx.float32, False),
            ("mxfp8", 640, 1, mx.float16, False),
            ("nvfp4", 192, 3, mx.float16, False),
            ("nvfp4", 256, 7, mx.float16, False),
            ("nvfp4", 768, 8, mx.float16, False),
            ("nvfp4", 64, 9, mx.float16, True),
            ("nvfp4", 128, 13, mx.float16, True),
            ("nvfp4", 192, 1, mx.bfloat16, True),
            ("nvfp4", 256, 3, mx.bfloat16, True),
            ("nvfp4", 768, 7, mx.bfloat16, True),
        ):
            check(mode, K, N, dtype, use_gs)
        for dtype in tolerances:
            for N in (1, 3, 7, 8, 9, 13):
                check("mxfp4", 192, N, dtype, batch=True)
                check("mxfp8", 384, N, dtype, batch=True)

        check("mxfp4", 192, 13, mx.float32, gather=True)
        check("mxfp4", 192, 13, mx.float16, gather=True, M=2)
        check("mxfp4", 512, 9, mx.float16, gather=True)
        check("mxfp8", 384, 7, mx.bfloat16, gather=True)
        check("nvfp4", 256, 9, mx.bfloat16, gather=True)
        if mx.default_device() != mx.cpu:
            check("nvfp4", 256, 9, mx.bfloat16, use_gs=True, gather=True)

        if not mx.cuda.is_available():
            check("fp8", 4, 1, mx.float32)
            check("fp8", 132, 1, mx.float32)
            check("fp8", 252, 7, mx.float16)
            check("fp8", 384, 127, mx.bfloat16)
            check("fp8", 132, 129, mx.float32)
            check("fp8", 640, 131, mx.bfloat16)
            check("fp8", 384, 129, mx.bfloat16, gather=True)


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
