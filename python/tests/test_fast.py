# Copyright © 2023-2026 Apple Inc.

import math
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx_tests
from mlx.nn.layers.upsample import _interpolate_separable, _linear_indices


def _upsample_ref(x, scale, align_corners):
    return _interpolate_separable(
        x.astype(mx.float32), scale, _linear_indices, align_corners
    )


def rope_orig(x, dims, traditional, base, scale, offset, freqs=None):
    N = x.shape[-2]
    dtype = x.dtype
    half_D = dims // 2
    positions = mx.arange(N, dtype=dtype)
    if isinstance(offset, mx.array) and offset.size > 1:
        expand = tuple(range(1, x.ndim - 1))
        positions = mx.expand_dims(offset, expand) + positions
    else:
        positions = offset + positions
    positions = positions * scale
    if freqs is None:
        inv_freqs = mx.exp(
            -mx.arange(0.0, half_D, dtype=dtype) * (math.log(base) / half_D)
        )
    else:
        inv_freqs = (1 / freqs).astype(x.dtype)
    theta = mx.expand_dims(positions, -1) * inv_freqs
    costheta, sintheta = mx.cos(theta), mx.sin(theta)
    if traditional:
        x1 = x[..., :dims:2]
        x2 = x[..., 1:dims:2]
        rx1 = x1 * costheta - x2 * sintheta
        rx2 = x1 * sintheta + x2 * costheta
        rx = mx.concatenate([rx1[..., None], rx2[..., None]], axis=-1)
        if dims < x.shape[-1]:
            rx = mx.reshape(rx, (*x.shape[:-1], dims))
            rx = mx.concatenate([rx, x[..., dims:]], axis=-1)
        return mx.reshape(rx, x.shape)
    else:
        x1 = x[..., : dims // 2]
        x2 = x[..., dims // 2 : dims]
        rx1 = x1 * costheta - x2 * sintheta
        rx2 = x1 * sintheta + x2 * costheta
        if dims < x.shape[-1]:
            rx = mx.concatenate([rx1, rx2, x[..., dims:]], axis=-1)
        else:
            rx = mx.concatenate([rx1, rx2], axis=-1)
        return rx


def rms_norm(x, weight, eps):
    x = x.astype(mx.float32)
    x = x * mx.rsqrt(x.square().mean(-1, keepdims=True) + eps)
    return weight * x.astype(weight.dtype)


def layer_norm(x, weight, bias, eps):
    ot = x.dtype
    x = x.astype(mx.float32)
    mean = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)
    x = (x - mean) * mx.rsqrt(var + eps)
    x = x.astype(ot)
    if weight is not None:
        x = x * weight
    if bias is not None:
        x = x + bias
    return x


class TestFast(mlx_tests.MLXTestCase):
    def test_rope(self):
        T = 4

        # Defaults: dims, dtype, base, scale, offset, traditional
        defaults = (8, mx.float32, 10000.0, 1.0, 0, False)

        # Per dtype absolute tolerance
        tolerances = {mx.float32: 1e-6, mx.float16: 1e-3, mx.bfloat16: 1e-2}

        # Test cases:
        dtypes = [mx.float32, mx.float16, mx.bfloat16]
        bases = [10000.0, 1000000.0]
        scales = [1.0, 2.0]
        offsets = [0, 3, mx.array(3)]
        traditional = [True, False]

        for traditional in [True, False]:
            dims, dtype, _, scale, offset, _ = defaults
            for base in bases:
                x = mx.random.uniform(shape=(2, T, dims)).astype(dtype)
                rx = rope_orig(x, dims, traditional, base, scale, offset)
                rx_fast = mx.fast.rope(
                    x,
                    dims,
                    traditional=traditional,
                    base=base,
                    scale=scale,
                    offset=offset,
                )
                self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])

            dims, _, base, scale, offset, _ = defaults
            for dtype in dtypes:
                x = mx.random.uniform(shape=(2, T, dims)).astype(dtype)
                rx = rope_orig(x, dims, traditional, base, scale, offset)
                rx_fast = mx.fast.rope(
                    x,
                    dims,
                    traditional=traditional,
                    base=base,
                    scale=scale,
                    offset=offset,
                )
                if dtype != mx.float32:
                    ry = rope_orig(
                        x.astype(mx.float32), dims, traditional, base, scale, offset
                    )
                    self.assertLess(mx.abs(ry - rx_fast).max(), tolerances[dtype])
                self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])

            dims, dtype, base, scale, _, _ = defaults
            for offset in offsets:
                x = mx.random.uniform(shape=(2, T, dims)).astype(dtype)
                rx = rope_orig(x, dims, traditional, base, scale, offset)
                rx_fast = mx.fast.rope(
                    x,
                    dims,
                    traditional=traditional,
                    base=base,
                    scale=scale,
                    offset=offset,
                )
                self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])

            dims, dtype, base, _, offset, _ = defaults
            for scale in scales:
                x = mx.random.uniform(shape=(2, T, dims)).astype(dtype)
                rx = rope_orig(x, dims, traditional, base, scale, offset)
                rx_fast = mx.fast.rope(
                    x,
                    dims,
                    traditional=traditional,
                    base=base,
                    scale=scale,
                    offset=offset,
                )
                self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])

        # Test transpose into rope
        dims, _, base, scale, offset, traditional = defaults
        x = mx.random.uniform(shape=(1, 1, 4, dims)).swapaxes(1, 2)
        rx = rope_orig(x, dims, traditional, base, scale, offset)
        rx_fast = mx.fast.rope(
            1.0 * x,  # multiply here to allow donation
            dims,
            traditional=traditional,
            base=base,
            scale=scale,
            offset=offset,
        )
        self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[mx.float32])

        # Test raises with integer inputs
        dims, _, base, scale, offset, traditional = defaults
        x = (mx.random.uniform(shape=(2, T, dims)) * 10).astype(mx.int32)
        with self.assertRaises(ValueError):
            mx.fast.rope(
                x, dims, traditional=traditional, base=base, scale=scale, offset=offset
            )

    @unittest.skipIf("CI" in os.environ, "Allocates too much memory for CI")
    def test_rope_large_input(self):
        dims, seq_len, batch_size, n_heads = 32, 8192, 8, 32
        base, scale, offset, traditional = 10000.0, 1.0, 0, False
        x = mx.random.normal(shape=[batch_size, seq_len, n_heads, dims]).astype(
            mx.float32
        )
        x = x.swapaxes(1, 2)
        rx_fast = mx.fast.rope(
            x, dims, traditional=traditional, base=base, scale=scale, offset=offset
        )
        ref = rope_orig(x, dims, traditional, base, scale, offset)
        self.assertLess(mx.abs(ref - rx_fast).max(), 5e-3)

    def test_rope_dims_validation(self):
        T = 4
        feature_dim = 64
        x = mx.random.uniform(shape=(1, T, feature_dim))

        # dims = 0 should raise
        with self.assertRaises(ValueError):
            mx.fast.rope(
                x, dims=0, traditional=False, base=10000.0, scale=1.0, offset=0
            )

        # negative dims should raise
        with self.assertRaises(ValueError):
            mx.fast.rope(
                x, dims=-2, traditional=False, base=10000.0, scale=1.0, offset=0
            )

        # odd dims should raise
        with self.assertRaises(ValueError):
            mx.fast.rope(
                x, dims=7, traditional=False, base=10000.0, scale=1.0, offset=0
            )

        # dims > feature_dim should raise
        with self.assertRaises(ValueError):
            mx.fast.rope(
                x, dims=128, traditional=False, base=10000.0, scale=1.0, offset=0
            )

        # valid dims should not raise
        mx.fast.rope(x, dims=32, traditional=False, base=10000.0, scale=1.0, offset=0)
        mx.fast.rope(
            x, dims=feature_dim, traditional=False, base=10000.0, scale=1.0, offset=0
        )

    def test_rope_with_freqs(self):
        mx.random.seed(0)

        # Check throws
        T = 4
        dims = 8
        x = mx.random.uniform(shape=(2, T, dims))

        with self.assertRaises(ValueError):
            freqs = mx.random.uniform(shape=(dims - 1,))
            mx.fast.rope(
                x,
                dims,
                traditional=False,
                base=None,
                scale=1.0,
                offset=0,
                freqs=freqs,
            )
        with self.assertRaises(ValueError):
            freqs = mx.random.uniform(shape=(1, dims))
            mx.fast.rope(
                x,
                dims,
                traditional=False,
                base=None,
                scale=1.0,
                offset=0,
                freqs=freqs,
            )

        freqs = mx.random.uniform(shape=(dims // 2,))

        tolerances = {mx.float32: 1e-5, mx.float16: 1e-2}
        for dtype in [mx.float32, mx.float16]:
            x_ = x.astype(dtype)
            rx = rope_orig(x_, dims, False, None, 1.0, 0, freqs)
            rx_fast = mx.fast.rope(
                x_,
                dims,
                traditional=False,
                base=None,
                scale=1.0,
                offset=0,
                freqs=freqs,
            )
            self.assertEqual(dtype, rx.dtype)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
            return

        # Test single vector
        x = mx.random.uniform(shape=(1, 1, dims))
        rx = rope_orig(x, dims, False, None, 1.0, 0, freqs)
        rx_fast = mx.fast.rope(
            x,
            dims,
            traditional=False,
            base=None,
            scale=1.0,
            offset=0,
            freqs=freqs,
        )
        self.assertLess(mx.abs(rx - rx_fast).max(), 1e-5)

        # Test grad with freqs
        def f1(x, y):
            return (rope_orig(x, dims, False, None, 1.0, 0, freqs) * y).sum()

        def f2(x, y):
            return (
                mx.fast.rope(
                    x,
                    dims,
                    traditional=False,
                    base=None,
                    scale=1.0,
                    offset=0,
                    freqs=freqs,
                )
                * y
            ).sum()

        x = mx.random.uniform(shape=(2, 4, dims))
        y = mx.random.uniform(shape=(2, 4, dims))
        g1 = mx.grad(f1)(x, y)
        g2 = mx.grad(f2)(x, y)
        self.assertLess(mx.abs(g1 - g2).max(), 1e-5)

    def test_rope_grad(self):
        D = 32
        defaults = (D, 10000.0, 1.0, 0, False)
        for dims in (D, D // 2):
            for traditional in (True, False):
                _, base, scale, offset, _ = defaults

                def f1(x, y):
                    return (
                        rope_orig(x, dims, traditional, base, scale, offset) * y
                    ).sum()

                def f2(x, y):
                    return (
                        mx.fast.rope(
                            x,
                            dims,
                            traditional=traditional,
                            base=base,
                            scale=scale,
                            offset=offset,
                        )
                        * y
                    ).sum()

                x = mx.random.uniform(shape=(2, 100, D))
                y = mx.random.uniform(shape=(2, 100, D))
                g1 = mx.grad(f1)(x, y)
                g2 = mx.grad(f2)(x, y)
                self.assertLess(mx.abs(g1 - g2).max(), 1e-5)

    def test_rope_batch(self):
        T = 4
        base = 10000.0
        scale = 1.0
        traditional = True
        batch_sizes = [3, 8, 11]
        num_heads = [1, 3, 5]
        dims = 32

        x = mx.random.uniform(shape=(8, 4, T, dims))

        offset = mx.array([1, 2, 3])
        with self.assertRaises(ValueError):
            mx.fast.rope(
                x,
                dims,
                traditional=traditional,
                base=base,
                scale=scale,
                offset=offset,
            )

        for batch_size in batch_sizes:
            for n_head in num_heads:
                x = mx.random.uniform(shape=(batch_size, n_head, T, dims))
                offset = mx.arange(batch_size)
                rx = rope_orig(x, dims, traditional, base, scale, offset)
                rx_fast = mx.fast.rope(
                    x,
                    dims,
                    traditional=traditional,
                    base=base,
                    scale=scale,
                    offset=offset,
                )
                self.assertLess(mx.abs(rx - rx_fast).max(), 1e-5)
        x = mx.random.normal(shape=(2, 6, 8, 64)).transpose(0, 2, 1, 3)
        dims = 64
        offset = 0
        rx_fast = mx.fast.rope(
            x, dims, traditional=traditional, scale=scale, base=base, offset=offset
        )
        _rx_fast_single = mx.fast.rope(
            x[0:1], dims, traditional=traditional, scale=scale, base=base, offset=offset
        )

        rx = rope_orig(x, dims, traditional, base, scale, offset)
        self.assertLess(mx.abs(rx - rx_fast).max(), 1e-5)

    def test_rope_single_batch(self):
        base = 10000.0
        scale = 1.0
        offset = 5

        for traditional in [True, False]:
            for B in [2, 4, 8]:
                for n_head in [1, 4, 7]:
                    for dims in [64, 128]:
                        x = mx.random.uniform(shape=(B, n_head, 1, dims))
                        mx.eval(x)
                        rx_fast = mx.fast.rope(
                            x,
                            dims,
                            traditional=traditional,
                            base=base,
                            scale=scale,
                            offset=offset,
                        )
                        rx = rope_orig(x, dims, traditional, base, scale, offset)
                        self.assertLess(mx.abs(rx - rx_fast).max(), 1e-5)

    def test_rope_with_large_offset(self):
        x = mx.random.normal(shape=(1, 1, 1024, 32))
        rx_fp32 = mx.fast.rope(
            x,
            32,
            traditional=False,
            scale=1.0,
            base=10000,
            offset=4000,
        )
        rx_bf16 = mx.fast.rope(
            x.astype(mx.bfloat16),
            32,
            traditional=False,
            scale=1.0,
            base=10000,
            offset=4000,
        )
        self.assertLess((rx_fp32 - rx_bf16).abs().max(), 1e-1)

    def test_rms_norm(self):
        # Per dtype absolute tolerance
        tolerances = {mx.float32: 1e-6, mx.float16: 1e-3, mx.bfloat16: 1e-2}

        dtypes = [mx.float32, mx.float16, mx.bfloat16]
        epss = [1e-3, 1e-5]
        dimss = [31, 32, 33, 256, 512]
        defaults = (mx.float32, 1e-5, 32)

        for dtype in dtypes:
            _, eps, dims = defaults
            x = mx.random.uniform(
                shape=(
                    2,
                    dims,
                )
            ).astype(dtype)
            weight = mx.random.uniform(shape=(dims,)).astype(dtype)
            rx = rms_norm(x, weight, eps)
            rx_fast = mx.fast.rms_norm(x, weight, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
            rx = rms_norm(x, mx.ones_like(weight), eps)
            rx_fast = mx.fast.rms_norm(x, None, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])

        for eps in epss:
            dtype, _, dims = defaults
            x = mx.random.uniform(shape=(2, dims)).astype(dtype)
            weight = mx.random.uniform(shape=(dims,)).astype(dtype)
            rx = rms_norm(x, weight, eps)
            rx_fast = mx.fast.rms_norm(x, weight, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
            rx = rms_norm(x, mx.ones_like(weight), eps)
            rx_fast = mx.fast.rms_norm(x, None, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])

        for dims in dimss:
            dtype, eps, _ = defaults
            x = mx.random.uniform(shape=(2, dims)).astype(dtype)
            weight = mx.random.uniform(shape=(dims,)).astype(dtype)
            rx = rms_norm(x, weight, eps)
            rx_fast = mx.fast.rms_norm(x, weight, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
            rx = rms_norm(x, mx.ones_like(weight), eps)
            rx_fast = mx.fast.rms_norm(x, None, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])

        # Test > 4096
        dims, dtype, eps = 4099, mx.float32, 1e-5
        x = mx.random.uniform(shape=(dims,)).astype(dtype)
        weight = mx.random.uniform(shape=(dims,)).astype(dtype)
        rx = rms_norm(x, weight, eps)
        rx_fast = mx.fast.rms_norm(x, weight, eps)
        self.assertLess(mx.abs(rx - rx_fast).max(), 1e-6)

        # Wrong size w raises
        with self.assertRaises(ValueError):
            x = mx.random.uniform(shape=(1, 5))
            mx.fast.rms_norm(x, mx.ones((4,)), 1e-5)

    def test_rms_norm_grad(self):
        eps = 1e-5
        tolerances = {mx.float32: 1e-5, mx.float16: 1e-2, mx.bfloat16: 8e-2}
        cases = [
            ((8, 100, 32), 1),
            ((8, 100, 256), 1),
            ((8192, 1024), 1),
            ((16384, 512), 1),
            ((3, 1025), 1),
            ((3, 1024), 2),
            ((2, 2, 8192), 1),
        ]

        def check_vjp(fast, ref, primals, cotangent, tol):
            out, grads = mx.vjp(fast, primals, [cotangent])
            ref_out, ref_grads = mx.vjp(ref, primals, [cotangent])
            for name, a, b in zip(("y", "dx", "dw"), out + grads, ref_out + ref_grads):
                atol = tol * mx.abs(b).mean().item() if name == "dw" else tol
                with self.subTest(output=name):
                    self.assertEqualArray(a, b, atol=atol, rtol=tol)

        for dtype, tol in tolerances.items():
            for shape, w_stride in cases:
                with self.subTest(dtype=dtype, shape=shape, w_stride=w_stride):
                    D = shape[-1]
                    x = mx.random.uniform(shape=shape).astype(dtype)
                    w = mx.random.uniform(shape=(D * w_stride,)).astype(dtype)
                    w = w[::w_stride]
                    g = mx.random.uniform(shape=shape).astype(dtype)
                    ones = mx.ones((D,), dtype)
                    mx.eval(x, w, g, ones)
                    check_vjp(
                        lambda x, w: mx.fast.rms_norm(x, w, eps),
                        lambda x, w: rms_norm(x, w, eps),
                        [x, w],
                        g,
                        tol,
                    )
                    check_vjp(
                        lambda x: mx.fast.rms_norm(x, None, eps),
                        lambda x: rms_norm(x, ones, eps),
                        [x],
                        g,
                        tol,
                    )

        def f1(x, w, y):
            return (rms_norm(x, w, eps) * y).sum()

        def f2(x, w, y):
            return (mx.fast.rms_norm(x, w, eps) * y).sum()

        D = 8192
        x = mx.random.uniform(shape=(2, 2, D))
        w = mx.random.uniform(shape=(D,))
        y = mx.random.uniform(shape=(2, 2, D))

        def gf(f):
            def inner(x, w, y):
                gx, gw = mx.grad(f, argnums=(0, 1))(x, w, y)
                return (gx + gw).sum()

            return inner

        gx1, gw1 = mx.grad(gf(f1), argnums=(0, 1))(x, w, y)
        gx2, gw2 = mx.grad(gf(f2), argnums=(0, 1))(x, w, y)
        self.assertLess(mx.abs(gx1 - gx2).max(), 1e-5)
        self.assertLess(mx.abs(gw1 - gw2).max() / mx.abs(gw1).mean(), 1e-5)

    def test_rms_norm_grad_shapeless(self):
        eps = 1e-5

        def loss_with_w(x, w):
            return mx.fast.rms_norm(x, w, eps).sum()

        def ref_with_w(x, w):
            return rms_norm(x, w, eps).sum()

        cgrad_w = mx.compile(mx.grad(loss_with_w, argnums=(0, 1)), shapeless=True)
        rgrad_w = mx.grad(ref_with_w, argnums=(0, 1))
        for shape in [(4, 64), (7, 64), (1, 64), (3, 129), (2, 4099)]:
            D = shape[-1]
            x = mx.random.normal(shape=shape)
            w = mx.random.normal(shape=(D,))
            mx.eval(x, w)
            gx, gw = cgrad_w(x, w)
            rx, rw = rgrad_w(x, w)
            self.assertEqual(gx.shape, x.shape)
            self.assertEqual(gw.shape, w.shape)
            self.assertTrue(mx.allclose(gx, rx, atol=1e-5, rtol=1e-5))
            self.assertTrue(mx.allclose(gw, rw, atol=1e-4, rtol=1e-4))

        def loss_no_w(x):
            return mx.fast.rms_norm(x, None, eps).sum()

        def ref_no_w(x):
            return rms_norm(x, mx.ones((x.shape[-1],), dtype=x.dtype), eps).sum()

        cgrad_no_w = mx.compile(mx.grad(loss_no_w), shapeless=True)
        rgrad_no_w = mx.grad(ref_no_w)
        for shape in [(2, 3, 64), (5, 2, 64), (3, 4, 128)]:
            x = mx.random.normal(shape=shape)
            mx.eval(x)
            gx = cgrad_no_w(x)
            rx = rgrad_no_w(x)
            self.assertEqual(gx.shape, x.shape)
            self.assertTrue(mx.allclose(gx, rx, atol=1e-5, rtol=1e-5))

    def test_cross_entropy(self):
        def cross_entropy_ref(logits, targets):
            score = mx.take_along_axis(logits, mx.expand_dims(targets, -1), -1).squeeze(
                -1
            )
            return mx.logsumexp(logits.astype(mx.float32), axis=-1) - score.astype(
                mx.float32
            )

        tolerances = {mx.float32: 1e-5, mx.float16: 3e-2, mx.bfloat16: 3e-1}
        # The fused GPU kernels accumulate in float32 for every input dtype.
        if mx.default_device() == mx.gpu:
            tolerances = {mx.float32: 1e-5, mx.float16: 1e-3, mx.bfloat16: 1e-3}

        for V in [7, 32, 128, 255, 256, 1000, 4096, 8192]:
            for dtype in [mx.float32, mx.float16, mx.bfloat16]:
                logits = (mx.random.normal(shape=(4, 7, V), scale=3.0) * 2).astype(
                    dtype
                )
                targets = mx.random.randint(0, V, shape=(4, 7))
                expected = cross_entropy_ref(logits, targets)
                out = mx.fast.cross_entropy(logits, targets)
                self.assertEqual(out.dtype, mx.float32)
                self.assertEqual(out.shape, targets.shape)
                self.assertLess(mx.abs(out - expected).max().item(), tolerances[dtype])

    def test_cross_entropy_shape_checks(self):
        logits = mx.random.normal(shape=(4, 16))
        with self.assertRaises(ValueError):
            mx.fast.cross_entropy(logits, mx.zeros((5,), mx.int32))
        with self.assertRaises(ValueError):
            # Probability targets are not supported by the fused op.
            mx.fast.cross_entropy(logits, mx.zeros((4, 16), mx.int32))
        with self.assertRaises(ValueError):
            mx.fast.cross_entropy(logits, mx.zeros((4,), mx.float32))

    def test_cross_entropy_grad(self):
        def ref(logits, targets):
            score = mx.take_along_axis(logits, mx.expand_dims(targets, -1), -1).squeeze(
                -1
            )
            return mx.logsumexp(logits, axis=-1) - score

        def f1(x, y):
            return ref(x, y).mean()

        def f2(x, y):
            return mx.fast.cross_entropy(x, y).mean()

        for V in [7, 128, 1000, 4096]:
            logits = mx.random.normal(shape=(4, 7, V), scale=2.0)
            targets = mx.random.randint(0, V, shape=(4, 7))
            g1 = mx.grad(f1, argnums=0)(logits, targets)
            g2 = mx.grad(f2, argnums=0)(logits, targets)
            self.assertEqual(g2.shape, logits.shape)
            self.assertLess(mx.abs(g1 - g2).max().item(), 1e-6)

        w = mx.random.uniform(shape=(4, 7))

        def f3(x, y):
            return (ref(x, y) * w).sum()

        def f4(x, y):
            return (mx.fast.cross_entropy(x, y) * w).sum()

        logits = mx.random.normal(shape=(4, 7, 512), scale=2.0)
        targets = mx.random.randint(0, 512, shape=(4, 7))
        g1 = mx.grad(f3, argnums=0)(logits, targets)
        g2 = mx.grad(f4, argnums=0)(logits, targets)
        self.assertEqual(g2.shape, logits.shape)
        self.assertLess(mx.abs(g1 - g2).max().item(), 1e-6)

    @unittest.skipIf(not mx.is_available(mx.gpu), "No GPU available")
    def test_cross_entropy_grad_non_contiguous(self):
        B, L, V = 32, 129, 8192
        logits = mx.random.normal(shape=(B, L, V)).astype(mx.bfloat16)
        targets = mx.random.randint(0, V, shape=(B, L))

        def f_sliced(x):
            return mx.fast.cross_entropy(x[:, :-1], targets[:, 1:]).sum()

        def f_contiguous(x):
            return mx.fast.cross_entropy(mx.contiguous(x[:, :-1]), targets[:, 1:]).sum()

        expected = mx.grad(f_contiguous)(logits)
        g = mx.grad(f_sliced)(logits)
        self.assertTrue(mx.array_equal(g, expected))

    def test_layer_norm_dim_check(self):
        with self.assertRaises(ValueError):
            weight = mx.ones((129,))
            x = mx.random.randint(low=0, high=10, shape=(4, 128))
            mx.fast.layer_norm(x, weight, None, 1e-3)

        with self.assertRaises(ValueError):
            bias = mx.ones((129,))
            x = mx.random.randint(low=0, high=10, shape=(4, 128))
            mx.fast.layer_norm(x, None, bias, 1e-3)

    def test_layer_norm(self):
        # Per dtype absolute tolerance
        tolerances = {mx.float32: 1e-5, mx.float16: 5e-3, mx.bfloat16: 5e-2}

        dtypes = [mx.float32, mx.float16, mx.bfloat16]
        epss = [1e-3, 1e-5]
        dimss = [31, 32, 33]
        defaults = (mx.float32, 1e-5, 32)

        for dtype in dtypes:
            _, eps, dims = defaults
            x = mx.random.uniform(
                shape=(
                    2,
                    dims,
                )
            ).astype(dtype)
            weight = mx.random.uniform(shape=(dims,)).astype(dtype)
            bias = mx.random.uniform(shape=(dims,)).astype(dtype)
            rx = layer_norm(x, weight, bias, eps)
            rx_fast = mx.fast.layer_norm(x, weight, bias, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
            rx = layer_norm(x, weight, None, eps)
            rx_fast = mx.fast.layer_norm(x, weight, None, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
            rx = layer_norm(x, None, bias, eps)
            rx_fast = mx.fast.layer_norm(x, None, bias, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
            rx = layer_norm(x, None, None, eps)
            rx_fast = mx.fast.layer_norm(x, None, None, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])

        for eps in epss:
            dtype, _, dims = defaults
            x = mx.random.uniform(shape=(2, dims)).astype(dtype)
            weight = mx.random.uniform(shape=(dims,)).astype(dtype)
            bias = mx.random.uniform(shape=(dims,)).astype(dtype)
            rx = layer_norm(x, weight, bias, eps)
            rx_fast = mx.fast.layer_norm(x, weight, bias, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
            rx = layer_norm(x, weight, None, eps)
            rx_fast = mx.fast.layer_norm(x, weight, None, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
            rx = layer_norm(x, None, bias, eps)
            rx_fast = mx.fast.layer_norm(x, None, bias, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
            rx = layer_norm(x, None, None, eps)
            rx_fast = mx.fast.layer_norm(x, None, None, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])

        for dims in dimss:
            dtype, eps, _ = defaults
            x = mx.random.uniform(shape=(2, dims)).astype(dtype)
            weight = mx.random.uniform(shape=(dims,)).astype(dtype)
            bias = mx.random.uniform(shape=(dims,)).astype(dtype)
            rx = layer_norm(x, weight, bias, eps)
            rx_fast = mx.fast.layer_norm(x, weight, bias, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
            rx = layer_norm(x, weight, None, eps)
            rx_fast = mx.fast.layer_norm(x, weight, None, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
            rx = layer_norm(x, None, bias, eps)
            rx_fast = mx.fast.layer_norm(x, None, bias, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
            rx = layer_norm(x, None, None, eps)
            rx_fast = mx.fast.layer_norm(x, None, None, eps)
            self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])

        # Test > 4096
        dims, dtype, eps = 4099, mx.float32, 1e-5
        x = mx.random.uniform(shape=(dims,)).astype(dtype)
        weight = mx.random.uniform(shape=(dims,)).astype(dtype)
        bias = mx.random.uniform(shape=(dims,)).astype(dtype)
        rx = layer_norm(x, weight, bias, eps)
        rx_fast = mx.fast.layer_norm(x, weight, bias, eps)
        self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
        rx = layer_norm(x, weight, None, eps)
        rx_fast = mx.fast.layer_norm(x, weight, None, eps)
        self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
        rx = layer_norm(x, None, bias, eps)
        rx_fast = mx.fast.layer_norm(x, None, bias, eps)
        self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])
        rx = layer_norm(x, None, None, eps)
        rx_fast = mx.fast.layer_norm(x, None, None, eps)
        self.assertLess(mx.abs(rx - rx_fast).max(), tolerances[dtype])

    def test_slice_into_layer_norm(self):
        eps = 1e-5
        x = mx.random.uniform(shape=(8, 100, 128))[:, 99:]
        rx_fast = mx.fast.layer_norm(x, weight=None, bias=None, eps=eps)
        rx = layer_norm(x, None, None, eps)
        self.assertLess(mx.abs(rx - rx_fast).max(), 1e-4)

    def test_layer_norm_grad(self):
        eps = 1e-5
        tolerances = {mx.float32: 5e-5, mx.float16: 1e-2, mx.bfloat16: 8e-2}
        shapes = [
            (8, 100, 32),
            (3, 33),
            (3, 36),
            (3, 128),
            (3, 1024),
            (3, 1025),
            (3, 4096),
            (8, 100, 8192),
        ]
        for dtype, tol in tolerances.items():
            for shape in shapes:
                with self.subTest(dtype=dtype, shape=shape):
                    D = shape[-1]
                    x = mx.random.uniform(shape=shape).astype(dtype)
                    w = mx.random.uniform(shape=(D,)).astype(dtype)
                    b = mx.random.uniform(shape=(D,)).astype(dtype)
                    g = mx.random.uniform(shape=shape).astype(dtype)
                    mx.eval(x, w, b, g)
                    out, grads = mx.vjp(
                        lambda x, w, b: mx.fast.layer_norm(x, w, b, eps),
                        [x, w, b],
                        [g],
                    )
                    ref_out, ref_grads = mx.vjp(
                        lambda x, w, b: layer_norm(x, w, b, eps),
                        [x, w, b],
                        [g],
                    )
                    for name, a, r in zip(
                        ("y", "dx", "dw", "db"), out + grads, ref_out + ref_grads
                    ):
                        atol = (
                            tol * mx.abs(r).mean().item()
                            if name in ("dw", "db")
                            else tol
                        )
                        with self.subTest(output=name):
                            self.assertEqualArray(a, r, atol=atol, rtol=tol)

        def f1(x, w, b, y):
            return (layer_norm(x, w, b, eps) * y).sum()

        def f2(x, w, b, y):
            return (mx.fast.layer_norm(x, w, b, eps) * y).sum()

        D = 8192
        x = mx.random.uniform(shape=(8, 100, D))
        w = mx.random.uniform(shape=(D,))
        b = mx.random.uniform(shape=(D,))
        y = mx.random.uniform(shape=(8, 100, D))

        def gf(f):
            def inner(x, w, b, y):
                gx, gw, gb = mx.grad(f, argnums=(0, 1, 2))(x, w, b, y)
                return ((gx + gw + gb) * y).sum()

            return inner

        gx1, gw1, gb1 = mx.grad(gf(f1), argnums=(0, 1, 2))(x, w, b, y)
        gx2, gw2, gb2 = mx.grad(gf(f2), argnums=(0, 1, 2))(x, w, b, y)
        self.assertLess(mx.abs(gx1 - gx2).max() / mx.abs(gx1).mean(), 5e-5)
        self.assertLess(mx.abs(gw1 - gw2).max() / mx.abs(gw1).mean(), 5e-5)
        self.assertLess(mx.abs(gb1).max(), 1e-9)
        self.assertLess(mx.abs(gb2).max(), 1e-9)

    def test_layer_norm_grad_no_bias(self):
        # Second-order gradient through layer_norm with weight but no bias.
        # Regression test: the VJP fallback had zeros_like(w) instead of
        # zeros_like(b) for the bias placeholder gradient, causing a shape
        # mismatch that crashes on higher-order differentiation.
        D = 8
        eps = 1e-5
        x = mx.random.uniform(shape=(2, 4, D))
        w = mx.random.uniform(shape=(D,))
        y = mx.random.uniform(shape=(2, 4, D))
        mx.eval(x, w, y)

        def f_ref(x, w, y):
            return (layer_norm(x, w, None, eps) * y).sum()

        def f_fast(x, w, y):
            return (mx.fast.layer_norm(x, w, None, eps) * y).sum()

        # First order should match reference
        gx1, gw1 = mx.grad(f_ref, argnums=(0, 1))(x, w, y)
        gx2, gw2 = mx.grad(f_fast, argnums=(0, 1))(x, w, y)
        self.assertLess(mx.abs(gx1 - gx2).max(), 1e-5)
        self.assertLess(mx.abs(gw1 - gw2).max() / mx.abs(gw1).mean(), 1e-5)

        # Second order — this crashes without the fix due to shape mismatch
        # in the bias placeholder gradient: zeros_like(w) shape (D,) vs
        # expected zeros_like(b) shape ()
        def gf(f):
            def inner(x, w, y):
                gx, gw = mx.grad(f, argnums=(0, 1))(x, w, y)
                return ((gx + gw) * y).sum()

            return inner

        gx1, gw1 = mx.grad(gf(f_ref), argnums=(0, 1))(x, w, y)
        gx2, gw2 = mx.grad(gf(f_fast), argnums=(0, 1))(x, w, y)
        self.assertLess(mx.abs(gx1 - gx2).max() / mx.abs(gx1).mean(), 5e-5)
        self.assertLess(mx.abs(gw1 - gw2).max() / mx.abs(gw1).mean(), 5e-5)

    def test_layer_norm_grad_no_params(self):
        eps = 1e-5

        def f1(x):
            return layer_norm(x, None, None, eps).sum()

        def f2(x):
            return mx.fast.layer_norm(x, None, None, eps).sum()

        x = mx.random.normal(shape=(2, 2, 8))
        mx.eval(x)

        gx1 = mx.grad(f1)(x)
        gx2 = mx.grad(f2)(x)
        self.assertTrue(mx.allclose(gx1, gx2, atol=1e-6))

    def test_layer_norm_grad_params(self):
        eps = 1e-5

        def f1(params, x):
            return (layer_norm(x, params[0], params[1], eps)).sum()

        def f2(params, x):
            return (mx.fast.layer_norm(x, params[0], params[1], eps)).sum()

        w = mx.ones((8,))
        b = mx.zeros((8,))
        x = mx.random.normal(shape=(2, 2, 8))
        mx.eval(x, w, b)

        gw1, gb1 = mx.grad(f1)((w, b), x)
        gw2, gb2 = mx.grad(f2)((w, b), x)
        self.assertLess(mx.abs(gw1 - gw2).max() / mx.abs(gw1).mean(), 1e-5)
        self.assertLess(mx.abs(gb1 - gb2).max() / mx.abs(gb1).mean(), 1e-5)

    def test_layer_norm_grad_shapeless(self):
        eps = 1e-5

        def loss_wb(x, w, b):
            return mx.fast.layer_norm(x, w, b, eps).sum()

        def ref_wb(x, w, b):
            return layer_norm(x, w, b, eps).sum()

        cgrad_wb = mx.compile(mx.grad(loss_wb, argnums=(0, 1, 2)), shapeless=True)
        rgrad_wb = mx.grad(ref_wb, argnums=(0, 1, 2))
        for shape in [(4, 64), (7, 64), (1, 64), (2, 128), (2, 8196)]:
            D = shape[-1]
            x = mx.random.normal(shape=shape)
            w = mx.random.normal(shape=(D,))
            b = mx.random.normal(shape=(D,))
            mx.eval(x, w, b)
            gx, gw, gb = cgrad_wb(x, w, b)
            rx, rw, rb = rgrad_wb(x, w, b)
            self.assertEqual(gx.shape, x.shape)
            self.assertEqual(gw.shape, w.shape)
            self.assertEqual(gb.shape, b.shape)
            self.assertTrue(mx.allclose(gx, rx, atol=1e-4, rtol=1e-4))
            self.assertTrue(mx.allclose(gw, rw, atol=1e-4, rtol=1e-4))
            self.assertTrue(mx.allclose(gb, rb, atol=1e-4, rtol=1e-4))

        cgrad_w = mx.compile(
            mx.grad(
                lambda x, w: mx.fast.layer_norm(x, w, None, eps).sum(),
                argnums=(0, 1),
            ),
            shapeless=True,
        )
        rgrad_w = mx.grad(
            lambda x, w: layer_norm(x, w, None, eps).sum(), argnums=(0, 1)
        )
        cgrad_b = mx.compile(
            mx.grad(
                lambda x, b: mx.fast.layer_norm(x, None, b, eps).sum(),
                argnums=(0, 1),
            ),
            shapeless=True,
        )
        rgrad_b = mx.grad(
            lambda x, b: layer_norm(x, None, b, eps).sum(), argnums=(0, 1)
        )
        cgrad_none = mx.compile(
            mx.grad(lambda x: mx.fast.layer_norm(x, None, None, eps).sum()),
            shapeless=True,
        )
        rgrad_none = mx.grad(lambda x: layer_norm(x, None, None, eps).sum())

        for shape in [(2, 4, 32), (5, 3, 64)]:
            D = shape[-1]
            x = mx.random.normal(shape=shape)
            w = mx.random.normal(shape=(D,))
            b = mx.random.normal(shape=(D,))
            mx.eval(x, w, b)

            gx, gw = cgrad_w(x, w)
            rx, rw = rgrad_w(x, w)
            self.assertTrue(mx.allclose(gx, rx, atol=1e-4, rtol=1e-4))
            self.assertTrue(mx.allclose(gw, rw, atol=1e-4, rtol=1e-4))

            gx, gb = cgrad_b(x, b)
            rx, rb = rgrad_b(x, b)
            self.assertTrue(mx.allclose(gx, rx, atol=1e-4, rtol=1e-4))
            self.assertTrue(mx.allclose(gb, rb, atol=1e-4, rtol=1e-4))

            gx = cgrad_none(x)
            rx = rgrad_none(x)
            self.assertTrue(mx.allclose(gx, rx, atol=1e-4, rtol=1e-4))

    def test_fast_transforms(self):
        x = mx.random.uniform(shape=(2, 2, 8))

        defaults = (8, False, 10000.0, 1.0, 0)
        dims, traditional, base, scale, offset = defaults

        # VJP
        _, vjp_out = mx.vjp(lambda x: rope_orig(x, *defaults), (x,), (mx.ones_like(x),))
        _, vjp_fast_out = mx.vjp(
            lambda x: mx.fast.rope(
                x, dims, traditional=traditional, base=base, scale=scale, offset=offset
            ),
            (x,),
            (mx.ones_like(x),),
        )
        self.assertTrue(mx.allclose(vjp_out[0], vjp_fast_out[0]))

        # JVP
        _, jvp_out = mx.jvp(lambda x: rope_orig(x, *defaults), (x,), (mx.ones_like(x),))
        _, jvp_fast_out = mx.jvp(
            lambda x: mx.fast.rope(
                x, dims, traditional=traditional, base=base, scale=scale, offset=offset
            ),
            (x,),
            (mx.ones_like(x),),
        )
        self.assertTrue(mx.allclose(jvp_out[0], jvp_fast_out[0]))

        # VMAP
        x = mx.random.uniform(shape=(2, 2, 2, 8))
        vmap_out = mx.vmap(lambda x: rope_orig(x, *defaults))(x)
        vmap_fast_out = mx.vmap(
            lambda x: mx.fast.rope(
                x, dims, traditional=traditional, base=base, scale=scale, offset=offset
            )
        )(x)
        self.assertTrue(mx.allclose(vmap_out, vmap_fast_out))

    @unittest.skipIf(not mx.is_available(mx.gpu), "No GPU available")
    def test_custom_kernel_basic(self):
        if mx.metal.is_available():
            source = """
                uint elem = thread_position_in_grid.x;
                out1[elem] = a[elem];
            """
            custom_kernel = mx.fast.metal_kernel
        elif mx.cuda.is_available():
            source = """
                auto elem = cooperative_groups::this_grid().thread_rank();
                out1[elem] = a[elem];
            """
            custom_kernel = mx.fast.cuda_kernel

        mx.random.seed(7)
        a = mx.random.normal(shape=(2, 2))
        kernel = custom_kernel(
            name="basic",
            input_names=["a"],
            output_names=["out1"],
            source=source,
        )
        out = kernel(
            inputs=[a],
            grid=(4, 1, 1),
            threadgroup=(2, 1, 1),
            output_shapes=[(2, 2)],
            output_dtypes=[mx.float32],
            stream=mx.gpu,
        )
        self.assertTrue(mx.allclose(out[0], a))

    @unittest.skipIf(not mx.is_available(mx.gpu), "No GPU available")
    def test_custom_kernel_args(self):
        if mx.metal.is_available():
            source = """
                uint elem = thread_position_in_grid.x;
                T tmp = a[0];
                if (e) {
                    out1[elem] = a[1] + b[2] + c[3] + d + f;
                } else {
                    out1[elem] = 1;
                }
                out2[elem] = a[1] + b[2] + c[1] - d;
            """
            custom_kernel = mx.fast.metal_kernel
        elif mx.cuda.is_available():
            source = """
                auto elem = cooperative_groups::this_grid().thread_rank();
                T tmp = a[0];
                if (e) {
                    out1[elem] = a[1] + b[2] + static_cast<float>(c[3]) + d[0] + f;
                } else {
                    out1[elem] = 1;
                }
                out2[elem] = a[1] + b[2] + static_cast<float>(c[1]) - d[0];
            """
            custom_kernel = mx.fast.cuda_kernel

        mx.random.seed(7)
        a = mx.random.normal(shape=(3, 6))
        c = mx.random.normal(shape=(2, 2)).astype(mx.bfloat16)

        kernel = custom_kernel(
            name="arg_test",
            input_names=["a", "b", "c", "d"],
            output_names=["out1", "out2"],
            source=source,
        )
        out = kernel(
            inputs=[
                a,
                mx.array([3, 4, 5]),
                c,
                7.3,
            ],
            template=[
                ("e", True),
                ("f", 3),
                ("T", mx.float16),
            ],
            grid=(6, 1, 1),
            threadgroup=(2, 1, 1),
            output_shapes=[(3, 2), (3, 2)],
            output_dtypes=[mx.float32, mx.int32],
            stream=mx.gpu,
        )

        self.assertTrue(mx.allclose(out[0], mx.full((3, 2), 14.0484)))
        self.assertTrue(mx.allclose(out[1], mx.full((3, 2), -2, dtype=mx.int32)))

    @unittest.skipIf(not mx.is_available(mx.gpu), "No GPU available")
    def test_custom_kernel_strides(self):
        if mx.metal.is_available():
            source = """
                uint elem = thread_position_in_grid.x;
                uint loc = elem_to_loc(elem, inp_shape, inp_strides, inp_ndim);
                T tmp = inp[loc];
                out[elem] = metal::precise::exp(tmp) * threads_per_simdgroup;
            """
            source_contig = """
                uint elem = thread_position_in_grid.x;
                T tmp = inp[elem];
                out[elem] = metal::precise::exp(tmp) * threads_per_simdgroup;
            """
            custom_kernel = mx.fast.metal_kernel
        elif mx.cuda.is_available():
            source = """
                auto elem = cooperative_groups::this_grid().thread_rank();
                auto loc = elem_to_loc(
                    elem, inp_shape.data(), inp_strides.data(), inp_ndim);
                T tmp = inp[loc];
                out[elem] = exp(tmp) * WARP_SIZE;
            """
            source_contig = """
                auto elem = cooperative_groups::this_grid().thread_rank();
                T tmp = inp[elem];
                out[elem] = exp(tmp) * WARP_SIZE;
            """
            custom_kernel = mx.fast.cuda_kernel

        mx.random.seed(7)
        a = mx.random.normal(shape=(3, 6))

        # non contiguous
        a = mx.tile(a[::2], [4, 1])

        for contig in [True, False]:
            kernel = custom_kernel(
                name="myexp" + str(contig),
                input_names=["inp"],
                output_names=["out"],
                source=source_contig if contig else source,
                ensure_row_contiguous=contig,
            )
            outputs = kernel(
                inputs=[a],
                template=[("T", mx.float32)],
                grid=(a.size, 1, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[a.shape],
                output_dtypes=[a.dtype],
                stream=mx.gpu,
            )
            self.assertTrue(mx.allclose(mx.exp(a) * 32, outputs[0]))

    @unittest.skipIf(not mx.is_available(mx.gpu), "No GPU available")
    def test_custom_kernel_helper(self):
        if mx.metal.is_available():
            header = """
            template <typename T>
            T do_exp(T x) {
                return metal::precise::exp(x);
            }
            """
            source = """
                uint elem = thread_position_in_grid.x;
                out1[elem] = do_exp(a[elem]);
            """
            custom_kernel = mx.fast.metal_kernel
        elif mx.cuda.is_available():
            header = """
            template <typename T>
            __device__ T do_exp(T x) {
                return exp(x);
            }
            """
            source = """
                auto elem = cooperative_groups::this_grid().thread_rank();
                out1[elem] = do_exp(a[elem]);
            """
            custom_kernel = mx.fast.cuda_kernel

        mx.random.seed(7)
        a = mx.random.normal(shape=(2, 2))
        kernel = custom_kernel(
            name="helper",
            input_names=["a"],
            output_names=["out1"],
            header=header,
            source=source,
        )
        out = kernel(
            inputs=[a],
            grid=(4, 1, 1),
            threadgroup=(2, 1, 1),
            output_shapes=[(2, 2)],
            output_dtypes=[mx.float32],
            stream=mx.gpu,
        )
        self.assertTrue(mx.allclose(out[0], mx.exp(a)))

    @unittest.skipIf(not mx.is_available(mx.gpu), "No GPU available")
    def test_custom_kernel_attributes(self):
        if mx.metal.is_available():
            source = "out[0] = threads_per_threadgroup.x;"
            custom_kernel = mx.fast.metal_kernel
        elif mx.cuda.is_available():
            source = "out[0] = blockDim.x;"
            custom_kernel = mx.fast.cuda_kernel

        a = mx.zeros(shape=(1, 1))
        kernel = custom_kernel(
            name="test_fun",
            input_names=["a"],
            output_names=["out"],
            source=source,
        )
        out = kernel(
            inputs=[a],
            grid=(2, 1, 1),
            threadgroup=(2, 1, 1),
            output_shapes=[(1, 1)],
            output_dtypes=[mx.uint32],
            stream=mx.gpu,
        )[0]
        self.assertEqual(out.item(), 2)

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_custom_kernel_caching(self):
        def call_kernel(a: mx.array, source):
            kernel = mx.fast.metal_kernel(
                name="my_kernel",
                input_names=["inp"],
                output_names=["out"],
                source=source,
            )
            return kernel(
                inputs=[a],
                grid=(a.size, 1, 1),
                threadgroup=(a.size, 1, 1),
                output_shapes=[a.shape],
                output_dtypes=[a.dtype],
                stream=mx.gpu,
            )[0]

        a = mx.random.normal(shape=(32,))

        source = """
            uint elem = thread_position_in_grid.x;
            out[elem] = 0.0;
        """

        out = call_kernel(a, source)
        self.assertTrue(mx.array_equal(out, mx.zeros_like(out)))

        source = """
            uint elem = thread_position_in_grid.x;
            out[elem] = 1.0;
        """
        out = call_kernel(a, source)
        self.assertTrue(mx.array_equal(out, mx.ones_like(out)))

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_custom_kernel_same_name_different_source_one_eval(self):
        # Regression test for #3832: two kernels sharing a name but with
        # different sources, dispatched in a SINGLE eval batch, must each run
        # their own compiled code instead of silently reusing the first's.
        def call_kernel(a, source):
            kernel = mx.fast.metal_kernel(
                name="dup_name",
                input_names=["inp"],
                output_names=["out"],
                source=source,
            )
            return kernel(
                inputs=[a],
                grid=(a.size, 1, 1),
                threadgroup=(a.size, 1, 1),
                output_shapes=[a.shape],
                output_dtypes=[a.dtype],
                stream=mx.gpu,
            )[0]

        a = mx.arange(32, dtype=mx.float32)
        out_a = call_kernel(
            a, "uint e = thread_position_in_grid.x; out[e] = inp[e] * 2.0f;"
        )
        out_b = call_kernel(
            a, "uint e = thread_position_in_grid.x; out[e] = inp[e] + 100.0f;"
        )
        mx.eval(out_a, out_b)  # one batch — the reported failure case
        self.assertTrue(mx.array_equal(out_a, a * 2.0))
        self.assertTrue(mx.array_equal(out_b, a + 100.0))

    @unittest.skipIf(not mx.cuda.is_available(), "CUDA is not available")
    def test_custom_kernel_cuda_same_name_different_source(self):
        # The CUDA module cache was keyed on the kernel name alone, so the
        # second kernel here silently ran the first one's code. Metal had the
        # same bug, fixed in #3833.
        def call_kernel(a, source):
            kernel = mx.fast.cuda_kernel(
                name="dup_name",
                input_names=["inp"],
                output_names=["out"],
                source=source,
            )
            return kernel(
                inputs=[a],
                grid=(a.size, 1, 1),
                threadgroup=(a.size, 1, 1),
                output_shapes=[a.shape],
                output_dtypes=[a.dtype],
                stream=mx.gpu,
            )[0]

        a = mx.arange(32, dtype=mx.float32)
        elem = "auto e = cooperative_groups::this_grid().thread_rank();"
        out_a = call_kernel(a, f"{elem} out[e] = inp[e] * 2.0f;")
        out_b = call_kernel(a, f"{elem} out[e] = inp[e] + 100.0f;")
        mx.eval(out_a, out_b)
        self.assertTrue(mx.array_equal(out_a, a * 2.0))
        self.assertTrue(mx.array_equal(out_b, a + 100.0))

    @unittest.skipIf(not mx.cuda.is_available(), "CUDA is not available")
    def test_custom_kernel_cuda_disk_cache(self):
        code = textwrap.dedent(
            r"""
            import sys
            import mlx.core as mx

            def check_kernel(name="disk_cache", factor=1):
                kernel = mx.fast.cuda_kernel(
                    name=name, input_names=["inp"], output_names=["out"],
                    header='#include "' + sys.argv[1] + '"\n',
                    source=("auto i = threadIdx.x; "
                            f"out[i] = inp[i] * CACHE_VALUE * {factor};"),
                )
                a = mx.array(list(range(32)), dtype=mx.float32)
                out = kernel(
                    inputs=[a], output_shapes=[a.shape], output_dtypes=[a.dtype],
                    grid=(32, 1, 1), threadgroup=(32, 1, 1), stream=mx.gpu,
                )[0]
                assert out.tolist() == [i * 2.0 * factor for i in range(32)]
            """
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            header = root / "cache_value.h"
            header.write_text("#define CACHE_VALUE 2.0f\n")
            cache = root / "ptx_\U0001f4be"
            env = dict(
                os.environ,
                MLX_PTX_CACHE_DIR=str(cache),
                MLX_CUDA_CACHE_CUSTOM_KERNELS="1",
            )

            def command(call="check_kernel()"):
                return [sys.executable, "-c", code + call, header.as_posix()]

            # Each disk-cache check starts with an empty in-memory JIT cache.
            def run(call="check_kernel()"):
                result = subprocess.run(
                    command(call),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=90,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

            run(
                textwrap.dedent(
                    """
                    with mx.config.scoped_update(MLX_CUDA_CACHE_CUSTOM_KERNELS=0):
                        check_kernel("no_cache")
                    with mx.config.scoped_update(MLX_CUDA_CACHE_CUSTOM_KERNELS=1):
                        check_kernel()
                    """
                )
            )
            files = list(cache.rglob("custom_kernel*.ptx"))
            self.assertEqual(len(files), 1)

            # The same kernel name with a different source gets its own entry.
            run("check_kernel(factor=2)")
            self.assertEqual(len(list(cache.rglob("custom_kernel*.ptx"))), 2)

            # A cache hit must work without compiling the external header again.
            header.write_text("#error Cache entry was not reused\n")
            run()

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_custom_metal_kernel_math_mode(self):
        with self.assertRaises(ValueError):
            mx.fast.metal_kernel(
                name="invalid_math_mode",
                input_names=["inp"],
                output_names=["out"],
                source="out[0] = inp[0];",
                compile_options={"math_mode": "precise"},
            )

        with self.assertRaises(ValueError):
            mx.fast.metal_kernel(
                name="invalid_compile_options",
                input_names=["inp"],
                output_names=["out"],
                source="out[0] = inp[0];",
                compile_options={"unknown": "value"},
            )

        # Numerical special cases such as exp(-inf) can agree between math
        # modes, so they don't reliably detect whether the mode was applied.
        # Branch on the compiler's __FAST_MATH__ macro instead: it is defined
        # only when fast math is enabled, so the test fails if the selected
        # math mode is not forwarded to the Metal compiler.
        source = """
            uint elem = thread_position_in_grid.x;
            #if defined(__FAST_MATH__) && __FAST_MATH__
            out[elem] = 1.0f;
            #else
            out[elem] = 0.0f;
            #endif
        """

        a = mx.zeros((4,), dtype=mx.float32)
        expected = {
            "safe": mx.zeros_like(a),
            "fast": mx.ones_like(a),
        }

        # Reuse the same kernel name across modes so the library cache is forced
        # to rebuild when the math mode changes, guarding against a stale build
        # being returned for a different mode.
        for mode, expected_out in expected.items():
            kernel = mx.fast.metal_kernel(
                name="math_mode",
                input_names=["inp"],
                output_names=["out"],
                source=source,
                compile_options={"math_mode": mode},
            )
            out = kernel(
                inputs=[a],
                grid=(a.size, 1, 1),
                threadgroup=(a.size, 1, 1),
                output_shapes=[a.shape],
                output_dtypes=[a.dtype],
                stream=mx.gpu,
            )[0]
            self.assertTrue(mx.array_equal(out, expected_out))

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_custom_kernel_mixed_dtypes(self):
        # Calling the same kernel with different input dtypes in a single
        # graph should not invalidate pipeline states that are still in use
        # by an uncommitted command buffer
        kernel = mx.fast.metal_kernel(
            name="mixed_dtypes",
            input_names=["inp"],
            output_names=["out"],
            source="""
                uint elem = thread_position_in_grid.x;
                out[elem] = inp[elem] + inp[elem];
            """,
        )

        def call_kernel(a: mx.array):
            return kernel(
                inputs=[a],
                grid=(a.size, 1, 1),
                threadgroup=(a.size, 1, 1),
                output_shapes=[a.shape],
                output_dtypes=[a.dtype],
                stream=mx.gpu,
            )[0]

        a = mx.full((32,), 1.5, dtype=mx.float16)
        b = mx.full((32,), 2.5, dtype=mx.float32)
        out = call_kernel(a).astype(mx.float32) + call_kernel(b)
        self.assertTrue(mx.allclose(out, mx.full((32,), 8.0)))

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_custom_metal_kernel_negative_template_int(self):
        # Negative int template values used to produce a '-' in the generated
        # kernel name (via make_template_hash), which fails Metal compilation
        # (#4579).
        kernel = mx.fast.metal_kernel(
            name="negtmpl",
            input_names=["inp"],
            output_names=["out"],
            source="out[thread_position_in_grid.x] = T(V);",
        )
        (out,) = kernel(
            inputs=[mx.zeros((4,), dtype=mx.int32)],
            template=[("T", mx.int32), ("V", -1)],
            grid=(4, 1, 1),
            threadgroup=(4, 1, 1),
            output_shapes=[(4,)],
            output_dtypes=[mx.int32],
        )
        mx.eval(out)
        self.assertEqual(out.tolist(), [-1, -1, -1, -1])

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_custom_kernel_template_args_one_object(self):
        # An int 1 and a bool true template argument give the same kernel name
        # but a different signature, which sizeof(S) exposes. Calling them in
        # alternation on one kernel object must run the right source each time.
        kernel = mx.fast.metal_kernel(
            name="template_args",
            input_names=["inp"],
            output_names=["out"],
            source="""
                uint elem = thread_position_in_grid.x;
                out[elem] = inp[elem] * S + sizeof(S);
            """,
        )

        a = mx.arange(32, dtype=mx.float32)
        cases = [(3, a * 3 + 4), (1, a + 4), (True, a + 1)]
        for _ in range(2):
            for s, expected in cases:
                (out,) = kernel(
                    inputs=[a],
                    template=[("S", s)],
                    grid=(a.size, 1, 1),
                    threadgroup=(a.size, 1, 1),
                    output_shapes=[a.shape],
                    output_dtypes=[a.dtype],
                    stream=mx.gpu,
                )
                self.assertTrue(mx.array_equal(out, expected))

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_custom_function_metal_kernel_vmap_jvp(self):
        kernel = mx.fast.metal_kernel(
            name="double_it",
            input_names=["inp"],
            output_names=["out"],
            source="out[thread_position_in_grid.x] = "
            + "inp[thread_position_in_grid.x] * 2.0f;",
        )

        def body(a):
            (o,) = kernel(
                inputs=[a],
                grid=(a.size, 1, 1),
                threadgroup=(a.size, 1, 1),
                output_shapes=[a.shape],
                output_dtypes=[a.dtype],
            )
            return o

        @mx.custom_function
        def f(a):
            return body(a)

        @f.vjp
        def f_vjp(primals, cotangent, output):
            return body(cotangent)

        @f.jvp
        def f_jvp(primals, tangents):
            return body(tangents)

        @f.vmap
        def f_vmap(inputs, axes):
            return body(inputs), axes

        x = mx.ones((8,))
        grad_out = mx.grad(lambda a: mx.sum(f(a)))(x)
        self.assertTrue(mx.allclose(grad_out, mx.full((8,), 2.0)))

        _, jvp_out = mx.jvp(f, [x], [x])
        self.assertTrue(mx.allclose(jvp_out[0], mx.full((8,), 2.0)))

        vmap_out = mx.vmap(f)(mx.ones((4, 8)))
        self.assertEqual(vmap_out.shape, (4, 8))
        self.assertTrue(mx.allclose(vmap_out, mx.full((4, 8), 2.0)))

    def _upsample_devices(self):
        devices = [mx.cpu]
        if mx.metal.is_available():
            devices = [mx.gpu, mx.cpu]
        return devices

    def test_upsample_bilinear_forward(self):
        scales = [
            (2.0, 2.0),
            (4.0, 4.0),
            (1.5, 1.5),
            (3.0, 3.0),
            (0.5, 0.5),
            (0.25, 0.25),
            (2.0, 3.0),
        ]
        dtypes = [(mx.float32, 1e-5), (mx.float16, 2e-2), (mx.bfloat16, 6e-2)]
        for dev in self._upsample_devices():
            with mx.stream(dev):
                for scale in scales:
                    for align_corners in (False, True):
                        for B in (1, 2):
                            for C in (1, 4, 32):
                                x = mx.random.uniform(shape=(B, 7, 5, C))
                                for dtype, atol in dtypes:
                                    xd = x.astype(dtype)
                                    out = mx.fast.upsample_bilinear(
                                        xd, scale, align_corners
                                    )
                                    ref = _upsample_ref(xd, scale, align_corners)
                                    self.assertEqual(out.dtype, dtype)
                                    self.assertTrue(
                                        mx.allclose(
                                            out.astype(mx.float32),
                                            ref.astype(mx.float32),
                                            atol=atol,
                                        )
                                    )

    def test_upsample_bilinear_single_pixel(self):
        # PSPNet-style 1x1 input upsampled with a large scale factor.
        for dev in self._upsample_devices():
            with mx.stream(dev):
                x = mx.random.uniform(shape=(1, 1, 1, 512))
                out = mx.fast.upsample_bilinear(x, (60.0, 60.0), False)
                ref = _upsample_ref(x, (60.0, 60.0), False)
                self.assertTrue(mx.allclose(out, ref, atol=1e-5))

    def test_upsample_bilinear_int_input(self):
        for dev in self._upsample_devices():
            with mx.stream(dev):
                x = mx.arange(1 * 4 * 4 * 2, dtype=mx.int32).reshape(1, 4, 4, 2)
                out = mx.fast.upsample_bilinear(x, (2.0, 2.0), False)
                ref = _upsample_ref(x, (2.0, 2.0), False)
                self.assertEqual(out.dtype, mx.float32)
                self.assertTrue(mx.allclose(out, ref, atol=1e-5))

    def test_upsample_bilinear_grad(self):
        scales = [(2.0, 2.0), (0.5, 0.5), (60.0, 60.0)]
        for dev in self._upsample_devices():
            with mx.stream(dev):
                for scale in scales:
                    if scale == (60.0, 60.0):
                        x = mx.random.uniform(shape=(1, 1, 1, 512))
                    else:
                        x = mx.random.uniform(shape=(2, 7, 5, 4))
                    out_h = int(scale[0] * x.shape[1])
                    out_w = int(scale[1] * x.shape[2])
                    y = mx.random.uniform(shape=(x.shape[0], out_h, out_w, x.shape[3]))

                    def f_fast(x):
                        return (mx.fast.upsample_bilinear(x, scale, False) * y).sum()

                    def f_ref(x):
                        return (_upsample_ref(x, scale, False) * y).sum()

                    g_fast = mx.grad(f_fast)(x)
                    g_ref = mx.grad(f_ref)(x)
                    scale_atol = 1e-5 * max(1.0, float(mx.abs(g_ref).max()))
                    self.assertTrue(mx.allclose(g_fast, g_ref, atol=scale_atol))

    def test_upsample_bilinear_grad_float16(self):
        for dev in self._upsample_devices():
            with mx.stream(dev):
                x = mx.random.uniform(shape=(2, 7, 5, 4)).astype(mx.float16)
                y = mx.random.uniform(shape=(2, 14, 10, 4)).astype(mx.float16)

                def f_fast(x):
                    return (mx.fast.upsample_bilinear(x, (2.0, 2.0), False) * y).sum()

                def f_ref(x):
                    return (_upsample_ref(x, (2.0, 2.0), False) * y).sum()

                g_fast = mx.grad(f_fast)(x)
                g_ref = mx.grad(f_ref)(x)
                self.assertTrue(
                    mx.allclose(
                        g_fast.astype(mx.float32),
                        g_ref.astype(mx.float32),
                        atol=1e-1,
                    )
                )

    def test_upsample_bilinear_grad_align_corners(self):
        for dev in self._upsample_devices():
            with mx.stream(dev):
                x = mx.random.uniform(shape=(2, 7, 5, 4))
                y = mx.random.uniform(shape=(2, 14, 10, 4))

                def f_fast(x):
                    return (mx.fast.upsample_bilinear(x, (2.0, 2.0), True) * y).sum()

                def f_ref(x):
                    return (_upsample_ref(x, (2.0, 2.0), True) * y).sum()

                g_fast = mx.grad(f_fast)(x)
                g_ref = mx.grad(f_ref)(x)
                scale_atol = 1e-5 * max(1.0, float(mx.abs(g_ref).max()))
                self.assertTrue(mx.allclose(g_fast, g_ref, atol=scale_atol))

    def test_upsample_bilinear_grad_float16_downscale(self):
        for dev in self._upsample_devices():
            with mx.stream(dev):
                x = mx.random.uniform(shape=(2, 8, 6, 4)).astype(mx.float16)
                y = mx.random.uniform(shape=(2, 4, 3, 4)).astype(mx.float16)

                def f_fast(x):
                    return (mx.fast.upsample_bilinear(x, (0.5, 0.5), False) * y).sum()

                def f_ref(x):
                    return (_upsample_ref(x, (0.5, 0.5), False) * y).sum()

                g_fast = mx.grad(f_fast)(x)
                g_ref = mx.grad(f_ref)(x)
                self.assertTrue(
                    mx.allclose(
                        g_fast.astype(mx.float32),
                        g_ref.astype(mx.float32),
                        atol=1e-1,
                    )
                )

    def test_upsample_bilinear_empty(self):
        for dev in self._upsample_devices():
            with mx.stream(dev):
                # Zero-size batch.
                x = mx.random.uniform(shape=(0, 7, 5, 4))
                out = mx.fast.upsample_bilinear(x, (2.0, 2.0), False)
                ref = _upsample_ref(x, (2.0, 2.0), False)
                self.assertEqual(out.shape, ref.shape)
                self.assertEqual(out.shape, (0, 14, 10, 4))

                # A scale small enough to give an empty output on one axis.
                x = mx.random.uniform(shape=(2, 4, 5, 4))
                out = mx.fast.upsample_bilinear(x, (0.1, 2.0), False)
                ref = _upsample_ref(x, (0.1, 2.0), False)
                self.assertEqual(out.shape, ref.shape)
                self.assertEqual(out.shape[1], 0)

    def test_upsample_bilinear_vmap_jvp(self):
        x = mx.random.uniform(shape=(3, 2, 7, 5, 4))

        def f(x):
            return mx.fast.upsample_bilinear(x, (2.0, 3.0), False)

        def f_ref(x):
            return _upsample_ref(x, (2.0, 3.0), False)

        out = mx.vmap(f)(x)
        ref = mx.vmap(f_ref)(x)
        self.assertTrue(mx.allclose(out, ref, atol=1e-5))

        x0 = x[0]
        tangent = mx.random.uniform(shape=x0.shape)
        _, jvp_out = mx.jvp(f, (x0,), (tangent,))
        _, jvp_ref = mx.jvp(f_ref, (x0,), (tangent,))
        self.assertTrue(mx.allclose(jvp_out[0], jvp_ref[0], atol=1e-5))

    def test_upsample_bilinear_nn_layer_dtypes(self):
        x = mx.random.uniform(shape=(2, 7, 5, 4)).astype(mx.float16)
        layer = nn.Upsample(scale_factor=2.0, mode="linear")
        out = layer(x)
        ref = _upsample_ref(x, (2.0, 2.0), False)
        self.assertEqual(out.dtype, mx.float16)
        self.assertTrue(mx.allclose(out.astype(mx.float32), ref, atol=2e-2))

        xi = mx.arange(2 * 4 * 4 * 2, dtype=mx.int32).reshape(2, 4, 4, 2)
        out_i = nn.Upsample(scale_factor=2.0, mode="linear")(xi)
        self.assertEqual(out_i.dtype, mx.float32)

    def test_upsample_bilinear_noncontiguous(self):
        for dev in self._upsample_devices():
            with mx.stream(dev):
                x = mx.random.uniform(shape=(2, 4, 7, 5))
                xt = mx.transpose(x, (0, 2, 1, 3))
                out = mx.fast.upsample_bilinear(xt, (2.0, 1.5), False)
                ref = _upsample_ref(xt, (2.0, 1.5), False)
                self.assertTrue(mx.allclose(out, ref, atol=1e-5))

    def test_upsample_bilinear_compile(self):
        x = mx.random.uniform(shape=(2, 7, 5, 4))

        def f(x):
            return mx.fast.upsample_bilinear(x, (2.0, 3.0), False)

        out_eager = f(x)
        out_compiled = mx.compile(f)(x)
        self.assertTrue(mx.allclose(out_eager, out_compiled, atol=1e-6))

    def test_upsample_bilinear_errors(self):
        x = mx.random.uniform(shape=(2, 5, 4))
        with self.assertRaises(ValueError):
            mx.fast.upsample_bilinear(x, (2.0, 2.0))


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
