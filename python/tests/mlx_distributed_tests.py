# Copyright © 2025 Apple Inc.

import math

import mlx.core as mx
import mlx.nn as nn
import mlx_tests
from mlx.nn.layers.distributed import shard_inplace, shard_linear
from mlx.nn.utils import average_gradients, clip_grad_norm_sharded


class MLXDistributedCommonTestCase(mlx_tests.MLXTestCase):
    def test_average_gradients(self):
        original_all_sum = mx.distributed.all_sum
        n_calls = 0
        xtype = None

        def new_all_sum(x, **kwargs):
            nonlocal n_calls
            nonlocal xtype

            n_calls += 1
            if xtype is not None:
                self.assertEqual(xtype, x.dtype)

            return original_all_sum(x, **kwargs)

        mx.distributed.all_sum = new_all_sum

        try:
            grads = [mx.ones(10) for i in range(10)]
            new_grads = average_gradients(grads)
            mx.eval(new_grads)
            self.assertEqual(len(new_grads), 10)
            self.assertTrue(all(mx.all(g == 1) for g in new_grads))
            self.assertEqual(n_calls, 1)

            n_calls = 0
            new_grads = average_gradients(grads, all_reduce_size=4 * 50)
            mx.eval(new_grads)
            self.assertEqual(len(new_grads), 10)
            self.assertTrue(all(mx.all(g == 1) for g in new_grads))
            self.assertEqual(n_calls, 2)

            n_calls = 0
            new_grads = average_gradients(grads, all_reduce_size=0)
            mx.eval(new_grads)
            self.assertEqual(len(new_grads), 10)
            self.assertTrue(all(mx.all(g == 1) for g in new_grads))
            self.assertEqual(n_calls, 10)

        finally:
            mx.distributed.all_sum = original_all_sum

    def test_all_reduce(self):
        g = mx.distributed.init()
        dtypes = [
            (mx.int8, 0),
            (mx.uint8, 0),
            (mx.int32, 0),
            (mx.uint32, 0),
            (mx.float32, 1e-6),
            (mx.float16, 5e-3),
            (mx.bfloat16, 1e-1),
        ]
        sizes = [
            (7,),
            (10,),
            (1024,),
            (1024, 1024),
        ]
        key = mx.random.key(0)

        for dt, rtol in dtypes:
            for sh in sizes:
                x = (mx.random.uniform(shape=(g.size(),) + sh, key=key) * 10).astype(dt)

                # All sum
                y = mx.distributed.all_sum(x[g.rank()], group=g)
                z = x.sum(0)
                maxrelerror = (y - z).abs()
                if rtol > 0:
                    maxrelerror /= z.abs()
                maxrelerror = maxrelerror.max()
                self.assertLessEqual(maxrelerror, rtol)

                # All max
                y = mx.distributed.all_max(x[g.rank()], group=g)
                z = x.max(0)
                self.assertTrue(mx.all(y == z))

                # All min
                y = mx.distributed.all_min(x[g.rank()], group=g)
                z = x.min(0)
                self.assertTrue(mx.all(y == z))

    def test_all_reduce_nan(self):
        # all_max / all_min must propagate NaN to match mx.max / mx.min.
        # float32 is omitted: the MPI backend reduces it with the built-in
        # MPI_MAX/MPI_MIN, which do not propagate NaN. float16 and bfloat16 go
        # through the MLX reduction ops in every backend and cover the fix.
        g = mx.distributed.init()
        dtypes = [mx.float16, mx.bfloat16]
        for dt in dtypes:
            # Every rank builds the same full input so the reference reduction
            # is identical everywhere. Rank 0's row holds a NaN in one slot.
            x = mx.ones((g.size(), 4))
            x[0, 1] = mx.array(float("nan"))
            x = x.astype(dt)

            y = mx.distributed.all_max(x[g.rank()], group=g)
            z = x.max(0)
            self.assertTrue(mx.array_equal(y, z, equal_nan=True))

            y = mx.distributed.all_min(x[g.rank()], group=g)
            z = x.min(0)
            self.assertTrue(mx.array_equal(y, z, equal_nan=True))

    def test_donation(self):
        x = mx.random.normal((1024,))
        mx.eval(x)
        mx.synchronize()

        mx.reset_peak_memory()
        scale = mx.array(2.0)
        y = mx.distributed.all_sum(x)
        mx.eval(y)
        mx.synchronize()
        all_sum_only = mx.get_peak_memory()
        y = mx.distributed.all_sum(x) * scale
        mx.eval(y)
        mx.synchronize()
        all_sum_with_binary = mx.get_peak_memory()

        self.assertEqual(all_sum_only, all_sum_with_binary)

    def test_shard_linear(self):
        # Seed the prng to have the same inputs and weights generated everywhere
        mx.random.seed(0xF0F0F0F0)

        # Prepare inputs
        world = mx.distributed.init()
        part = (
            slice(None),
            slice(
                world.rank() * 1024 // world.size(),
                (world.rank() + 1) * 1024 // world.size(),
            ),
        )
        x = mx.random.normal((4, 1024))

        # Create and shard some linear layers
        lin = nn.Linear(1024, 1024, bias=True)
        slin1 = shard_linear(lin, "all-to-sharded")
        slin2 = shard_linear(lin, "sharded-to-all")
        y = lin(x)
        y1 = slin1(x)
        y2 = slin2(x[part])
        self.assertTrue(mx.allclose(y, y2, atol=self.atol, rtol=self.rtol))
        self.assertTrue(mx.allclose(y[part], y1, atol=self.atol, rtol=self.rtol))

        # And their quant versions (QuantizedMatmul is not supported on CUDA)
        if not mx.cuda.is_available():
            qlin = lin.to_quantized()
            slin1 = shard_linear(qlin, "all-to-sharded")
            slin2 = shard_linear(qlin, "sharded-to-all")
            y = qlin(x)
            y1 = slin1(x)
            y2 = slin2(x[part])
            self.assertTrue(mx.allclose(y, y2, atol=self.atol, rtol=self.rtol))
            self.assertTrue(mx.allclose(y[part], y1))

            # Integer segments count inputs, not packed words. Power-of-two
            # scales, offsets in eighths and integer inputs keep every sum
            # exact, so the sharded layer must match bit for bit whatever the
            # summation order.
            def exact(layer):
                shape = layer.scales.shape
                layer.scales = mx.power(2.0, mx.random.randint(-5, -2, shape))
                layer.biases = mx.random.randint(-8, 8, shape) / 8
                layer.bias = mx.random.randint(-8, 8, layer.bias.shape) / 8
                return layer

            qlin3 = exact(lin.to_quantized())
            slin3 = shard_linear(qlin3, "sharded-to-all", segments=[512])
            x3 = mx.random.randint(-4, 5, x.shape).astype(mx.float32)
            step = 512 // world.size()
            lo = world.rank() * step
            x3_part = mx.concatenate(
                [x3[:, lo : lo + step], x3[:, 512 + lo : 512 + lo + step]], axis=1
            )
            self.assertTrue(mx.array_equal(qlin3(x3), slin3(x3_part)))

            # A segment must split into whole quantization groups
            with self.assertRaises(ValueError):
                shard_linear(qlin, "sharded-to-all", segments=[528])

            # Boundaries stay exact when the input size is not a power of two
            step1, step2 = 15 * 64, 7 * 64
            seg = step1 * world.size()
            dims = seg + step2 * world.size()
            qlin2 = exact(nn.Linear(dims, 32).to_quantized())
            slin4 = shard_linear(qlin2, "sharded-to-all", segments=[seg])
            x2 = mx.random.randint(-4, 5, (4, dims)).astype(mx.float32)
            lo1 = world.rank() * step1
            lo2 = seg + world.rank() * step2
            x2_part = mx.concatenate(
                [x2[:, lo1 : lo1 + step1], x2[:, lo2 : lo2 + step2]], axis=1
            )
            self.assertTrue(mx.array_equal(qlin2(x2), slin4(x2_part)))

            # Test non-affine quantization modes (mxfp8)
            qlin_mxfp8 = lin.to_quantized(group_size=32, bits=8, mode="mxfp8")
            self.assertEqual(qlin_mxfp8.mode, "mxfp8")

            slin1_mxfp8 = shard_linear(qlin_mxfp8, "all-to-sharded")
            slin2_mxfp8 = shard_linear(qlin_mxfp8, "sharded-to-all")

            # Verify mode is propagated
            self.assertEqual(slin1_mxfp8.mode, "mxfp8")
            self.assertEqual(slin2_mxfp8.mode, "mxfp8")

            # Verify biases parameter is not set for mxfp8
            self.assertIsNone(slin1_mxfp8.get("biases"))
            self.assertIsNone(slin2_mxfp8.get("biases"))

            y = qlin_mxfp8(x)
            y1 = slin1_mxfp8(x)
            y2 = slin2_mxfp8(x[part])
            self.assertTrue(mx.allclose(y, y2, atol=self.atol, rtol=self.rtol))
            self.assertTrue(mx.allclose(y[part], y1))

        # Check the backward works as expected
        def dummy_loss(model, x, y):
            return (model(x) * y).sum()

        mod = nn.Sequential(
            nn.Linear(128, 128),
            nn.Linear(128, 128),
            nn.Linear(128, 128),
            nn.Linear(128, 128),
        )
        smod = nn.Sequential(
            shard_linear(mod.layers[0], "all-to-sharded"),
            shard_linear(mod.layers[1], "sharded-to-all"),
            shard_linear(mod.layers[2], "all-to-sharded"),
            shard_linear(mod.layers[3], "sharded-to-all"),
        )

        grad1 = nn.value_and_grad(mod, dummy_loss)
        grad2 = nn.value_and_grad(smod, dummy_loss)

        x = mx.random.normal((4, 128))
        y = mx.random.normal((4, 128))

        l1, g1 = grad1(mod, x, y)
        l2, g2 = grad2(smod, x, y)
        mx.eval(l1, g1, l2, g2)

        part = slice(
            world.rank() * 128 // world.size(), (world.rank() + 1) * 128 // world.size()
        )
        self.assertTrue(mx.allclose(l1, l2))
        self.assertTrue(
            mx.allclose(
                g1["layers"][0]["weight"][part],
                g2["layers"][0]["weight"],
                atol=1e-6,
                rtol=1e-4,
            )
        )
        self.assertTrue(
            mx.allclose(
                g1["layers"][2]["weight"][part],
                g2["layers"][2]["weight"],
                atol=1e-6,
                rtol=1e-4,
            )
        )
        self.assertTrue(
            mx.allclose(
                g1["layers"][1]["weight"][:, part],
                g2["layers"][1]["weight"],
                atol=1e-6,
                rtol=1e-4,
            )
        )
        self.assertTrue(
            mx.allclose(
                g1["layers"][3]["weight"][:, part],
                g2["layers"][3]["weight"],
                atol=1e-6,
                rtol=1e-4,
            )
        )
        self.assertTrue(
            mx.allclose(
                g1["layers"][0]["bias"][part],
                g2["layers"][0]["bias"],
                atol=1e-6,
                rtol=1e-4,
            )
        )
        self.assertTrue(
            mx.allclose(
                g1["layers"][2]["bias"][part],
                g2["layers"][2]["bias"],
                atol=1e-6,
                rtol=1e-4,
            )
        )
        self.assertTrue(
            mx.allclose(
                g1["layers"][1]["bias"],
                g2["layers"][1]["bias"],
                atol=self.atol,
                rtol=self.rtol,
            )
        )
        self.assertTrue(
            mx.allclose(
                g1["layers"][3]["bias"],
                g2["layers"][3]["bias"],
                atol=self.atol,
                rtol=self.rtol,
            )
        )

    def test_sharded_to_all_bias(self):
        # The bias is added after the sum, so all ranks must hold the same bias
        world = mx.distributed.init()
        mx.random.seed(world.rank())
        layer = nn.ShardedToAllLinear(16, 4)
        biases = mx.distributed.all_gather(layer.bias[None])
        self.assertTrue(mx.all(biases == biases[0]).item())

    def test_shard_predicate(self):
        mx.random.seed(0xF0F0F0F0)

        class MyConv(nn.Module):
            def __init__(self, *args, **kwargs):
                super().__init__()
                self.aggregate = kwargs.pop("aggregate", False)
                self.conv = nn.Conv2d(*args, **kwargs)

            def __call__(self, x):
                x = self.conv(x)
                if self.aggregate:
                    x = mx.distributed.all_sum(x)
                return x

        def sharding(path, weight):
            parts = path.split(".")
            even = int(parts[1]) % 2 == 0
            if even:
                return 0
            else:
                return -1 if parts[-1] != "bias" else None

        mod = nn.Sequential(
            MyConv(3, 128, kernel_size=3),
            MyConv(128, 128, kernel_size=3),
            MyConv(128, 128, kernel_size=3),
            MyConv(128, 3, kernel_size=3),
        )
        smod = nn.Sequential(
            MyConv(3, 128, kernel_size=3),
            MyConv(128, 128, kernel_size=3, aggregate=True),
            MyConv(128, 128, kernel_size=3),
            MyConv(128, 3, kernel_size=3, aggregate=True),
        )
        smod.update(mod.parameters())
        shard_inplace(smod, sharding)

        x = mx.random.normal((4, 16, 16, 3))
        y1 = mod(x)
        y2 = smod(x)
        self.assertTrue(mx.allclose(y1, y2, atol=1e-6, rtol=1e-4))

    def test_all_gather(self):
        world = mx.distributed.init()
        dtypes = [
            mx.int8,
            mx.uint8,
            mx.int32,
            mx.uint32,
            mx.float32,
            mx.float16,
            mx.bfloat16,
        ]
        for dt in dtypes:
            x = mx.ones((2, 2, 4), dtype=dt)
            y = mx.distributed.all_gather(x)
            self.assertEqual(y.shape, (world.size() * 2, 2, 4))
            self.assertTrue(mx.all(y == 1))

    def test_all_gather_rank_data(self):
        # Every rank contributes distinct data so that a missing, stale, or
        # misplaced peer region is detected (an all-ones gather cannot tell).
        # Sizes include one large enough that backends which slice transfers
        # across directions/wires (e.g. the jaccl ring) exercise every slice,
        # and odd sizes that exercise the tail clamping.
        world = mx.distributed.init()
        for size in [7, 1024, 1000003, 4 * 1024 * 1024]:
            base = mx.arange(size, dtype=mx.int32) % 100003
            x = base + world.rank()
            y = mx.distributed.all_gather(x)
            self.assertEqual(y.shape, (world.size() * size,))
            regions = y.reshape(world.size(), size)
            for r in range(world.size()):
                self.assertTrue(mx.all(regions[r] == base + r).item())

    def test_clip_grad_norm_sharded(self):
        world = mx.distributed.init()
        N = world.size()

        value = 3.0
        grads_slice = {"a": mx.ones((4, 3)) * value, "b": mx.ones((5,)) * value}
        local_numel = 4 * 3 + 5
        expected_norm = math.sqrt(N * local_numel) * value

        clipped, grad_norm = clip_grad_norm_sharded(
            grads_slice, max_norm=1e9, group=world
        )
        mx.eval(clipped, grad_norm)
        self.assertTrue(
            mx.allclose(
                grad_norm, mx.array(expected_norm), atol=self.atol, rtol=self.rtol
            )
        )
        for k in grads_slice:
            self.assertTrue(
                mx.allclose(clipped[k], grads_slice[k], atol=self.atol, rtol=self.rtol)
            )

        max_norm = 1.0
        clipped, grad_norm = clip_grad_norm_sharded(
            grads_slice, max_norm=max_norm, group=world
        )
        mx.eval(clipped, grad_norm)
        scale = max_norm / (expected_norm + 1e-6)
        for k in grads_slice:
            self.assertTrue(
                mx.allclose(
                    clipped[k], grads_slice[k] * scale, atol=self.atol, rtol=self.rtol
                )
            )

    def test_clip_grad_norm_sharded_float16(self):
        world = mx.distributed.init()
        N = world.size()

        # 300^2 overflows float16
        grads_slice = {"a": mx.full((4,), 300.0, dtype=mx.float16)}
        expected_norm = math.sqrt(N * 4) * 300.0

        for max_norm in (1.0, 1e-5):
            clipped, grad_norm = clip_grad_norm_sharded(
                grads_slice, max_norm=max_norm, group=world
            )
            mx.eval(clipped, grad_norm)
            self.assertEqual(grad_norm.dtype, mx.float32)
            self.assertTrue(
                mx.allclose(grad_norm, mx.array(expected_norm), rtol=self.rtol)
            )
            self.assertEqual(clipped["a"].dtype, mx.float16)
            expected = 300.0 * max_norm / expected_norm
            self.assertTrue(
                mx.allclose(clipped["a"], mx.array(expected), rtol=1e-3, atol=1e-7)
            )

    def test_clip_grad_norm_sharded_complex(self):
        world = mx.distributed.init()
        N = world.size()

        grads_slice = {"a": mx.array([3.0 + 4.0j], dtype=mx.complex64)}
        expected_norm = math.sqrt(N) * 5.0

        clipped, grad_norm = clip_grad_norm_sharded(
            grads_slice, max_norm=1e9, group=world
        )
        mx.eval(clipped, grad_norm)
        self.assertEqual(grad_norm.dtype, mx.float32)
        self.assertAlmostEqual(grad_norm.item(), expected_norm, places=4)
        self.assertEqual(clipped["a"].dtype, mx.complex64)
        self.assertTrue(mx.allclose(clipped["a"], grads_slice["a"], atol=1e-6))

        max_norm = 1.0
        clipped, grad_norm = clip_grad_norm_sharded(
            grads_slice, max_norm=max_norm, group=world
        )
        mx.eval(clipped, grad_norm)
        scale = max_norm / (expected_norm + 1e-6)
        self.assertEqual(clipped["a"].dtype, mx.complex64)
        self.assertTrue(mx.allclose(clipped["a"], grads_slice["a"] * scale, atol=1e-5))

    def test_jaccl_all_gather_factory_validation(self):
        # A custom side-channel factory is only valid with the jaccl backend.
        with self.assertRaises(ValueError):
            mx.distributed.init(
                backend="ring",
                all_gather_factory=lambda rank, size: lambda src, n_bytes: b"",
            )

        # The factory must be callable.
        with self.assertRaises(TypeError):
            mx.distributed.init(backend="jaccl", all_gather_factory="not_callable")

    def test_shard_inplace_quantized_segments(self):
        # Integer segments count inputs, not packed words
        mx.random.seed(0xF0F0F0F0)
        world = mx.distributed.init()
        step = 512 // world.size()
        lo = world.rank() * step
        x = mx.random.normal((4, 1024))
        x_part = mx.concatenate(
            [x[:, lo : lo + step], x[:, 512 + lo : 512 + lo + step]], axis=1
        )
        qlin = nn.Linear(1024, 32, bias=False).to_quantized()
        y = qlin(x)
        shard_inplace(qlin, "sharded-to-all", segments=[512])
        y_part = mx.distributed.all_sum(qlin(x_part))
        self.assertTrue(mx.allclose(y, y_part, atol=self.atol, rtol=self.rtol))

        # A segment must split into whole quantization groups
        with self.assertRaises(ValueError):
            qlin = nn.Linear(1024, 32).to_quantized()
            shard_inplace(qlin, "sharded-to-all", segments=[528])
