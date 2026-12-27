# Copyright © 2023-2024 Apple Inc.

import gc

import mlx.core as mx
import mlx_tests


class TestVmap(mlx_tests.MLXTestCase):
    def test_basics(self):
        # Can't vmap over scalars, axis 0 is out of bounds for a 0d array
        with self.assertRaises(IndexError):
            mx.vmap(mx.exp)(mx.array(1.0))

        # Invalid input
        with self.assertRaises(ValueError):
            mx.vmap(mx.exp)("hello")

        # Invalid axes
        with self.assertRaises(ValueError):
            mx.vmap(mx.exp, in_axes="hello")(mx.array([0, 1]))

        with self.assertRaises(IndexError):
            mx.vmap(mx.exp, in_axes=2)(mx.array([0, 1]))

        with self.assertRaises(ValueError):
            mx.vmap(mx.exp, out_axes="hello")(mx.array([0, 1]))

        with self.assertRaises(IndexError):
            mx.vmap(mx.exp, out_axes=2)(mx.array([0, 1]))

    def test_unary(self):
        ops = [
            "abs",
            "cos",
            "erf",
            "erfinv",
            "exp",
            "log",
            "log1p",
            "log2",
            "log10",
            "logical_not",
            "negative",
            "reciprocal",
            "rsqrt",
            "sigmoid",
            "sign",
            "signbit",
            "sin",
            "sqrt",
            "square",
            "degrees",
            "radians",
        ]
        for opname in ops:
            with self.subTest(op=opname):
                op = getattr(mx, opname)
                x = mx.arange(5)
                y = mx.vmap(op)(x)
                self.assertTrue(mx.array_equal(y, op(x), equal_nan=True))

                x = mx.arange(8).reshape(2, 4)
                y = mx.vmap(op)(x)
                self.assertTrue(mx.array_equal(y, op(x), equal_nan=True))

                y = mx.vmap(op, in_axes=1, out_axes=1)(x)
                self.assertTrue(mx.array_equal(y, op(x), equal_nan=True))

    def test_signbit(self):
        # `signbit` implementation shortcuts to `less` on integer input.
        # This tests the normal path with float explicitly.
        x = mx.array([[-2.0, -0.0, 0.0], [1.0, -3.0, 4.0]])
        self.assertTrue(mx.array_equal(mx.vmap(mx.signbit)(x), mx.signbit(x)))

    def test_binary(self):
        ops = [
            "add",
            "divide",
            "equal",
            "greater",
            "greater_equal",
            "hypot",
            "less",
            "less_equal",
            "logaddexp",
            "maximum",
            "minimum",
            "multiply",
            "power",
            "subtract",
            "logical_or",
            "logical_and",
        ]
        for opname in ops:
            with self.subTest(op=opname):
                op = getattr(mx, opname)
                x = mx.random.uniform(shape=(5,))
                y = mx.random.uniform(shape=(5,))
                out = mx.vmap(op)(x, y)
                self.assertTrue(mx.array_equal(out, op(x, y)))

                x = mx.random.uniform(shape=(2, 4))
                y = mx.random.uniform(shape=(2, 4))
                out = mx.vmap(op)(x, y)
                self.assertTrue(mx.array_equal(out, op(x, y)))

                out = mx.vmap(op, in_axes=(0, 0), out_axes=0)(x, y)
                self.assertTrue(mx.array_equal(out, op(x, y)))

                y = mx.random.uniform(shape=(4, 2))
                out = mx.vmap(op, in_axes=(0, 1), out_axes=0)(x, y)
                self.assertTrue(mx.array_equal(out, op(x, y.T)))

                out = mx.vmap(op, in_axes=(0, 1), out_axes=1)(x, y)
                self.assertTrue(mx.array_equal(out, op(x, y.T).T))

    def test_vmap_array_equal(self):
        x = mx.array([[1.0, mx.nan], [2.0, 3.0], [1.0, 4.0]])
        y = mx.array([[1.0, mx.nan], [2.0, 3.0], [1.0, mx.nan]])

        for equal_nan in (False, True):

            def compare(a, b):
                return mx.array_equal(a, b, equal_nan=equal_nan)

            expected = mx.stack([compare(a, b) for a, b in zip(x, y)])
            self.assertTrue(mx.array_equal(mx.vmap(compare)(x, y), expected))

            expected = mx.stack([compare(x[0], b) for b in y])
            out = mx.vmap(compare, in_axes=(None, 0))(x[0], y)
            self.assertTrue(mx.array_equal(out, expected))
            out = mx.vmap(compare, in_axes=(0, None))(y, x[0])
            self.assertTrue(mx.array_equal(out, expected))

    def test_tree(self):
        def my_fun(tree):
            return (tree["a"] + tree["b"][0]) * tree["b"][1]

        tree = {
            "a": mx.random.uniform(shape=(2, 4)),
            "b": (
                mx.random.uniform(shape=(2, 4)),
                mx.random.uniform(shape=(2, 4)),
            ),
        }
        out = mx.vmap(my_fun)(tree)
        expected = my_fun(tree)
        self.assertTrue(mx.array_equal(out, my_fun(tree)))

        with self.assertRaises(ValueError):
            mx.vmap(my_fun, in_axes={"a": 0, "b": ((0, 0), 0)}, out_axes=0)(tree)

        out = mx.vmap(my_fun, in_axes={"a": 0, "b": 0}, out_axes=0)(tree)
        self.assertTrue(mx.array_equal(out, my_fun(tree)))

        out = mx.vmap(my_fun, in_axes={"a": 0, "b": (0, 0)}, out_axes=0)(tree)
        self.assertTrue(mx.array_equal(out, my_fun(tree)))

        tree = {
            "a": mx.random.uniform(shape=(2, 4)),
            "b": (
                mx.random.uniform(shape=(4, 2)),
                mx.random.uniform(shape=(4, 2)),
            ),
        }
        out = mx.vmap(my_fun, in_axes={"a": 0, "b": (1, 1)}, out_axes=0)(tree)
        expected = (tree["a"] + tree["b"][0].T) * tree["b"][1].T
        self.assertTrue(mx.array_equal(out, expected))

        def my_fun(x, y):
            return {"a": x + y, "b": x * y}

        x = mx.random.uniform(shape=(2, 4))
        y = mx.random.uniform(shape=(2, 4))
        out = mx.vmap(my_fun, in_axes=0, out_axes=0)(x, y)
        expected = my_fun(x, y)
        self.assertTrue(mx.array_equal(out["a"], expected["a"]))
        self.assertTrue(mx.array_equal(out["b"], expected["b"]))

        with self.assertRaises(ValueError):
            mx.vmap(my_fun, in_axes=0, out_axes=(0, 1))(x, y)

        with self.assertRaises(ValueError):
            mx.vmap(my_fun, in_axes=0, out_axes={"a": 0, "c": 1})(x, y)

        out = mx.vmap(my_fun, in_axes=0, out_axes={"a": 1, "b": 0})(x, y)
        expected = my_fun(x, y)
        self.assertTrue(mx.array_equal(out["a"].T, expected["a"]))
        self.assertTrue(mx.array_equal(out["b"], expected["b"]))

    def test_vmap_indexing(self):
        x = mx.arange(16).reshape(2, 2, 2, 2)
        inds = mx.array([[0, 1, 0], [1, 1, 0]])

        out = mx.vmap(lambda x, y: x[y], in_axes=(0, 0))(x, inds)
        expected = mx.array(
            [
                [[[0, 1], [2, 3]], [[4, 5], [6, 7]], [[0, 1], [2, 3]]],
                [[[12, 13], [14, 15]], [[12, 13], [14, 15]], [[8, 9], [10, 11]]],
            ]
        )
        self.assertTrue(mx.array_equal(out, expected))

        out = mx.vmap(lambda x, y: x[y], in_axes=(0, None))(x, inds)
        expected = mx.array(
            [
                [
                    [[[0, 1], [2, 3]], [[4, 5], [6, 7]], [[0, 1], [2, 3]]],
                    [[[4, 5], [6, 7]], [[4, 5], [6, 7]], [[0, 1], [2, 3]]],
                ],
                [
                    [[[8, 9], [10, 11]], [[12, 13], [14, 15]], [[8, 9], [10, 11]]],
                    [[[12, 13], [14, 15]], [[12, 13], [14, 15]], [[8, 9], [10, 11]]],
                ],
            ]
        )
        self.assertTrue(mx.array_equal(out, expected))

        out = mx.vmap(lambda x, y: x[y], in_axes=(None, 0))(x, inds)
        expected = mx.array(
            [
                [
                    [[[0, 1], [2, 3]], [[4, 5], [6, 7]]],
                    [[[8, 9], [10, 11]], [[12, 13], [14, 15]]],
                    [[[0, 1], [2, 3]], [[4, 5], [6, 7]]],
                ],
                [
                    [[[8, 9], [10, 11]], [[12, 13], [14, 15]]],
                    [[[8, 9], [10, 11]], [[12, 13], [14, 15]]],
                    [[[0, 1], [2, 3]], [[4, 5], [6, 7]]],
                ],
            ]
        )
        self.assertTrue(mx.array_equal(out, expected))

        inds2 = mx.array([[0, 1, 0], [0, 1, 0]])
        out = mx.vmap(lambda x, y, z: x[y, z], in_axes=(None, 0, 0))(x, inds, inds2)
        expected = mx.array(
            [
                [[[0, 1], [2, 3]], [[12, 13], [14, 15]], [[0, 1], [2, 3]]],
                [[[8, 9], [10, 11]], [[12, 13], [14, 15]], [[0, 1], [2, 3]]],
            ]
        )
        self.assertTrue(mx.array_equal(out, expected))

    def test_vmap_strided_slice_single_element(self):
        # A strided slice selecting exactly one element must vmap to the
        # batched version of what the un-batched slice returns (regression:
        # the stored stride was collapsed to 1 without narrowing stop, so
        # re-deriving the region returned every element in the span).
        x = mx.arange(24, dtype=mx.float32).reshape(4, 2, 3)
        out = mx.vmap(lambda t: t[0::2])(x)
        self.assertTrue(mx.array_equal(out, x[:, 0:1]))

        y = mx.arange(48, dtype=mx.float32).reshape(4, 4, 3)
        out = mx.vmap(lambda t: t[0::2])(y)
        self.assertTrue(mx.array_equal(out, y[:, 0:4:2]))

    def test_vmap_reduce(self):
        a = mx.ones((5, 5), mx.int32)
        out = mx.vmap(lambda x: x.sum())(a)
        self.assertTrue(mx.array_equal(out, mx.full((5,), 5)))

        out = mx.vmap(lambda x: x.sum(keepdims=True))(a)
        self.assertTrue(mx.array_equal(out, mx.full((5, 1), 5)))

        out = mx.vmap(lambda x: x.sum(axis=0))(a)
        self.assertTrue(mx.array_equal(out, mx.full((5,), 5)))

        a = mx.ones((5, 3, 2), mx.int32)
        out = mx.vmap(lambda x: x.sum(axis=(0, 1)))(a)
        self.assertTrue(mx.array_equal(out, mx.full((5,), 6)))

        a = mx.ones((5, 3, 2), mx.int32)
        out = mx.vmap(lambda x: x.sum(axis=(0, 1)), in_axes=(1,))(a)
        self.assertTrue(mx.array_equal(out, mx.full((3,), 10)))

        a = mx.ones((5, 3, 2), mx.int32)
        out = mx.vmap(lambda x: x.sum(axis=(0, 1)), in_axes=(2,))(a)
        self.assertTrue(mx.array_equal(out, mx.full((2,), 15)))

    def test_vmap_argreduce(self):
        a = mx.array([[1, 2, 3], [2, 3, 1]])
        out = mx.vmap(lambda x: mx.argmin(x))(a)
        expected = mx.array([0, 2])
        self.assertTrue(mx.array_equal(out, expected))

        out = mx.vmap(lambda x: mx.argmax(x))(a)
        expected = mx.array([2, 1])
        self.assertTrue(mx.array_equal(out, expected))

    def _unstack(self, x, axis):
        return [s.squeeze(axis) for s in mx.split(x, x.shape[axis], axis=axis)]

    def test_vmap_partition(self):
        # Distinct values so each lane has a single valid kth element
        a = mx.random.permutation(2 * 3 * 4).reshape(2, 3, 4).astype(mx.float32)

        for in_axis in (0, 1, 2):
            slices = self._unstack(a, in_axis)
            # Axis of the batched output that the inner axis maps onto
            out_axes_map = [d for d in range(a.ndim) if d != in_axis]
            for axis in (0, 1, -1):
                oaxis = out_axes_map[axis if axis >= 0 else axis + 2]
                for kth in range(slices[0].shape[axis]):
                    expected = mx.stack(
                        [mx.partition(x, kth, axis=axis) for x in slices],
                        axis=in_axis,
                    )
                    pivot = mx.take(expected, mx.array([kth]), axis=oaxis)

                    out = mx.vmap(
                        lambda x: mx.partition(x, kth, axis=axis),
                        in_axes=in_axis,
                        out_axes=in_axis,
                    )(a)
                    self.assertEqual(out.shape, expected.shape)
                    # partition only pins the kth element; the two sides are
                    # an arbitrary permutation, so compare against the sorted
                    # input rather than element-wise.
                    self.assertTrue(
                        mx.array_equal(mx.sort(out, axis=oaxis), mx.sort(a, axis=oaxis))
                    )
                    self.assertTrue(
                        mx.array_equal(mx.take(out, mx.array([kth]), axis=oaxis), pivot)
                    )

                    idx = mx.vmap(
                        lambda x: mx.argpartition(x, kth, axis=axis),
                        in_axes=in_axis,
                        out_axes=in_axis,
                    )(a)
                    self.assertEqual(idx.shape, expected.shape)
                    gathered = mx.take_along_axis(a, idx, axis=oaxis)
                    self.assertTrue(
                        mx.array_equal(
                            mx.sort(gathered, axis=oaxis), mx.sort(a, axis=oaxis)
                        )
                    )
                    self.assertTrue(
                        mx.array_equal(
                            mx.take(gathered, mx.array([kth]), axis=oaxis), pivot
                        )
                    )

    def test_vmap_topk(self):
        a = mx.random.permutation(2 * 3 * 4).reshape(2, 3, 4).astype(mx.float32)

        for in_axis in (0, 1, 2):
            slices = self._unstack(a, in_axis)
            out_axes_map = [d for d in range(a.ndim) if d != in_axis]
            for axis in (0, 1, -1):
                oaxis = out_axes_map[axis if axis >= 0 else axis + 2]
                for k in range(1, slices[0].shape[axis] + 1):
                    out = mx.vmap(
                        lambda x: mx.topk(x, k, axis=axis),
                        in_axes=in_axis,
                        out_axes=in_axis,
                    )(a)
                    expected = mx.stack(
                        [mx.topk(x, k, axis=axis) for x in slices], axis=in_axis
                    )
                    self.assertEqual(out.shape, expected.shape)
                    # topk does not promise an order within the k elements
                    self.assertTrue(
                        mx.array_equal(
                            mx.sort(out, axis=oaxis), mx.sort(expected, axis=oaxis)
                        )
                    )

    def test_vmap_mean(self):
        a = mx.arange(8).reshape(2, 4)
        out = mx.vmap(mx.mean)(a)
        expected = mx.mean(a, axis=1)
        self.assertTrue(mx.allclose(out, expected))

        a = mx.arange(16).reshape(2, 2, 4)
        out = mx.vmap(mx.vmap(mx.mean))(a)
        expected = mx.mean(a, axis=2)
        self.assertTrue(mx.allclose(out, expected))

    def test_mismatch_input_sizes(self):
        a = mx.ones((10, 1))
        b = mx.ones((1, 1, 1, 5))

        with self.assertRaises(ValueError):
            mx.vmap(lambda x, y: x + y)(a, b)

        b = mx.ones((10, 5))
        with self.assertRaises(ValueError):
            mx.vmap(lambda x, y: x + y, in_axes=(0, 1))(a, b)

    def test_vmap_matmul(self):
        a = mx.random.uniform(shape=(2, 3, 4))
        b = mx.random.uniform(shape=(4, 3))

        # matmul
        out = mx.vmap(mx.matmul, in_axes=(0, None))(a, b)
        self.assertTrue(mx.allclose(out, a @ b))

        # addmm
        c = mx.random.uniform(shape=(3,))
        out = mx.vmap(mx.addmm, in_axes=(None, 0, None))(c, a, b)
        self.assertTrue(mx.allclose(out, mx.addmm(c, a, b)))

        b = mx.random.uniform(shape=(4, 2))

        # matmul
        out = mx.vmap(mx.matmul, in_axes=(1, None), out_axes=(1,))(a, b)
        expected = mx.moveaxis(mx.moveaxis(a, 1, 0) @ b, 0, 1)
        self.assertTrue(mx.allclose(out, expected))

        # addmm
        c = mx.random.uniform(shape=(2,))
        out = mx.vmap(mx.addmm, in_axes=(None, 1, None))(c, a, b)
        self.assertTrue(mx.allclose(out, mx.addmm(c, mx.moveaxis(a, 1, 0), b)))

        a = mx.random.uniform(shape=(2, 3, 4))
        b = mx.random.uniform(shape=(4, 2, 3))

        # matmul
        out = mx.vmap(mx.matmul, in_axes=(0, 1))(a, b)
        expected = a @ mx.moveaxis(b, 1, 0)
        self.assertTrue(mx.allclose(out, expected))

        # addmm
        c = mx.random.uniform(shape=(3, 3, 2))
        out = mx.vmap(mx.addmm, in_axes=(2, 0, 1))(c, a, b)
        expected = mx.addmm(mx.moveaxis(c, 2, 0), a, mx.moveaxis(b, 1, 0))
        self.assertTrue(mx.allclose(out, expected))

        # addmm with only c batched
        a = mx.random.uniform(shape=(3, 4))
        b = mx.random.uniform(shape=(4, 2))
        c = mx.random.uniform(shape=(5, 3, 2))

        def fn(c, a, b):
            return mx.addmm(c, a, b, alpha=2.0, beta=3.0)

        expected = 3.0 * c + 2.0 * (a @ b)
        out = mx.vmap(fn, in_axes=(0, None, None))(c, a, b)
        self.assertEqual(out.shape, (5, 3, 2))
        self.assertTrue(mx.allclose(out, expected))

        out = mx.vmap(fn, in_axes=(1, None, None))(mx.moveaxis(c, 0, 1), a, b)
        self.assertTrue(mx.allclose(out, expected))

        out = mx.vmap(fn, in_axes=(0, None, None), out_axes=1)(c, a, b)
        self.assertTrue(mx.allclose(out, mx.moveaxis(expected, 0, 1)))

    def test_vmap_slice_update(self):
        src = mx.arange(24, dtype=mx.float32).reshape(3, 4, 2)
        upd = mx.array([[100.0, 200.0]])
        start = mx.array([1, 0])

        def dynamic(s, u, k):
            return mx.slice_update(s, u, k, axes=(0, 1))

        def static(s, u):
            s = s + 0
            s[1:2, 0:2] = u
            return s

        for ax in range(3):
            # Batched src, unbatched update
            s = mx.moveaxis(src, 0, ax)
            out = mx.vmap(dynamic, in_axes=(ax, None, None))(s, upd, start)
            expected = mx.stack([dynamic(src[i], upd, start) for i in range(3)])
            self.assertTrue(mx.array_equal(out, expected))

            out = mx.vmap(static, in_axes=(ax, None))(s, upd)
            expected = mx.stack([static(src[i], upd) for i in range(3)])
            self.assertTrue(mx.array_equal(out, expected))

        # Batched update, unbatched src
        u = mx.stack([upd + i for i in range(3)])
        out = mx.vmap(dynamic, in_axes=(None, 0, None))(src[0], u, start)
        expected = mx.stack([dynamic(src[0], u[i], start) for i in range(3)])
        self.assertTrue(mx.array_equal(out, expected))

        out = mx.vmap(static, in_axes=(None, 0))(src[0], u)
        expected = mx.stack([static(src[0], u[i]) for i in range(3)])
        self.assertTrue(mx.array_equal(out, expected))

        # Both batched
        out = mx.vmap(dynamic, in_axes=(0, 0, None))(src, u, start)
        expected = mx.stack([dynamic(src[i], u[i], start) for i in range(3)])
        self.assertTrue(mx.array_equal(out, expected))

        out = mx.vmap(static, in_axes=(0, 0))(src, u)
        expected = mx.stack([static(src[i], u[i]) for i in range(3)])
        self.assertTrue(mx.array_equal(out, expected))

    def test_vmap_divmod(self):
        x = mx.array([[5.5, -3.25, 7.0], [-7.5, 0.5, 2.0]])
        y = mx.array([[2.0, 1.5, -2.5], [-2.0, 4.0, 3.0]])

        out = mx.vmap(mx.divmod)(x, y)
        self.assertEqual(len(out), 2)
        for i in range(2):
            self.assertEqual(out[i].shape, (2, 3))
            self.assertTrue(mx.array_equal(out[i], mx.divmod(x, y)[i]))

        out = mx.vmap(mx.divmod, in_axes=(1, None))(x, y[:, 0])
        expected = mx.divmod(x.T, y[:, 0])
        for o, e in zip(out, expected):
            self.assertTrue(mx.array_equal(o, e))

        out = mx.vmap(mx.divmod, in_axes=(None, 1), out_axes=[1, 0])(x[:, 0], y)
        expected = mx.divmod(x[:, 0], y.T)
        self.assertTrue(mx.array_equal(out[0], expected[0].T))
        self.assertTrue(mx.array_equal(out[1], expected[1]))

        out = mx.vmap(lambda a, b: mx.divmod(a, b)[1])(x, y)
        self.assertTrue(mx.array_equal(out, mx.remainder(x, y)))

    def test_vmap_svd(self):
        a = mx.random.uniform(shape=(3, 4, 2))

        def cpu_svd_full(x):
            return mx.linalg.svd(x, compute_uv=True, stream=mx.cpu)

        def cpu_svd_singular(x):
            return mx.linalg.svd(x, compute_uv=False, stream=mx.cpu)

        # Vmap over the first axis (this is already supported natively by the
        # primitive).
        Us, Ss, Vts = mx.vmap(cpu_svd_full, in_axes=(0,))(a)
        self.assertEqual(Us.shape, (a.shape[0], a.shape[1], a.shape[1]))
        self.assertEqual(Ss.shape, (a.shape[0], a.shape[2]))
        self.assertEqual(Vts.shape, (a.shape[0], a.shape[2], a.shape[2]))

        Sv = mx.vmap(cpu_svd_singular, in_axes=(0,))(a)
        self.assertEqual(Sv.shape, (a.shape[0], a.shape[2]))

        for i in range(a.shape[0]):
            M = a[i]
            U, S, Vt = Us[i], Ss[i], Vts[i]
            self.assertTrue(
                mx.allclose(U[:, : len(S)] @ mx.diag(S) @ Vt, M, rtol=1e-5, atol=1e-7)
            )
            self.assertTrue(
                mx.allclose(
                    mx.linalg.norm(Sv[i]),
                    mx.linalg.norm(M, ord="fro"),
                    rtol=1e-5,
                    atol=1e-7,
                )
            )

        # Vmap over the second axis.
        Us, Ss, Vts = mx.vmap(cpu_svd_full, in_axes=(1,))(a)
        self.assertEqual(Us.shape, (a.shape[1], a.shape[0], a.shape[0]))
        self.assertEqual(Ss.shape, (a.shape[1], a.shape[2]))
        self.assertEqual(Vts.shape, (a.shape[1], a.shape[2], a.shape[2]))

        Sv = mx.vmap(cpu_svd_singular, in_axes=(1,))(a)
        self.assertEqual(Sv.shape, (a.shape[1], a.shape[2]))

        for i in range(a.shape[1]):
            M = a[:, i, :]
            U, S, Vt = Us[i], Ss[i], Vts[i]
            self.assertTrue(
                mx.allclose(U[:, : len(S)] @ mx.diag(S) @ Vt, M, rtol=1e-5, atol=1e-7)
            )
            self.assertTrue(
                mx.allclose(
                    mx.linalg.norm(Sv[i]),
                    mx.linalg.norm(M, ord="fro"),
                    rtol=1e-5,
                    atol=1e-7,
                )
            )

    def test_vmap_inverse(self):
        mx.random.seed(42)
        a = mx.random.uniform(shape=(3, 4, 4))

        def cpu_inv(x):
            return mx.linalg.inv(x, stream=mx.cpu)

        # Vmap over the first axis (this is already supported natively by the
        # primitive).
        invs = mx.vmap(cpu_inv, in_axes=(0,))(a)

        for i in range(a.shape[0]):
            self.assertTrue(
                mx.allclose(a[i] @ invs[i], mx.eye(a.shape[1]), rtol=1e-4, atol=1e-5)
            )

        a = mx.random.uniform(shape=(4, 3, 4))

        # Without vmapping, each input matrix is not square.
        with self.assertRaises(ValueError):
            mx.eval(cpu_inv(a))

        # Vmap over the second axis.
        invs = mx.vmap(cpu_inv, in_axes=(1,))(a)

        for i in range(a.shape[1]):
            self.assertTrue(
                mx.allclose(
                    a[:, i, :] @ invs[i], mx.eye(a.shape[0]), rtol=1e-4, atol=1e-5
                )
            )

    def test_vmap_tri_inverse(self):
        mx.random.seed(42)
        a = mx.random.normal(shape=(3, 4, 4)) + 4 * mx.eye(4)

        for upper in (False, True):

            def cpu_tri_inv(x):
                return mx.linalg.tri_inv(x, upper=upper, stream=mx.cpu)

            expected = cpu_tri_inv(a)
            out = mx.vmap(cpu_tri_inv, in_axes=(0,))(a)
            self.assertTrue(mx.allclose(out, expected, rtol=1e-4, atol=1e-5))
            out = mx.vmap(cpu_tri_inv, in_axes=(1,))(a.swapaxes(0, 1))
            self.assertTrue(mx.allclose(out, expected, rtol=1e-4, atol=1e-5))

    def test_vmap_gather(self):
        def gather(a, idx):
            return a[idx]

        a = mx.array([[1, 2], [3, 4]])
        idx = mx.array(0)
        out = mx.vmap(gather, (0, None))(a, idx)
        self.assertTrue(mx.array_equal(out, mx.array([1, 3])))

        out = mx.vmap(gather, (1, None))(a, idx)
        self.assertTrue(mx.array_equal(out, mx.array([1, 2])))

        idx = mx.array([0, 1])
        out = mx.vmap(gather, (0, 0))(a, idx)
        self.assertTrue(mx.array_equal(out, mx.array([1, 4])))

        a = mx.ones((2, 3, 4))
        idx = mx.zeros(4, mx.int32)
        out = mx.vmap(gather, (2, 0))(a, idx)
        self.assertEqual(out.shape, (4, 3))

        f = mx.vmap(gather, (0, None))
        f = mx.vmap(gather, (0, 0))
        out = f(mx.ones((2, 3, 4)), mx.zeros(2, dtype=mx.int32))
        self.assertEqual(out.shape, (2, 4))

        def gather(a, idxa, idxb):
            return a[idxa, idxb]

        a = mx.ones((2, 3, 4))
        idxa = mx.zeros((2, 3), mx.int32)
        idxb = mx.zeros(3, mx.int32)
        out = mx.vmap(gather, (0, 0, None))(a, idxa, idxb)
        self.assertEqual(out.shape, (2, 3))

        idxa = mx.zeros((3, 1, 2), mx.int32)
        idxb = mx.zeros((2, 3, 1, 2), mx.int32)
        out = mx.vmap(gather, (0, None, 0))(a, idxa, idxb)
        self.assertEqual(out.shape, (2, 3, 1, 2))

        idxa = mx.zeros((3, 1, 2), mx.int32)
        idxb = mx.zeros((3, 1, 2, 2), mx.int32)
        out = mx.vmap(gather, (0, None, 3))(a, idxa, idxb)
        self.assertEqual(out.shape, (2, 3, 1, 2))

    def test_vmap_scatter(self):
        def scatter(a):
            a[mx.array(0)] = mx.array(0.0)
            return a

        a = mx.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
        out = mx.vmap(scatter)(a)
        expected = mx.array([[0.0, 2.0, 3.0], [0.0, 3.0, 4.0]])
        self.assertTrue(mx.allclose(out, expected))

        out = mx.vmap(scatter, in_axes=(1,), out_axes=1)(a)
        expected = mx.array([[0.0, 0.0, 0.0], [2.0, 3.0, 4.0]])
        self.assertTrue(mx.allclose(out, expected))

        def scatter_add(a):
            return a.at[mx.array(0)].add(mx.array(1.0))

        a = mx.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])
        out = mx.vmap(scatter_add)(a)
        expected = mx.array([[2.0, 2.0, 3.0], [3.0, 3.0, 4.0]])
        self.assertTrue(mx.allclose(out, expected))

        out = mx.vmap(scatter_add, in_axes=(1,), out_axes=1)(a)
        expected = mx.array([[2.0, 3.0, 4.0], [2.0, 3.0, 4.0]])
        self.assertTrue(mx.allclose(out, expected))

    def test_vmap_scatter_higher_rank(self):
        # The vmap axis becomes an extra scattered source axis, so the
        # singleton added to the updates has to land at that axis rather than
        # at the front of the source dims. Only shows up for a vmap axis >= 2,
        # where the misplaced singleton actually reorders a non-unit dim.
        def unstack(x, axis):
            return [s.squeeze(axis) for s in mx.split(x, x.shape[axis], axis=axis)]

        for shape in [(2, 3), (2, 3, 4), (2, 3, 4, 5)]:
            n = 1
            for d in shape:
                n *= d
            a = mx.arange(n, dtype=mx.float32).reshape(shape)

            fns = {
                "add_derived": lambda x: x.at[mx.array([0])].add(x[:1]),
                "add_const": lambda x: x.at[mx.array([0])].add(
                    mx.ones((1,) + tuple(x.shape[1:]), dtype=x.dtype)
                ),
                "add_dup": lambda x: x.at[mx.array([0, 0])].add(
                    mx.ones((2,) + tuple(x.shape[1:]), dtype=x.dtype)
                ),
                "maximum": lambda x: x.at[mx.array([0])].maximum(x[:1] + 1.0),
            }
            for name, fn in fns.items():
                for ax in range(len(shape)):
                    out = mx.vmap(fn, in_axes=ax, out_axes=ax)(a)
                    expected = mx.stack([fn(s) for s in unstack(a, ax)], axis=ax)
                    self.assertEqual(
                        out.shape, expected.shape, f"{name} ax{ax} {shape}"
                    )
                    self.assertTrue(
                        mx.array_equal(out, expected), f"{name} ax{ax} {shape}"
                    )

        # Multiple indices
        def scatter(a):
            a[mx.array([0, 1]), mx.array([0, 1])] = mx.array((1.0, 1.0))
            return a

        a = mx.zeros((3, 3, 3))

        expected = mx.repeat(scatter(mx.zeros((3, 3)))[None], 3, axis=0)
        out = mx.vmap(scatter, in_axes=(0,), out_axes=0)(a)
        self.assertTrue(mx.allclose(out, expected))

        expected = mx.zeros((3, 3, 3))
        expected[0, :, 0] = 1
        expected[1, :, 1] = 1
        out = mx.vmap(scatter, in_axes=(1,), out_axes=1)(a)
        self.assertTrue(mx.allclose(out, expected))

        expected = mx.zeros((3, 3, 3))
        expected[0, 0, :] = 1
        expected[1, 1, :] = 1
        out = mx.vmap(scatter, in_axes=(2,), out_axes=2)(a)
        self.assertTrue(mx.allclose(out, expected))

        # vmap over src and indices
        def scatter(a, idx):
            a[idx] = mx.array(1.0)
            return a

        a = mx.zeros((3, 4))
        idx = mx.array([0, 1, 2])
        out = mx.vmap(scatter, in_axes=(0, 0), out_axes=0)(a, idx)
        self.assertTrue(mx.allclose(out, mx.eye(n=3, m=4)))

        # vmap over only indices
        out = mx.vmap(scatter, in_axes=(None, 0), out_axes=0)(a, idx)
        expected = mx.zeros((3, 3, 4))
        expected[0, 0] = 1
        expected[1, 1] = 1
        expected[2, 2] = 1
        self.assertTrue(mx.allclose(out, expected))

        # vmap over src, indices, updates
        def scatter(a, idx, updates):
            a[idx] = updates
            return a

        a = mx.zeros((3, 4))
        idx = mx.array([0, 1, 2])
        updates = mx.array([1, 2, 3])
        out = mx.vmap(scatter, in_axes=(0, 0, 0), out_axes=0)(a, idx, updates)
        expected = mx.diag(mx.array([1, 2, 3]), k=-1)[1:]
        self.assertTrue(mx.allclose(out, expected))

        # vmap over only updates
        def scatter(a, idx, updates):
            a[idx] = updates
            return a

        a = mx.zeros((3, 4))
        idx = mx.array([0])
        updates = mx.array([1, 2, 3])
        out = mx.vmap(scatter, in_axes=(None, None, 0), out_axes=0)(a, idx, updates)
        expected = mx.zeros((3, 3, 4))
        expected[:, 0] = mx.array([1, 2, 3])[:, None]
        self.assertTrue(mx.allclose(out, expected))

    def test_vmap_const_func(self):
        a = mx.random.uniform(shape=(2, 3, 4))
        b = mx.random.uniform(shape=(4, 3))

        def const_func(a, b):
            return mx.array(2)

        out = mx.vmap(const_func, in_axes=(0, None))(a, b)
        self.assertTrue(mx.array_equal(mx.full((2,), 2), out))
        out = mx.vmap(const_func, in_axes=(None, 0))(a, b)
        self.assertTrue(mx.array_equal(mx.full((4,), 2), out))
        out = mx.vmap(const_func, in_axes=(1, 1))(a, b)
        self.assertTrue(mx.array_equal(mx.full((3,), 2), out))

        with self.assertRaises(ValueError):
            out = mx.vmap(const_func, in_axes=(None, None))(a, b)

        with self.assertRaises(ValueError):
            out = mx.vmap(const_func, in_axes=(0, 0))(a, b)

    def test_vmap_concatenate(self):
        x = mx.random.uniform(shape=(2, 2, 2))

        def cat_fun(x, y):
            return mx.concatenate([x, y], axis=1)

        def cat_constant(x):
            y = mx.ones((2, 1))
            return mx.concatenate([x, y], 1)

        out = mx.vmap(cat_fun, in_axes=(0, 2))(x, x)
        target = mx.stack(
            [mx.concatenate([x[i], x[:, :, i]], axis=1) for i in range(2)]
        )
        self.assertTrue(mx.array_equal(out, target))

        out = mx.vmap(cat_constant)(x)
        target = mx.concatenate([x, mx.ones((2, 2, 1))], axis=2)
        self.assertTrue(mx.array_equal(out, target))

    def test_vmap_take_along_axis(self):
        a = mx.zeros((4, 5, 1))
        idx = mx.zeros((2, 4, 1), mx.int32)

        def fun(a, idx):
            return mx.take_along_axis(a, idx, axis=0)

        out = mx.vmap(fun, in_axes=(0, 1))(a, idx)
        self.assertEqual(out.shape, (4, 2, 1))

        idx = mx.zeros((2, 1), mx.int32)

        out = mx.vmap(fun, in_axes=(0, None))(a, idx)
        self.assertEqual(out.shape, (4, 2, 1))

        a = mx.zeros((5, 1))
        idx = mx.zeros((4, 2, 1), mx.int32)

        out = mx.vmap(fun, in_axes=(None, 0))(a, idx)
        self.assertEqual(out.shape, (4, 2, 1))

        a = mx.zeros((4, 5, 3))
        idx = mx.zeros((2, 2, 1, 3), mx.int32)

        out = mx.vmap(fun, in_axes=(None, 0))(a, idx)
        self.assertEqual(out.shape, (2, 2, 5, 3))

    def test_vmap_put_along_axis(self):
        a = mx.zeros((4, 5, 1))
        idx = mx.ones((2, 4, 1), mx.int32)
        upd = mx.ones((2, 4, 1))

        def fun(a, idx, upd):
            return mx.put_along_axis(a, idx, upd, axis=0)

        out = mx.vmap(fun, in_axes=(0, 1, 1))(a, idx, upd)
        self.assertEqual(out.shape, (4, 5, 1))

        upd = mx.ones((2, 1))
        out = mx.vmap(fun, in_axes=(0, 1, None))(a, idx, upd)
        self.assertEqual(out.shape, (4, 5, 1))

        idx = mx.ones((2, 1), mx.int32)
        upd = mx.ones((2, 1))
        out = mx.vmap(fun, in_axes=(0, None, None))(a, idx, upd)
        self.assertEqual(out.shape, (4, 5, 1))

        a = mx.zeros((5, 1))
        idx = mx.ones((2, 4, 1), mx.int32)
        upd = mx.ones((2, 4, 1))
        out = mx.vmap(fun, in_axes=(None, 1, 1))(a, idx, upd)
        self.assertEqual(out.shape, (4, 5, 1))

    def test_vmap_split_vmap(self):
        def fun(x):
            a, b = mx.split(x, 2, 1)
            return mx.concatenate([b, a], 1)

        x = mx.ones((5, 6, 7))
        y = mx.ones((5, 4, 6, 7))
        fx = fun(x)
        fy = mx.vmap(fun, in_axes=1)(y)
        self.assertEqual(fx.shape, (5, 6, 7))
        self.assertEqual(fy.shape, (4, 5, 6, 7))

    def test_leaks(self):
        gc.collect()
        mx.synchronize()
        if mx.metal.is_available():
            mem_pre = mx.get_active_memory()
        else:
            mem_pre = 0

        def outer():
            d = {}

            def f(x):
                return d["x"]

            d["f"] = mx.vmap(f)
            d["x"] = mx.array([0] * 1000)

        for _ in range(5):
            outer()
            gc.collect()

        mx.synchronize()
        if mx.metal.is_available():
            mem_post = mx.get_active_memory()
        else:
            mem_post = 0

        self.assertEqual(mem_pre, mem_post)

    def test_vmap_flatten(self):
        def fun(x):
            return mx.flatten(x, 0, 1)

        x = mx.zeros((2, 3, 4))

        self.assertEqual(mx.vmap(fun)(x).shape, (2, 12))
        self.assertEqual(mx.vmap(fun, in_axes=(1,))(x).shape, (3, 8))
        self.assertEqual(mx.vmap(fun, in_axes=(2,))(x).shape, (4, 6))

    def test_vmap_conv(self):
        # vmap input only
        x = mx.random.uniform(shape=(2, 2, 5, 4))
        w = mx.random.uniform(shape=(8, 3, 4))

        expected = mx.stack([mx.conv1d(xi, w) for xi in x])
        out = mx.vmap(mx.conv1d, in_axes=(0, None))(x, w)
        self.assertTrue(mx.allclose(expected, out))

        x = mx.moveaxis(x, 0, 2)
        out = mx.vmap(mx.conv1d, in_axes=(2, None))(x, w)
        self.assertTrue(mx.allclose(expected, out))

        # vmap weights only
        x = mx.random.uniform(shape=(2, 5, 4))
        w = mx.random.uniform(shape=(3, 8, 3, 4))

        expected = mx.stack([mx.conv1d(x, wi) for wi in w])
        out = mx.vmap(mx.conv1d, in_axes=(None, 0))(x, w)
        self.assertTrue(mx.allclose(expected, out))

        w = mx.moveaxis(w, 0, 1)
        out = mx.vmap(mx.conv1d, in_axes=(None, 1))(x, w)
        self.assertTrue(mx.allclose(expected, out))

        # vmap weights and input
        x = mx.random.uniform(shape=(3, 2, 5, 4))
        w = mx.random.uniform(shape=(3, 8, 3, 4))

        expected = mx.stack([mx.conv1d(xi, wi) for xi, wi in zip(x, w)])
        out = mx.vmap(mx.conv1d, in_axes=(0, 0))(x, w)
        self.assertTrue(mx.allclose(expected, out))

        x = mx.random.uniform(shape=(2, 3, 5, 4))
        w = mx.random.uniform(shape=(8, 3, 4, 3))

        expected = mx.stack([mx.conv1d(x[:, i], w[..., i]) for i in range(3)])
        out = mx.vmap(mx.conv1d, in_axes=(1, 3))(x, w)
        self.assertTrue(mx.allclose(expected, out))

        # Test with groups
        x = mx.random.uniform(shape=(3, 2, 5, 8))
        w = mx.random.uniform(shape=(3, 2, 3, 4))

        def gconv(x, w):
            return mx.conv1d(x, w, groups=2)

        expected = mx.stack([gconv(xi, wi) for xi, wi in zip(x, w)])
        out = mx.vmap(gconv, in_axes=(0, 0))(x, w)
        self.assertTrue(mx.allclose(expected, out))

        # vmap with groups but it only maps over weights
        x = mx.random.uniform(shape=(2, 5, 8))

        expected = mx.stack([gconv(x, wi) for wi in w])
        out = mx.vmap(gconv, in_axes=(None, 0))(x, w)
        self.assertTrue(mx.allclose(expected, out))

    def test_vmap_pad(self):
        def pad2d(x, value=0.0):
            return mx.pad(x, ((1, 2), (0, 1)), constant_values=value)

        x = mx.arange(24, dtype=mx.float32).reshape(2, 3, 4)

        expected = mx.stack([pad2d(xi) for xi in x])
        out = mx.vmap(pad2d, in_axes=0)(x)
        self.assertTrue(mx.array_equal(out, expected))

        expected = mx.stack([pad2d(x[:, i, :]) for i in range(x.shape[1])])
        out = mx.vmap(pad2d, in_axes=1)(x)
        self.assertTrue(mx.array_equal(out, expected))

        expected = mx.stack([pad2d(x[:, :, i]) for i in range(x.shape[2])], axis=2)
        out = mx.vmap(pad2d, in_axes=-1, out_axes=-1)(x)
        self.assertTrue(mx.array_equal(out, expected))

        nested = mx.vmap(mx.vmap(lambda y: mx.pad(y, (1, 1))))
        out = nested(x)
        expected = mx.pad(x, ((0, 0), (0, 0), (1, 1)))
        self.assertTrue(mx.array_equal(out, expected))

        out = mx.vmap(
            lambda a, v: mx.pad(a, ((1, 1), (1, 1)), constant_values=v),
            in_axes=(0, None),
        )(x, mx.array(5.0))
        expected = mx.stack(
            [mx.pad(xi, ((1, 1), (1, 1)), constant_values=mx.array(5.0)) for xi in x]
        )
        self.assertTrue(mx.array_equal(out, expected))

        pad_values = mx.array([3.0, 4.0])
        with self.assertRaises(ValueError):
            mx.vmap(lambda a, v: mx.pad(a, ((1, 1), (1, 1)), constant_values=v))(
                x, pad_values
            )

    def test_vmap_types(self):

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

        vmap_transform = mx.vmap(transform)
        vmap_transform_tuple = mx.vmap(transform_tuple)
        vmap_transform_vector = mx.vmap(transform_vector)

        x_batch_tuple = (mx.array([1, 2, 3]), mx.array([4, 5, 6]))
        out1 = vmap_transform_tuple(x_batch_tuple)

        self.assertTrue(isinstance(out1, tuple))
        self.assertTrue(mx.array_equal(out1[0], mx.array([11, 12, 13])))
        self.assertTrue(mx.array_equal(out1[1], mx.array([40, 50, 60])))

        x_batch = State(mx.array([1, 2, 3]), mx.array([4, 5, 6]))
        out2 = vmap_transform(x_batch)
        self.assertTrue(isinstance(out2, State))
        self.assertTrue(mx.array_equal(out2.a, mx.array([11, 12, 13])))
        self.assertTrue(mx.array_equal(out2.b, mx.array([40, 50, 60])))

        x_batch_vector = Vector([mx.array([1, 2, 3]), mx.array([4, 5, 6])])
        out3 = vmap_transform_vector(x_batch_vector)
        self.assertTrue(isinstance(out3, Vector))
        self.assertTrue(mx.array_equal(out3[0], mx.array([11, 12, 13])))
        self.assertTrue(mx.array_equal(out3[1], mx.array([40, 50, 60])))

    def test_vmap_masked_scatter(self):
        def scatter_fn(x, m, src):
            x[m] = src
            return x

        # Batched sources
        a = mx.array([[10, 20, 30, 40], [50, 60, 70, 80]])
        mask = mx.array([[False, True, True, True], [True, False, True, True]])
        src = mx.array([[1, 2, 3], [4, 5, 6]])

        expected = mx.array([[10, 1, 2, 3], [4, 60, 5, 6]])
        vmap_scatter = mx.vmap(scatter_fn, in_axes=(0, 0, 0))
        out = vmap_scatter(a, mask, src)
        self.assertTrue(mx.array_equal(expected, out))

        # Shared source across batch (matching mask populations)
        a = mx.array([[0, 0, 0], [5, 5, 5]])
        mask = mx.array([[True, False, True], [False, True, True]])
        src = mx.array([9, 8])

        expected = mx.array([[9, 0, 8], [5, 9, 8]])
        vmap_scatter = mx.vmap(scatter_fn, in_axes=(0, 0, None))
        out = vmap_scatter(a, mask, src)
        self.assertTrue(mx.array_equal(expected, out))

        # Shared destination with batched mask and sources
        a = mx.array([10, 20, 30, 40])
        mask = mx.array([[True, False, False, True], [False, True, True, False]])
        src = mx.array([[1, 2], [3, 4]])

        expected = mx.array([[1, 20, 30, 2], [10, 3, 4, 40]])
        vmap_scatter = mx.vmap(scatter_fn, in_axes=(None, 0, 0))
        out = vmap_scatter(a, mask, src)
        self.assertTrue(mx.array_equal(expected, out))

        # Shared mask across batch with batched sources
        a = mx.array([[0, 0, 0, 0], [10, 20, 30, 40]])
        mask = mx.array([True, False, True, False])
        src = mx.array([[7, 8], [9, 10]])

        expected = mx.array([[7, 0, 8, 0], [9, 20, 10, 40]])
        vmap_scatter = mx.vmap(scatter_fn, in_axes=(0, None, 0))
        out = vmap_scatter(a, mask, src)
        self.assertTrue(mx.array_equal(expected, out))

        # Uneven mask populations with scalar broadcast
        a = mx.array([[0.0, 0.0, 0.0, 0.0], [10.0, 20.0, 30.0, 40.0]])
        mask = mx.array([[True, False, True, True], [False, True, False, False]])
        shared_src = mx.array(1.5)

        expected = mx.array(
            [[1.5, 0.0, 1.5, 1.5], [10.0, 1.5, 30.0, 40.0]], dtype=a.dtype
        )
        vmap_scatter = mx.vmap(scatter_fn, in_axes=(0, 0, None))
        out = vmap_scatter(a, mask, shared_src)
        self.assertTrue(mx.array_equal(expected, out))

        # Shared src with identical masks must restart for each batch
        a = mx.array([[0, 0, 0, 0, 0], [10, 20, 30, 40, 50]])
        mask = mx.array(
            [[True, True, True, False, False], [True, True, True, False, False]]
        )
        src = mx.array([1, 2, 3, 4, 5])

        expected = mx.array([[1, 2, 3, 0, 0], [1, 2, 3, 40, 50]])
        vmap_scatter = mx.vmap(scatter_fn, in_axes=(0, 0, None))
        out = vmap_scatter(a, mask, src)
        self.assertTrue(mx.array_equal(expected, out))

        # Double vmap
        a = mx.zeros((8, 8, 8))
        mask = mx.random.normal((8, 8, 8)) > 0
        src = mx.random.normal((8, 8))
        expected = mx.stack(
            [
                mx.stack(
                    [scatter_fn(a[i, j] + 0, mask[i, j], src[i]) for j in range(8)]
                )
                for i in range(8)
            ]
        )
        double_scatter = mx.vmap(
            mx.vmap(scatter_fn, in_axes=(0, 0, None)), in_axes=(0, 0, 0)
        )
        out = double_scatter(a + 0, mask, src)
        self.assertTrue(mx.array_equal(expected, out))

    def test_broadcast_axes_vmap(self):
        # Broadcast axes requires shapeless compile to properly test

        counter = [0]

        def fn(x, y):
            counter[0] += 1
            return mx.matmul(x, y)

        x = mx.random.normal((2, 3, 1, 4, 5))
        y = mx.random.normal((1, 2, 5, 6))
        z = mx.random.normal((3, 2, 1, 4, 5))
        w = mx.random.normal((2, 3, 5, 6))

        vmap_fn = mx.vmap(fn, in_axes=(0, 1))
        cvmap_fn = mx.compile(vmap_fn, shapeless=True)

        expected = vmap_fn(x, y)
        out = cvmap_fn(x, y)
        self.assertTrue(mx.array_equal(expected, out))
        self.assertEqual(2, counter[0])

        expected = vmap_fn(z, w)
        out = cvmap_fn(z, w)
        self.assertTrue(mx.array_equal(expected, out))
        self.assertEqual(3, counter[0])

        x = mx.random.normal((2, 3, 1, 4, 5))
        y = mx.random.normal((1, 2, 5, 6))
        z = mx.random.normal((2, 3, 1, 7, 2))
        w = mx.random.normal((1, 2, 2, 3))

        vmap_fn = mx.vmap(fn, in_axes=(0, None))
        cvmap_fn = mx.compile(vmap_fn, shapeless=True)

        expected = vmap_fn(x, y)
        out = cvmap_fn(x, y)
        self.assertTrue(mx.array_equal(expected, out))
        self.assertEqual(5, counter[0])

        expected = vmap_fn(z, w)
        out = cvmap_fn(z, w)
        self.assertTrue(mx.array_equal(expected, out))
        self.assertEqual(6, counter[0])

    def test_vmap_sort(self):
        a = mx.random.uniform(shape=(3, 5))
        expected = mx.stack([mx.sort(a[:, i]) for i in range(a.shape[1])], axis=1)
        for axis in (0, -1):
            out = mx.vmap(lambda x: mx.sort(x, axis=axis), in_axes=1, out_axes=1)(a)
            self.assertTrue(mx.array_equal(out, expected))

    def test_vmap_argsort(self):
        a = mx.random.uniform(shape=(3, 5))
        expected = mx.stack([mx.argsort(a[:, i]) for i in range(a.shape[1])], axis=1)
        for axis in (0, -1):
            out = mx.vmap(lambda x: mx.argsort(x, axis=axis), in_axes=1, out_axes=1)(a)
            self.assertTrue(mx.array_equal(out, expected))

    def test_vmap_view(self):
        a = mx.arange(16, dtype=mx.uint8).reshape(4, 4)
        b = mx.arange(16, dtype=mx.int32).reshape(4, 4)
        for x, dtype in [(a, mx.int8), (a, mx.int16), (a, mx.int32), (b, mx.uint8)]:
            for in_axes in [0, 1, -1]:
                expected = mx.stack(
                    [mx.take(x, i, axis=in_axes).view(dtype) for i in range(4)]
                )
                out = mx.vmap(lambda y: y.view(dtype), in_axes=in_axes)(x)
                self.assertTrue(mx.array_equal(out, expected))

    def test_vmap_as_strided(self):
        def strided(shape, strides, offset=0):
            return lambda x: mx.as_strided(x, shape, strides, offset)

        a = mx.arange(60).reshape(3, 4, 5)
        fn = strided((3, 2), (3, 2), 1)
        for in_axes in [0, 1, 2]:
            expected = mx.stack(
                [fn(mx.take(a, i, axis=in_axes)) for i in range(a.shape[in_axes])]
            )
            out = mx.vmap(fn, in_axes=in_axes)(a)
            self.assertTrue(mx.array_equal(out, expected))

        fn = strided((2, 2), (1, 1))
        out = mx.vmap(mx.vmap(fn, in_axes=1), in_axes=0)(a)
        expected = mx.stack(
            [mx.stack([fn(a[i, :, j]) for j in range(5)]) for i in range(3)]
        )
        self.assertTrue(mx.array_equal(out, expected))


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
