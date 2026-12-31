# Copyright © 2023 Apple Inc.

import io
import itertools
import math
import unittest

import mlx.core as mx
import mlx_tests
import numpy as np
from numpy.testing import assert_allclose


class TestLinalg(mlx_tests.MLXTestCase):
    def test_vector_norm(self):
        ords = [0, 1, 2, 3, 0.5, -1, -2, float("inf"), -float("inf")]

        # Shapes, axes, keepdims, ords across float32 and float16
        cases = [
            ((), [None, ()]),
            ((4,), [None, 0, -1, ()]),
            ((2, 3), [None, 0, 1, -1, (0, 1), ()]),
            ((2, 3, 4), [None, 1, -1, (0, 2), (0, 1, 2)]),
        ]
        for dtype_mx, dtype_np, tol in [
            (mx.float32, np.float32, 1e-5),
            (mx.float16, np.float16, 1e-2),
        ]:
            for shape, axes_list in cases:
                n = math.prod(shape)
                x_np = (
                    np.arange(1, n + 1, dtype=dtype_np).reshape(shape) / max(n, 1)
                    if n > 0
                    else np.array(2.5, dtype=dtype_np)
                )
                if shape == ():
                    x_np = np.array(-2.5, dtype=dtype_np)
                x_mx = mx.array(x_np)
                for axis in axes_list:
                    for keepdims in [False, True]:
                        for o in ords:
                            with self.subTest(
                                dtype=dtype_mx,
                                shape=shape,
                                axis=axis,
                                keepdims=keepdims,
                                ord=o,
                            ):
                                out_mx = mx.linalg.vector_norm(
                                    x_mx, axis=axis, keepdims=keepdims, ord=o
                                )
                                out_np = np.linalg.vector_norm(
                                    x_np, axis=axis, keepdims=keepdims, ord=o
                                )
                                self.assertEqual(out_mx.dtype, dtype_mx)
                                self.assertEqual(out_mx.shape, out_np.shape)
                                self.assertTrue(
                                    np.allclose(out_np, out_mx, atol=tol, rtol=tol)
                                )

        # bfloat16 check
        x_np = np.arange(1, 7, dtype=np.float32).reshape(2, 3) / 2.0
        x_bf16 = mx.array(x_np, dtype=mx.bfloat16)
        for o in ords:
            for axis in [None, -1, (0, 1)]:
                out_mx = mx.linalg.vector_norm(x_bf16, axis=axis, ord=o)
                out_np = np.linalg.vector_norm(
                    np.array(x_bf16.astype(mx.float32)), axis=axis, ord=o
                )
                self.assertEqual(out_mx.dtype, mx.bfloat16)
                self.assertEqual(out_mx.shape, out_np.shape)
                self.assertTrue(
                    np.allclose(out_np, out_mx.astype(mx.float32), atol=2e-2, rtol=2e-2)
                )

        # complex64 -> float32
        x_c = np.array([[1 + 2j, -3 + 4j], [0 - 1j, 2 - 2j]], dtype=np.complex64)
        x_mx_c = mx.array(x_c)
        for axis in [None, 0, -1, (0, 1)]:
            for keepdims in [False, True]:
                for o in ords:
                    out_mx = mx.linalg.vector_norm(
                        x_mx_c, axis=axis, keepdims=keepdims, ord=o
                    )
                    out_np = np.linalg.vector_norm(
                        x_c, axis=axis, keepdims=keepdims, ord=o
                    )
                    self.assertEqual(out_mx.dtype, mx.float32)
                    self.assertEqual(out_mx.shape, out_np.shape)
                    self.assertTrue(np.allclose(out_np, out_mx, atol=1e-5, rtol=1e-5))

        # Empty shapes: reduction over a zero-sized axis
        for shape, axis, keepdims, expected_shape in [
            ((0,), None, False, ()),
            ((0,), None, True, (1,)),
            ((2, 0), -1, False, (2,)),
            ((2, 0), -1, True, (2, 1)),
            ((2, 0), None, False, ()),
            ((3, 0, 3), 1, False, (3, 3)),
            ((3, 0, 3), 1, True, (3, 1, 3)),
        ]:
            x_empty = mx.zeros(shape, dtype=mx.float32)
            for o in ords:
                if o == -float("inf"):
                    with self.assertRaises(ValueError):
                        mx.linalg.vector_norm(
                            x_empty, axis=axis, keepdims=keepdims, ord=o
                        )
                    continue
                out_mx = mx.linalg.vector_norm(
                    x_empty, axis=axis, keepdims=keepdims, ord=o
                )
                self.assertEqual(out_mx.shape, expected_shape)
                self.assertEqual(out_mx.dtype, mx.float32)
                expected_val = 0.0 if o >= 0 else float("inf")
                self.assertTrue(
                    np.array_equal(
                        np.array(out_mx),
                        np.full(expected_shape, expected_val, dtype=np.float32),
                    )
                )

        # Empty shapes: reduction over a non-zero axis
        x_empty_np = np.zeros((3, 0, 3), dtype=np.float32)
        x_empty_mx = mx.array(x_empty_np)
        for keepdims in [False, True]:
            for o in ords:
                out_mx = mx.linalg.vector_norm(
                    x_empty_mx, axis=0, keepdims=keepdims, ord=o
                )
                out_np = np.linalg.vector_norm(
                    x_empty_np, axis=0, keepdims=keepdims, ord=o
                )
                self.assertEqual(out_mx.shape, out_np.shape)
                self.assertEqual(out_mx.dtype, mx.float32)

        # NaN and inf handling
        x_nan = mx.array([0.0, float("nan"), 2.0], dtype=mx.float32)
        for o in [1, 2, -1, -2, float("inf"), -float("inf")]:
            with self.subTest(nan_ord=o):
                self.assertTrue(mx.isnan(mx.linalg.vector_norm(x_nan, ord=o)).item())

        x_inf_np = np.array([1.0, float("inf"), 2.0], dtype=np.float32)
        x_inf_mx = mx.array(x_inf_np)
        for o in [0, 1, 2, -1, -2, float("inf"), -float("inf")]:
            with self.subTest(inf_ord=o):
                out_mx = mx.linalg.vector_norm(x_inf_mx, ord=o)
                out_np = np.linalg.vector_norm(x_inf_np, ord=o)
                self.assertTrue(
                    np.allclose(out_np, out_mx, atol=1e-5, rtol=1e-5, equal_nan=True)
                )

        # Invalid and duplicate axes
        x = mx.ones((2, 3))
        with self.assertRaises(IndexError):
            mx.linalg.vector_norm(x, axis=2)
        with self.assertRaises(IndexError):
            mx.linalg.vector_norm(x, axis=-3)
        with self.assertRaises(ValueError):
            mx.linalg.vector_norm(x, axis=(0, 0))
        with self.assertRaises(ValueError):
            mx.linalg.vector_norm(x, axis=(1, -1))

    def test_matrix_norm(self):
        x_np = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
        x = mx.array(x_np)
        self.assertEqual(mx.linalg.matrix_norm(x).item(), 5.0)
        for o in ["fro", 1, -1, 2, -2, "nuc", float("inf"), -float("inf")]:
            stream = mx.cpu if o in (2, -2, "nuc") else mx.default_device()
            out = mx.linalg.matrix_norm(x, ord=o, stream=stream)
            expected = np.linalg.matrix_norm(x_np, ord=o)
            with self.subTest(ord=o):
                self.assertAlmostEqual(out.item(), float(expected), places=5)

        # Reduce the last two axes and keep the batch shape
        b = mx.ones((2, 3, 3))
        self.assertTrue(np.array_equal(np.array(mx.linalg.matrix_norm(b)), [3.0, 3.0]))
        self.assertEqual(mx.linalg.matrix_norm(b, keepdims=True).shape, (2, 1, 1))

        # Integer input is promoted, so squares do not wrap
        i = mx.array([[100, 100], [100, 100]], dtype=mx.int8)
        self.assertEqual(mx.linalg.matrix_norm(i).dtype, mx.float32)
        self.assertAlmostEqual(mx.linalg.matrix_norm(i).item(), 200.0)

        # Complex input gives a real dtype
        c = mx.array([[1 + 2j, -3 + 4j], [0 - 1j, 2 - 2j]], dtype=mx.complex64)
        for o in [1, -1, float("inf"), -float("inf")]:
            self.assertEqual(mx.linalg.matrix_norm(c, ord=o).dtype, mx.float32)

    def test_norm(self):
        vector_ords = [None, 0.5, 0, 1, 2, 3, -1, float("inf"), -float("inf")]
        matrix_ords = [None, "fro", "nuc", -1, 1, -2, 2, float("inf"), -float("inf")]

        for shape in [(3,), (2, 3), (2, 3, 3)]:
            x_mx = mx.arange(1, math.prod(shape) + 1, dtype=mx.float32).reshape(shape)
            x_np = np.arange(1, math.prod(shape) + 1, dtype=np.float32).reshape(shape)
            # Test when at least one axis is provided
            for num_axes in range(1, len(shape)):
                if num_axes == 1:
                    ords = vector_ords
                else:
                    ords = matrix_ords
                for axis in itertools.combinations(range(len(shape)), num_axes):
                    for keepdims in [True, False]:
                        for o in ords:
                            stream = (
                                mx.cpu if o in ["nuc", -2, 2] else mx.default_device()
                            )
                            out_np = np.linalg.norm(
                                x_np, ord=o, axis=axis, keepdims=keepdims
                            )
                            out_mx = mx.linalg.norm(
                                x_mx, ord=o, axis=axis, keepdims=keepdims, stream=stream
                            )
                            with self.subTest(
                                shape=shape, ord=o, axis=axis, keepdims=keepdims
                            ):
                                self.assertEqual(out_mx.shape, out_np.shape)
                                self.assertTrue(
                                    np.allclose(out_np, out_mx, atol=1e-5, rtol=1e-6)
                                )

        # Test only ord provided
        for shape in [(3,), (2, 3)]:
            x_mx = mx.arange(1, math.prod(shape) + 1).reshape(shape)
            x_np = np.arange(1, math.prod(shape) + 1).reshape(shape)
            for o in [None, 1, -1, float("inf"), -float("inf")]:
                for keepdims in [True, False]:
                    out_np = np.linalg.norm(x_np, ord=o, keepdims=keepdims)
                    out_mx = mx.linalg.norm(x_mx, ord=o, keepdims=keepdims)
                    with self.subTest(shape=shape, ord=o, keepdims=keepdims):
                        self.assertEqual(out_mx.shape, out_np.shape)
                        self.assertTrue(
                            np.allclose(out_np, out_mx, atol=1e-5, rtol=1e-6)
                        )

        # Test no ord and no axis provided
        for shape in [(3,), (2, 3), (2, 3, 3)]:
            x_mx = mx.arange(1, math.prod(shape) + 1).reshape(shape)
            x_np = np.arange(1, math.prod(shape) + 1).reshape(shape)
            for keepdims in [True, False]:
                out_np = np.linalg.norm(x_np, keepdims=keepdims)
                out_mx = mx.linalg.norm(x_mx, keepdims=keepdims)
                with self.subTest(shape=shape, keepdims=keepdims):
                    self.assertEqual(out_mx.shape, out_np.shape)
                    self.assertTrue(np.allclose(out_np, out_mx, atol=1e-5, rtol=1e-6))

        # tests for negative indexing: -1/1/inf/-inf/
        norms = [-1, 1, -float("inf"), float("inf")]
        for shape in [(3, 3), (2, 3, 3), (2, 3, 3, 3)]:
            x_mx = mx.arange(1, math.prod(shape) + 1, dtype=mx.float32).reshape(shape)
            x_np = np.arange(1, math.prod(shape) + 1, dtype=np.float32).reshape(shape)
            neg_indices = [-i for i in range(1, x_np.ndim + 1)]
            neg_axes = [list(p) for p in itertools.permutations(neg_indices, 2)]
            for ord in norms:
                for axes in neg_axes:
                    out_np = np.linalg.norm(
                        x_np,
                        ord=ord,
                        axis=tuple(axes),
                    )
                    out_mx = mx.linalg.norm(x_mx, ord=ord, axis=axes)
                    with self.subTest(ord=ord, axes=axes):
                        self.assertTrue(
                            np.allclose(out_np, out_mx, atol=1e-5, rtol=1e-6)
                        )

    def test_complex_norm(self):
        for shape in [(3,), (2, 3), (2, 3, 3)]:
            x_np = np.random.uniform(size=shape).astype(
                np.float32
            ) + 1j * np.random.uniform(size=shape).astype(np.float32)
            x_mx = mx.array(x_np)
            out_np = np.linalg.norm(x_np)
            out_mx = mx.linalg.norm(x_mx)
            with self.subTest(shape=shape):
                self.assertTrue(np.allclose(out_np, out_mx, atol=1e-5, rtol=1e-6))
            for num_axes in range(1, len(shape)):
                for axis in itertools.combinations(range(len(shape)), num_axes):
                    out_np = np.linalg.norm(x_np, axis=axis)
                    out_mx = mx.linalg.norm(x_mx, axis=axis)
                    with self.subTest(shape=shape, axis=axis):
                        self.assertTrue(
                            np.allclose(out_np, out_mx, atol=1e-5, rtol=1e-6)
                        )

        x_np = np.random.uniform(size=(4, 4)).astype(
            np.float32
        ) + 1j * np.random.uniform(size=(4, 4)).astype(np.float32)
        x_mx = mx.array(x_np)
        out_np = np.linalg.norm(x_np, ord="fro")
        out_mx = mx.linalg.norm(x_mx, ord="fro")
        self.assertTrue(np.allclose(out_np, out_mx, atol=1e-5, rtol=1e-6))

    def test_qr_factorization(self):
        with self.assertRaises(ValueError):
            mx.linalg.qr(mx.array(0.0))

        with self.assertRaises(ValueError):
            mx.linalg.qr(mx.array([0.0, 1.0]))

        with self.assertRaises(ValueError):
            mx.linalg.qr(mx.array([[0, 1], [1, 0]]))

        A = mx.array([[2.0, 3.0], [1.0, 2.0]])
        Q, R = mx.linalg.qr(A, stream=mx.cpu)
        out = Q @ R
        self.assertTrue(mx.allclose(out, A))
        out = Q.T @ Q
        self.assertTrue(mx.allclose(out, mx.eye(2), rtol=1e-5, atol=1e-7))
        self.assertTrue(mx.allclose(mx.tril(R, -1), mx.zeros_like(R)))
        self.assertEqual(Q.dtype, mx.float32)
        self.assertEqual(R.dtype, mx.float32)

        # Multiple matrices
        B = mx.array([[-1.0, 2.0], [-4.0, 1.0]])
        A = mx.stack([A, B])
        Q, R = mx.linalg.qr(A, stream=mx.cpu)
        for a, q, r in zip(A, Q, R):
            out = q @ r
            self.assertTrue(mx.allclose(out, a))
            out = q.T @ q
            self.assertTrue(mx.allclose(out, mx.eye(2), rtol=1e-5, atol=1e-7))
            self.assertTrue(mx.allclose(mx.tril(r, -1), mx.zeros_like(r)))

        # Non square matrices
        for shape in [(4, 8), (8, 4)]:
            A = mx.random.uniform(shape=shape)
            Q, R = mx.linalg.qr(A, stream=mx.cpu)
            out = Q @ R
            self.assertTrue(mx.allclose(out, A, rtol=1e-4, atol=1e-6))
            out = Q.T @ Q
            self.assertTrue(
                mx.allclose(out, mx.eye(min(A.shape)), rtol=1e-4, atol=1e-6)
            )

        # Zero-size inputs. Both factors carry min(M, N) as a dimension, so
        # both are empty whichever dimension is zero.
        for shape in [(0, 0), (3, 0, 0), (0, 4, 4), (5, 0), (0, 5)]:
            A_np = np.zeros(shape, dtype=np.float32)
            Q, R = mx.linalg.qr(mx.array(A_np), stream=mx.cpu)
            mx.eval(Q, R)
            Q_np, R_np = np.linalg.qr(A_np)
            self.assertEqual(Q.shape, Q_np.shape)
            self.assertEqual(R.shape, R_np.shape)

    def test_qr_metal(self):
        if not mx.metal.is_available():
            self.skipTest("Metal is not available")

        def check(a, case, *, triangular=False):
            with self.subTest(shape=a.shape, case=case):
                m, n = a.shape[-2:]
                k = min(m, n)
                q, r = mx.linalg.qr(a, stream=mx.gpu)
                self.assertEqual(q.shape, a.shape[:-2] + (m, k))
                self.assertEqual(r.shape, a.shape[:-2] + (k, n))
                self.assertTrue(q.dtype == r.dtype == mx.float32)

                # Check each column in FP64 so large columns cannot hide errors.
                x, q, r = (np.asarray(t, np.float64) for t in (a, q, r))
                tol = 4 * np.finfo(np.float32).eps * math.sqrt(max(k, 1))
                error = np.linalg.norm(q @ r - x, axis=-2)
                self.assertTrue(np.all(error <= tol * np.linalg.norm(x, axis=-2)))
                gram = q.swapaxes(-1, -2) @ q
                np.testing.assert_allclose(gram - np.eye(k), 0, atol=2 * tol)
                np.testing.assert_array_equal(np.tril(r, -1), 0)
                if triangular:
                    np.testing.assert_array_equal(abs(r), abs(x))

        for shape in [(3, 3), (2, 3, 31, 32), (32, 33), (65, 65), (1025, 35)]:
            check(mx.random.normal(shape), "random")
        for shape in [(0, 4, 4), (5, 0), (0, 5), (40, 33)]:
            check(mx.zeros(shape), "zeros")
        for scale in [1e-30, 1e30]:
            check(mx.random.normal((65, 33)) * scale, scale)
        view = mx.random.normal((2, 67, 70))[:, :, ::2].swapaxes(-1, -2)
        check(view, "strided")
        check(mx.broadcast_to(view, (2, 2) + view.shape), "broadcast")
        check(mx.ones((33, 35)), "rank deficient")

        # Orthonormal columns spanning two panels.
        a = np.eye(32768, 33, dtype=np.float32)
        a[:, [0, -1]] = 0
        a[32:, 0], a[0, -1] = 1 / np.sqrt(len(a) - 32), 1
        check(mx.array(a), "long projection")
        check(mx.array(np.stack([a, -a])), "batched long projection")

        # Each thread adds small squared terms after a leading one.
        for n in (1, 2):
            x = np.full((2**20, n), 2.0**-12, dtype=np.float32)
            x[:1024] = 1
            check(mx.array(x), "long reduction")

        # Exercise panel and blocked updates near the FP32 limits.
        for n in (2, 33):
            a = np.eye(n, dtype=np.float32)
            a[-1, 0], a[0, -1], a[-1, -1] = 1, 1, 0.5
            check(mx.array(np.ldexp(a, 127)), "large")
            a[0, -1], a[-1, -1] = 0, 2
            check(mx.array(np.ldexp(a, -126)), "small")
            a[:, [0, -1]] *= [2.0**126, 2.0**-126]
            check(mx.array(a), "mixed scales")

        # A normwise check alone would miss a lost diagonal.
        check(mx.array([[1e-40, 0.0], [0.0, -2e-40]]), "subnormal", triangular=True)
        for d in (1e-24, 1e-38):
            check(mx.array([[1.0, 2e38], [0.0, d]]), d, triangular=True)

    def test_svd_decomposition(self):
        A = mx.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=mx.float32)
        U, S, Vt = mx.linalg.svd(A, compute_uv=True, stream=mx.cpu)
        self.assertTrue(
            mx.allclose(U[:, : len(S)] @ mx.diag(S) @ Vt, A, rtol=1e-5, atol=1e-7)
        )

        S = mx.linalg.svd(A, compute_uv=False, stream=mx.cpu)
        self.assertTrue(
            mx.allclose(
                mx.linalg.norm(S), mx.linalg.norm(A, ord="fro"), rtol=1e-5, atol=1e-7
            )
        )

        # Multiple matrices
        B = A + 10.0
        AB = mx.stack([A, B])
        Us, Ss, Vts = mx.linalg.svd(AB, compute_uv=True, stream=mx.cpu)
        for M, U, S, Vt in zip([A, B], Us, Ss, Vts):
            self.assertTrue(
                mx.allclose(U[:, : len(S)] @ mx.diag(S) @ Vt, M, rtol=1e-5, atol=1e-7)
            )

        Ss = mx.linalg.svd(AB, compute_uv=False, stream=mx.cpu)
        for M, S in zip([A, B], Ss):
            self.assertTrue(
                mx.allclose(
                    mx.linalg.norm(S),
                    mx.linalg.norm(M, ord="fro"),
                    rtol=1e-5,
                    atol=1e-7,
                )
            )

        # Zero-size inputs. When only one of the dimensions is zero the
        # factors are not empty and hold the identity, like numpy.
        for shape in [(0, 4, 4), (3, 0, 0), (2, 5, 0), (2, 0, 5), (5, 0), (0, 5)]:
            a_np = np.zeros(shape, dtype=np.float32)
            U, S, Vt = mx.linalg.svd(mx.array(a_np), stream=mx.cpu)
            mx.eval(U, S, Vt)
            U_np, S_np, Vt_np = np.linalg.svd(a_np)
            self.assertEqual(U.shape, U_np.shape)
            self.assertEqual(S.shape, S_np.shape)
            self.assertEqual(Vt.shape, Vt_np.shape)
            self.assertTrue(np.array_equal(np.array(U), U_np))
            self.assertTrue(np.array_equal(np.array(Vt), Vt_np))

            S_only = mx.linalg.svd(mx.array(a_np), compute_uv=False, stream=mx.cpu)
            mx.eval(S_only)
            self.assertEqual(S_only.shape, S_np.shape)

        # Test float64 - use CPU stream since float64 is not supported on GPU
        with mx.stream(mx.cpu):
            A_f64 = mx.array(
                [[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]], dtype=mx.float64
            )
            U_f64, S_f64, Vt_f64 = mx.linalg.svd(A_f64, compute_uv=True)
            mx.eval(U_f64, S_f64, Vt_f64)
            self.assertTrue(
                mx.allclose(
                    U_f64[:, : len(S_f64)] @ mx.diag(S_f64) @ Vt_f64,
                    A_f64,
                    rtol=1e-5,
                    atol=1e-7,
                )
            )
            self.assertEqual(S_f64.dtype, mx.float64)

        with mx.stream(mx.cpu):
            A_c64 = mx.array(
                [[1.0 + 1j, 2.0 + 2j], [3.0 + 3j, 4.0 + 4j]], dtype=mx.complex64
            )
            U_c64, S_c64, Vt_c64 = mx.linalg.svd(A_c64, compute_uv=True)
            mx.eval(U_c64, S_c64, Vt_c64)
            self.assertTrue(
                mx.allclose(
                    U_c64[:, : len(S_c64)] @ mx.diag(S_c64) @ Vt_c64,
                    A_c64,
                    rtol=1e-5,
                    atol=1e-7,
                )
            )
            self.assertEqual(S_c64.dtype, mx.float32)
            self.assertEqual(U_c64.dtype, mx.complex64)
            self.assertEqual(Vt_c64.dtype, mx.complex64)

    def test_svdvals(self):
        # svd is CPU-only on some backends (e.g. CUDA), so run on the CPU stream,
        # like test_svd_decomposition. Full rank with well-separated singular
        # values: a rank-deficient matrix has a ~0 singular value whose rounding
        # differs across SVD backends.
        with mx.stream(mx.cpu):
            A = mx.array([[3, 1, 1], [1, 3, 1], [1, 1, 3], [2, 0, 1]], dtype=mx.float32)

            # svdvals returns the same singular values as svd(compute_uv=False)
            self.assertTrue(
                mx.allclose(
                    mx.linalg.svdvals(A),
                    mx.linalg.svd(A, compute_uv=False),
                    rtol=1e-5,
                    atol=1e-7,
                )
            )

            # and matches numpy
            self.assertTrue(
                mx.allclose(
                    mx.linalg.svdvals(A),
                    mx.array(np.linalg.svd(np.array(A), compute_uv=False)),
                    rtol=1e-5,
                    atol=1e-6,
                )
            )

            # batched input: one set of singular values per matrix
            AB = mx.stack([A, A + 10.0])
            self.assertEqual(mx.linalg.svdvals(AB).shape, (2, 3))
            self.assertTrue(
                mx.allclose(
                    mx.linalg.svdvals(AB),
                    mx.linalg.svd(AB, compute_uv=False),
                    rtol=1e-5,
                    atol=1e-7,
                )
            )

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_svd_metal(self):
        def check(a, *, rtol=0, atol=None):
            m, n = a.shape[-2:]
            k = min(m, n)
            u, s, vh = mx.linalg.svd(a, stream=mx.gpu)
            vals = mx.linalg.svd(a, compute_uv=False, stream=mx.gpu)
            dtype = np.complex128 if a.dtype == mx.complex64 else np.float64
            ref = np.asarray(a, dtype=dtype)
            expected = np.linalg.svd(ref, compute_uv=False)
            if atol is None:
                atol = 5e-6 * expected.max(axis=-1, keepdims=True, initial=0)
            for v in (s, vals):
                self.assertEqual(v.dtype, mx.float32)
                self.assertEqual(v.shape, expected.shape)
                self.assertTrue(np.allclose(v, expected, rtol=rtol, atol=atol))

            self.assertEqual((u.dtype, vh.dtype), (a.dtype, a.dtype))
            u, vh = np.asarray(u, dtype=dtype), np.asarray(vh, dtype=dtype)
            for q, dim in ((u, m), (vh, n)):
                self.assertEqual(q.shape, a.shape[:-2] + (dim, dim))
                gram = q.conj().swapaxes(-1, -2) @ q
                assert_allclose(gram - np.eye(dim), 0, atol=1e-5)
            s = np.asarray(s)
            self.assertTrue(np.all(np.diff(s) <= 0) and np.all(s >= 0))
            out = (u[..., :k] * s[..., None, :]) @ vh[..., :k, :]
            error = np.linalg.norm(out - ref, axis=(-2, -1))
            norm = np.linalg.norm(ref, axis=(-2, -1))
            self.assertTrue(np.all(error <= 5e-6 * norm))
            if rtol:
                assert_allclose(out, ref, rtol=1e-5, atol=1e-5)

        key = mx.random.key(42)
        for dtype in (mx.float32, mx.complex64):
            x = mx.random.normal((2, 3, 7, 5), dtype, key=key)
            y = mx.random.normal((2, 97, 96), dtype, key=key)
            for a in [
                mx.random.normal((1, 1), dtype, key=key),
                x,
                x.swapaxes(-1, -2),
                mx.broadcast_to(x[0, 0], (4, 7, 5)),
                mx.ones((5, 4), dtype=dtype),
                mx.zeros((2, 0, 5), dtype=dtype),
                mx.zeros((0, 3, 3), dtype=dtype),
                mx.random.normal((64, 64), dtype, key=key),
                y,
                y.swapaxes(-1, -2),
                mx.eye(96).astype(dtype)[:, ::2],
                mx.zeros((96, 96), dtype=dtype),
            ]:
                with self.subTest(shape=a.shape, dtype=dtype):
                    check(a, rtol=1e-5, atol=1e-5)

        rng = np.random.default_rng(42)
        x = rng.standard_normal((257, 257), dtype=np.float32)
        for a in [
            np.stack([x, x * 1e-12]),
            rng.standard_normal((2, 512, 512), dtype=np.float32),
            rng.standard_normal((513, 128), dtype=np.float32),
            rng.standard_normal((127, 511), dtype=np.float32),
            np.eye(257, 256) + 1.25 * np.eye(257, 256, k=-1),
            x[:253, :255],
            x[:, :4] @ x[:4, :131],
            x[:, :1] @ x[:1, :],
            x * np.geomspace(1e-35, 1, len(x), dtype=np.float32)[:, None],
            x * (x > 2.75),
            np.diag(np.arange(191) % 3),
        ]:
            with self.subTest(shape=a.shape):
                check(mx.array(a, dtype=mx.float32))

        # Jacobi convergence for repeated rows and wide ranges of magnitudes.
        rows = np.repeat([[6, -1], [5, 4]], 1024, axis=0)
        for a in (rows, np.tri(512, 64)):
            check(mx.array(a, dtype=mx.float32), rtol=1e-5, atol=0)
        a = np.random.default_rng(2).standard_normal((256, 256, 2), dtype=np.float32)
        a = a.view(np.complex64).reshape(256, 256)
        check(mx.array(a * np.geomspace(1, 1e-35, 256, dtype=np.float32)[:, None]))

        # Small correlations shift one singular value by (n - 1) * c.
        for n, dtype, c in [(89, np.float32, 2e-7), (128, np.complex64, -5e-8)]:
            a = np.full((n, n), c, dtype=dtype)
            np.fill_diagonal(a, 1)
            check(mx.array(a))

        # Small reflector updates accumulate in the last column.
        c = 2.0**-12
        a = np.eye(513, 512, k=-1, dtype=np.float32)
        a -= np.triu(np.full_like(a, c * c))
        a[0, ::2] = 0
        a[-1] = c
        a[:-1, -1], a[-1, -1] = -32 * c, 32
        with self.subTest(shape=a.shape):
            check(mx.array(a))

        # Small Jacobi rotations must preserve the norm of the first vector.
        a = np.diag(np.linspace(0.999, 1.001, 256, dtype=np.complex64))
        a[0, 0], a[1:, 0] = 1.1, 5e-5
        with self.subTest(shape=a.shape, dtype=a.dtype):
            check(mx.array(a))

        # Close singular values stress the product used to recover the vectors.
        a = np.eye(1024) + 1e-3 * np.eye(1024, k=1)
        _, _, vh = mx.linalg.svd(mx.array(a), stream=mx.gpu)
        norms = np.sum(np.square(np.asarray(vh), dtype=float), axis=0)
        assert_allclose(norms, 1, rtol=0, atol=1e-5)

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_svd_metal_numerics(self):
        def values(a):
            return np.asarray(
                mx.linalg.svd(mx.array(a), compute_uv=False, stream=mx.gpu)
            )

        def full(a):
            return tuple(map(np.asarray, mx.linalg.svd(mx.array(a), stream=mx.gpu)))

        for n in (1, 257):
            x = np.random.default_rng(42).standard_normal((n, n), dtype=np.float32)
            mixed = np.stack([x, x, x * 0.125, x])
            mixed[1, 0, 0], mixed[3, 0, 0] = np.inf, np.nan
            vals = values(mixed)
            for out in (*full(mixed), vals):
                self.assertTrue(np.isnan(out[[1, 3]]).all())
                self.assertTrue(np.isfinite(out[[0, 2]]).all())
            assert_allclose(vals[0] * 0.125, vals[2], rtol=1e-6)

        # Preserve tiny singular values on both sides of the algorithm switch.
        for n in (2, 89, 90, 91, 96):
            batch = np.stack([np.eye(n, dtype=np.float32)] * 3)
            batch[0, -1, -1] = -1e-30
            batch[1, 0, 0] = 2.0**120
            batch[2, 0, :2] = [1e-8, 1]
            u, s, vh = full(batch)
            expected = [1e-30, 1, 1e-8 / np.sqrt(2)]
            diag = batch[0].diagonal()
            for v in (s, values(batch)):
                assert_allclose(v[0], abs(diag), rtol=1e-6)
                assert_allclose(v[:, -1], expected, rtol=1e-6)
            norm = mx.linalg.norm(mx.array(batch), ord=-2, axis=(-2, -1), stream=mx.gpu)
            assert_allclose(norm, expected, rtol=1e-6)
            assert_allclose(((u[0] * s[0]) @ vh[0]).diagonal(), diag, rtol=1e-6)

        a = np.array([[1, 1], [1, -1]], dtype=np.float32)
        b = np.array([[1, 1e-35], [0, 1e-35j]], dtype=np.complex64)
        for x, scale in [(a, 1e-38), (a, 1e38), (b, 1)]:
            u, s, vh = full(x * scale)
            assert_allclose((u * (s / scale)) @ vh, x, rtol=1e-6)

        # The two smaller singular values are subnormal at the first scale.
        a = np.array(
            [[1.5, 1, 0, 0], [1, 1.5, 0, 0], [0, 0, 1.25, 1], [0, 0, 1, 1.25]],
            dtype=np.float32,
        )
        scales = np.array([2.0**-126, 2.0**-130, 1], dtype=np.float32)
        x = a * scales[:, None, None]
        spectrum = np.array([2.5, 2.25, 0.5, 0.25], dtype=np.float32)
        for v in (full(x)[1], values(x)):
            assert_allclose(v, scales[:, None] * spectrum, rtol=1e-6)

        for order, expected in [(2, 2.5), (-2, 0.25), ("nuc", 5.5)]:
            norm = mx.linalg.norm(mx.array(a), ord=order, stream=mx.gpu)
            assert_allclose(norm, expected, rtol=1e-6)

        a = np.zeros((2**18, 2), dtype=np.float32)
        a[0, 0], a[1:, 1] = 1, 1e-30
        for x in (a, np.linspace(-1, 1, 65536, dtype=np.float32)[:, None]):
            assert_allclose(
                values(x), np.linalg.norm(x.astype(float), axis=0), rtol=1e-6
            )

        rng = np.random.default_rng(42)
        for m in (4097, 8193):
            a = rng.standard_normal((2, m, 91), dtype=np.float32)
            expected = np.linalg.svd(a.astype(float), compute_uv=False)
            for x in (a, a.swapaxes(-2, -1)):
                assert_allclose(values(x), expected, rtol=5e-6)

    def test_inverse(self):
        A = mx.array([[1, 2, 3], [6, -5, 4], [-9, 8, 7]], dtype=mx.float32)
        A_inv = mx.linalg.inv(A, stream=mx.cpu)
        self.assertTrue(mx.allclose(A @ A_inv, mx.eye(A.shape[0]), rtol=0, atol=1e-6))

        # Multiple matrices
        B = A - 100
        AB = mx.stack([A, B])
        invs = mx.linalg.inv(AB, stream=mx.cpu)
        for M, M_inv in zip(AB, invs):
            self.assertTrue(
                mx.allclose(M @ M_inv, mx.eye(M.shape[0]), rtol=0, atol=1e-5)
            )

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_inverse_metal(self):
        with mx.stream(mx.gpu), mx.config.scoped_update(MLX_ENABLE_TF32=1):
            with self.assertRaises(ValueError):
                mx.linalg.inv(mx.ones((2, 3)))

            # A cyclic row shift distinguishes the permutation from its inverse.
            a = mx.eye(64) + 0.02 * mx.random.normal((64, 64), key=mx.random.key(0))
            a = mx.roll(a, 1, axis=0)
            batch = mx.broadcast_to(mx.stack([a, a.T]), (3, 2, 64, 64))
            for x in (a, a.T, batch, mx.zeros((2, 0, 0)), mx.zeros((0, 3, 3))):
                expected = np.linalg.inv(np.asarray(x).astype(np.float64))
                assert_allclose(mx.linalg.inv(x), expected, atol=1e-6)

            # Modified Wilkinson matrix with large pivot growth when factoring A.
            for n in (32, 33):
                a = np.eye(n) - np.tri(n, k=-1)
                a[:, -1] = 1
                a[-1, -2] = -0.5
                out = mx.linalg.inv(mx.array(a, dtype=mx.float32))
                assert_allclose(a @ np.asarray(out), np.eye(n), atol=1e-6)

            # Small corrections to the diagonal can round away during the solve.
            a = np.eye(64) - np.tri(64, k=-1)
            a[:, -1] = 1
            out = mx.linalg.inv(mx.array(a.T, dtype=mx.float32))
            assert_allclose(a.T @ np.asarray(out), np.eye(64), atol=1e-6)

            singular = mx.array([[1.0, 2.0], [2.0, 4.0]])
            self.assertFalse(mx.all(mx.isfinite(mx.linalg.inv(singular))))

    def test_tri_inverse(self):
        for upper in (False, True):
            A = mx.array([[1, 0, 0], [6, -5, 0], [-9, 8, 7]], dtype=mx.float32)
            B = mx.array([[7, 0, 0], [3, -2, 0], [1, 8, 3]], dtype=mx.float32)
            if upper:
                A = A.T
                B = B.T
            AB = mx.stack([A, B])
            invs = mx.linalg.tri_inv(AB, upper=upper, stream=mx.cpu)
            for M, M_inv in zip(AB, invs):
                self.assertTrue(
                    mx.allclose(M @ M_inv, mx.eye(M.shape[0]), rtol=0, atol=1e-5)
                )

        # Ensure that tri_inv will 0-out the supposedly 0 triangle
        x = mx.random.normal((2, 8, 8))
        y1 = mx.linalg.tri_inv(x, upper=True, stream=mx.cpu)
        y2 = mx.linalg.tri_inv(x, upper=False, stream=mx.cpu)
        self.assertTrue(mx.all(y1 == mx.triu(y1)))
        self.assertTrue(mx.all(y2 == mx.tril(y2)))

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_tri_inverse_metal(self):
        shapes = [(0, 0), (2, 0, 0), (0, 3, 3)]
        shapes += [(2, n, n) for n in (1, 3, 31, 32, 33, 128, 129, 173, 256, 257)]
        for shape in shapes:
            n = shape[-1]
            a = mx.eye(n) + 0.05 * mx.random.normal(shape)
            a = mx.where(mx.tri(n), a, mx.nan)
            for upper, x in ((False, a), (True, a.swapaxes(-1, -2))):
                tri = np.triu if upper else np.tril
                out = mx.linalg.tri_inv(x, upper=upper, stream=mx.gpu)
                ref = np.linalg.inv(tri(x).astype(np.float64))
                assert_allclose(out, ref, rtol=1e-5, atol=1e-6)
                np.testing.assert_array_equal(out, tri(out))

        # Exercise subnormal inputs and outputs across a block boundary.
        a = np.eye(33, dtype=np.float32)
        a[-1, :2] = 1
        a[:, :2] *= [2.0**-127, 2.0**127]
        out = mx.linalg.tri_inv(mx.array(a), stream=mx.gpu)
        assert_allclose(a.astype(np.float64) @ np.asarray(out), np.eye(33), atol=1e-6)

        # Two terms of magnitude 2^128 cancel in the block product.
        a = np.eye(128, dtype=np.float32)
        a[np.arange(65, 128), np.arange(64, 127)] = 4
        a[64, 0], a[65, 0] = 4, 16
        out = mx.linalg.tri_inv(mx.array(a), stream=mx.gpu)
        np.testing.assert_array_equal(
            a.astype(np.float64) @ np.asarray(out), np.eye(128)
        )

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_tri_inverse_metal_underflow(self):
        for n in (2, 33, 129, 1025):
            a = np.stack([np.eye(n, dtype=np.float32)] * 2)
            # The product tiny * 0.5 must survive until division by tiny.
            a[0, 0, 0] = 2
            a[0, -1, 0] = a[0, -1, -1] = np.finfo(np.float32).tiny
            # Scaling the last row by a full 2^24 would overflow.
            a[1, 0, 0] = 2.0**90
            a[1, -1, 0] = 2.0**104
            a[1, -1, -1] = 2.0**-101
            for upper, x in ((False, a), (True, a[:, ::-1, ::-1].copy())):
                out = mx.linalg.tri_inv(mx.array(x), upper=upper, stream=mx.gpu)
                inv = np.asarray(out, dtype=np.float64)
                entry = inv[:, 0, -1] if upper else inv[:, -1, 0]
                assert_allclose(entry, [-0.5, -(2.0**115)])
                eye = np.broadcast_to(np.eye(n), x.shape)
                assert_allclose(x @ inv, eye, atol=1e-6)
                assert_allclose(inv @ x, eye, atol=1e-6)

    def test_cholesky(self):
        sqrtA = mx.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=mx.float32
        )
        A = sqrtA.T @ sqrtA / 81
        L = mx.linalg.cholesky(A, stream=mx.cpu)
        U = mx.linalg.cholesky(A, upper=True, stream=mx.cpu)
        self.assertTrue(mx.allclose(L @ L.T, A, rtol=1e-5, atol=1e-7))
        self.assertTrue(mx.allclose(U.T @ U, A, rtol=1e-5, atol=1e-7))

        # Multiple matrices
        B = A + 1 / 9
        AB = mx.stack([A, B])
        Ls = mx.linalg.cholesky(AB, stream=mx.cpu)
        for M, L in zip(AB, Ls):
            self.assertTrue(mx.allclose(L @ L.T, M, rtol=1e-5, atol=1e-7))

        if mx.is_available(mx.gpu):
            # The matrix above is singular, so its factor is undefined past the
            # rank boundary. Compare the GPU and CPU on positive definite inputs.
            mx.random.seed(7)
            # Use a partial final panel on Metal and keep the large cuSOLVER case.
            n_large = 513 if mx.metal.is_available() else 2048
            for batch, n in [((), 3), ((2,), n_large), ((2, 3), 65), ((16,), 8)]:
                x = mx.random.normal(batch + (n, n))
                A = x @ mx.swapaxes(x, -1, -2) + n * mx.eye(n)
                for upper in [False, True]:
                    G = mx.linalg.cholesky(A, upper=upper, stream=mx.gpu)
                    C = mx.linalg.cholesky(A, upper=upper, stream=mx.cpu)
                    self.assertTrue(mx.allclose(G, C, rtol=1e-4, atol=1e-5))
                    tri = mx.tril(G, k=-1) if upper else mx.triu(G, k=1)
                    self.assertTrue(mx.all(tri == 0))

            # Empty and non contiguous inputs
            for shape in [(0, 0), (0, 3, 3), (2, 0, 0)]:
                G = mx.linalg.cholesky(mx.zeros(shape), stream=mx.gpu)
                mx.eval(G)
                self.assertEqual(G.shape, shape)
            At = mx.swapaxes(A, -1, -2)
            self.assertTrue(
                mx.allclose(
                    mx.linalg.cholesky(At, stream=mx.gpu),
                    mx.linalg.cholesky(At, stream=mx.cpu),
                    rtol=1e-4,
                    atol=1e-5,
                )
            )

    def test_pseudo_inverse(self):
        A = mx.array([[1, 2, 3], [6, -5, 4], [-9, 8, 7]], dtype=mx.float32)
        A_plus = mx.linalg.pinv(A, stream=mx.cpu)
        self.assertTrue(mx.allclose(A @ A_plus @ A, A, rtol=0, atol=1e-5))

        # Multiple matrices
        B = A - 100
        AB = mx.stack([A, B])
        pinvs = mx.linalg.pinv(AB, stream=mx.cpu)
        for M, M_plus in zip(AB, pinvs):
            self.assertTrue(mx.allclose(M @ M_plus @ M, M, rtol=0, atol=1e-3))

        # Test singular matrix
        A = mx.array([[4.0, 1.0], [4.0, 1.0]])
        A_plus = mx.linalg.pinv(A, stream=mx.cpu)
        self.assertTrue(mx.allclose(A @ A_plus @ A, A))

        # Zero-size inputs. The result takes the shape of the transposed input.
        for shape in [(0, 0), (0, 3), (3, 0), (0, 2, 2), (2, 0, 0), (0, 4, 3)]:
            A_np = np.zeros(shape, dtype=np.float32)
            A_plus = mx.linalg.pinv(mx.array(A_np), stream=mx.cpu)
            mx.eval(A_plus)
            self.assertEqual(A_plus.shape, np.linalg.pinv(A_np).shape)

    def assert_uses_qr(self, out, expected):
        # Look for the QR primitive in the graph of an array not yet evaluated.
        buf = io.StringIO()
        mx.export_to_dot(buf, out)
        self.assertEqual("QRF" in buf.getvalue(), expected)

    def test_pseudo_inverse_tall_wide(self):
        # Shapes on both sides of the switch to QR on the CPU and the GPU.
        mx.random.seed(0)
        gpu = mx.metal.is_available()
        stream = mx.gpu if gpu else mx.cpu
        for m, n, cpu_qr, gpu_qr in [
            (16, 8, True, False),
            (96, 64, False, True),
            (200, 8, True, True),
            (200, 96, True, False),
            (4096, 96, True, True),
        ]:
            uses_qr = gpu_qr if gpu else cpu_qr
            low_rank = mx.random.normal((m, 3)) @ mx.random.normal((3, n))
            a = mx.stack([mx.random.normal((m, n)), low_rank, mx.zeros((m, n))])
            for x in (a, a.swapaxes(-1, -2)):
                with self.subTest(shape=x.shape):
                    rcond = 10 * max(m, n) * np.finfo(np.float32).eps
                    expected = np.linalg.pinv(np.asarray(x, np.float64), rcond)
                    out = mx.linalg.pinv(x, stream=stream)
                    self.assert_uses_qr(out, uses_qr)
                    assert_allclose(out, expected, atol=1e-4)
                    out = mx.vmap(lambda y: mx.linalg.pinv(y, stream=stream))(x)
                    self.assert_uses_qr(out, uses_qr)
                    assert_allclose(out, expected, atol=1e-4)

    def test_pseudo_inverse_memory(self):
        # The m x m factor U must not be formed: it alone would take 64 MB.
        stream = mx.gpu if mx.metal.is_available() else mx.cpu
        a = mx.random.normal((4000, 16))
        mx.eval(a)
        mx.synchronize()
        mx.reset_peak_memory()
        base = mx.get_active_memory()
        out = mx.linalg.pinv(a, stream=stream)
        self.assert_uses_qr(out, True)
        mx.eval(out)
        self.assertLess(mx.get_peak_memory() - base, 16e6)

    def test_qr_vmap(self):
        a = mx.random.normal((5, 3, 4))
        for ax in range(3):
            q, r = mx.vmap(lambda x: mx.linalg.qr(x, stream=mx.cpu), in_axes=ax)(a)
            q2, r2 = mx.linalg.qr(mx.moveaxis(a, ax, 0), stream=mx.cpu)
            self.assertTrue(mx.array_equal(q, q2))
            self.assertTrue(mx.array_equal(r, r2))

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_pseudo_inverse_metal(self):
        a = mx.array([[[1, 2, 3], [4, 5, 6]], [[1, 2, 3], [2, 4, 6]]], mx.float32)
        with mx.stream(mx.gpu), mx.config.scoped_update(MLX_ENABLE_TF32=1):
            for x in (a, mx.swapaxes(a, -1, -2), mx.zeros((2, 0, 3))):
                expected = np.linalg.pinv(np.asarray(x))
                assert_allclose(mx.linalg.pinv(x), expected, atol=1e-5)
                assert_allclose(mx.vmap(mx.linalg.pinv)(x), expected, atol=1e-5)
            self.assertEqual(mx.config.get("MLX_ENABLE_TF32", 0), 1)

    def test_cholesky_inv(self):
        mx.random.seed(7)

        sqrtA = mx.array(
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], dtype=mx.float32
        )
        A = sqrtA.T @ sqrtA / 81

        N = 3
        A = mx.random.uniform(shape=(N, N))
        A = A @ A.T

        for upper in (False, True):
            L = mx.linalg.cholesky(A, upper=upper, stream=mx.cpu)
            A_inv = mx.linalg.cholesky_inv(L, upper=upper, stream=mx.cpu)
            self.assertTrue(mx.allclose(A @ A_inv, mx.eye(N), atol=1e-4))

        # Multiple matrices
        B = A + 1 / 9
        AB = mx.stack([A, B])
        Ls = mx.linalg.cholesky(AB, stream=mx.cpu)
        for upper in (False, True):
            Ls = mx.linalg.cholesky(AB, upper=upper, stream=mx.cpu)
            AB_inv = mx.linalg.cholesky_inv(Ls, upper=upper, stream=mx.cpu)
            for M, M_inv in zip(AB, AB_inv):
                self.assertTrue(mx.allclose(M @ M_inv, mx.eye(N), atol=1e-4))

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_cholesky_inv_metal(self):
        a = mx.array([[[4, 1], [1, 3]], [[2, -1], [-1, 2]]], mx.float32)
        with mx.stream(mx.gpu), mx.config.scoped_update(MLX_ENABLE_TF32=1):
            for x in (a[0], a, mx.zeros((2, 0, 0))):
                expected = np.linalg.inv(np.asarray(x))
                L = mx.linalg.cholesky(x)
                for upper, factor in ((False, L), (True, L.swapaxes(-1, -2))):
                    out = mx.linalg.cholesky_inv(factor, upper=upper)
                    assert_allclose(out, expected, atol=1e-6)

    def test_cross_product(self):
        a = mx.array([1.0, 2.0, 3.0])
        b = mx.array([4.0, 5.0, 6.0])
        result = mx.linalg.cross(a, b)
        expected = np.cross(a, b)
        self.assertTrue(np.allclose(result, expected))

        # Test with negative values
        a = mx.array([-1.0, -2.0, -3.0])
        b = mx.array([4.0, -5.0, 6.0])
        result = mx.linalg.cross(a, b)
        expected = np.cross(a, b)
        self.assertTrue(np.allclose(result, expected))

        # Test with integer values
        a = mx.array([1, 2, 3])
        b = mx.array([4, 5, 6])
        result = mx.linalg.cross(a, b)
        expected = np.cross(a, b)
        self.assertTrue(np.allclose(result, expected))

        # Test with 2D arrays and axis parameter
        a = mx.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        b = mx.array([[4.0, 5.0, 6.0], [1.0, 2.0, 3.0]])
        result = mx.linalg.cross(a, b, axis=1)
        expected = np.cross(a, b, axis=1)
        self.assertTrue(np.allclose(result, expected))

        # Test with broadcast
        a = mx.random.uniform(shape=(2, 1, 3))
        b = mx.random.uniform(shape=(1, 2, 3))
        result = mx.linalg.cross(a, b)
        expected = np.cross(a, b)
        self.assertTrue(np.allclose(result, expected))

        # Type promotion
        a = mx.array([1.0, 2.0, 3.0])
        b = mx.array([4, 5, 6])
        result = mx.linalg.cross(a, b)
        expected = np.cross(a, b)
        self.assertTrue(np.allclose(result, expected))

        # Test with incorrect vector size (should raise an exception)
        a = mx.array([1.0])
        b = mx.array([4.0])
        with self.assertRaises(ValueError):
            mx.linalg.cross(a, b)

    def test_eig(self):
        tols = {"atol": 1e-5, "rtol": 1e-5}

        def check_eigs_and_vecs(A_np, kwargs={}):
            A = mx.array(A_np)
            eig_vals, eig_vecs = mx.linalg.eig(A, stream=mx.cpu, **kwargs)
            self.assertTrue(
                mx.allclose(A @ eig_vecs, eig_vals[..., None, :] * eig_vecs, **tols)
            )
            eig_vals_only = mx.linalg.eigvals(A, stream=mx.cpu, **kwargs)
            self.assertTrue(mx.allclose(eig_vals, eig_vals_only, **tols))

        # Test a simple 2x2 matrix
        A_np = np.array([[1.0, 1.0], [3.0, 4.0]], dtype=np.float32)
        check_eigs_and_vecs(A_np)

        # Test complex eigenvalues
        A_np = np.array([[1.0, -1.0], [1.0, 1.0]], dtype=np.float32)
        check_eigs_and_vecs(A_np)

        # Test a larger random symmetric matrix
        n = 5
        np.random.seed(1)
        A_np = np.random.randn(n, n).astype(np.float32)
        check_eigs_and_vecs(A_np)

        # Test with batched input
        A_np = np.random.randn(3, n, n).astype(np.float32)
        check_eigs_and_vecs(A_np)

        # Test float64 - use CPU stream since float64 is not supported on GPU
        with mx.stream(mx.cpu):
            A_np_f64 = np.array([[1.0, 1.0], [3.0, 4.0]], dtype=np.float64)
            A_f64 = mx.array(A_np_f64, dtype=mx.float64)
            eig_vals_f64, eig_vecs_f64 = mx.linalg.eig(A_f64)
            mx.eval(eig_vals_f64, eig_vecs_f64)
            self.assertTrue(
                mx.allclose(
                    A_f64 @ eig_vecs_f64,
                    eig_vals_f64[..., None, :] * eig_vecs_f64,
                    rtol=1e-5,
                    atol=1e-5,
                )
            )
            # Eigenvalues should be complex64 (output dtype)
            self.assertEqual(eig_vals_f64.dtype, mx.complex64)
            self.assertEqual(eig_vecs_f64.dtype, mx.complex64)

        # Test complex64 input - use CPU stream since complex64 is not supported on GPU
        with mx.stream(mx.cpu):
            A_np_c64 = np.array(
                [[1.0 + 1j, 2.0 + 2j], [3.0 + 3j, 4.0 + 4j]], dtype=np.complex64
            )
            A_c64 = mx.array(A_np_c64, dtype=mx.complex64)
            eig_vals_c64, eig_vecs_c64 = mx.linalg.eig(A_c64)
            mx.eval(eig_vals_c64, eig_vecs_c64)
            self.assertTrue(
                mx.allclose(
                    A_c64 @ eig_vecs_c64,
                    eig_vals_c64[..., None, :] * eig_vecs_c64,
                    rtol=1e-5,
                    atol=1e-5,
                )
            )
            self.assertEqual(eig_vals_c64.dtype, mx.complex64)
            self.assertEqual(eig_vecs_c64.dtype, mx.complex64)

        # Zero-size inputs. The input is square, so both outputs are empty.
        for shape in [(0, 0), (3, 0, 0), (0, 4, 4)]:
            A_np = np.zeros(shape, dtype=np.float32)
            eig_vals, eig_vecs = mx.linalg.eig(mx.array(A_np), stream=mx.cpu)
            mx.eval(eig_vals, eig_vecs)
            vals_np, vecs_np = np.linalg.eig(A_np)
            self.assertEqual(eig_vals.shape, vals_np.shape)
            self.assertEqual(eig_vecs.shape, vecs_np.shape)

            vals_only = mx.linalg.eigvals(mx.array(A_np), stream=mx.cpu)
            mx.eval(vals_only)
            self.assertEqual(vals_only.shape, vals_np.shape)

        # Test error cases
        with self.assertRaises(ValueError):
            mx.linalg.eig(mx.array([1.0, 2.0]))  # 1D array

        with self.assertRaises(ValueError):
            mx.linalg.eig(
                mx.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
            )  # Non-square matrix

        with self.assertRaises(ValueError):
            mx.linalg.eigvals(mx.array([1.0, 2.0]))  # 1D array

        with self.assertRaises(ValueError):
            mx.linalg.eigvals(
                mx.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
            )  # Non-square matrix

    def test_eigh(self):
        tols = {"atol": 1e-5, "rtol": 1e-5}

        def check_eigs_and_vecs(A_np, kwargs={}):
            A = mx.array(A_np)
            eig_vals, eig_vecs = mx.linalg.eigh(A, stream=mx.cpu, **kwargs)
            eig_vals_np, _ = np.linalg.eigh(A_np, **kwargs)
            self.assertTrue(np.allclose(eig_vals, eig_vals_np, **tols))
            self.assertTrue(
                mx.allclose(A @ eig_vecs, eig_vals[..., None, :] * eig_vecs, **tols)
            )

            eig_vals_only = mx.linalg.eigvalsh(A, stream=mx.cpu, **kwargs)
            self.assertTrue(mx.allclose(eig_vals, eig_vals_only, **tols))

        # Test a simple 2x2 symmetric matrix
        A_np = np.array([[1.0, 2.0], [2.0, 4.0]], dtype=np.float32)
        check_eigs_and_vecs(A_np)

        # Test a larger random symmetric matrix
        n = 5
        np.random.seed(1)
        A_np = np.random.randn(n, n).astype(np.float32)
        A_np = (A_np + A_np.T) / 2
        check_eigs_and_vecs(A_np)

        # Test with upper triangle
        check_eigs_and_vecs(A_np, {"UPLO": "U"})

        # Test with batched input
        A_np = np.random.randn(3, n, n).astype(np.float32)
        A_np = (A_np + np.transpose(A_np, (0, 2, 1))) / 2
        check_eigs_and_vecs(A_np)

        # Test with complex inputs
        A_np = (
            np.random.randn(8, 8, 2).astype(np.float32).view(np.complex64).squeeze(-1)
        )
        A_np = A_np + A_np.T.conj()
        check_eigs_and_vecs(A_np)

        # UPLO picks the triangle like numpy; only observable when the two
        # triangles disagree
        A_np = np.array([[1.0, 999.0], [2.0, 3.0]], dtype=np.float32)
        for uplo in ("L", "U"):
            w = mx.linalg.eigvalsh(mx.array(A_np), UPLO=uplo, stream=mx.cpu)
            w_np = np.linalg.eigvalsh(A_np, UPLO=uplo)
            self.assertTrue(np.allclose(w, w_np, atol=1e-5))

        # Zero-size inputs
        for shape in [(0, 4, 4), (3, 0, 0), (0, 0)]:
            a_np = np.zeros(shape, dtype=np.float32)
            w, v = mx.linalg.eigh(mx.array(a_np), stream=mx.cpu)
            mx.eval(w, v)
            w_np, v_np = np.linalg.eigh(a_np)
            self.assertEqual(w.shape, w_np.shape)
            self.assertEqual(v.shape, v_np.shape)
            self.assertTrue(np.array_equal(np.array(w), w_np))
            self.assertTrue(np.array_equal(np.array(v), v_np))

            w_only = mx.linalg.eigvalsh(mx.array(a_np), stream=mx.cpu)
            mx.eval(w_only)
            self.assertEqual(w_only.shape, w_np.shape)

        # Test error cases
        with self.assertRaises(ValueError):
            mx.linalg.eigh(mx.array([1.0, 2.0]))  # 1D array

        with self.assertRaises(ValueError):
            mx.linalg.eigh(
                mx.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
            )  # Non-square matrix

        with self.assertRaises(ValueError):
            mx.linalg.eigvalsh(mx.array([1.0, 2.0]))  # 1D array

        with self.assertRaises(ValueError):
            mx.linalg.eigvalsh(
                mx.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
            )  # Non-square matrix

    def test_lu(self):
        with self.assertRaises(ValueError):
            mx.linalg.lu(mx.array(0.0), stream=mx.cpu)

        with self.assertRaises(ValueError):
            mx.linalg.lu(mx.array([0.0, 1.0]), stream=mx.cpu)

        with self.assertRaises(ValueError):
            mx.linalg.lu(mx.array([[0, 1], [1, 0]]), stream=mx.cpu)

        # Test 3x3 matrix
        a = mx.array([[3.0, 1.0, 2.0], [1.0, 8.0, 6.0], [9.0, 2.0, 5.0]])
        P, L, U = mx.linalg.lu(a, stream=mx.cpu)
        self.assertTrue(mx.allclose(L[P, :] @ U, a))

        # Test batch dimension
        a = mx.broadcast_to(a, (5, 5, 3, 3))
        P, L, U = mx.linalg.lu(a, stream=mx.cpu)
        L = mx.take_along_axis(L, P[..., None], axis=-2)
        self.assertTrue(mx.allclose(L @ U, a))

        # Test non-square matrix
        a = mx.array([[3.0, 1.0, 2.0], [1.0, 8.0, 6.0]])
        P, L, U = mx.linalg.lu(a, stream=mx.cpu)
        self.assertTrue(mx.allclose(L[P, :] @ U, a))

        a = mx.array([[3.0, 1.0], [1.0, 8.0], [9.0, 2.0]])
        P, L, U = mx.linalg.lu(a, stream=mx.cpu)
        self.assertTrue(mx.allclose(L[P, :] @ U, a))

        # Test singular matrix (should not throw)
        a = mx.array(
            [
                [1.0, 2.0, 3.0, 4.0],
                [2.0, 4.0, 6.0, 8.0],
                [0.0, 1.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
            ]
        )
        P, L, U = mx.linalg.lu(a, stream=mx.cpu)
        L_permuted = mx.take_along_axis(L, P[..., None], axis=-2)
        self.assertTrue(mx.allclose(L_permuted @ U, a))

    def test_lu_factor(self):
        mx.random.seed(7)

        # Test 3x3 matrix
        a = mx.random.uniform(shape=(5, 5))
        LU, pivots = mx.linalg.lu_factor(a, stream=mx.cpu)
        n = a.shape[-1]

        pivots = pivots.tolist()
        perm = list(range(n))
        for i in range(len(pivots)):
            perm[i], perm[pivots[i]] = perm[pivots[i]], perm[i]

        L = mx.add(mx.tril(LU, k=-1), mx.eye(n))
        U = mx.triu(LU)
        self.assertTrue(mx.allclose(L @ U, a[perm, :]))

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_lu_metal(self):
        mx.random.seed(7)
        # A tied pivot, two row swaps and a zero pivot.
        a = mx.array([[0.0, 0.0, 0.0], [2.0, 0.0, 3.0], [-2.0, 1.0, 0.0]])
        lu, pivots = mx.linalg.lu_factor(a, stream=mx.gpu)
        np.testing.assert_array_equal(pivots, [1, 2, 2])
        np.testing.assert_array_equal(lu, mx.linalg.lu_factor(a, stream=mx.cpu)[0])
        _, pivots = mx.linalg.lu_factor(mx.full((33, 3), float("nan")), stream=mx.gpu)
        np.testing.assert_array_equal(pivots, np.arange(3))

        # A NaN below a zero pivot must propagate through the row update.
        for m in (2, 1025):
            singular = np.ones((m, 2), dtype=np.float32)
            singular[:, 0] = 0
            singular[-1, 0] = np.nan
            lu, _ = mx.linalg.lu_factor(mx.array(singular), stream=mx.gpu)
            self.assertTrue(mx.all(mx.isnan(lu[-1])))

        def check(a):
            with self.subTest(shape=a.shape):
                p, L, U = mx.linalg.lu(a, stream=mx.gpu)
                rows = np.take_along_axis(np.asarray(L), np.asarray(p)[..., None], -2)
                k = min(a.shape[-2:])
                atol = max(1e-5, k * np.finfo(np.float32).eps)
                assert_allclose(rows.astype(np.float64) @ np.asarray(U), a, atol=atol)

        check(a)
        for shape in [
            (16, 16),
            (33, 65),
            (2, 67, 63),
            (256, 256),
            (512, 512),
            (1024, 1024),
            (1025, 35),
            (35, 1025),
            (0, 3, 3),
            (0, 4),
        ]:
            check(mx.random.normal(shape))
        view = mx.random.normal((2, 65, 70))[:, :, ::2].swapaxes(-1, -2)
        check(mx.broadcast_to(view, (3,) + view.shape))
        p, _, _ = mx.linalg.lu(mx.zeros((2, 4, 0)), stream=mx.gpu)
        np.testing.assert_array_equal(p, np.tile(np.arange(4), (2, 1)))

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_lu_factor_metal_scaling(self):
        # Swapping the last row into the first position must leave L unscaled.
        for m in (2, 1025):
            for x, y in [(2.0**-140, 2.0**127), (2.0**127, 2.0**-140)]:
                a = np.zeros((m, 2), dtype=np.float32)
                a[0, 0] = x / 2
                a[-1] = [x, y]
                lu, pivots = mx.linalg.lu_factor(mx.array(a), stream=mx.gpu)
                np.testing.assert_array_equal(pivots, [m - 1, m - 1])
                expected = np.zeros_like(a)
                expected[0] = [x, y]
                expected[1] = [0.5, -y / 2]
                np.testing.assert_array_equal(lu, expected)

        # A large entry must not erase a tiny pivot in the same column.
        limits = np.finfo(np.float32)
        for m in (3, 1025):
            a = np.zeros((m, 3), dtype=np.float32)
            a[:3] = [[1, limits.max, 0], [0, 0, 1], [0, limits.tiny, 0]]
            lu, pivots = mx.linalg.lu_factor(mx.array(a), stream=mx.gpu)
            np.testing.assert_array_equal(pivots, [0, 2, 2])
            np.testing.assert_array_equal(lu[:3], a[[0, 2, 1]])

        # The last pivot is subnormal even though all inputs are normal.
        t = 2.0**-126
        a = mx.array([[1, 0, 2.0**104], [0, 1, t], [0, 1, 1.25 * t], [0, 1, 1.5 * t]])
        lu, pivots = mx.linalg.lu_factor(a, stream=mx.gpu)
        self.assertEqual(pivots[2].item(), 3)
        self.assertEqual(lu[2, 2].item(), t / 2)

        # The product overflows, but the trailing update h - h - h is finite.
        h = 2.0**127
        for m in (17, 1025):
            a = np.eye(m, 17, dtype=np.float32)
            a[16, :2] = 1
            a[[0, 1, 16], 16] = h
            a[2, 16] = limits.tiny
            lu, _ = mx.linalg.lu_factor(mx.array(a), stream=mx.gpu)
            self.assertEqual(lu[2, 16].item(), limits.tiny)
            self.assertEqual(lu[16, 16].item(), -h)

        # The last column of a Wilkinson matrix doubles at each step.
        for n, exponent in [(130, -65), (260, -149)]:
            a = np.eye(n, dtype=np.float32) - np.tri(n, k=-1, dtype=np.float32)
            a[:, -1] = 2.0**exponent
            lu, _ = mx.linalg.lu_factor(mx.array(a), stream=mx.gpu)
            np.testing.assert_array_equal(lu[:, -1], np.exp2(np.arange(n) + exponent))

        # A growing column can still need a tiny pivot in a later panel.
        n = 160
        for m in (n, 1025):
            a = np.eye(m, n, dtype=np.float32)
            a[: n - 3] -= np.tri(n - 3, n, k=-1, dtype=np.float32)
            a[: n - 3, -1] = 2.0**-65
            a[n - 3 : n, -1] = limits.tiny
            a[n - 1, -3:-1] = [0.5, -0.5]
            lu, _ = mx.linalg.lu_factor(mx.array(a), stream=mx.gpu)
            self.assertEqual(lu[n - 1, -1].item(), limits.tiny)

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_lu_factor_vjp_metal(self):
        # At the identity, the packed LU gradient equals the input cotangent.
        with mx.stream(mx.gpu), mx.config.scoped_update(MLX_ENABLE_TF32=1):
            for m, n in [(2, 2), (2, 4), (4, 2)]:
                w = mx.full((m, n), 1.0 + 2**-12)
                grad = mx.grad(lambda a: (mx.linalg.lu_factor(a)[0] * w).sum())
                np.testing.assert_array_equal(grad(mx.eye(m, n)), w)

    def test_lu_factor_vjp(self):
        def fun(a, c):
            return (c * mx.linalg.lu_factor(a)[0]).sum()

        mx.random.seed(7)
        with mx.stream(mx.cpu):
            for shape in [(4, 4), (3, 5), (5, 3), (2, 4, 4)]:
                a = mx.random.normal(shape).astype(mx.float64)
                c = mx.random.normal(shape).astype(mx.float64)
                grad = mx.grad(fun)(a, c)

                # Central finite differences
                expected = np.zeros(shape)
                for idx in np.ndindex(*shape):
                    e = np.zeros(shape)
                    e[idx] = 1e-6
                    e = mx.array(e, dtype=mx.float64)
                    diff = fun(a + e, c) - fun(a - e, c)
                    expected[idx] = diff.item() / 2e-6
                self.assertTrue(np.allclose(grad, expected, atol=1e-6))

            # Reconstructing a from the factors has an identity gradient
            for shape in [(4, 4), (3, 5), (5, 3)]:
                a = mx.random.normal(shape)
                w = mx.random.normal(shape)

                def fun(a):
                    P, L, U = mx.linalg.lu(a)
                    return (w * (L[mx.stop_gradient(P)] @ U)).sum()

                self.assertTrue(mx.allclose(mx.grad(fun)(a), w, atol=1e-5))

            # The det and slogdet of a large matrix use lu_factor
            a = mx.random.normal((5, 5))
            grad = mx.grad(mx.linalg.det)(a)
            expected = mx.linalg.det(a) * mx.linalg.inv(a).T
            self.assertTrue(mx.allclose(grad, expected, atol=1e-5))
            grad = mx.grad(lambda a: mx.linalg.slogdet(a)[1])(a)
            self.assertTrue(mx.allclose(grad, mx.linalg.inv(a).T, atol=1e-5))

    def test_solve(self):
        mx.random.seed(7)

        # Test 3x3 matrix with 1D rhs
        a = mx.array([[3.0, 1.0, 2.0], [1.0, 8.0, 6.0], [9.0, 2.0, 5.0]])
        b = mx.array([11.0, 35.0, 28.0])

        result = mx.linalg.solve(a, b, stream=mx.cpu)
        expected = np.linalg.solve(a, b)
        self.assertTrue(np.allclose(result, expected))

        # Test symmetric positive-definite matrix
        N = 5
        a = mx.random.uniform(shape=(N, N))
        a = mx.matmul(a, a.T) + N * mx.eye(N)
        b = mx.random.uniform(shape=(N, 1))

        result = mx.linalg.solve(a, b, stream=mx.cpu)
        expected = np.linalg.solve(a, b)
        self.assertTrue(np.allclose(result, expected))

        # Test batch dimension
        a = mx.random.uniform(shape=(5, 5, 4, 4))
        b = mx.random.uniform(shape=(5, 5, 4, 1))

        result = mx.linalg.solve(a, b, stream=mx.cpu)
        expected = np.linalg.solve(a, b)
        self.assertTrue(np.allclose(result, expected, atol=1e-5))

        # Test large matrix
        N = 1000
        a = mx.random.uniform(shape=(N, N))
        b = mx.random.uniform(shape=(N, 1))

        result = mx.linalg.solve(a, b, stream=mx.cpu)
        expected = np.linalg.solve(a, b)
        self.assertTrue(np.allclose(result, expected, atol=1e-3))

        # Test multi-column rhs
        a = mx.random.uniform(shape=(5, 5))
        b = mx.random.uniform(shape=(5, 8))

        result = mx.linalg.solve(a, b, stream=mx.cpu)
        expected = np.linalg.solve(a, b)
        self.assertTrue(np.allclose(result, expected))

        # Test batched multi-column rhs
        a = mx.broadcast_to(a, (3, 2, 5, 5))
        b = mx.broadcast_to(b, (3, 1, 5, 8))

        result = mx.linalg.solve(a, b, stream=mx.cpu)
        expected = np.linalg.solve(a, b)
        self.assertTrue(np.allclose(result, expected, rtol=1e-5, atol=1e-5))

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_solve_metal(self):
        with mx.stream(mx.gpu), mx.config.scoped_update(MLX_ENABLE_TF32=1):
            # Shift the rows so the permutation differs from its inverse.
            a = 4 * mx.eye(64) + mx.eye(64, k=-1) + mx.eye(64, k=1)
            a = mx.roll(a, 1, axis=0)
            b = mx.eye(64)
            for lhs, rhs in [(a, b[0]), (a.T, b), (mx.stack([a, a.T]), b[None])]:
                out = mx.linalg.solve(lhs, rhs)
                assert_allclose(out, np.linalg.solve(lhs, rhs), atol=1e-6)

    def test_solve_triangular(self):
        # Test lower triangular matrix
        a = mx.array([[4.0, 0.0, 0.0], [2.0, 3.0, 0.0], [1.0, -2.0, 5.0]])
        b = mx.array([8.0, 14.0, 3.0])

        result = mx.linalg.solve_triangular(a, b, upper=False, stream=mx.cpu)
        expected = np.linalg.solve(a, b)
        self.assertTrue(np.allclose(result, expected))

        # Test upper triangular matrix
        a = mx.array([[3.0, 2.0, 1.0], [0.0, 5.0, 4.0], [0.0, 0.0, 6.0]])
        b = mx.array([13.0, 33.0, 18.0])

        result = mx.linalg.solve_triangular(a, b, upper=True, stream=mx.cpu)
        expected = np.linalg.solve(a, b)
        self.assertTrue(np.allclose(result, expected))

        # Test batch multi-column rhs
        a = mx.broadcast_to(a, (3, 4, 3, 3))
        b = mx.broadcast_to(mx.expand_dims(b, -1), (3, 4, 3, 8))

        result = mx.linalg.solve_triangular(a, b, upper=True, stream=mx.cpu)
        expected = np.linalg.solve(a, b)
        self.assertTrue(np.allclose(result, expected))

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_solve_triangular_metal(self):
        with mx.stream(mx.gpu), mx.config.scoped_update(MLX_ENABLE_TF32=1):
            a = 3 * mx.eye(64) + mx.eye(64, k=-1)
            for upper, tri in [(False, a), (True, a.T)]:
                for b in [mx.ones(64), mx.ones((2, 64, 64))]:
                    out = mx.linalg.solve_triangular(tri, b, upper=upper)
                    assert_allclose(out, np.linalg.solve(tri, b), atol=1e-6)

    def test_det(self):
        # 1x1 fast path
        A = mx.array([[5.0]])
        self.assertTrue(np.allclose(mx.linalg.det(A, stream=mx.cpu), 5.0))

        # 2x2 fast path
        A = mx.array([[1.0, 2.0], [3.0, 4.0]])
        d = mx.linalg.det(A, stream=mx.cpu)
        self.assertTrue(np.allclose(d, -2.0))

        # 3x3 fast path
        A = mx.array([[1.0, 2.0, 3.0], [0.0, 1.0, 4.0], [5.0, 6.0, 0.0]])
        d = mx.linalg.det(A, stream=mx.cpu)
        expected = np.linalg.det(np.array(A))
        self.assertTrue(np.allclose(d, expected, atol=1e-5))

        # 4x4 LU path: compare with numpy
        np.random.seed(42)
        A_np = np.random.randn(4, 4).astype(np.float32)
        A_mx = mx.array(A_np)
        d_mx = mx.linalg.det(A_mx, stream=mx.cpu)
        d_np = np.linalg.det(A_np)
        self.assertTrue(np.allclose(d_mx, d_np, atol=1e-4))

        # 5x5 LU path
        A_np = np.random.randn(5, 5).astype(np.float32)
        A_mx = mx.array(A_np)
        d_mx = mx.linalg.det(A_mx, stream=mx.cpu)
        d_np = np.linalg.det(A_np)
        self.assertTrue(np.allclose(d_mx, d_np, atol=1e-4))

        # Identity matrix
        A = mx.eye(5)
        self.assertTrue(np.allclose(mx.linalg.det(A, stream=mx.cpu), 1.0))

        # Batched: (3, 4, 4)
        A_np = np.random.randn(3, 4, 4).astype(np.float32)
        A_mx = mx.array(A_np)
        d_mx = mx.linalg.det(A_mx, stream=mx.cpu)
        d_np = np.linalg.det(A_np)
        self.assertTrue(np.allclose(d_mx, d_np, atol=1e-4))

        # Multi-batch: (2, 3, 3, 3)
        A_np = np.random.randn(2, 3, 3, 3).astype(np.float32)
        A_mx = mx.array(A_np)
        d_mx = mx.linalg.det(A_mx, stream=mx.cpu)
        d_np = np.linalg.det(A_np)
        self.assertTrue(np.allclose(d_mx, d_np, atol=1e-4))

        # Integer input auto-promotes to float
        A = mx.array([[1, 2], [3, 4]])
        d = mx.linalg.det(A, stream=mx.cpu)
        self.assertTrue(np.allclose(d, -2.0))

        # float64
        A_np = np.random.randn(4, 4).astype(np.float64)
        A_mx = mx.array(A_np)
        d_mx = mx.linalg.det(A_mx, stream=mx.cpu)
        d_np = np.linalg.det(A_np)
        self.assertTrue(np.allclose(d_mx, d_np, atol=1e-10))

        # Singular 4x4 matrix (LU path): det should be 0
        A = mx.array(
            [
                [1.0, 2.0, 3.0, 4.0],
                [2.0, 4.0, 6.0, 8.0],
                [0.0, 1.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
            ]
        )
        d = mx.linalg.det(A, stream=mx.cpu)
        self.assertTrue(np.allclose(d, 0.0, atol=1e-5))

        # Singular 5x5 matrix (LU path)
        A_np = np.ones((5, 5), dtype=np.float32)
        A_mx = mx.array(A_np)
        d = mx.linalg.det(A_mx, stream=mx.cpu)
        self.assertTrue(np.allclose(d, 0.0, atol=1e-5))

        # Batched singular matrices (LU path)
        A_np = np.array([np.diag([1.0, 2.0, 0.0, 3.0]), np.eye(4, dtype=np.float32)])
        A_mx = mx.array(A_np)
        d_mx = mx.linalg.det(A_mx, stream=mx.cpu)
        d_np = np.linalg.det(A_np)
        self.assertTrue(np.allclose(d_mx, d_np, atol=1e-5))

        # Empty 0x0 matrix: det is the empty product = 1
        d = mx.linalg.det(mx.zeros((0, 0)), stream=mx.cpu)
        self.assertEqual(d.shape, ())
        self.assertEqual(float(d), 1.0)

        # Batched empty matrices: shape preserves batch dims
        d = mx.linalg.det(mx.zeros((3, 0, 0)), stream=mx.cpu)
        self.assertTrue(np.allclose(d, np.linalg.det(np.zeros((3, 0, 0)))))

        # Error: non-square
        with self.assertRaises(ValueError):
            mx.linalg.det(mx.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), stream=mx.cpu)

        # Error: 1D
        with self.assertRaises(ValueError):
            mx.linalg.det(mx.array([1.0, 2.0]), stream=mx.cpu)

        # Error: complex unsupported (small-matrix path)
        with self.assertRaises(ValueError):
            mx.linalg.det(mx.array([[1.0 + 1j, 2.0], [3.0, 4.0]]), stream=mx.cpu)

        # Error: complex unsupported (LU path)
        with self.assertRaises(ValueError):
            mx.linalg.det(mx.eye(4).astype(mx.complex64), stream=mx.cpu)

    def test_slogdet(self):
        # 2x2: det = -2 => sign = -1, logabsdet = log(2)
        A = mx.array([[1.0, 2.0], [3.0, 4.0]])
        sign, logabsdet = mx.linalg.slogdet(A, stream=mx.cpu)
        self.assertTrue(np.allclose(sign, -1.0))
        self.assertTrue(np.allclose(logabsdet, np.log(2.0), atol=1e-5))

        # Identity: sign = 1, logabsdet = 0
        A = mx.eye(4)
        sign, logabsdet = mx.linalg.slogdet(A, stream=mx.cpu)
        self.assertTrue(np.allclose(sign, 1.0))
        self.assertTrue(np.allclose(logabsdet, 0.0, atol=1e-6))

        # Compare with numpy for random matrices
        np.random.seed(42)
        for n in [1, 2, 3, 4, 5]:
            A_np = np.random.randn(n, n).astype(np.float32)
            A_mx = mx.array(A_np)
            sign_mx, logabs_mx = mx.linalg.slogdet(A_mx, stream=mx.cpu)
            sign_np, logabs_np = np.linalg.slogdet(A_np)
            with self.subTest(n=n):
                self.assertTrue(np.allclose(sign_mx, sign_np, atol=1e-5))
                self.assertTrue(np.allclose(logabs_mx, logabs_np, atol=1e-4))

        # Singular matrix 2x2 (fast path): sign = 0, logabsdet = -inf
        A = mx.array([[1.0, 2.0], [2.0, 4.0]])
        sign, logabsdet = mx.linalg.slogdet(A, stream=mx.cpu)
        self.assertEqual(float(sign), 0.0)
        self.assertEqual(float(logabsdet), float("-inf"))

        # Singular 4x4 matrix (LU path): sign = 0, logabsdet = -inf
        A = mx.array(
            [
                [1.0, 2.0, 3.0, 4.0],
                [2.0, 4.0, 6.0, 8.0],
                [0.0, 1.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 1.0],
            ]
        )
        sign, logabsdet = mx.linalg.slogdet(A, stream=mx.cpu)
        self.assertEqual(float(sign), 0.0)
        self.assertEqual(float(logabsdet), float("-inf"))

        # Singular 5x5 matrix (LU path): all-ones matrix
        A = mx.array(np.ones((5, 5), dtype=np.float32))
        sign, logabsdet = mx.linalg.slogdet(A, stream=mx.cpu)
        self.assertEqual(float(sign), 0.0)
        self.assertEqual(float(logabsdet), float("-inf"))

        # Batched with mix of singular and non-singular (LU path)
        A_np = np.array([np.diag([1.0, 2.0, 0.0, 3.0]), np.eye(4, dtype=np.float32)])
        A_mx = mx.array(A_np)
        sign_mx, logabs_mx = mx.linalg.slogdet(A_mx, stream=mx.cpu)
        sign_np, logabs_np = np.linalg.slogdet(A_np)
        self.assertTrue(np.allclose(sign_mx, sign_np, atol=1e-5))
        # Check -inf for singular, 0.0 for identity
        self.assertEqual(float(logabs_mx[0]), float("-inf"))
        self.assertTrue(np.allclose(logabs_mx[1], 0.0, atol=1e-6))

        # Batched
        A_np = np.random.randn(3, 4, 4).astype(np.float32)
        A_mx = mx.array(A_np)
        sign_mx, logabs_mx = mx.linalg.slogdet(A_mx, stream=mx.cpu)
        sign_np, logabs_np = np.linalg.slogdet(A_np)
        self.assertTrue(np.allclose(sign_mx, sign_np, atol=1e-5))
        self.assertTrue(np.allclose(logabs_mx, logabs_np, atol=1e-4))

        # Multi-batch
        A_np = np.random.randn(2, 3, 3, 3).astype(np.float32)
        A_mx = mx.array(A_np)
        sign_mx, logabs_mx = mx.linalg.slogdet(A_mx, stream=mx.cpu)
        sign_np, logabs_np = np.linalg.slogdet(A_np)
        self.assertTrue(np.allclose(sign_mx, sign_np, atol=1e-5))
        self.assertTrue(np.allclose(logabs_mx, logabs_np, atol=1e-4))

        # Numerical stability: large matrix where det overflows
        # 0.1 * I_100 has det = 0.1^100 which underflows in float32
        # but slogdet should give sign=1, logabsdet = 100*log(0.1)
        n = 100
        A = mx.array(0.1) * mx.eye(n)
        sign, logabsdet = mx.linalg.slogdet(A, stream=mx.cpu)
        self.assertTrue(np.allclose(sign, 1.0))
        self.assertTrue(np.allclose(logabsdet, n * np.log(0.1), atol=1e-3))

        # Verify det = sign * exp(logabsdet) for non-singular cases
        A_np = np.random.randn(5, 5).astype(np.float32)
        A_mx = mx.array(A_np)
        sign_mx, logabs_mx = mx.linalg.slogdet(A_mx, stream=mx.cpu)
        det_mx = mx.linalg.det(A_mx, stream=mx.cpu)
        reconstructed = float(sign_mx) * np.exp(float(logabs_mx))
        self.assertTrue(np.allclose(float(det_mx), reconstructed, rtol=1e-4))

        # float64
        A_np = np.random.randn(4, 4).astype(np.float64)
        A_mx = mx.array(A_np)
        sign_mx, logabs_mx = mx.linalg.slogdet(A_mx, stream=mx.cpu)
        sign_np, logabs_np = np.linalg.slogdet(A_np)
        self.assertTrue(np.allclose(sign_mx, sign_np))
        self.assertTrue(np.allclose(logabs_mx, logabs_np, atol=1e-10))

        # Empty 0x0 matrix: sign = 1, logabsdet = 0 (empty product)
        sign, logabsdet = mx.linalg.slogdet(mx.zeros((0, 0)), stream=mx.cpu)
        self.assertEqual(sign.shape, ())
        self.assertEqual(logabsdet.shape, ())
        self.assertEqual(float(sign), 1.0)
        self.assertEqual(float(logabsdet), 0.0)

        # Batched empty matrices
        sign, logabsdet = mx.linalg.slogdet(mx.zeros((3, 0, 0)), stream=mx.cpu)
        sign_np, logabs_np = np.linalg.slogdet(np.zeros((3, 0, 0)))
        self.assertTrue(np.allclose(sign, sign_np))
        self.assertTrue(np.allclose(logabsdet, logabs_np))

        # Error: non-square
        with self.assertRaises(ValueError):
            mx.linalg.slogdet(
                mx.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]), stream=mx.cpu
            )

        # Error: 1D
        with self.assertRaises(ValueError):
            mx.linalg.slogdet(mx.array([1.0, 2.0]), stream=mx.cpu)

        # Error: complex unsupported (small-matrix path)
        with self.assertRaises(ValueError):
            mx.linalg.slogdet(mx.array([[1.0 + 1j, 2.0], [3.0, 4.0]]), stream=mx.cpu)

        # Error: complex unsupported (LU path)
        with self.assertRaises(ValueError):
            mx.linalg.slogdet(mx.eye(4).astype(mx.complex64), stream=mx.cpu)

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_det_slogdet_metal(self):
        rng = np.random.default_rng(42)
        with mx.stream(mx.gpu):
            for n in (0, 1, 2, 3, 4, 17):
                with self.subTest(n=n):
                    a = rng.standard_normal((3, n, n), dtype=np.float32)
                    a[0] = 0
                    x = mx.array(a).swapaxes(-1, -2)
                    x = mx.broadcast_to(x, (2,) + x.shape)
                    ref = np.asarray(x)
                    assert_allclose(mx.linalg.det(x), np.linalg.det(ref), rtol=1e-5)
                    sign, logabs = mx.linalg.slogdet(x)
                    sign_np, logabs_np = np.linalg.slogdet(ref)
                    np.testing.assert_array_equal(sign, sign_np)
                    assert_allclose(logabs, logabs_np, atol=1e-5)

    def test_diagonal(self):
        a = mx.arange(24).reshape(2, 3, 4)
        for offset in (0, 1, -1, 5, -5):
            result = mx.linalg.diagonal(a, offset=offset)
            expected = np.linalg.diagonal(np.asarray(a), offset=offset)
            self.assertEqual(result.shape, expected.shape)
            self.assertTrue(np.allclose(result, expected))

        with self.assertRaises(TypeError):
            mx.linalg.diagonal(a, 1)

    def test_trace(self):
        a = mx.arange(24).reshape(2, 3, 4)
        for offset in (0, 1, -1, 5, -5):
            result = mx.linalg.trace(a, offset=offset)
            expected = np.linalg.trace(np.asarray(a), offset=offset)
            self.assertEqual(result.shape, expected.shape)
            self.assertTrue(np.allclose(result, expected))

        result = mx.linalg.trace(a, dtype=mx.float32)
        expected = np.linalg.trace(np.asarray(a), dtype=np.float32)
        self.assertEqual(result.dtype, mx.float32)
        self.assertTrue(np.allclose(result, expected))

        small = a.astype(mx.uint8)
        self.assertEqual(mx.linalg.trace(small).dtype, mx.uint32)
        self.assertEqualArray(
            mx.linalg.trace(small, dtype=mx.uint8), mx.array([15, 51], mx.uint8)
        )

        with self.assertRaises(TypeError):
            mx.linalg.trace(a, 1)

        self.assertTrue(np.allclose(mx.trace(a), np.trace(np.asarray(a))))

    def test_matrix_power(self):
        np.random.seed(42)
        shapes = [(2, 2), (5, 5), (3, 4, 4), (2, 3, 3, 3), (0, 0), (0, 2, 2)]

        def near_identity(shape, dtype=np.float32):
            # Singular values in [0.8, 1.2], so powers and inverses stay small
            x = np.random.normal(size=shape)
            if np.issubdtype(dtype, np.complexfloating):
                x = x + 1j * np.random.normal(size=shape)
            if shape[-1] > 0:
                x = 0.2 * x / np.linalg.norm(x, ord=2, axis=(-2, -1), keepdims=True)
            return (np.eye(shape[-1]) + x).astype(dtype)

        for dtype_mx, dtype_np, tol in [
            (mx.float32, np.float32, 1e-5),
            (mx.float16, np.float16, 1e-2),
            (mx.complex64, np.complex64, 1e-5),
        ]:
            for shape in shapes:
                x_np = near_identity(shape, dtype_np)
                for n in [0, 1, 2, 3, 5, 10]:
                    with self.subTest(dtype=dtype_mx, shape=shape, n=n):
                        out_mx = mx.linalg.matrix_power(mx.array(x_np), n)
                        out_np = np.linalg.matrix_power(x_np, n)
                        self.assertEqual(out_mx.dtype, dtype_mx)
                        self.assertEqual(out_mx.shape, out_np.shape)
                        self.assertTrue(np.allclose(out_np, out_mx, atol=tol, rtol=tol))

        # Negative powers use inv, which runs on the CPU only
        for shape in shapes:
            x_np = near_identity(shape)
            for n in [-1, -2, -3]:
                with self.subTest(shape=shape, n=n):
                    out_mx = mx.linalg.matrix_power(mx.array(x_np), n, stream=mx.cpu)
                    out_np = np.linalg.matrix_power(x_np, n)
                    self.assertEqual(out_mx.dtype, mx.float32)
                    self.assertEqual(out_mx.shape, out_np.shape)
                    self.assertTrue(np.allclose(out_np, out_mx, atol=1e-5, rtol=1e-5))

        # bfloat16 check, compared in float32
        for shape in shapes:
            x_mx = mx.array(near_identity(shape)).astype(mx.bfloat16)
            x_np = np.array(x_mx.astype(mx.float32))
            for n in [0, 1, 2, 3, 5]:
                with self.subTest(dtype=mx.bfloat16, shape=shape, n=n):
                    out_mx = mx.linalg.matrix_power(x_mx, n)
                    out_np = np.linalg.matrix_power(x_np, n)
                    self.assertEqual(out_mx.dtype, mx.bfloat16)
                    self.assertEqual(out_mx.shape, out_np.shape)
                    self.assertTrue(
                        np.allclose(
                            out_np, out_mx.astype(mx.float32), atol=2e-2, rtol=2e-2
                        )
                    )

        a = mx.array([[1.0, 1.0], [0.0, 1.0]])

        # Error: 1D
        with self.assertRaises(ValueError):
            mx.linalg.matrix_power(mx.array([1.0, 2.0]), 2)

        # Error: non-square, for every n
        for n in [0, 1, 2]:
            with self.assertRaises(ValueError):
                mx.linalg.matrix_power(mx.zeros((2, 3)), n)

        # Error: integer types, for every n
        for n in [0, 1, 2]:
            with self.assertRaises(ValueError):
                mx.linalg.matrix_power(mx.array([[1, 0], [0, 1]]), n)

        # Error: negative powers on the GPU
        if mx.is_available(mx.gpu):
            with self.assertRaises(ValueError):
                mx.linalg.matrix_power(a, -1, stream=mx.gpu)

        # Error: negative powers need float32 or float64
        with self.assertRaises(ValueError):
            mx.linalg.matrix_power(a.astype(mx.complex64), -1, stream=mx.cpu)

        # Error: a and n are positional-only
        with self.assertRaises(TypeError):
            mx.linalg.matrix_power(a, n=2)

    @unittest.skipIf(mx.cuda.is_available(), "svd is not supported on CUDA")
    def test_matrix_rank(self):
        # Full rank, rank deficient, zero, non-square and batched.
        cases = [
            [[1.0, 0.0], [0.0, 1.0]],
            [[1.0, 2.0], [2.0, 4.0]],
            [[0.0, 0.0], [0.0, 0.0]],
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]],
            [[[1.0, 0.0], [0.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]]],
        ]
        for c in cases:
            a_np = np.array(c, dtype=np.float32)
            out_mx = mx.linalg.matrix_rank(mx.array(a_np))
            out_np = np.linalg.matrix_rank(a_np)
            self.assertEqual(out_mx.dtype, mx.int32)
            self.assertEqual(out_mx.shape, tuple(a_np.shape[:-2]))
            self.assertTrue(np.array_equal(np.array(out_mx), out_np))

        # An explicit float rtol drops the small singular value.
        a_np = np.array([[1.0, 0.0], [0.0, 1e-4]], dtype=np.float32)
        a = mx.array(a_np)
        self.assertEqual(mx.linalg.matrix_rank(a).item(), 2)
        self.assertEqual(mx.linalg.matrix_rank(a, rtol=1e-2).item(), 1)
        self.assertTrue(
            np.array_equal(
                np.array(mx.linalg.matrix_rank(a, rtol=1e-2)),
                np.linalg.matrix_rank(a_np, tol=1e-2 * np.linalg.svd(a_np)[1].max()),
            )
        )

        # An rtol array broadcasts against the batch shape.
        batch = mx.array(
            np.array(
                [[[1.0, 0.0], [0.0, 1e-4]], [[1.0, 0.0], [0.0, 1e-4]]],
                dtype=np.float32,
            )
        )
        out = mx.linalg.matrix_rank(batch, rtol=mx.array([1e-2, 1e-6]))
        self.assertEqual(out.shape, (2,))
        self.assertTrue(np.array_equal(np.array(out), np.array([1, 2])))

        # An empty matrix has rank zero, as in numpy.
        for shape in [(0, 3), (3, 0), (0, 0), (2, 0, 3)]:
            a_np = np.zeros(shape, dtype=np.float32)
            out_mx = mx.linalg.matrix_rank(mx.zeros(shape))
            self.assertEqual(out_mx.dtype, mx.int32)
            self.assertTrue(
                np.array_equal(np.array(out_mx), np.linalg.matrix_rank(a_np))
            )

        with self.assertRaises(ValueError):
            mx.linalg.matrix_rank(mx.array([1.0, 2.0]))


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
