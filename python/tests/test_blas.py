# Copyright © 2023-2024 Apple Inc.

import math
import os
import unittest
from itertools import product

import mlx.core as mx
import mlx_tests
import numpy as np

# Ignore matmul warnings.
np.seterr(divide="ignore", over="ignore", invalid="ignore")


class TestBlas(mlx_tests.MLXTestCase):
    @property
    def dtypes(self):
        return ["float32", "float16"]

    def __gemm_test(
        self,
        shape_a,
        shape_b,
        np_dtype=np.float32,
        f_np_a=lambda x: x,
        f_np_b=lambda x: x,
        f_mx_a=lambda x: x,
        f_mx_b=lambda x: x,
    ):
        with self.subTest(
            dtype=np.dtype(np_dtype).name, shape_a=shape_a, shape_b=shape_b
        ):
            np.random.seed(42)
            scale = max(np.sum(shape_a), 128)
            a_np = np.random.normal(0.0, 1.0 / scale, shape_a).astype(np_dtype)
            b_np = np.random.normal(0.0, 1.0 / scale, shape_b).astype(np_dtype)

            a_mx = mx.array(a_np)
            b_mx = mx.array(b_np)

            a_np = f_np_a(a_np.astype(np.float32))
            b_np = f_np_b(b_np.astype(np.float32))
            a_mx = f_mx_a(a_mx)
            b_mx = f_mx_b(b_mx)

            out_npy = a_np @ b_np
            out_mlx = a_mx @ b_mx

            self.assertListEqual(list(out_npy.shape), list(out_mlx.shape))
            self.assertTrue(np.allclose(out_mlx, out_npy.astype(np_dtype), atol=1e-5))

    def test_matmul_unaligned(self):
        if not mx.is_available(mx.gpu):
            return

        for dtype in self.dtypes:
            np_dtype = getattr(np, dtype)
            base_shapes = [4, 8, 16, 32, 64, 128]
            perturbations = [-2, -1, 0, 1, 2]

            for dim in base_shapes:
                for p in perturbations:
                    shape_a = (dim + p, dim + p)
                    shape_b = (dim + p, dim + p)
                    self.__gemm_test(shape_a, shape_b, np_dtype)

    def test_matvec_unaligned(self):
        a = mx.random.normal(shape=(4, 128))
        b = mx.random.normal(shape=(129,))[1:]
        out = a @ b
        np_out = np.array(a) @ np.array(b)
        self.assertTrue(np.allclose(out, np_out))

    def test_matmul_shapes(self):
        if not mx.is_available(mx.gpu):
            return

        shapes = [
            (1, 2, 1, 1),
            (1, 1, 2, 1),
            (3, 23, 457, 3),
        ]

        if mx.default_device() == mx.gpu:
            shapes += [
                (16, 768, 768, 128),
                (1, 64, 64, 4096),
            ]

        for dtype in self.dtypes:
            np_dtype = getattr(np, dtype)

            for B, M, N, K in shapes:
                with self.subTest(transpose="nn"):
                    shape_a = (B, M, K)
                    shape_b = (B, K, N)
                    self.__gemm_test(shape_a, shape_b, np_dtype)

                with self.subTest(transpose="nt"):
                    shape_a = (B, M, K)
                    shape_b = (B, N, K)
                    self.__gemm_test(
                        shape_a,
                        shape_b,
                        np_dtype,
                        f_np_b=lambda x: np.transpose(x, (0, 2, 1)),
                        f_mx_b=lambda x: mx.transpose(x, (0, 2, 1)),
                    )

                with self.subTest(transpose="tn"):
                    shape_a = (B, K, M)
                    shape_b = (B, K, N)
                    self.__gemm_test(
                        shape_a,
                        shape_b,
                        np_dtype,
                        f_np_a=lambda x: np.transpose(x, (0, 2, 1)),
                        f_mx_a=lambda x: mx.transpose(x, (0, 2, 1)),
                    )

                with self.subTest(transpose="tt"):
                    shape_a = (B, K, M)
                    shape_b = (B, N, K)
                    self.__gemm_test(
                        shape_a,
                        shape_b,
                        np_dtype,
                        f_np_a=lambda x: np.transpose(x, (0, 2, 1)),
                        f_mx_a=lambda x: mx.transpose(x, (0, 2, 1)),
                        f_np_b=lambda x: np.transpose(x, (0, 2, 1)),
                        f_mx_b=lambda x: mx.transpose(x, (0, 2, 1)),
                    )

    def test_matmul(self):
        # Note: so far, matmul only works with floating-point types
        a = mx.array([[1.0, 2.0], [3.0, 4.0]])

        b = mx.array([[0.0, -1.0], [-3.0, 3.0]])

        expected = [[-6.0, 5.0], [-12.0, 9.0]]

        self.assertEqual((a @ b).tolist(), expected)
        self.assertEqual(mx.matmul(a, b).tolist(), expected)

        # Transposed matmul
        np.random.seed(0)
        a_npy = np.random.normal(0.0, 1.0 / 128, (128, 16)).astype(np.float32)
        b_npy = np.random.normal(0.0, 1.0 / 128, (128, 16)).astype(np.float32)
        c_npy = a_npy @ np.transpose(b_npy, (1, 0))
        d_npy = np.transpose(a_npy, (1, 0)) @ b_npy

        a_mlx = mx.array(a_npy)
        b_mlx = mx.array(b_npy)
        c_mlx = a_mlx @ mx.transpose(b_mlx, (1, 0))
        d_mlx = mx.transpose(a_mlx, (1, 0)) @ b_mlx

        self.assertListEqual(list(c_npy.shape), list(c_mlx.shape))
        self.assertListEqual(list(d_npy.shape), list(d_mlx.shape))

        self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-6))
        self.assertTrue(np.allclose(d_mlx, d_npy, atol=1e-6))

    def test_matmul_dtypes(self):
        for dt in self.dtypes:
            a_npy = np.random.normal(0.0, 1.0 / 256, (16, 16, 16)).astype(
                getattr(np, dt)
            )
            b_npy = np.random.normal(0.0, 1.0 / 256, (16, 16, 16)).astype(
                getattr(np, dt)
            )
            a_mlx = mx.array(a_npy)
            b_mlx = mx.array(b_npy)

            c_npy = np.matmul(a_npy, b_npy, dtype=getattr(np, dt))
            c_mlx = a_mlx @ b_mlx

            self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-6))

    def test_matmul_batched(self):
        np.random.seed(0)
        # Batched matmul
        a_npy = np.random.normal(0.0, 1.0 / 128, (32, 128, 16)).astype(np.float32)
        b_npy = np.random.normal(0.0, 1.0 / 128, (32, 16, 16)).astype(np.float32)
        c_npy = a_npy @ b_npy

        a_mlx = mx.array(a_npy)
        b_mlx = mx.array(b_npy)
        c_mlx = a_mlx @ b_mlx

        self.assertListEqual(list(c_npy.shape), list(c_mlx.shape))
        self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-6))

        # Batched and transposed matmul
        b_npy = np.random.normal(0.0, 1.0 / 128, (32, 128, 16)).astype(np.float32)
        c_npy = a_npy @ np.transpose(b_npy, (0, 2, 1))

        b_mlx = mx.array(b_npy)
        c_mlx = a_mlx @ mx.transpose(b_mlx, (0, 2, 1))

        self.assertListEqual(list(c_npy.shape), list(c_mlx.shape))
        self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-6))

        # Batched matmul with simple broadcast
        a_npy = np.random.normal(0.0, 1.0 / 128, (32, 128, 16)).astype(np.float32)
        b_npy = np.random.normal(0.0, 1.0 / 128, (16, 16)).astype(np.float32)
        c_npy = a_npy @ b_npy

        a_mlx = mx.array(a_npy)
        b_mlx = mx.array(b_npy)
        c_mlx = a_mlx @ b_mlx

        self.assertListEqual(list(c_npy.shape), list(c_mlx.shape))
        self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-6))

        # Both operands broadcasted
        d_npy = np.broadcast_to(b_npy, (5, 16, 16))
        d_mlx = mx.broadcast_to(b_mlx, (5, 16, 16))

        e_npy = d_npy @ d_npy
        e_mlx = d_mlx @ d_mlx

        self.assertListEqual(list(e_npy.shape), list(e_mlx.shape))
        self.assertTrue(np.allclose(e_mlx, e_npy, atol=1e-6))

        # Batched and transposed matmul with simple broadcast
        a_npy = np.random.normal(0.0, 1.0 / 128, (32, 128, 16)).astype(np.float32)
        b_npy = np.random.normal(0.0, 1.0 / 128, (128, 16)).astype(np.float32)
        a_mlx = mx.array(a_npy)
        b_mlx = mx.array(b_npy)

        c_npy = a_npy @ np.transpose(b_npy, (1, 0))
        c_mlx = a_mlx @ mx.transpose(b_mlx, (1, 0))

        self.assertListEqual(list(c_npy.shape), list(c_mlx.shape))
        self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-6))

        # Matmul with vector
        a_npy = np.random.normal(0.0, 1.0 / 128, (32, 128, 16)).astype(np.float32)
        b_npy = np.random.normal(0.0, 1.0 / 128, (16,)).astype(np.float32)
        a_mlx = mx.array(a_npy)
        b_mlx = mx.array(b_npy)

        c_npy = a_npy @ b_npy
        c_mlx = a_mlx @ b_mlx

        self.assertListEqual(list(c_npy.shape), list(c_mlx.shape))
        self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-6))

        # Test Multiheaded attention style matmul
        a_npy = np.random.normal(0.0, 1.0 / 128, (64, 16, 4, 32)).astype(np.float32)
        b_npy = np.random.normal(0.0, 1.0 / 128, (64, 16, 4, 32)).astype(np.float32)
        a_mlx = mx.array(a_npy)
        b_mlx = mx.array(b_npy)

        a_npy = np.transpose(a_npy, (0, 2, 1, 3))
        b_npy = np.transpose(b_npy, (0, 2, 1, 3))
        a_mlx = mx.transpose(a_mlx, (0, 2, 1, 3))
        b_mlx = mx.transpose(b_mlx, (0, 2, 1, 3))

        c_npy = a_npy @ np.transpose(b_npy, (0, 1, 3, 2))
        c_mlx = a_mlx @ mx.transpose(b_mlx, (0, 1, 3, 2))
        self.assertListEqual(list(c_npy.shape), list(c_mlx.shape))
        self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-6))

    def __gemv_test(
        self,
        shape_mat,
        shape_vec,
        np_dtype=np.float32,
        mat_first=True,
        np_mat_f=lambda x: x,
        np_vec_f=lambda x: x,
        mlx_mat_f=lambda x: x,
        mlx_vec_f=lambda x: x,
    ):
        with self.subTest(
            shape_mat=shape_mat, shape_vec=shape_vec, mat_first=mat_first
        ):
            np.random.seed(42)
            scale = max(np.sum(shape_mat), 32)
            mat_npy = np.random.normal(0.0, 1.0 / scale, shape_mat).astype(np_dtype)
            vec_npy = np.random.normal(0.0, 1.0 / scale, shape_vec).astype(np_dtype)

            mat_mlx = mx.array(mat_npy)
            vec_mlx = mx.array(vec_npy)

            mat_npy = np_mat_f(mat_npy)
            vec_npy = np_vec_f(vec_npy)
            mat_mlx = mlx_mat_f(mat_mlx)
            vec_mlx = mlx_vec_f(vec_mlx)

            if mat_first:
                out_npy = mat_npy @ vec_npy
                out_mlx = mat_mlx @ vec_mlx
            else:
                out_npy = vec_npy @ mat_npy
                out_mlx = vec_mlx @ mat_mlx

            # Due to some bug, numpy sometimes has NaNs on macOS
            # See https://github.com/ml-explore/mlx/pull/3063
            nans = np.isnan(out_npy)
            if np.any(nans):
                nan_ids = np.where(nans)
                mlx_nan_ids = tuple(mx.array(n) for n in nan_ids)
                out_npy[nan_ids] = 0.0
                out_mlx[mlx_nan_ids] = 0.0

            self.assertListEqual(list(out_npy.shape), list(out_mlx.shape))
            self.assertTrue(np.allclose(out_mlx, out_npy, atol=1e-5))

    def test_matrix_vector(self):
        for dtype in self.dtypes:
            with self.subTest(dtype=dtype):
                np_dtype = getattr(np, dtype)

                # Basic square matrix test
                self.__gemv_test(
                    shape_mat=(64, 64), shape_vec=(64, 1), np_dtype=np_dtype
                )
                self.__gemv_test(
                    shape_mat=(64, 64),
                    shape_vec=(64, 1),
                    np_dtype=np_dtype,
                    mat_first=False,
                    np_vec_f=lambda x: np.transpose(x, (1, 0)),
                    mlx_vec_f=lambda x: mx.transpose(x, (1, 0)),
                )

                # Vector matrix product with aligned and unaligned shapes
                for in_len_base, out_len_base in (
                    (2, 2),
                    (32, 32),
                    (64, 64),
                    (300, 40),
                    (2048, 2048),
                ):
                    for mi in (-1, 0, 1):
                        for mj in (-1, 0, 1):
                            # Vec mat
                            shape_mat = (in_len_base + mi, out_len_base + mj)
                            shape_vec = (1, in_len_base + mi)
                            self.__gemv_test(
                                shape_mat, shape_vec, mat_first=False, np_dtype=np_dtype
                            )

                            # Mat vec
                            shape_mat = (out_len_base + mj, in_len_base + mi)
                            shape_vec = (in_len_base + mi, 1)
                            self.__gemv_test(
                                shape_mat, shape_vec, mat_first=True, np_dtype=np_dtype
                            )

    def test_matrix_vector_batched(self):
        for dtype in self.dtypes:
            with self.subTest(dtype=dtype):
                np_dtype = getattr(np, dtype)

                # Batched mat vec
                for shape_mat, shape_vec in (
                    ((32, 128, 64), (32, 64, 1)),
                    ((128, 64), (32, 64, 1)),
                    ((32, 128, 64), (64, 1)),
                    ((2, 1, 8, 1, 6, 128), (2, 1, 8, 4, 128, 1)),
                ):
                    self.__gemv_test(
                        shape_mat, shape_vec, mat_first=True, np_dtype=np_dtype
                    )

                # Batched vec mat
                for shape_vec, shape_mat in (
                    ((32, 1, 128), (32, 128, 64)),
                    ((32, 1, 128), (128, 64)),
                    ((1, 128), (32, 128, 64)),
                    ((1, 8, 4, 1, 128), (1, 8, 1, 128, 6)),
                    ((3, 1, 300), (3, 300, 40)),
                    ((2, 1, 1, 300), (1, 3, 300, 40)),
                ):
                    self.__gemv_test(
                        shape_mat, shape_vec, mat_first=False, np_dtype=np_dtype
                    )

    def test_matrix_vector_broadcast(self):
        for dtype in self.dtypes:
            with self.subTest(dtype=dtype):
                np_dtype = getattr(np, dtype)

                # Different broadcasts mat vec
                for shape_mat, shape_vec in (
                    ((32, 64, 64), (32, 64, 1)),
                    ((64, 64), (32, 64, 1)),
                    ((32, 64, 64), (64, 1)),
                ):
                    self.__gemv_test(
                        shape_mat=(64, 64),
                        shape_vec=(64, 1),
                        np_dtype=np_dtype,
                        np_mat_f=(lambda mat_npy: np.broadcast_to(mat_npy, shape_mat)),
                        np_vec_f=(lambda vec_npy: np.broadcast_to(vec_npy, shape_vec)),
                        mlx_mat_f=(lambda mat_mlx: mx.broadcast_to(mat_mlx, shape_mat)),
                        mlx_vec_f=(lambda vec_mlx: mx.broadcast_to(vec_mlx, shape_vec)),
                    )

                # Different broadcasts vec mat
                for shape_vec, shape_mat in (
                    ((32, 1, 64), (32, 64, 64)),
                    ((32, 1, 64), (64, 64)),
                    ((1, 64), (32, 64, 64)),
                ):
                    self.__gemv_test(
                        shape_mat=(64, 64),
                        shape_vec=(1, 64),
                        np_dtype=np_dtype,
                        mat_first=False,
                        np_mat_f=lambda mat_npy: np.broadcast_to(mat_npy, shape_mat),
                        np_vec_f=lambda vec_npy: np.broadcast_to(vec_npy, shape_vec),
                        mlx_mat_f=lambda mat_mlx: mx.broadcast_to(mat_mlx, shape_mat),
                        mlx_vec_f=lambda vec_mlx: mx.broadcast_to(vec_mlx, shape_vec),
                    )

    def test_matrix_vector_attn(self):
        # Multi-query style attention check
        for dtype in self.dtypes:
            # fmt: off
            for (B,  D, n_kv_heads, factor,  qsl,  ksl) in (
                (1, 16,          8,      4,    1,  256),
                (1, 16,          8,      4,   32,  256),
                (1, 16,          8,      4,  256,    1),
                (4, 16,          8,      4,    1,  256),
                (4, 16,          8,      4,  256,    1),
            ):
            # fmt: on
                with self.subTest(
                        B=B, # Batch size
                        D=D, # Dimension of mm
                        n_kv_heads=n_kv_heads, # key-value heads
                        factor=factor, # factor to get query heads
                        qsl=qsl, # Query sequence length
                        ksl=ksl, # Key sequence length
                        dtype=dtype # Data type
                    ):

                    np_dtype = getattr(np, dtype)

                    # Fix shapes for kqv
                    n_q_heads = n_kv_heads * factor
                    Dk = D * n_kv_heads
                    Dq = D * n_q_heads
                    scale = 1. / math.sqrt(Dk)

                    shape_queries = (B, qsl, Dq)
                    shape_keys = (B, ksl, Dk)
                    shape_values = (B, ksl, Dk)

                    # Prepare numpy arrays
                    q_np = np.random.uniform(-scale, scale, size=shape_queries).astype(
                        np_dtype
                    )
                    k_np = np.random.uniform(-scale, scale, size=shape_keys).astype(
                        np_dtype
                    )
                    v_np = np.random.uniform(-scale, scale, size=shape_values).astype(
                        np_dtype
                    )

                    # Rearrange to move heads up
                    q_np_reshape = q_np.reshape(
                        B, qsl, n_kv_heads, factor, -1
                    ).transpose(0, 2, 3, 1, 4)
                    k_np_reshape = k_np.reshape(B, ksl, n_kv_heads, 1, -1).transpose(
                        0, 2, 3, 4, 1
                    )
                    v_np_reshape = v_np.reshape(B, ksl, n_kv_heads, 1, -1).transpose(
                        0, 2, 3, 1, 4
                    )

                    # Do attn style matmul
                    s_np = q_np_reshape @ k_np_reshape
                    o_np = s_np @ v_np_reshape
                    o_np = o_np.transpose(0, 3, 1, 2, 4).reshape(B, qsl, -1)

                    # Test mlx
                    q_mx = mx.array(q_np)
                    k_mx = mx.array(k_np)
                    v_mx = mx.array(v_np)

                    # Rearrange to move heads up
                    q_mx_reshape = q_mx.reshape(
                        B, qsl, n_kv_heads, factor, -1
                    ).transpose(0, 2, 3, 1, 4)
                    k_mx_reshape = k_mx.reshape(B, ksl, n_kv_heads, 1, -1).transpose(
                        0, 2, 3, 4, 1
                    )
                    v_mx_reshape = v_mx.reshape(B, ksl, n_kv_heads, 1, -1).transpose(
                        0, 2, 3, 1, 4
                    )

                    # Do attn style matmul
                    s_mx = q_mx_reshape @ k_mx_reshape
                    o_mx = (s_mx @ v_mx_reshape)
                    o_mx = o_mx.transpose(0, 3, 1, 2, 4).reshape(B, qsl, -1)

                    # Check against np
                    self.assertListEqual(list(s_np.shape), list(s_mx.shape))
                    self.assertTrue(np.allclose(s_np, s_mx, atol=1e-4))

                    self.assertListEqual(list(o_np.shape), list(o_mx.shape))
                    self.assertTrue(np.allclose(o_np, o_mx, atol=1e-4))

    def test_matrix_vector_edgecases(self):
        for dtype in self.dtypes:
            with self.subTest(dtype=dtype):
                np_dtype = getattr(np, dtype)

                for in_vec_len in np.arange(1, 5):
                    for out_vec_len in np.arange(1, 5):
                        for batch_size in np.arange(1, 5):
                            with self.subTest(
                                problem_shape=(batch_size, in_vec_len, out_vec_len)
                            ):
                                # Matrix vector
                                with self.subTest(transpose=False):
                                    a_npy = np.ones(
                                        (batch_size, out_vec_len, in_vec_len),
                                        dtype=np_dtype,
                                    )
                                    b_npy = np.ones(
                                        (batch_size, in_vec_len, 1), dtype=np_dtype
                                    )
                                    for i in range(batch_size):
                                        b_npy[i] *= i + 1.0

                                    a_mlx, b_mlx = map(mx.array, [a_npy, b_npy])
                                    c_npy = a_npy @ b_npy
                                    c_mlx = a_mlx @ b_mlx

                                    self.assertListEqual(
                                        list(c_npy.shape), list(c_mlx.shape)
                                    )
                                    self.assertTrue(np.array_equal(c_mlx, c_npy))

                                # Vector matrix
                                with self.subTest(transpose=True):
                                    a_npy = np.ones(
                                        (batch_size, out_vec_len, in_vec_len),
                                        dtype=np_dtype,
                                    )
                                    b_npy = np.ones(
                                        (batch_size, 1, out_vec_len), dtype=np_dtype
                                    )
                                    for i in range(batch_size):
                                        b_npy[i] *= i + 1.0

                                    a_mlx, b_mlx = map(mx.array, [a_npy, b_npy])
                                    c_npy = b_npy @ a_npy
                                    c_mlx = b_mlx @ a_mlx

                                    self.assertListEqual(
                                        list(c_npy.shape), list(c_mlx.shape)
                                    )
                                    self.assertTrue(np.array_equal(c_mlx, c_npy))

    def test_dot_product(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("requires GPU")

        def run_test(dtype, size, offset, atol):
            with self.subTest(dtype=str(dtype), size=size, offset=offset):
                np.random.seed(42)
                scale = size**-0.5
                a_mx = mx.array(
                    np.random.normal(0.0, scale, size + offset).astype(np.float32)
                ).astype(dtype)[offset:]
                b_mx = mx.array(
                    np.random.normal(0.0, scale, size + offset).astype(np.float32)
                ).astype(dtype)[offset:]

                expected = np.inner(
                    np.array(a_mx.astype(mx.float32)),
                    np.array(b_mx.astype(mx.float32)),
                )
                actual = np.array(mx.inner(a_mx, b_mx).astype(mx.float32))
                self.assertTrue(np.allclose(actual, expected, atol=atol))

        for dtype, atol in (
            (mx.float32, 1e-5),
            (mx.float16, 2e-3),
            (mx.bfloat16, 2e-3),
        ):
            for size in (1023, 1024, 1025, 16385, 131072, 1000000):
                for offset in (0, 1):
                    run_test(dtype, size, offset, atol)

    def test_wide_matmul(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("requires GPU")

        # Eligible a @ b.T products of a few rows take the wide gemv route on metal;
        # cover numerical correctness across the routing boundaries: row tails,
        # K not divisible by 4, offset and sliced views, and batching.
        # Inputs scale as K**-0.5 so outputs stay O(K**-0.5); atol scales
        # with them, above output rounding for every dtype but below a
        # dropped reduction block.
        def run_test(dtype, shape_a, shape_b, f_np_b, f_mx_b):
            with self.subTest(dtype=str(dtype), shape_a=shape_a, shape_b=shape_b):
                np.random.seed(7)
                scale = shape_a[-1] ** -0.5
                a_mx = mx.array(
                    np.random.normal(0.0, scale, shape_a).astype(np.float32)
                ).astype(dtype)
                b_mx = mx.array(
                    np.random.normal(0.0, scale, shape_b).astype(np.float32)
                ).astype(dtype)
                a_np = np.array(a_mx.astype(mx.float32))
                b_np = np.array(b_mx.astype(mx.float32))

                out_np = a_np @ f_np_b(b_np)
                out_mx = (a_mx @ f_mx_b(b_mx)).astype(mx.float32)

                self.assertListEqual(list(out_np.shape), list(out_mx.shape))
                self.assertTrue(np.allclose(out_mx, out_np, atol=0.05 * scale))

        def nt_np(b):
            return b.swapaxes(-1, -2)

        def nt_mx(b):
            return mx.swapaxes(b, -1, -2)

        for dtype in (mx.float32, mx.float16, mx.bfloat16):
            for M in (1, 2, 3, 5, 8, 11, 16):
                for K, N in (
                    (64, 128),
                    (512, 128),
                    (2048, 256),
                    (2048, 32),
                    (2052, 1000),
                ):
                    run_test(dtype, (M, K), (N, K), nt_np, nt_mx)

            # K % 4 != 0 falls back to the general kernels
            run_test(dtype, (5, 514), (333, 514), nt_np, nt_mx)

            # sliced weights: leading dimension != K, plus offset views at 16-
            # and 8-byte alignment, and a slice with an odd vec4 tail
            run_test(
                dtype,
                (5, 512),
                (333, 576),
                lambda b: b[:, :512].swapaxes(-1, -2),
                lambda b: mx.swapaxes(b[:, :512], -1, -2),
            )
            run_test(
                dtype,
                (5, 512),
                (333, 512),
                lambda b: b[7:, :].swapaxes(-1, -2),
                lambda b: mx.swapaxes(b[7:, :], -1, -2),
            )
            run_test(
                dtype,
                (3, 512),
                (333, 520),
                lambda b: b[:, 4:516].swapaxes(-1, -2),
                lambda b: mx.swapaxes(b[:, 4:516], -1, -2),
            )
            run_test(
                dtype,
                (3, 2052),
                (129, 2056),
                lambda b: b[:, :2052].swapaxes(-1, -2),
                lambda b: mx.swapaxes(b[:, :2052], -1, -2),
            )

            # batched: regular, broadcast weights, and multi-dim batch
            run_test(dtype, (4, 3, 512), (4, 257, 512), nt_np, nt_mx)
            run_test(
                dtype,
                (4, 3, 512),
                (1, 257, 512),
                lambda b: np.broadcast_to(b, (4, 257, 512)).swapaxes(-1, -2),
                lambda b: mx.swapaxes(mx.broadcast_to(b, (4, 257, 512)), -1, -2),
            )
            run_test(dtype, (2, 3, 5, 512), (2, 3, 129, 512), nt_np, nt_mx)

    def test_mismatch_stride_mm(self):
        np.random.seed(0)
        a_npy = np.random.normal(0.0, 1.0 / 128, (4, 16, 16)).astype(np.float32)
        b_npy = np.random.normal(0.0, 1.0 / 128, (4, 16, 16)).astype(np.float32)

        a_mlx = mx.array(a_npy)
        b_mlx = mx.array(b_npy)

        # Matmul with batches
        c_npy = a_npy[::2, :, :] @ b_npy[1::2, :, :]
        c_mlx = a_mlx[::2, :, :] @ b_mlx[1::2, :, :]

        self.assertListEqual(list(c_npy.shape), list(c_mlx.shape))
        self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-5))

        # Matvec with batches
        c_npy = a_npy[::2, :, :] @ b_npy[1::2, :, 2:3]
        c_mlx = a_mlx[::2, :, :] @ b_mlx[1::2, :, 2:3]

        self.assertListEqual(list(c_npy.shape), list(c_mlx.shape))
        self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-5))

        # Matmul with slice
        c_npy = a_npy[:, :8, :] @ b_npy[:, :, :8]
        c_mlx = a_mlx[:, :8, :] @ b_mlx[:, :, :8]

        self.assertListEqual(list(c_npy.shape), list(c_mlx.shape))
        self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-5))

        # Matmul with slice
        c_npy = a_npy[:, :, :8] @ b_npy[:, :8, :]
        c_mlx = a_mlx[:, :, :8] @ b_mlx[:, :8, :]

        self.assertListEqual(list(c_npy.shape), list(c_mlx.shape))
        self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-5))

        # Matmul transpose with slice
        c_npy = a_npy[:, :8, :] @ b_npy[:, :8, :].swapaxes(-1, -2)
        c_mlx = a_mlx[:, :8, :] @ b_mlx[:, :8, :].swapaxes(-1, -2)

        self.assertListEqual(list(c_npy.shape), list(c_mlx.shape))
        self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-5))

        # Matmul transpose with slice
        c_npy = a_npy[:, :, :8] @ b_npy[:, :, :8].swapaxes(-1, -2)
        c_mlx = a_mlx[:, :, :8] @ b_mlx[:, :, :8].swapaxes(-1, -2)

        self.assertListEqual(list(c_npy.shape), list(c_mlx.shape))
        self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-5))

        # Matvec with slice
        c_npy = a_npy[:, :8, :] @ b_npy[:, :, 6:7]
        c_mlx = a_mlx[:, :8, :] @ b_mlx[:, :, 6:7]

        self.assertListEqual(list(c_npy.shape), list(c_mlx.shape))
        self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-5))

        # Matvec with slice
        c_npy = a_npy[:, :, :8] @ b_npy[:, 3:11, 2:3]
        c_mlx = a_mlx[:, :, :8] @ b_mlx[:, 3:11, 2:3]

        self.assertListEqual(list(c_npy.shape), list(c_mlx.shape))
        self.assertTrue(np.allclose(c_mlx, c_npy, atol=1e-5))

    def test_addmm(self):
        np.random.seed(0)
        # Batched matmul
        alpha = 0.5
        for beta in (1.0, 2.0):
            # c must broadcast to the output shape
            with self.assertRaises(ValueError):
                mx.addmm(mx.zeros((2, 2, 2)), mx.zeros((2, 2)), mx.zeros((2, 2)))

            # Regular batched case
            a_npy = np.random.normal(0.0, 1.0 / 128, (32, 128, 16)).astype(np.float32)
            b_npy = np.random.normal(0.0, 1.0 / 128, (32, 16, 16)).astype(np.float32)

            a_mlx = mx.array(a_npy)
            b_mlx = mx.array(b_npy)

            for c_shape in ((1,), (1, 16), (32, 1, 16), (1, 128, 16)):
                c_npy = np.ones(c_shape).astype(np.float32)
                c_mlx = mx.array(c_npy)

                d_npy = alpha * (a_npy @ b_npy) + beta * c_npy
                d_mlx = mx.addmm(c_mlx, a_mlx, b_mlx, alpha, beta)

                self.assertListEqual(list(d_npy.shape), list(d_mlx.shape))
                self.assertTrue(np.allclose(d_mlx, d_npy, atol=1e-5))

            # Batched and transposed matmul
            b_npy = np.random.normal(0.0, 1.0 / 128, (32, 128, 16)).astype(np.float32)
            b_mlx = mx.array(b_npy)

            for c_shape in ((1,), (32, 1, 128), (1, 128)):
                c_npy = np.ones(c_shape).astype(np.float32)
                c_mlx = mx.array(c_npy)

                b_np_t = np.transpose(b_npy, (0, 2, 1))
                b_mx_t = mx.transpose(b_mlx, (0, 2, 1))

                d_npy = alpha * (a_npy @ b_np_t) + beta * c_npy
                d_mlx = mx.addmm(c_mlx, a_mlx, b_mx_t, alpha, beta)

                self.assertListEqual(list(d_npy.shape), list(d_mlx.shape))
                self.assertTrue(np.allclose(d_mlx, d_npy, atol=1e-5))
            # Batched matmul with simple broadcast
            a_npy = np.random.normal(0.0, 1.0 / 128, (32, 128, 16)).astype(np.float32)
            b_npy = np.random.normal(0.0, 1.0 / 128, (16, 16)).astype(np.float32)

            a_mlx = mx.array(a_npy)
            b_mlx = mx.array(b_npy)

            for c_shape in ((1,), (1, 16), (32, 1, 16), (1, 128, 16)):
                c_npy = np.ones(c_shape).astype(np.float32)
                c_mlx = mx.array(c_npy)

                d_npy = alpha * (a_npy @ b_npy) + beta * c_npy
                d_mlx = mx.addmm(c_mlx, a_mlx, b_mlx, alpha, beta)

                self.assertListEqual(list(d_npy.shape), list(d_mlx.shape))
                self.assertTrue(np.allclose(d_mlx, d_npy, atol=1e-5))
            # Matmul with vector
            a_npy = np.random.normal(0.0, 1.0 / 128, (16,)).astype(np.float32)
            b_npy = np.random.normal(0.0, 1.0 / 128, (32, 16, 128)).astype(np.float32)
            a_mlx = mx.array(a_npy)
            b_mlx = mx.array(b_npy)

            for c_shape in ((1,), (128,), (32, 128)):
                c_npy = np.ones(c_shape).astype(np.float32)
                c_mlx = mx.array(c_npy)

                d_npy = alpha * (a_npy @ b_npy) + beta * c_npy
                d_mlx = mx.addmm(c_mlx, a_mlx, b_mlx, alpha, beta)

                self.assertListEqual(list(d_npy.shape), list(d_mlx.shape))
                self.assertTrue(np.allclose(d_mlx, d_npy, atol=1e-5))

            # Matrix times vector with a bias that changes along M
            a_npy = np.random.normal(0.0, 1.0, (4, 32, 16)).astype(np.float32)
            b_npy = np.random.normal(0.0, 1.0, (4, 16, 1)).astype(np.float32)
            a_mlx = mx.array(a_npy)
            b_mlx = mx.array(b_npy)
            for c_shape in ((32, 1), (4, 32, 1)):
                c_npy = np.random.normal(0.0, 1.0, c_shape).astype(np.float32)
                d_npy = alpha * (a_npy @ b_npy) + beta * c_npy
                d_mlx = mx.addmm(mx.array(c_npy), a_mlx, b_mlx, alpha, beta)
                self.assertTrue(np.allclose(d_mlx, d_npy, atol=1e-4))

            # Same with a transposed (non-contiguous) bias column
            c_npy = np.random.normal(0.0, 1.0, (1, 32)).astype(np.float32)
            d_npy = alpha * (a_npy[0] @ b_npy[0]) + beta * c_npy.T
            d_mlx = mx.addmm(mx.array(c_npy).T, a_mlx[0], b_mlx[0], alpha, beta)
            self.assertTrue(np.allclose(d_mlx, d_npy, atol=1e-4))

            # Matmul with vector and a long K, on a local generator to keep
            # the global numpy state for later tests
            rng = np.random.default_rng(0)
            for k, n, batch in ((512, 128, (4,)), (8192, 2048, ())):
                a_npy = rng.normal(0.0, 1.0 / 128, (k,)).astype(np.float32)
                b_npy = rng.normal(0.0, 1.0 / 128, batch + (k, n)).astype(np.float32)

                for c_shape in ((1,), (n,), batch + (n,)):
                    c_npy = np.ones(c_shape).astype(np.float32)
                    d_npy = alpha * (a_npy @ b_npy) + beta * c_npy
                    d_mlx = mx.addmm(
                        mx.array(c_npy), mx.array(a_npy), mx.array(b_npy), alpha, beta
                    )
                    self.assertTrue(np.allclose(d_mlx, d_npy, atol=1e-5))

            # Matmul with vector
            a_npy = np.random.normal(0.0, 1.0 / 128, (32, 128, 16)).astype(np.float32)
            b_npy = np.random.normal(0.0, 1.0 / 128, (16,)).astype(np.float32)
            a_mlx = mx.array(a_npy)
            b_mlx = mx.array(b_npy)

            for c_shape in ((1,), (32, 128)):
                c_npy = np.ones(c_shape).astype(np.float32)
                c_mlx = mx.array(c_npy)

                d_npy = alpha * (a_npy @ b_npy) + beta * c_npy
                d_mlx = mx.addmm(c_mlx, a_mlx, b_mlx, alpha, beta)

                self.assertListEqual(list(d_npy.shape), list(d_mlx.shape))
                self.assertTrue(np.allclose(d_mlx, d_npy, atol=1e-5))

            # Split K specializtion
            a_npy = np.random.normal(0.0, 1.0 / 128, (64, 4096)).astype(np.float32)
            b_npy = np.random.normal(0.0, 1.0 / 128, (4096, 32)).astype(np.float32)

            a_mlx = mx.array(a_npy)
            b_mlx = mx.array(b_npy)

            for c_shape in ((1,), (1, 32), (64, 1), (64, 32)):
                c_npy = np.ones(c_shape).astype(np.float32)
                c_mlx = mx.array(c_npy)

                d_npy = alpha * (a_npy @ b_npy) + beta * c_npy
                d_mlx = mx.addmm(c_mlx, a_mlx, b_mlx, alpha, beta)

                self.assertListEqual(list(d_npy.shape), list(d_mlx.shape))
                self.assertTrue(np.allclose(d_mlx, d_npy, atol=1e-5))

            # Transposed c
            a = mx.ones((10, 5)).T
            b = mx.ones((5, 5))
            out = mx.addmm(a, b, a, beta=beta, alpha=alpha)
            expected = beta * a + alpha * (b @ a)
            self.assertTrue(mx.allclose(expected, out))

            # Broadcast c
            a = mx.ones((5, 5))
            b = mx.ones((5, 5))
            c = mx.ones((1, 5))
            out = mx.addmm(c, a, b, beta=beta, alpha=alpha)
            expected = beta * c + alpha * (a @ b)
            self.assertTrue(mx.allclose(expected, out))

        # Test half precision
        for t, tol in [(mx.float16, 1e-3), (mx.bfloat16, 1e-2)]:
            c = mx.ones((32, 32)).astype(t)
            a = mx.random.uniform(shape=(32, 32)).astype(t)
            b = mx.random.uniform(shape=(32, 32)).astype(t)
            out = mx.addmm(c, a, b, alpha=0.5, beta=2.0)
            expected = 0.5 * (a @ b) + 2.0 * c
            self.assertTrue(mx.allclose(out, expected, rtol=tol, atol=tol))

    def test_wide_addmm(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("requires GPU")

        # Eligible few-row addmm shapes take the wide gemv route on metal; cover
        # the axpby epilogue against bias shapes, scales, and batching.
        def run_test(dtype, B, M, K, N, c_shape, alpha, beta):
            with self.subTest(dtype=str(dtype), c_shape=c_shape, alpha=alpha):
                np.random.seed(3)
                shape_a = (M, K) if B is None else (B, M, K)
                shape_b = (N, K) if B is None else (B, N, K)
                scale = K**-0.5
                a_mx = mx.array(
                    np.random.normal(0.0, scale, shape_a).astype(np.float32)
                ).astype(dtype)
                b_mx = mx.array(
                    np.random.normal(0.0, scale, shape_b).astype(np.float32)
                ).astype(dtype)
                c_mx = mx.array(
                    np.random.normal(0.0, scale, c_shape).astype(np.float32)
                ).astype(dtype)
                a_np = np.array(a_mx.astype(mx.float32))
                b_np = np.array(b_mx.astype(mx.float32))
                c_np = np.array(c_mx.astype(mx.float32))

                out_np = alpha * (a_np @ b_np.swapaxes(-1, -2)) + beta * c_np
                out_mx = mx.addmm(
                    c_mx,
                    a_mx,
                    mx.swapaxes(b_mx, -1, -2),
                    alpha,
                    beta,
                ).astype(mx.float32)

                self.assertListEqual(list(out_np.shape), list(out_mx.shape))
                atol = 0.05 * (abs(alpha) + abs(beta)) * scale
                self.assertTrue(np.allclose(out_mx, out_np, atol=atol))

        for dtype in (mx.float32, mx.float16, mx.bfloat16):
            for M in (2, 5, 12):
                for c_shape in ((250,), (1, 250), (M, 250)):
                    for alpha, beta in ((1.0, 1.0), (2.5, 0.5), (1.0, 0.0)):
                        run_test(dtype, None, M, 512, 250, c_shape, alpha, beta)
            run_test(dtype, 3, 4, 512, 250, (3, 4, 250), 1.0, 1.0)

            # the epilogue must scale the accumulator before narrowing: a
            # product past the fp16 max rescued by alpha stays finite (M = 4
            # keeps the 2-byte shape routed on every supported generation)
            with self.subTest(dtype=str(dtype), case="alpha rescue"):
                a = mx.full((4, 512), 2.0, dtype=dtype)
                b = mx.full((250, 512), 100.0, dtype=dtype)
                c = mx.ones((4, 250), dtype=dtype)
                out = mx.addmm(c, a, mx.swapaxes(b, -1, -2), 0.125, 0.0)
                self.assertTrue(np.allclose(out.astype(mx.float32), 12800.0))

    def _check_matmul_layouts(self, shapes, a_layouts=("n",)):
        np.random.seed(0)
        for M, N, K in shapes:
            scale = K**-0.5
            a_np = np.random.normal(0.0, scale, (M, K)).astype(np.float32)
            b_np = np.random.normal(0.0, scale, (N, K)).astype(np.float32)
            c_np = np.random.normal(0.0, scale, (N,)).astype(np.float32)
            for dtype in (mx.float16, mx.bfloat16):
                a, b, c = (mx.array(x).astype(dtype) for x in (a_np, b_np, c_np))
                a_r, b_r, c_r = (np.array(x.astype(mx.float32)) for x in (a, b, c))
                ref = a_r @ b_r.T
                ref_c = 0.5 * ref + 2.0 * c_r
                a_mx = {"n": a, "t": mx.contiguous(a.T).T}
                b_mx = {"t": b.T, "n": mx.contiguous(b.T)}
                for la in a_layouts:
                    for lb in ("t", "n"):
                        x, y = a_mx[la], b_mx[lb]
                        with self.subTest(
                            shape=(M, N, K), dtype=str(dtype), layout=la + lb
                        ):
                            out = (x @ y).astype(mx.float32)
                            self.assertTrue(np.allclose(out, ref, 1e-2, 0.05 * scale))
                            out = mx.addmm(c, x, y, 0.5, 2.0).astype(mx.float32)
                            self.assertTrue(
                                np.allclose(out, ref_c, 1e-2, 0.125 * scale)
                            )

    def test_thin_matmul(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("requires GPU")

        # few output columns or few rows with a transposed b takes the thin NAX
        # kernel on Metal.
        shapes = [(2048, 64, 2048), (2049, 48, 300), (4100, 16, 1), (1025, 24, 63)]
        shapes += [(20, 300, 1), (33, 1000, 999), (64, 2560, 128)]
        self._check_matmul_layouts(shapes)

    def test_split_k_matmul(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("requires GPU")

        # Cover uneven K tiles, partial tiles, and an even split.
        shapes = [
            (16, 16, 272),
            (16, 16, 273),
            (16, 16, 1008),
            (16, 16, 1009),
            (32, 32, 272),
            (32, 32, 1024),
            (33, 31, 1023),
            (64, 64, 1008),
        ]
        self._check_matmul_layouts(shapes, a_layouts=("n", "t"))

    def test_long_k_matmul(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("requires GPU")

        # Takes 128x128 NAX tiles on M5 Ultra, with M, N and K tails.
        self._check_matmul_layouts([(4097, 4100, 8200)], a_layouts=("n", "t"))

    def test_matmul_large_output(self):
        if not mx.cuda.is_available() or mx.default_device() == mx.cpu:
            self.skipTest("CUDA only")

        # M * N = 2**32 does not fit in int32
        a = mx.ones((16384, 64), mx.float16)
        b = mx.ones((64, 262144), mx.float16)
        c = mx.ones((262144,), mx.float16)
        out = a @ b
        self.assertEqual(out[-1, -1].item(), 64.0)
        out = mx.addmm(c, a, b, 1.0, 2.0)
        self.assertEqual(out[-1, -1].item(), 66.0)

    def test_addmm_grad(self):
        def make_ref_addmm(alpha, beta):
            return lambda c, a, b: alpha * (a @ b) + beta * c

        def make_addmm(alpha, beta):
            return lambda c, a, b: mx.addmm(c, a, b, alpha, beta)

        # B, M, N, K
        shapes = ((1, 64, 32, 128), (4, 28, 24, 47), (1, 1, 24, 47))

        alpha = 2.0
        for beta in (1.0, 0.5):
            f_test = make_addmm(alpha, beta)
            f_ref = make_ref_addmm(alpha, beta)

            for B, M, N, K in shapes:
                cotan = mx.ones((B, M, N))
                c = mx.random.normal((B, M, N))
                a = mx.random.normal((B, M, K))
                b = mx.random.normal((B, K, N))

                out_ref, dout_ref = mx.vjp(
                    f_ref,
                    [c, a, b],
                    [cotan],
                )
                out_test, dout_test = mx.vjp(
                    f_test,
                    [c, a, b],
                    [cotan],
                )

                self.assertTrue(mx.allclose(out_ref[0], out_test[0], atol=1e-4).item())

                for r, t in zip(dout_ref, dout_test):
                    self.assertEqual(r.shape, t.shape)
                    self.assertTrue(mx.allclose(r, t, atol=1e-4).item())

    def test_empty_matmul(self):
        a = mx.array([[], []]).T
        b = mx.array([[1.0, 2.0], [2.0, 3.0]])
        c = a @ b
        mx.eval(c)
        self.assertEqual(c.shape, (0, 2))

        a = mx.array([[1.0, 2.0], [2.0, 3.0]])
        b = mx.array([[], []])
        c = a @ b
        mx.eval(c)
        self.assertEqual(c.shape, (2, 0))

        a = mx.array([[], []]).T
        b = mx.array([[], []])
        c = a @ b
        mx.eval(c)
        self.assertEqual(c.shape, (0, 0))

        c = mx.array(1.0, dtype=mx.float32)
        a = mx.array([], dtype=mx.float32)
        b = mx.array([], dtype=mx.float32)
        out = mx.addmm(c, a, b)
        self.assertEqual(out.item(), 1.0)
        self.assertEqual(out.shape, ())

        a = mx.ones((2, 0))
        b = mx.ones((0, 2))
        c = mx.ones((2, 2))

        test_cases = [
            (0.0, 1.0),
            (0.0, 2.0),
            (0.0, 0.5),
            (0.0, 0.0),
            (1.0, 2.0),
        ]

        for alpha, beta in test_cases:
            with self.subTest(alpha=alpha, beta=beta):
                result = mx.addmm(c, a, b, alpha=alpha, beta=beta)
                expected = c * beta  # a @ b = 0 for empty matrices
                self.assertTrue(mx.allclose(result, expected))

        shapes_tests = [
            ((3, 0), (0, 3), (3, 3)),
            ((5, 0), (0, 5), (5, 5)),
            ((1, 0), (0, 10), (1, 10)),
            ((10, 0), (0, 1), (10, 1)),
        ]

        for shape_a, shape_b, shape_c in shapes_tests:
            with self.subTest(shape_a=shape_a, shape_b=shape_b, shape_c=shape_c):
                a = mx.ones(shape_a)
                b = mx.ones(shape_b)
                c = mx.ones(shape_c)
                result = mx.addmm(c, a, b, alpha=0.5, beta=2.0)
                expected = c * 2.0
                self.assertTrue(mx.allclose(result, expected))

        a = mx.ones((2, 5, 0))
        b = mx.ones((2, 0, 5))
        c = mx.ones((2, 5, 5))
        result = mx.addmm(c, a, b, alpha=0.0, beta=3.0)
        expected = c * 3.0
        self.assertTrue(mx.allclose(result, expected))

    def test_block_masked_matmul(self):
        def ref_block_masked_mm(
            a, b, block_size, out_mask=None, lhs_mask=None, rhs_mask=None
        ):
            # Get mask adjusted shapes
            M = a.shape[-2]
            N = b.shape[-1]
            K = a.shape[-1]

            bsx_shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])

            # Expand mask dims
            def expand_mask(mask, block_size, Y, X):
                mask = mx.expand_dims(mask, (-3, -1))
                mask_shape = list(bsx_shape) + list(mask.shape[-4:])
                mask_shape[-1] = block_size
                x = mask_shape[-2] * block_size
                mask_shape[-3] = block_size
                y = mask_shape[-4] * block_size
                mask = mx.broadcast_to(mask, mask_shape)
                mask_shape = mask_shape[:-4] + [y, x]
                return mask.reshape(mask_shape)[..., :Y, :X]

            a_masked = a
            b_masked = b

            if lhs_mask is not None:
                lhs_mask = expand_mask(lhs_mask, block_size, M, K).astype(mx.float32)
                a_masked = lhs_mask * a_masked

            if rhs_mask is not None:
                rhs_mask = expand_mask(rhs_mask, block_size, K, N).astype(mx.float32)
                b_masked = rhs_mask * b_masked

            out = a_masked @ b_masked

            if out_mask is not None:
                out_mask = expand_mask(out_mask, block_size, M, N).astype(mx.float32)
                out = out * out_mask
            return out

        def run_test(a, b, block_size, out_mask, a_mask, b_mask, cotan):
            def f_ref(a_, b_):
                return ref_block_masked_mm(a_, b_, block_size, out_mask, a_mask, b_mask)

            def f_test(a_, b_):
                return mx.block_masked_mm(a_, b_, block_size, out_mask, a_mask, b_mask)

            out_ref, dout_ref = mx.vjp(f_ref, [a, b], [cotan])
            out_test, dout_test = mx.vjp(f_test, [a, b], [cotan])

            self.assertTrue(mx.allclose(out_ref[0], out_test[0], atol=1e-5).item())

            for r, t in zip(dout_ref, dout_test):
                self.assertEqual(r.shape, t.shape)
                self.assertTrue(mx.allclose(r, t, atol=1e-4).item())

        def run_test_mask_vjp(a, b, block_size, out_mask, a_mask, b_mask, cotan):
            def f_ref(a_, b_, a_mask_, b_mask_):
                return ref_block_masked_mm(
                    a_, b_, block_size, out_mask, a_mask_, b_mask_
                )

            def f_test(a_, b_, a_mask_, b_mask_):
                return mx.block_masked_mm(
                    a_, b_, block_size, out_mask, a_mask_, b_mask_
                )

            out_ref, dout_ref = mx.vjp(f_ref, [a, b, a_mask, b_mask], [cotan])
            out_test, dout_test = mx.vjp(f_test, [a, b, a_mask, b_mask], [cotan])

            mx.eval((out_ref, dout_ref, out_test, dout_test))

            self.assertTrue(mx.allclose(out_ref[0], out_test[0], atol=1e-5).item())

            for r, t in zip(dout_ref, dout_test):
                self.assertEqual(r.shape, t.shape)
                self.assertTrue(mx.allclose(r, t, atol=1e-4).item())

        def make_mask(tm_, tn_, batch, np_dtype):
            arr_np_mask = np.random.normal(size=batch + (tm_, tn_)).astype(np_dtype)
            arr_np_bool_mask = arr_np_mask < 0.0
            arr_np_mask[arr_np_bool_mask] = 0.0

            return mx.array(arr_np_bool_mask), mx.array(arr_np_mask)

        def test_shape(
            M,
            N,
            K,
            block_size,
            transpose=False,
            np_dtype=np.float32,
            batch_A=(),
            batch_B=(),
        ):
            with self.subTest(
                M=M,
                N=N,
                K=K,
                block_size=block_size,
                np_dtype=np_dtype,
                transpose=transpose,
                batch_A=batch_A,
                batch_B=batch_B,
            ):
                batch_out = np.broadcast_shapes(batch_A, batch_B)
                cotan = mx.ones(batch_out + (M, N))

                a_np = np.random.normal(size=batch_A + (M, K)).astype(np_dtype)
                b_np = np.random.normal(size=batch_B + (K, N)).astype(np_dtype)

                a_mx = mx.array(a_np)
                b_mx = mx.array(b_np)

                tm = (M + block_size - 1) // block_size
                tn = (N + block_size - 1) // block_size
                tk = (K + block_size - 1) // block_size

                a_mx_bool_mask, a_mx_mask = make_mask(tm, tk, batch_A, np_dtype)
                b_mx_bool_mask, b_mx_mask = make_mask(tk, tn, batch_B, np_dtype)
                out_mx_bool_mask, out_mx_mask = make_mask(tm, tn, batch_out, np_dtype)

                # Boolean block masks
                run_test(
                    a_mx,
                    b_mx,
                    block_size,
                    out_mx_bool_mask,
                    a_mx_bool_mask,
                    b_mx_bool_mask,
                    cotan,
                )
                run_test(a_mx, b_mx, block_size, out_mx_bool_mask, None, None, cotan)
                run_test(
                    a_mx, b_mx, block_size, None, a_mx_bool_mask, b_mx_bool_mask, cotan
                )

                # Float block masks
                run_test(
                    a_mx, b_mx, block_size, out_mx_mask, a_mx_mask, b_mx_mask, cotan
                )
                run_test(a_mx, b_mx, block_size, None, a_mx_mask, b_mx_mask, cotan)
                run_test_mask_vjp(
                    a_mx, b_mx, block_size, out_mx_mask, a_mx_mask, b_mx_mask, cotan
                )
                run_test_mask_vjp(
                    a_mx, b_mx, block_size, None, a_mx_mask, b_mx_mask, cotan
                )

        shapes = (
            (16, 16, 16, 32),
            (64, 64, 16, 32),
            (128, 128, 128, 32),
            (256, 256, 128, 64),
            (1, 128, 128, 32),
            (256, 1, 128, 64),
        )

        for M, N, K, block_size in shapes:
            test_shape(M, N, K, block_size)

        # Test broadcasting
        test_shape(64, 64, 64, 32, batch_A=(1, 2), batch_B=(2, 2))
        test_shape(1, 128, 128, 32, batch_A=(1, 2), batch_B=(2, 2))
        test_shape(128, 1, 128, 32, batch_A=(1, 2), batch_B=(2, 2))

        a_np = np.ones((128, 256)).astype(np.float32)
        b_np = np.ones((128, 1)).astype(np.float32)
        d_np = np.ones((1, 256)).astype(np.float32)
        a_mask_np = np.random.normal(size=(4, 8)).astype(np.float32)
        b_mask_np = np.ones((4, 1)).astype(np.bool_)
        d_mask_np = np.ones((1, 8)).astype(np.bool_)
        c_mask_np = np.random.normal(size=(8, 1)).astype(np.float32)
        e_mask_np = np.random.normal(size=(1, 4)).astype(np.float32)

        a_mask_np[a_mask_np < 0.0] = 0.0
        e_mask_np[e_mask_np < 0.0] = 0.0
        c_mask_np[c_mask_np < 0.0] = 0.0

        a_mx = mx.array(a_np)
        b_mx = mx.array(b_np)
        d_mx = mx.array(d_np)
        a_mask_mx = mx.array(a_mask_np)
        b_mask_mx = mx.array(b_mask_np)
        d_mask_mx = mx.array(d_mask_np)
        e_mask_mx = mx.array(e_mask_np)
        c_mask_mx = mx.array(c_mask_np)

        c_mx = mx.block_masked_mm(a_mx.T, b_mx, 32, c_mask_mx, a_mask_mx.T, b_mask_mx)
        e_mx = mx.block_masked_mm(d_mx, a_mx.T, 32, e_mask_mx, d_mask_mx, a_mask_mx.T)

        a_mask_np = np.broadcast_to(np.expand_dims(a_mask_np, (-3, -1)), (4, 32, 8, 32))
        a_mask_np = a_mask_np.reshape((128, 256))
        a_np *= a_mask_np

        c_np = a_np.T @ b_np
        e_np = d_np @ a_np.T

        c_mask_np = np.broadcast_to(np.expand_dims(c_mask_np, (-2)), (8, 32, 1))
        c_mask_np = c_mask_np.reshape((256, 1))
        c_np *= c_mask_np

        e_mask_np = np.broadcast_to(np.expand_dims(e_mask_np, (-1)), (1, 4, 32))
        e_mask_np = e_mask_np.reshape((1, 128))
        e_np *= e_mask_np

        self.assertTrue(np.allclose(c_mx, c_np, atol=1e-5))
        self.assertTrue(np.allclose(e_mx, e_np, atol=1e-5))

        # Strided output mask with a vector lhs
        a = mx.random.normal((1, 64))
        b = mx.random.normal((64, 128))
        mask = mx.array([[True, False, False, True, True, False, False, True]])
        out_mask = mask[:, ::2]
        out = mx.block_masked_mm(a, b, 32, out_mask)
        expected = ref_block_masked_mm(a, b, 32, out_mask)
        self.assertTrue(mx.allclose(out, expected, atol=1e-5))

    def test_gather_matmul(self):
        def np_gather_mm(a, b, lhs_indices=None, rhs_indices=None):
            a = a.reshape((-1, a.shape[-2], a.shape[-1]))
            b = b.reshape((-1, b.shape[-2], b.shape[-1]))
            lhs_indices = lhs_indices or np.arange(a.shape[0])
            rhs_indices = rhs_indices or np.arange(b.shape[0])
            a = a[lhs_indices, :, :]
            b = b[rhs_indices, :, :]
            out = a @ b
            return out

        def test_shape(
            M,
            N,
            K,
            np_dtype=np.float32,
            batch_A=(),
            batch_B=(),
            lhs_indices=None,
            rhs_indices=None,
        ):
            with self.subTest(
                M=M,
                N=N,
                K=K,
                np_dtype=np_dtype,
                batch_A=batch_A,
                batch_B=batch_B,
                lhs_indices=lhs_indices,
                rhs_indices=rhs_indices,
            ):
                a_np = np.random.normal(size=batch_A + (M, K)).astype(np_dtype)
                b_np = np.random.normal(size=batch_B + (K, N)).astype(np_dtype)

                a_mx = mx.array(a_np)
                b_mx = mx.array(b_np)

                out_np = np_gather_mm(a_np, b_np, lhs_indices, rhs_indices)

                lhs_indices_mx = None if lhs_indices is None else mx.array(lhs_indices)
                rhs_indices_mx = None if rhs_indices is None else mx.array(rhs_indices)

                out_mx = mx.gather_mm(a_mx, b_mx, lhs_indices_mx, rhs_indices_mx)

                self.assertTrue(np.allclose(out_np, out_mx, atol=1e-5))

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
        )

        for kwargs in inputs:
            test_shape(32, 32, 32, **kwargs)
            test_shape(16, 1, 16, **kwargs)

        # Add tests for broadcasting
        a_np = np.random.normal(size=(5, 32, 32)).astype(np.float32)
        b_np = np.random.normal(size=(3, 32, 32)).astype(np.float32)
        a_mx = mx.array(a_np)
        b_mx = mx.array(b_np)

        # Numpy
        a_np = a_np.reshape((5, 1, 32, 32))
        b_np = b_np.reshape((1, 3, 32, 32))

        a_np = np.broadcast_to(a_np, (5, 4, 32, 32))
        b_np = np.broadcast_to(b_np, (2, 3, 32, 32)).swapaxes(1, 0)

        lhs_indices = [0, 13, 12]
        rhs_indices = [0, 3, 5]

        out_np = np_gather_mm(a_np, b_np, lhs_indices, rhs_indices)

        # MLX
        a_mx = a_mx.reshape((5, 1, 32, 32))
        b_mx = b_mx.reshape((1, 3, 32, 32))

        a_mx = mx.broadcast_to(a_mx, (5, 4, 32, 32))
        b_mx = mx.broadcast_to(b_mx, (2, 3, 32, 32)).swapaxes(1, 0)

        lhs_indices_mx = mx.array(lhs_indices)
        rhs_indices_mx = mx.array(rhs_indices)

        out_mx = mx.gather_mm(a_mx, b_mx, lhs_indices_mx, rhs_indices_mx)

        self.assertTrue(np.allclose(out_np, out_mx, atol=1e-5))

        # Gemv test
        a_np = np.random.normal(size=(5, 1, 32)).astype(np.float32)
        b_np = np.random.normal(size=(3, 16, 32)).astype(np.float32)
        a_mx = mx.array(a_np)
        b_mx = mx.array(b_np)

        lhs_indices = [3, 1]
        rhs_indices = [0, 2]

        b_np_t = np.swapaxes(b_np, -1, -2)
        out_np = np_gather_mm(a_np, b_np_t, lhs_indices, rhs_indices)

        lhs_indices_mx = mx.array(lhs_indices)
        rhs_indices_mx = mx.array(rhs_indices)

        b_mx_t = mx.swapaxes(b_mx, -1, -2)
        out_mx = mx.gather_mm(a_mx, b_mx_t, lhs_indices_mx, rhs_indices_mx)

        self.assertTrue(np.allclose(out_np, out_mx, atol=1e-5))

    def test_gather_mm_blocks(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("requires GPU")

        # Eligible gathered products with few-row blocks route to the wide
        # gather on metal; check block indexing against a per-entry reference.
        def run_test(dtype, G, M, K, N, E, idx_shape):
            with self.subTest(dtype=str(dtype), G=G, M=M, idx=idx_shape):
                np.random.seed(11)
                scale = K**-0.5
                a_mx = mx.array(
                    np.random.normal(0.0, scale, (G, M, K)).astype(np.float32)
                ).astype(dtype)
                w_mx = mx.array(
                    np.random.normal(0.0, scale, (E, N, K)).astype(np.float32)
                ).astype(dtype)
                a_np = np.array(a_mx.astype(mx.float32))
                w_np = np.array(w_mx.astype(mx.float32))
                rhs = np.random.randint(0, E, size=idx_shape).astype(np.uint32)

                out_np = np.stack(
                    [a_np[i % G] @ w_np[r].T for i, r in enumerate(rhs.reshape(-1))]
                ).reshape(*idx_shape, M, N)
                out_mx = mx.gather_mm(
                    a_mx.reshape(*idx_shape, M, K),
                    mx.swapaxes(w_mx, -1, -2),
                    None,
                    mx.array(rhs),
                ).astype(mx.float32)

                self.assertListEqual(list(out_np.shape), list(out_mx.shape))
                self.assertTrue(np.allclose(out_mx, out_np, atol=0.05 * scale))

        for dtype in (mx.float32, mx.float16, mx.bfloat16):
            for M in (2, 4, 5, 11):
                run_test(dtype, 6, M, 2048, 1024, 8, (6,))
            run_test(dtype, 6, 3, 2048, 1024, 8, (2, 3))

            # scalar indices: batch_ndim == 0 must still bind index strides
            with self.subTest(dtype=str(dtype), idx="scalar"):
                np.random.seed(11)
                scale = 512**-0.5
                a_mx = mx.array(
                    np.random.normal(0.0, scale, (4, 512)).astype(np.float32)
                ).astype(dtype)
                w_mx = mx.array(
                    np.random.normal(0.0, scale, (8, 129, 512)).astype(np.float32)
                ).astype(dtype)
                out_np = (
                    np.array(a_mx.astype(mx.float32))
                    @ np.array(w_mx[3].astype(mx.float32)).T
                )
                out_mx = mx.gather_mm(
                    a_mx,
                    mx.swapaxes(w_mx, -1, -2),
                    None,
                    mx.array(3, dtype=mx.uint32),
                ).astype(mx.float32)
                self.assertListEqual(list(out_np.shape), list(out_mx.shape))
                self.assertTrue(np.allclose(out_mx, out_np, atol=0.05 * scale))

    def test_gather_matmul_grad(self):
        lhs_indices = mx.array([[7, 6], [4, 1], [0, 2]], dtype=mx.uint32)
        rhs_indices = mx.array([[2], [0], [1]], dtype=mx.uint32)

        def f_ref(a, b):
            lhs_indices_ = mx.broadcast_to(lhs_indices, (3, 2))
            rhs_indices_ = mx.broadcast_to(rhs_indices, (3, 2))
            M = a.shape[-2]
            N = b.shape[-1]
            K = a.shape[-1]

            a = a.reshape((-1, M, K))
            b = b.reshape((-1, K, N))

            a = mx.take(a, lhs_indices_, 0)
            b = mx.take(b, rhs_indices_, 0)

            return a @ b

        def f_test(a, b):
            return mx.gather_mm(a, b, lhs_indices, rhs_indices)

        a_mx = mx.random.normal((4, 2, 32, 32))
        b_mx = mx.random.normal((4, 1, 32, 32))

        out_test = f_test(a_mx, b_mx)
        out_ref = f_ref(a_mx, b_mx)

        self.assertTrue(mx.allclose(out_test, out_ref, atol=1e-5))

        cotan = mx.ones_like(out_test)
        out_ref, dout_ref = mx.vjp(
            f_ref,
            [a_mx, b_mx],
            [cotan],
        )
        out_test, dout_test = mx.vjp(
            f_test,
            [a_mx, b_mx],
            [cotan],
        )

        for r, t in zip(dout_ref, dout_test):
            self.assertEqual(r.shape, t.shape)
            self.assertTrue(mx.allclose(r, t, atol=1e-4).item())

    def test_gather_matmul_index_vjp_requires_stop_gradient(self):
        a = mx.ones((4, 1, 2, 2))
        b = mx.ones((4, 1, 2, 2))

        def fun(w):
            indices = mx.reshape(mx.argsort(w)[:2], (1, 2))
            return mx.gather_mm(a, b, indices, indices).sum()

        with self.assertRaisesRegex(ValueError, "stop_gradient"):
            mx.grad(fun)(mx.array([3.0, 1.0, 2.0, 0.0]))

        def fun_stopped(w):
            indices = mx.stop_gradient(mx.reshape(mx.argsort(w)[:2], (1, 2)))
            return mx.gather_mm(a, b, indices, indices).sum()

        grad = mx.grad(fun_stopped)(mx.array([3.0, 1.0, 2.0, 0.0]))
        self.assertTrue(mx.array_equal(grad, mx.zeros((4,))))

    def test_gather_mm_sorted(self):
        def gather_mm_ref(a, b, rhs):
            b = b[rhs]
            return a @ b

        def gather_mm_test(a, b, rhs):
            return mx.gather_mm(a, b, rhs_indices=rhs, sorted_indices=True)

        dtypes = [(mx.float32, 1e-4)]
        if mx.cuda.is_available():
            dtypes += [
                (mx.float16, 1e-3),
                (mx.bfloat16, 1e-2),
            ]

        for b_transposed in (True, False):
            for dtype, tol in dtypes:
                with self.subTest(b_transposed=b_transposed, dtype=dtype):
                    a = mx.random.normal((100, 1, 100), dtype=dtype)
                    b = mx.random.normal((8, 100, 100), dtype=dtype)
                    if b_transposed:
                        b = b.swapaxes(-1, -2)
                    rhs = mx.sort(mx.random.randint(0, 8, shape=(100,)))

                    c1 = gather_mm_ref(a, b, rhs)
                    c2 = gather_mm_test(a, b, rhs)
                    self.assertTrue(mx.allclose(c1, c2, rtol=tol, atol=tol))

                    # Size-1 axis from expand_dims
                    a = a.squeeze(1)[:, None, :]
                    c2 = gather_mm_test(a, b, rhs)
                    self.assertTrue(mx.allclose(c1, c2, rtol=tol, atol=tol))

    def test_gather_mm_sorted_tf32(self):
        # conftest.py turns TF32 off, so this is the only test of the TF32
        # grouped GEMM that sorted M == 1 gather_mm and segmented_mm use on
        # CUDA. TF32 keeps 10 mantissa bits: each input is off by at most
        # 2^-10 relative, so each product by 2^-9, and the output by
        # 2^-9 * sum(|a| * |b|), plus the float32 accumulation error.
        def tf32_bound(a_abs, b_abs, K):
            return (2**-9 + K * 2**-24) * (a_abs @ b_abs)

        def check(out, ref, bound):
            self.assertEqual(out.shape, ref.shape)
            self.assertTrue(mx.all(mx.abs(out - ref) <= bound).item())

        E, R = 8, 100
        for K, N, b_transposed in product((100, 1000), (64, 100), (False, True)):
            with self.subTest(K=K, N=N, b_transposed=b_transposed):
                a = mx.random.normal((R, 1, K))
                b = mx.random.normal((E, N, K) if b_transposed else (E, K, N))
                if b_transposed:
                    b = b.swapaxes(-1, -2)
                # Expert 0 gets no rows.
                rhs = mx.sort(mx.random.randint(1, E, shape=(R,)))
                with mx.config.scoped_update(MLX_ENABLE_TF32=1):
                    out = mx.gather_mm(a, b, rhs_indices=rhs, sorted_indices=True)
                    mx.eval(out)
                with mx.stream(mx.cpu):
                    ref = a @ b[rhs]
                    bound = tf32_bound(mx.abs(a), mx.abs(b[rhs]), K)
                check(out, ref, bound)

        M, N, K = 64, 100, 1000
        a = mx.random.normal((M, K))
        b = mx.random.normal((K, N))
        segments = mx.array([[0, 300], [300, 300], [300, K]], dtype=mx.uint32)
        with mx.config.scoped_update(MLX_ENABLE_TF32=1):
            out = mx.segmented_mm(a, b, segments)
            mx.eval(out)
        with mx.stream(mx.cpu):
            ref = mx.stack([a[:, s:e] @ b[s:e] for s, e in segments.tolist()])
            bound = mx.stack(
                [
                    tf32_bound(mx.abs(a[:, s:e]), mx.abs(b[s:e]), K)
                    for s, e in segments.tolist()
                ]
            )
        check(out, ref, bound)

    def test_gather_mm_sorted_vjp(self):
        def gather_mm_ref(a, b, rhs):
            b = b[rhs]
            return a @ b

        def gather_mm_test(a, b, rhs):
            return mx.gather_mm(a, b, rhs_indices=rhs, sorted_indices=True)

        a = mx.random.normal((100, 1, 100))
        b = mx.random.normal((8, 100, 100))
        rhs = mx.sort(mx.random.randint(0, 8, shape=(100,)))

        cotan = mx.random.normal((100, 1, 100))
        c1, dc1 = mx.vjp(
            lambda a, b: gather_mm_ref(a, b, rhs),
            [a, b],
            [cotan],
        )
        c2, dc2 = mx.vjp(
            lambda a, b: gather_mm_test(a, b, rhs),
            [a, b],
            [cotan],
        )
        self.assertTrue(mx.allclose(c1[0], c2[0], atol=1e-4))
        self.assertTrue(mx.allclose(dc1[0], dc2[0], atol=1e-4))
        self.assertTrue(mx.allclose(dc1[1], dc2[1], atol=1e-4))

    def test_gather_mm_strided_batch(self):
        # Operands whose matrices are packed but whose batch is not, e.g. one
        # half of a fused [E, 2N, K] expert stack.
        def check(a, b, rhs, sorted_indices, tol):
            c1 = a @ b.reshape(-1, *b.shape[-2:])[rhs]
            c2 = mx.gather_mm(a, b, rhs_indices=rhs, sorted_indices=sorted_indices)
            self.assertEqual(c1.shape, c2.shape)
            self.assertTrue(mx.allclose(c1, c2, rtol=tol, atol=tol))

        # 16-bit CUDA cases are in test_gather_mm_unaligned_operands: before
        # sm80 the CUDA gather kernel rounds each 16-bit product, so it does not
        # match a 16-bit matmul to 1e-3.
        dtypes = [(mx.float32, 1e-4)]
        if mx.metal.is_available() and mx.default_device() == mx.gpu:
            dtypes += [
                (mx.float16, 1e-3),
                (mx.bfloat16, 1e-2),
            ]

        E = 4
        rhs_sorted = mx.array([0, 0, 1, 1, 1, 2, 3, 3], mx.uint32)
        rhs_unsorted = mx.array([3, 1, 0, 2, 2, 0, 1, 3], mx.uint32)
        # M = 16 reaches the tiled gather kernels on backends that use a
        # matrix-vector kernel for small M.
        for (N, K), M, sorted_indices, (dtype, tol) in product(
            ((32, 64), (12, 64), (12, 36)), (1, 4, 16), (True, False), dtypes
        ):
            rhs = rhs_sorted if sorted_indices else rhs_unsorted
            a = mx.random.normal((8, M, K), dtype=dtype)

            def sub_test(name, a, b, idx=rhs):
                with self.subTest(
                    b=name, N=N, K=K, M=M, sorted_indices=sorted_indices, dtype=dtype
                ):
                    check(a, b, idx, sorted_indices, tol)

            # [E, N, K] halves transposed to [E, K, N] as nn.SwitchLinear does
            fused = mx.random.normal((E, 2 * N, K), dtype=dtype)
            for i, w in enumerate(mx.split(fused, 2, axis=1)):
                sub_test(f"transposed half {i}", a, w.swapaxes(-1, -2))
            sub_test("transposed reversed", a, fused[::-1, :N].swapaxes(-1, -2))

            # Row major [E, K, N] halves of a fused [E, 2K, N] stack
            fused = mx.random.normal((E, 2 * K, N), dtype=dtype)
            for i, b in enumerate(mx.split(fused, 2, axis=1)):
                sub_test(f"row major half {i}", a, b)

            # 4-D expert stacks, with and without a single batch stride
            fused = mx.random.normal((2, 4, K, N), dtype=dtype)
            sub_test("4d strided", a, fused[:, ::2])
            sub_test("4d reversed", a, fused[::-1, ::2])
            fused = mx.random.normal((4, 4, K, N), dtype=dtype)
            idx = mx.array([0, 1, 3, 3, 4, 5, 6, 7], mx.uint32)
            if not sorted_indices:
                idx = idx[::-1]
            sub_test("4d not strided", a, fused[:, :2], idx)

            # 4-D batches that collapse to one negative stride
            fused = mx.random.normal((2, 2, K, N), dtype=dtype)
            sub_test("4d fully reversed", a, fused[::-1, ::-1])
            fused = mx.random.normal((2, 2, N, K), dtype=dtype)
            bt = fused[::-1, ::-1].swapaxes(-1, -2)
            sub_test("4d fully reversed transposed", a, bt)
            x = mx.random.normal((2, 4, M, K), dtype=dtype)
            bt = mx.random.normal((E, N, K), dtype=dtype).swapaxes(-1, -2)
            sub_test("a 4d fully reversed", x[::-1, ::-1], bt, rhs.reshape(2, 4))

            # One matrix broadcast over the experts (batch stride 0)
            w = mx.random.normal((1, K, N), dtype=dtype)
            sub_test("broadcast", a, mx.broadcast_to(w, (E, K, N)))
            wt = mx.broadcast_to(w.swapaxes(-1, -2), (E, N, K))
            sub_test("broadcast transposed", a, wt.swapaxes(-1, -2))

            # A strided batch of a
            b = mx.random.normal((E, K, N), dtype=dtype)
            x = mx.random.normal((8, 2 * M, K), dtype=dtype)
            sub_test("a strided", x[:, M:], b)

            # Column major a
            x = mx.random.normal((8, K, M), dtype=dtype)
            sub_test("a transposed", x.swapaxes(-1, -2), b)

            # A batch of a that broadcasts with the indices
            sub_test("a broadcast", a[:1], b)

    @unittest.skipIf(mx.default_device() != mx.gpu, "16-bit gather_mm needs a GPU")
    def test_gather_mm_unaligned_operands(self):
        # 16-bit operands whose contiguous axis, base pointer or batch stride
        # does not allow 16-byte loads, and an aligned strided control.
        E, K = 4, 64
        dtype = mx.float16
        rhs_sorted = mx.array([0, 0, 1, 1, 1, 2, 3, 3], mx.uint32)
        rhs_unsorted = mx.array([3, 1, 0, 2, 2, 0, 1, 3], mx.uint32)
        for M, sorted_indices in product((1, 4, 12), (True, False)):
            rhs = rhs_sorted if sorted_indices else rhs_unsorted
            a = mx.random.normal((8, M, K), dtype=dtype)

            def sub_test(name, a, b):
                with self.subTest(b=name, M=M, sorted_indices=sorted_indices):
                    c1 = mx.gather_mm(
                        a, b, rhs_indices=rhs, sorted_indices=sorted_indices
                    )
                    b32 = b.astype(mx.float32).reshape(-1, *b.shape[-2:])
                    c2 = (a.astype(mx.float32) @ b32[rhs]).astype(dtype)
                    self.assertTrue(mx.allclose(c1, c2, rtol=1e-2, atol=2e-2))

            sub_test("row major N=12", a, mx.random.normal((E, K, 12), dtype=dtype))
            x = mx.random.normal((8, K, M), dtype=dtype)
            sub_test(
                "a transposed",
                x.swapaxes(-1, -2),
                mx.random.normal((E, K, 32), dtype=dtype),
            )
            flat = mx.random.normal((E * K * 32 + 4,), dtype=dtype)
            sub_test("offset 4", a, flat[4:].reshape(E, K, 32))
            flat = mx.random.normal((E * (K * 32 + 4),), dtype=dtype)
            sub_test(
                "batch stride K*N+4",
                a,
                mx.as_strided(flat, (E, K, 32), (K * 32 + 4, 32, 1)),
            )
            fused = mx.random.normal((E, 64, K), dtype=dtype)
            sub_test(
                "transposed half 1", a, mx.split(fused, 2, axis=1)[1].swapaxes(-1, -2)
            )

    def test_matmul_negative_batch_strides(self):
        # Batches with a negative stride on the outer axis, on the innermost
        # axis or on the only axis, against numpy.
        np.random.seed(0)
        views = {
            "outer": lambda x: x[::-1, ::2],
            "inner": lambda x: x[::2, ::-1],
            "3d": lambda x: x[0, ::-1],
        }

        shapes = ((1, 64, 32), (4, 64, 32), (16, 64, 32), (16, 64, 1))
        for view, (M, K, N), b_transposed in product(views, shapes, (False, True)):
            with self.subTest(view=view, M=M, K=K, N=N, b_transposed=b_transposed):

                def arr(*shape):
                    x = np.random.normal(size=(4, 4) + shape).astype(np.float32)
                    return views[view](mx.array(x))

                a, c = arr(M, K), arr(M, N)
                b = arr(N, K).swapaxes(-1, -2) if b_transposed else arr(K, N)
                a_np, b_np, c_np = (np.array(x) for x in (a, b, c))
                self.assertTrue(
                    np.allclose(np.array(a @ b), a_np @ b_np, rtol=1e-4, atol=1e-4)
                )
                self.assertTrue(
                    np.allclose(
                        np.array(mx.addmm(c, a, b)),
                        c_np + a_np @ b_np,
                        rtol=1e-4,
                        atol=1e-4,
                    )
                )

    def test_block_masked_mm_negative_batch_strides(self):
        # Operands with negative or broadcast (zero) batch strides and a
        # reversed batch of masks, against numpy. Each matrix of the batch has
        # its own operand masks.
        np.random.seed(0)
        bs, K, N = 32, 64, 64

        def dense(*shape):
            return mx.array(np.random.normal(size=shape).astype(np.float32))

        def arr(*shape):
            return dense(*shape)[::-1, ::2]

        def mask(dtype, *shape):
            u = np.random.uniform(size=shape)
            m = u < 0.6 if dtype == mx.bool_ else np.where(u < 0.6, u, 0)
            return mx.array(m).astype(dtype)[::-1, ::2]

        def expand(m, rows, cols):
            m = np.repeat(np.repeat(np.array(m), bs, axis=-2), bs, axis=-1)
            return m[..., :rows, :cols]

        layouts = {
            "reversed": lambda M: (arr(4, 4, M, K), arr(4, 4, K, N)),
            "a transposed reversed": lambda M: (
                arr(4, 4, K, M).swapaxes(-1, -2),
                dense(4, 2, K, N),
            ),
            "a broadcast": lambda M: (dense(M, K), dense(4, 2, K, N)),
            "b broadcast": lambda M: (dense(4, 2, M, K), dense(K, N)),
            "b fully reversed": lambda M: (dense(4, 2, M, K), dense(4, 2, K, N)[::-1]),
        }
        for M, layout, mask_dtype in product((1, 64), layouts, (mx.bool_, mx.float32)):
            with self.subTest(M=M, layout=layout, mask_dtype=mask_dtype):
                tm = (M + bs - 1) // bs
                a, b = layouts[layout](M)
                out_mask = mask(mask_dtype, 4, 4, tm, N // bs)
                lhs_mask = mask(mask_dtype, 4, 4, tm, K // bs)
                rhs_mask = mask(mask_dtype, 4, 4, K // bs, N // bs)
                out = mx.block_masked_mm(a, b, bs, out_mask, lhs_mask, rhs_mask)
                a_np = np.array(a) * expand(lhs_mask, M, K)
                b_np = np.array(b) * expand(rhs_mask, K, N)
                ref = (a_np @ b_np) * expand(out_mask, M, N)
                self.assertTrue(np.allclose(np.array(out), ref, rtol=1e-4, atol=1e-4))

    def test_segmented_mm(self):
        def segmented_mm_ref(a, b, s):
            s = s.tolist()
            c = []
            for s1, s2 in s:
                c.append(a[:, s1:s2] @ b[s1:s2, :])
            return mx.stack(c, axis=0)

        shapes = [
            (10, 10, 10),
            (10, 10, 1000),
            (1000, 1000, 1000),
        ]
        all_segments = [[0, 0, 1.0], [0, 0.5, 1.0], [r / 9 for r in range(10)]]

        for M, N, K in shapes:
            for s in all_segments:
                segments = []
                for i in range(len(s) - 1):
                    segments.append([s[i], s[i + 1]])
                segments = mx.array(segments)
                segments = mx.minimum(K - 1, (K * segments).astype(mx.uint32))
                a = mx.random.normal((M, K))
                b = mx.random.normal((K, N))
                c1 = segmented_mm_ref(a, b, segments)
                c2 = mx.segmented_mm(a, b, segments)
                self.assertTrue(mx.allclose(c1, c2, atol=1e-4))

                a = mx.random.normal((K, M))
                b = mx.random.normal((K, N))
                c1 = segmented_mm_ref(a.T, b, segments)
                c2 = mx.segmented_mm(a.T, b, segments)
                self.assertTrue(mx.allclose(c1, c2, atol=1e-4))

                a = mx.random.normal((M, K))
                b = mx.random.normal((N, K))
                c1 = segmented_mm_ref(a, b.T, segments)
                c2 = mx.segmented_mm(a, b.T, segments)
                self.assertTrue(mx.allclose(c1, c2, atol=1e-4))

                a = mx.random.normal((K, M))
                b = mx.random.normal((N, K))
                c1 = segmented_mm_ref(a.T, b.T, segments)
                c2 = mx.segmented_mm(a.T, b.T, segments)
                self.assertTrue(mx.allclose(c1, c2, atol=1e-4))

        # Negative leading dimension
        a = mx.random.normal((8, 64))
        b = mx.random.normal((64, 16))[::-1]
        segments = mx.array([[0, 20], [20, 64]], dtype=mx.uint32)
        c1 = segmented_mm_ref(a, b, segments)
        c2 = mx.segmented_mm(a, b, segments)
        self.assertTrue(mx.allclose(c1, c2, atol=1e-4))

        with self.assertRaises(ValueError):
            a = mx.ones((2, 10, 10))
            s = mx.array([[0, 5], [5, 10]]).astype(mx.uint32)
            mx.segmented_mm(a, a, s)

        a = mx.ones((10, 1000))
        s = mx.random.randint(0, 16, shape=(1000,))
        s = mx.zeros(16, dtype=s.dtype).at[s].add(1)
        s = mx.sort(s)
        s = mx.cumsum(s)
        s = mx.concatenate([mx.array([0]), s])
        s = mx.as_strided(s, (16, 2), (1, 1))
        s = mx.reshape(s, (2, 2, 4, 2))
        c = mx.segmented_mm(a, a.T, s)
        self.assertEqual(c.shape, (2, 2, 4, 10, 10))

        # Empty dimensions (M=0, N=0, K=0, num_segments=0) across dtypes
        segs = mx.array([[0, 2], [2, 4]], dtype=mx.uint32)
        zero_segs = mx.array([[0, 0]], dtype=mx.uint32)
        empty_segs = mx.zeros((0, 2), dtype=mx.uint32)
        for dtype in (mx.float32, mx.float16, mx.bfloat16):
            for a_arr, b_arr, s_arr, expected_shape in (
                (mx.zeros((0, 4), dtype), mx.zeros((4, 3), dtype), segs, (2, 0, 3)),
                (mx.zeros((4, 0), dtype).T, mx.zeros((4, 3), dtype), segs, (2, 0, 3)),
                (mx.zeros((3, 4), dtype), mx.zeros((4, 0), dtype), segs, (2, 3, 0)),
                (mx.zeros((3, 4), dtype), mx.zeros((0, 4), dtype).T, segs, (2, 3, 0)),
                (
                    mx.zeros((3, 4), dtype),
                    mx.zeros((4, 5), dtype),
                    empty_segs,
                    (0, 3, 5),
                ),
                (
                    mx.zeros((3, 4), dtype),
                    mx.zeros((4, 5), dtype),
                    mx.zeros((2, 0, 2), dtype=mx.uint32),
                    (2, 0, 3, 5),
                ),
            ):
                out = mx.segmented_mm(a_arr, b_arr, s_arr)
                mx.eval(out)
                self.assertEqual(out.shape, expected_shape)
                self.assertEqual(out.dtype, dtype)

            for a_arr, b_arr, s_arr in (
                (mx.zeros((3, 0), dtype), mx.zeros((0, 4), dtype), zero_segs),
                (mx.zeros((3, 0), dtype), mx.zeros((0, 4), dtype), segs),
                (mx.zeros((3, 0), dtype), mx.zeros((4, 5), dtype), segs),
                (mx.ones((3, 4), dtype), mx.zeros((0, 5), dtype), segs),
                (mx.ones((3, 4), dtype), mx.zeros((5, 0), dtype).T, segs),
            ):
                out = mx.segmented_mm(a_arr, b_arr, s_arr)
                mx.eval(out)
                self.assertEqual(
                    out.shape, (s_arr.shape[0], a_arr.shape[0], b_arr.shape[1])
                )
                self.assertTrue(mx.array_equal(out, mx.zeros(out.shape, dtype)))

    @unittest.skipIf(
        not mx.cuda.is_available() or "CI" in os.environ,
        "only implemented in CUDA backend",
    )
    def test_grouped_mm(self):
        def token_offsets(sizes):
            offsets = [sum(sizes[:g]) for g in range(len(sizes))]
            return mx.array(offsets, mx.int32).reshape(len(sizes), 1, 1)

        def grouped_mm_ref(a, b, sizes):
            c = []
            lo = 0
            for g, size in enumerate(sizes):
                if size > 0:
                    c.append(a[lo : lo + size] @ b[g])
                lo += size
            return mx.concatenate(c, axis=0)

        K, N = 64, 32
        allocations = [
            [16, 16, 16, 16],
            [5, 11, 1, 47],
            [5, 11, 1, 47, 15],
            [0, 7, 9, 0],
            [0, 0, 0, 24],
            [64],
        ]
        # in cudnn's grouped matmul tf32 can't be disabled.
        # So we only test float16 and bfloat16 for now.
        dtypes = [(mx.float16, 1e-3), (mx.bfloat16, 1e-2)]

        for allocation, b_transposed, a_transposed, (dtype, tol) in product(
            allocations, (True, False), (True, False), dtypes
        ):
            with self.subTest(
                sizes=allocation,
                b_transposed=b_transposed,
                a_transposed=a_transposed,
                dtype=dtype,
            ):
                E = len(allocation)
                T = sum(allocation)
                a_shape = (K, T) if a_transposed else (T, K)
                b_shape = (E, N, K) if b_transposed else (E, K, N)
                a = mx.random.normal(a_shape, dtype=dtype)
                b = mx.random.normal(b_shape, dtype=dtype)
                if a_transposed:
                    a = a.swapaxes(-1, -2)
                if b_transposed:
                    b = b.swapaxes(-1, -2)
                offsets = token_offsets(allocation)

                c1 = grouped_mm_ref(a, b, allocation)
                c2 = mx.grouped_mm(a, b, token_offsets=offsets)
                self.assertEqual(c2.shape, (T, N))
                self.assertEqual(c2.dtype, dtype)
                self.assertTrue(mx.allclose(c1, c2, rtol=tol, atol=tol))

    def test_gemv_gemm_same_precision(self):
        mx.random.seed(0)
        N = 256
        if mx.is_available(mx.gpu):
            t = mx.bfloat16
            a = mx.random.normal([1, N]).astype(t)
            b = mx.concatenate([a, a], axis=0).astype(t)
            c = mx.random.normal([N, 64]).astype(t)
            out_gemv = a @ c
            out_gemm = (b @ c)[0]
            self.assertTrue(mx.allclose(out_gemv, out_gemm))

    def test_complex_gemv(self):
        M = 16
        N = 50

        def rand(shape):
            return mx.random.uniform(shape=shape) + 1j * mx.random.uniform(shape=shape)

        a = rand((M, N))
        b = rand((N, 1))
        c = mx.matmul(a, b)
        c_np = np.matmul(a, b)
        self.assertTrue(np.allclose(c, c_np))

        # Transposed
        a = rand((N, M))
        b = rand((N, 1))
        c = mx.matmul(a.T, b)
        c_np = np.matmul(np.array(a).T, b)
        self.assertTrue(np.allclose(c, c_np))

        # Check shapes
        a = mx.random.normal((2, 3)).astype(mx.complex64)
        b = mx.random.normal((3,))
        self.assertEqual((a @ b).shape, (2,))

        a = mx.random.normal((2, 3)).astype(mx.complex64)
        b = mx.random.normal((3,))
        c = mx.random.normal((2,))
        self.assertEqual(mx.addmm(c, a, b).shape, (2,))

    def test_complex_gemm(self):
        M = 16
        K = 50
        N = 32

        def rand(shape):
            return mx.random.uniform(shape=shape) + 1j * mx.random.uniform(shape=shape)

        a = rand((M, K))
        b = rand((K, N))
        c = mx.matmul(a, b)
        c_np = np.matmul(a, b)
        self.assertTrue(np.allclose(c, c_np))

        # Test addmm
        a = rand((M, K))
        b = rand((K, N))
        c = rand((M, N))
        out = mx.addmm(c, a, b, 2.0, 2.0)
        out_np = 2.0 * np.matmul(a, b) + 2.0 * c
        self.assertTrue(np.allclose(out, out_np))

        # complex with real
        a = rand((M, K)).real
        b = rand((K, N))
        c = mx.matmul(a, b)
        c_np = np.matmul(a, b)
        self.assertTrue(np.allclose(out, out_np))

    def test_addmm_alpha_beta(self):
        mx.random.seed(0)
        dtypes = [
            (mx.float32, 1e-3 if mx.cuda.is_available() else 1e-4),
            (mx.float16, 1e-2),
            (mx.bfloat16, 2e-2),
        ]
        # Cover regular, regular NAX, thin NAX, unaligned, and multi-dim batch
        # Steel GEMM routes without entering split-K or gemv_wide.
        cases = [
            ((32, 32), (32, 32), (32, 32)),
            ((128, 64), (64, 128), (128, 128)),
            ((35, 33), (33, 37), (1, 37)),
            ((2, 2, 32, 32), (2, 2, 32, 32), (2, 1, 1, 32)),
        ]
        for dtype, tol in dtypes:
            for shape_a, shape_b, shape_c in cases:
                scale = shape_a[-1] ** -0.5
                a = mx.random.normal(shape_a, scale=scale, dtype=dtype)
                b = mx.random.normal(shape_b, scale=scale, dtype=dtype)
                c = mx.random.normal(shape_c, dtype=dtype) + 2.0
                ab_ref = a.astype(mx.float32) @ b.astype(mx.float32)
                c_ref = c.astype(mx.float32)
                for alpha, beta in (
                    (0.0, 1.0),
                    (1.0, 0.0),
                    (2.0, 0.0),
                    (0.0, 0.0),
                    (1.0, 1.0),
                ):
                    with self.subTest(
                        dtype=dtype, shape_a=shape_a, alpha=alpha, beta=beta
                    ):
                        out = mx.addmm(c, a, b, alpha=alpha, beta=beta)
                        expected = (alpha * ab_ref + beta * c_ref).astype(dtype)
                        self.assertTrue(mx.allclose(out, expected, rtol=tol, atol=tol))

                # alpha=1.0, beta=0.0 must ignore NaNs in C.
                with self.subTest(dtype=dtype, shape_a=shape_a, case="nan_c_beta_zero"):
                    c_nan = mx.full(shape_c, float("nan"), dtype=dtype)
                    out = mx.addmm(c_nan, a, b, alpha=1.0, beta=0.0)
                    self.assertTrue(mx.allclose(out, a @ b, rtol=tol, atol=tol))


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
