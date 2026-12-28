# Copyright © 2023-2024 Apple Inc.

import ctypes
import gc
import io
import mmap
import operator
import pickle
import platform
import sys
import time
import unittest
import warnings
import weakref
import zlib
from copy import copy, deepcopy
from itertools import permutations

import mlx.core as mx
import mlx_tests
import numpy as np

try:
    import tensorflow as tf

    has_tf = True
except ImportError:
    has_tf = False


try:
    import torch

    torch_version = [int(v) for v in torch.__version__.split("+")[0].split(".")]
    is_torch_212 = torch_version[0] > 2 or (
        torch_version[0] == 2 and torch_version[1] >= 12
    )
    has_torch_mps = (
        is_torch_212
        and hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    )
    has_torch_cuda = mx.cuda.is_available() and torch.cuda.is_available()
except ImportError:
    torch = None
    has_torch_mps = False
    has_torch_cuda = False


def slow_torch_cuda_zero():
    # A zero that is ready only after a lot of GPU work.
    x = y = torch.randn(4096, 4096, device="cuda")
    for _ in range(20):
        x = torch.tanh(x @ y)
    return x[0, 0] * 0


class TestVersion(mlx_tests.MLXTestCase):
    def test_version(self):
        v = mx.__version__
        vnums = v.split(".")
        self.assertGreaterEqual(len(vnums), 3)
        v = ".".join(str(int(vn)) for vn in vnums[:3])
        self.assertEqual(v, mx.__version__[: len(v)])


class TestArrayNamespsceInfo(mlx_tests.MLXTestCase):
    def test(self):
        namespace = mx.__array_namespace_info__()

        self.assertEqual(namespace.default_device(), mx.default_device())
        self.assertEqual(
            namespace.default_dtypes(),
            {
                "real floating": mx.float32,
                "complex floating": mx.complex64,
                "integral": mx.int32,
                "indexing": mx.int32,
            },
        )
        self.assertEqual(
            namespace.dtypes(device=mx.Device(mx.cpu), kind="real floating"),
            {"float32": mx.float32, "float64": mx.float64},
        )
        if mx.is_available(mx.gpu):
            self.assertEqual(
                namespace.dtypes(device=mx.Device(mx.gpu), kind="real floating"),
                {"float32": mx.float32},
            )
        self.assertEqual(
            namespace.dtypes(kind=("bool", "complex floating")),
            {"bool": mx.bool_, "complex64": mx.complex64},
        )
        with self.assertRaises(ValueError):
            namespace.dtypes(kind="invalid")


class TestDtypes(mlx_tests.MLXTestCase):
    def test_dtypes(self):
        self.assertEqual(mx.bool_.size, 1)
        self.assertEqual(mx.uint8.size, 1)
        self.assertEqual(mx.uint16.size, 2)
        self.assertEqual(mx.uint32.size, 4)
        self.assertEqual(mx.uint64.size, 8)
        self.assertEqual(mx.int8.size, 1)
        self.assertEqual(mx.int16.size, 2)
        self.assertEqual(mx.int32.size, 4)
        self.assertEqual(mx.int64.size, 8)
        self.assertEqual(mx.float16.size, 2)
        self.assertEqual(mx.float32.size, 4)
        self.assertEqual(mx.bfloat16.size, 2)
        self.assertEqual(mx.complex64.size, 8)

        self.assertEqual(str(mx.bool_), "mlx.core.bool")
        self.assertEqual(str(mx.uint8), "mlx.core.uint8")
        self.assertEqual(str(mx.uint16), "mlx.core.uint16")
        self.assertEqual(str(mx.uint32), "mlx.core.uint32")
        self.assertEqual(str(mx.uint64), "mlx.core.uint64")
        self.assertEqual(str(mx.int8), "mlx.core.int8")
        self.assertEqual(str(mx.int16), "mlx.core.int16")
        self.assertEqual(str(mx.int32), "mlx.core.int32")
        self.assertEqual(str(mx.int64), "mlx.core.int64")
        self.assertEqual(str(mx.float16), "mlx.core.float16")
        self.assertEqual(str(mx.float32), "mlx.core.float32")
        self.assertEqual(str(mx.bfloat16), "mlx.core.bfloat16")
        self.assertEqual(str(mx.complex64), "mlx.core.complex64")

    def test_scalar_conversion(self):
        dtypes = [
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "int8",
            "int16",
            "int32",
            "int64",
            "float16",
            "float32",
            "complex64",
        ]

        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                x = np.array(2, dtype=getattr(np, dtype))
                y = np.min(x)

                self.assertEqual(x.dtype, y.dtype)
                self.assertTupleEqual(x.shape, y.shape)

                z = mx.array(y)
                self.assertEqual(np.array(z), x)
                self.assertEqual(np.array(z), y)
                self.assertEqual(z.dtype, getattr(mx, dtype))
                self.assertListEqual(list(z.shape), list(x.shape))
                self.assertListEqual(list(z.shape), list(y.shape))

    def test_index_conversion(self):
        for dtype in [
            mx.uint8,
            mx.uint16,
            mx.uint32,
            mx.uint64,
            mx.int8,
            mx.int16,
            mx.int32,
            mx.int64,
        ]:
            with self.subTest(dtype=dtype):
                self.assertEqual(operator.index(mx.array(2, dtype)), 2)
                self.assertEqual(list(range(mx.array(3, dtype))), [0, 1, 2])

    def test_index_conversion_invalid(self):
        for dtype in [mx.float16, mx.float32, mx.bfloat16, mx.complex64, mx.bool_]:
            with self.subTest(dtype=dtype):
                with self.assertRaises(TypeError):
                    operator.index(mx.array(2, dtype))

                with self.assertRaises(TypeError):
                    list(range(mx.array(3, dtype)))

    def test_finfo(self):
        with self.assertRaises(ValueError):
            mx.finfo(mx.int32)

        self.assertEqual(mx.finfo(mx.float32).min, np.finfo(np.float32).min)
        self.assertEqual(mx.finfo(mx.float32).max, np.finfo(np.float32).max)
        self.assertEqual(mx.finfo(mx.float32).eps, np.finfo(np.float32).eps)
        self.assertEqual(mx.finfo(mx.float32).bits, np.finfo(np.float32).bits)
        self.assertEqual(
            mx.finfo(mx.float32).smallest_normal,
            float(np.finfo(np.float32).smallest_normal),
        )
        self.assertEqual(mx.finfo(mx.float32).dtype, mx.float32)
        self.assertEqual(mx.finfo(mx.array(1.0, dtype=mx.float16)).dtype, mx.float16)

        self.assertEqual(mx.finfo(mx.float16).min, np.finfo(np.float16).min)
        self.assertEqual(mx.finfo(mx.float16).max, np.finfo(np.float16).max)
        self.assertEqual(mx.finfo(mx.float16).eps, np.finfo(np.float16).eps)
        self.assertEqual(mx.finfo(mx.float16).bits, np.finfo(np.float16).bits)
        self.assertEqual(
            mx.finfo(mx.float16).smallest_normal,
            float(np.finfo(np.float16).smallest_normal),
        )
        self.assertEqual(mx.finfo(mx.float16).dtype, mx.float16)

        # bfloat16 has no numpy equivalent; check against known IEEE values.
        self.assertEqual(mx.finfo(mx.bfloat16).bits, 16)
        self.assertAlmostEqual(
            mx.finfo(mx.bfloat16).smallest_normal, 2.0**-126, places=40
        )

        # finfo of a complex type reports its real component (array API).
        self.assertEqual(mx.finfo(mx.complex64).dtype, mx.float32)
        self.assertEqual(mx.finfo(mx.complex64).bits, 32)

    def test_iinfo(self):
        with self.assertRaises(ValueError):
            mx.iinfo(mx.float32)

        self.assertEqual(mx.iinfo(mx.int32).min, np.iinfo(np.int32).min)
        self.assertEqual(mx.iinfo(mx.int32).max, np.iinfo(np.int32).max)
        self.assertEqual(mx.iinfo(mx.int32).dtype, mx.int32)

        self.assertEqual(mx.iinfo(mx.uint32).min, np.iinfo(np.uint32).min)
        self.assertEqual(mx.iinfo(mx.uint32).max, np.iinfo(np.uint32).max)
        self.assertEqual(mx.iinfo(mx.int8).dtype, mx.int8)

        for t in [mx.int8, mx.uint16, mx.int32, mx.uint64]:
            self.assertEqual(mx.iinfo(t).bits, t.size * 8)
        self.assertEqual(mx.iinfo(mx.array(1, dtype=mx.int16)).dtype, mx.int16)

    def test_result_type(self):
        self.assertEqual(mx.result_type(mx.int8, mx.int16), mx.int16)
        self.assertEqual(mx.result_type(mx.float32, mx.float64), mx.float64)
        # Accepts arrays as well as dtypes, and more than two inputs.
        self.assertEqual(
            mx.result_type(mx.array([1], dtype=mx.int8), mx.int16, mx.int32),
            mx.int32,
        )
        self.assertEqual(
            mx.result_type(mx.array(1.0), mx.array(1, dtype=mx.int32)),
            mx.float32,
        )
        with self.assertRaises(ValueError):
            mx.result_type()
        with self.assertRaises(TypeError):
            mx.result_type(mx.int32, "invalid")

        # Python scalar promotion in arbitrary positions.
        self.assertEqual(mx.result_type(mx.bool_, True), mx.bool_)
        self.assertEqual(mx.result_type(True, mx.bool_), mx.bool_)
        self.assertEqual(mx.result_type(mx.bool_, 1), mx.int32)
        self.assertEqual(mx.result_type(1, mx.bool_), mx.int32)
        self.assertEqual(mx.result_type(mx.bool_, 1.0), mx.float32)
        self.assertEqual(mx.result_type(1.0, mx.bool_), mx.float32)
        self.assertEqual(mx.result_type(mx.bool_, 1j), mx.complex64)
        self.assertEqual(mx.result_type(1j, mx.bool_), mx.complex64)

        self.assertEqual(mx.result_type(mx.int32, True), mx.int32)
        self.assertEqual(mx.result_type(mx.int32, 1), mx.int32)
        self.assertEqual(mx.result_type(1, mx.int32), mx.int32)
        self.assertEqual(mx.result_type(mx.int32, 1.0), mx.float32)
        self.assertEqual(mx.result_type(1.0, mx.int32), mx.float32)
        self.assertEqual(mx.result_type(mx.int32, 1j), mx.complex64)

        for dt in (
            mx.uint8,
            mx.uint16,
            mx.uint32,
            mx.uint64,
            mx.int8,
            mx.int16,
            mx.int32,
            mx.int64,
        ):
            self.assertEqual(mx.result_type(dt, True), dt)
            self.assertEqual(mx.result_type(dt, 1), dt)
            self.assertEqual(mx.result_type(1, dt), dt)
            self.assertEqual(mx.result_type(dt, dt, 1), dt)
            self.assertEqual(mx.result_type(dt, 1.0), mx.float32)
            self.assertEqual(mx.result_type(dt, 1j), mx.complex64)

        # Scalar-only inputs.
        self.assertEqual(mx.result_type(True), mx.bool_)
        self.assertEqual(mx.result_type(1), mx.int32)
        self.assertEqual(mx.result_type(1.0), mx.float32)
        self.assertEqual(mx.result_type(1j), mx.complex64)
        self.assertEqual(mx.result_type(True, 1), mx.int32)
        self.assertEqual(mx.result_type(1, 2.0), mx.float32)
        self.assertEqual(mx.result_type(2.0, 1), mx.float32)

        self.assertEqual(mx.result_type(mx.float16, 1), mx.float16)
        self.assertEqual(mx.result_type(mx.float16, 1.0), mx.float16)
        self.assertEqual(mx.result_type(1.0, mx.float16), mx.float16)
        self.assertEqual(mx.result_type(mx.float16, 1j), mx.complex64)

        self.assertEqual(mx.result_type(mx.float32, 1.0), mx.float32)
        self.assertEqual(mx.result_type(mx.float32, 1j), mx.complex64)

        self.assertEqual(mx.result_type(mx.complex64, True), mx.complex64)
        self.assertEqual(mx.result_type(mx.complex64, 1), mx.complex64)
        self.assertEqual(mx.result_type(mx.complex64, 1.0), mx.complex64)
        self.assertEqual(mx.result_type(mx.complex64, 1j), mx.complex64)

        # Multiple scalars and arrays/dtypes combined.
        self.assertEqual(mx.result_type(True, mx.int8, 1.0), mx.float32)
        self.assertEqual(
            mx.result_type(1, mx.array([1.0], dtype=mx.float16), 1j), mx.complex64
        )
        self.assertEqual(mx.result_type(mx.array([True]), True, 1), mx.int32)

    def test_can_cast(self):
        self.assertTrue(mx.can_cast(mx.int8, mx.int16))
        self.assertFalse(mx.can_cast(mx.int16, mx.int8))
        self.assertTrue(mx.can_cast(mx.float32, mx.float64))
        self.assertFalse(mx.can_cast(mx.float64, mx.float32))
        self.assertTrue(mx.can_cast(mx.uint8, mx.int16))
        self.assertFalse(mx.can_cast(mx.uint16, mx.int16))
        # Accepts an array for the source.
        self.assertTrue(mx.can_cast(mx.array([1, 2, 3], dtype=mx.int8), mx.int32))

    def test_isdtype(self):
        self.assertTrue(mx.isdtype(mx.int32, mx.int32))
        self.assertFalse(mx.isdtype(mx.int32, mx.int16))
        self.assertTrue(mx.isdtype(mx.int32, "signed integer"))
        self.assertTrue(mx.isdtype(mx.uint8, "unsigned integer"))
        self.assertFalse(mx.isdtype(mx.uint8, "signed integer"))
        self.assertTrue(mx.isdtype(mx.int16, "integral"))
        self.assertTrue(mx.isdtype(mx.float32, "real floating"))
        self.assertTrue(mx.isdtype(mx.complex64, "complex floating"))
        self.assertTrue(mx.isdtype(mx.bool_, "bool"))
        self.assertFalse(mx.isdtype(mx.bool_, "numeric"))
        self.assertTrue(mx.isdtype(mx.float32, "numeric"))
        # Tuple of kinds (any match).
        self.assertTrue(mx.isdtype(mx.float32, ("integral", "real floating")))
        self.assertTrue(mx.isdtype(mx.int8, (mx.int8, mx.int16)))
        self.assertFalse(mx.isdtype(mx.int32, ("bool", "real floating")))
        with self.assertRaises(ValueError):
            mx.isdtype(mx.int32, "not a kind")

        # Reachable through the array API namespace.
        xp = mx.array(1.0).__array_namespace__()
        for name in ("result_type", "can_cast", "isdtype", "vecdot"):
            self.assertTrue(hasattr(xp, name), msg=name)


class TestEquality(mlx_tests.MLXTestCase):
    def test_array_eq_array(self):
        a = mx.array([1, 2, 3])
        b = mx.array([1, 2, 3])
        c = mx.array([1, 2, 4])
        self.assertTrue(mx.all(a == b))
        self.assertFalse(mx.all(a == c))

    def test_array_eq_scalar(self):
        a = mx.array([1, 2, 3])
        b = 1
        c = 4
        d = 2.5
        e = mx.array([1, 2.5, 3.25])
        self.assertTrue(mx.any(a == b))
        self.assertFalse(mx.all(a == c))
        self.assertFalse(mx.all(a == d))
        self.assertTrue(mx.any(a == e))

    def test_list_equals_array(self):
        a = mx.array([1, 2, 3])
        b = [1, 2, 3]
        c = [1, 2, 4]

        # mlx array equality returns false if is compared with any kind of
        # object which is not an mlx array
        self.assertFalse(a == b)
        self.assertFalse(a == c)

    def test_tuple_equals_array(self):
        a = mx.array([1, 2, 3])
        b = (1, 2, 3)
        c = (1, 2, 4)

        # mlx array equality returns false if is compared with any kind of
        # object which is not an mlx array
        self.assertFalse(a == b)
        self.assertFalse(a == c)


class TestInequality(mlx_tests.MLXTestCase):
    def test_array_ne_array(self):
        a = mx.array([1, 2, 3])
        b = mx.array([1, 2, 3])
        c = mx.array([1, 2, 4])
        self.assertFalse(mx.any(a != b))
        self.assertTrue(mx.any(a != c))

    def test_array_ne_scalar(self):
        a = mx.array([1, 2, 3])
        b = 1
        c = 4
        d = 1.5
        e = 2.5
        f = mx.array([1, 2.5, 3.25])
        self.assertFalse(mx.all(a != b))
        self.assertTrue(mx.any(a != c))
        self.assertTrue(mx.any(a != d))
        self.assertTrue(mx.any(a != e))
        self.assertFalse(mx.all(a != f))

    def test_list_not_equals_array(self):
        a = mx.array([1, 2, 3])
        b = [1, 2, 3]
        c = [1, 2, 4]

        # mlx array inequality returns true if is compared with any kind of
        # object which is not an mlx array
        self.assertTrue(a != b)
        self.assertTrue(a != c)

    def test_dlx_device_type(self):
        a = mx.array([1, 2, 3])
        device_type, device_id = a.__dlpack_device__()
        self.assertIn(device_type, [1, 2, 8])
        self.assertEqual(device_id, 0)

        if device_type == 8:
            # Additional check if Metal is supposed to be available
            self.assertTrue(mx.metal.is_available())
        elif device_type == 2:
            self.assertTrue(mx.cuda.is_available())
        elif device_type == 1:
            # Additional check if CPU is the fallback
            self.assertFalse(mx.metal.is_available())
            self.assertFalse(mx.cuda.is_available())

    def test_tuple_not_equals_array(self):
        a = mx.array([1, 2, 3])
        b = (1, 2, 3)
        c = (1, 2, 4)

        # mlx array inequality returns true if is compared with any kind of
        # object which is not an mlx array
        self.assertTrue(a != b)
        self.assertTrue(a != c)

    def test_obj_inequality_array(self):
        str_ = "hello"
        a = mx.array([1, 2, 3])
        lst_ = [1, 2, 3]
        tpl_ = (1, 2, 3)

        # check if object comparison(</>/<=/>=) with mlx array should throw an exception
        # if not, the tests will fail
        with self.assertRaises(ValueError):
            a < str_
        with self.assertRaises(ValueError):
            a > str_
        with self.assertRaises(ValueError):
            a <= str_
        with self.assertRaises(ValueError):
            a >= str_
        with self.assertRaises(ValueError):
            a < lst_
        with self.assertRaises(ValueError):
            a > lst_
        with self.assertRaises(ValueError):
            a <= lst_
        with self.assertRaises(ValueError):
            a >= lst_
        with self.assertRaises(ValueError):
            a < tpl_
        with self.assertRaises(ValueError):
            a > tpl_
        with self.assertRaises(ValueError):
            a <= tpl_
        with self.assertRaises(ValueError):
            a >= tpl_

    def test_invalid_op_on_array(self):
        str_ = "hello"
        a = mx.array([1, 2.5, 3.25])
        lst_ = [1, 2.1, 3.25]
        tpl_ = (1, 2.5, 3.25)

        with self.assertRaises(ValueError):
            a * str_
        with self.assertRaises(ValueError):
            a *= str_
        with self.assertRaises(ValueError):
            a /= lst_
        with self.assertRaises(ValueError):
            a // lst_
        with self.assertRaises(ValueError):
            a % lst_
        with self.assertRaises(ValueError):
            a**tpl_
        with self.assertRaises(ValueError):
            a & tpl_
        with self.assertRaises(ValueError):
            a | str_


class TestArray(mlx_tests.MLXTestCase):
    def test_array_basics(self):
        x = mx.array(1)
        self.assertEqual(x.size, 1)
        self.assertEqual(x.ndim, 0)
        self.assertEqual(x.itemsize, 4)
        self.assertEqual(x.nbytes, 4)
        self.assertEqual(x.shape, ())
        self.assertEqual(x.dtype, mx.int32)
        self.assertEqual(x.item(), 1)
        self.assertTrue(isinstance(x.item(), int))

        with self.assertRaises(TypeError):
            len(x)

        x = mx.array(1, mx.uint32)
        self.assertEqual(x.item(), 1)
        self.assertTrue(isinstance(x.item(), int))

        x = mx.array(1, mx.int64)
        self.assertEqual(x.item(), 1)
        self.assertTrue(isinstance(x.item(), int))

        x = mx.array(1, mx.bfloat16)
        self.assertEqual(x.item(), 1.0)

        x = mx.array(1.0)
        self.assertEqual(x.size, 1)
        self.assertEqual(x.ndim, 0)
        self.assertEqual(x.shape, ())
        self.assertEqual(x.dtype, mx.float32)
        self.assertEqual(x.item(), 1.0)
        self.assertTrue(isinstance(x.item(), float))

        x = mx.array(False)
        self.assertEqual(x.size, 1)
        self.assertEqual(x.ndim, 0)
        self.assertEqual(x.shape, ())
        self.assertEqual(x.dtype, mx.bool_)
        self.assertEqual(x.item(), False)
        self.assertTrue(isinstance(x.item(), bool))

        x = mx.array(complex(1, 1))
        self.assertEqual(x.ndim, 0)
        self.assertEqual(x.shape, ())
        self.assertEqual(x.dtype, mx.complex64)
        self.assertEqual(x.item(), complex(1, 1))
        self.assertTrue(isinstance(x.item(), complex))

        x = mx.array([True, False, True])
        self.assertEqual(x.dtype, mx.bool_)
        self.assertEqual(x.ndim, 1)
        self.assertEqual(x.shape, (3,))
        self.assertEqual(len(x), 3)

        x = mx.array([True, False, True], mx.float32)
        self.assertEqual(x.dtype, mx.float32)

        x = mx.array([0, 1, 2])
        self.assertEqual(x.dtype, mx.int32)
        self.assertEqual(x.ndim, 1)
        self.assertEqual(x.shape, (3,))

        x = mx.array([0, 1, 2], mx.float32)
        self.assertEqual(x.dtype, mx.float32)

        x = mx.array([0.0, 1.0, 2.0])
        self.assertEqual(x.dtype, mx.float32)
        self.assertEqual(x.ndim, 1)
        self.assertEqual(x.shape, (3,))

        x = mx.array([1j, 1 + 0j])
        self.assertEqual(x.dtype, mx.complex64)
        self.assertEqual(x.ndim, 1)
        self.assertEqual(x.shape, (2,))

        # From tuple
        x = mx.array((1, 2, 3), mx.int32)
        self.assertEqual(x.dtype, mx.int32)
        self.assertEqual(x.tolist(), [1, 2, 3])

    def test_matrix_transpose(self):
        x = mx.array([[1, 2], [3, 4]])
        self.assertEqual(x.mT.tolist(), [[1, 3], [2, 4]])
        self.assertEqual(mx.matrix_transpose(x).tolist(), [[1, 3], [2, 4]])

        x = mx.arange(24).reshape((2, 3, 4))
        self.assertEqual(x.mT.shape, (2, 4, 3))
        self.assertEqualArray(x.mT, x.transpose((0, 2, 1)))
        self.assertEqualArray(x.mT.mT, x)

        self.assertEqual(mx.matrix_transpose(x).shape, (2, 4, 3))
        self.assertEqualArray(mx.matrix_transpose(x), x.transpose((0, 2, 1)))

        x = mx.array([1, 2, 3])

        with self.assertRaises(ValueError):
            x.mT

        with self.assertRaises(ValueError):
            mx.matrix_transpose(x)

    def test_bool_conversion(self):
        x = mx.array(True)
        self.assertTrue(x)
        x = mx.array(False)
        self.assertFalse(x)
        x = mx.array(1.0)
        self.assertTrue(x)
        x = mx.array(0.0)
        self.assertFalse(x)

    def test_int_type(self):
        x = mx.array(1)
        self.assertTrue(x.dtype == mx.int32)
        x = mx.array(2**32 - 1)
        self.assertTrue(x.dtype == mx.int64)
        x = mx.array(2**40)
        self.assertTrue(x.dtype == mx.int64)
        x = mx.array(2**32 - 1, dtype=mx.uint32)
        self.assertTrue(x.dtype == mx.uint32)
        x = mx.array([1, 2], dtype=mx.int64) + 0x80000000
        self.assertTrue(x.dtype == mx.int64)

    def test_construction_from_lists(self):
        x = mx.array([])
        self.assertEqual(x.size, 0)
        self.assertEqual(x.shape, (0,))
        self.assertEqual(x.dtype, mx.float32)

        x = mx.array([[], [], []])
        self.assertEqual(x.size, 0)
        self.assertEqual(x.shape, (3, 0))
        self.assertEqual(x.dtype, mx.float32)

        x = mx.array([[[], []], [[], []], [[], []]])
        self.assertEqual(x.size, 0)
        self.assertEqual(x.shape, (3, 2, 0))
        self.assertEqual(x.dtype, mx.float32)

        # Check failure cases
        with self.assertRaises(ValueError):
            x = mx.array([[[], []], [[]], [[], []]])

        with self.assertRaises(ValueError):
            x = mx.array([[[], []], [[1.0, 2.0], []], [[], []]])

        with self.assertRaises(ValueError):
            x = mx.array([[0, 1], [[0, 1], 1]])

        with self.assertRaises(ValueError):
            x = mx.array([[0, 1], ["hello", 1]])

        x = mx.array([True, False, 3])
        self.assertEqual(x.dtype, mx.int32)

        x = mx.array([True, False, 3, 4.0])
        self.assertEqual(x.dtype, mx.float32)

        x = mx.array([[True, False], [1, 3], [2, 4.0]])
        self.assertEqual(x.dtype, mx.float32)

        x = mx.array([[1.0, 2.0], [0.0, 3.9]], mx.bool_)
        self.assertEqual(x.dtype, mx.bool_)
        self.assertTrue(mx.array_equal(x, mx.array([[True, True], [False, True]])))

        x = mx.array([[1.0, 2.0], [0.0, 3.9]], mx.int32)
        self.assertTrue(mx.array_equal(x, mx.array([[1, 2], [0, 3]])))

        x = mx.array([1 + 0j, 2j, True, 0], mx.complex64)
        self.assertEqual(x.tolist(), [1 + 0j, 2j, 1 + 0j, 0j])

        xnp = np.array([0, 4294967295], dtype=np.uint32)
        x = mx.array([0, 4294967295], dtype=mx.uint32)
        self.assertTrue(np.array_equal(x, xnp))

        xnp = np.array([0, 4294967295], dtype=np.float32)
        x = mx.array([0, 4294967295], dtype=mx.float32)
        self.assertTrue(np.array_equal(x, xnp))

    def test_double_keeps_precision(self):
        x = 39.14223403241
        out = mx.array(x, dtype=mx.float64).item()
        self.assertEqual(out, x)

        out = mx.array([x], dtype=mx.float64).item()
        self.assertEqual(out, x)

        # Integer and bool targets
        v = 2**24 + 1
        self.assertEqual(mx.array(float(v), dtype=mx.int32).item(), v)
        self.assertEqual(mx.array([float(v)], dtype=mx.int64).tolist(), [v])
        # Small non-zero values are still True
        self.assertTrue(mx.array(1e-50, dtype=mx.bool_).item())
        self.assertEqual(mx.array([1e-50], dtype=mx.bool_).tolist(), [True])

        # Python ints to float64
        out = mx.array([v], dtype=mx.float64).tolist()
        self.assertEqual(out, [float(v)])

    def test_construction_from_lists_wide_ints(self):
        # A python int that does not fit in int32 widens to int64, the same
        # rule the scalar path already uses. It used to raise std::bad_cast.
        for value in (2**31, 2**40, -(2**31) - 1, -(2**40)):
            for make in (
                lambda v: [v],
                lambda v: (v,),
                lambda v: [[v]],
                lambda v: [v, 1],
            ):
                x = mx.array(make(value))
                self.assertEqual(x.dtype, mx.int64, msg=f"{value} {make(value)}")
                self.assertEqual(x.flatten()[0].item(), value)
                self.assertEqual(mx.array(value).dtype, mx.int64)

        # Values that still fit keep int32, including both boundaries.
        for value in (0, 1, 2**31 - 1, -(2**31)):
            x = mx.array([value])
            self.assertEqual(x.dtype, mx.int32, msg=str(value))
            self.assertEqual(x[0].item(), value)

        # An explicit dtype still wins.
        self.assertEqual(mx.array([2**40], mx.int64).dtype, mx.int64)
        self.assertEqual(mx.array([1, 2], mx.int64).dtype, mx.int64)
        # A float in the list still makes it float, not int64.
        self.assertEqual(mx.array([2**40, 1.5]).dtype, mx.float32)

    def test_construction_from_lists_of_mlx_arrays(self):
        dtypes = [
            mx.bool_,
            mx.uint8,
            mx.uint16,
            mx.uint32,
            mx.uint64,
            mx.int8,
            mx.int16,
            mx.int32,
            mx.int64,
            mx.float16,
            mx.float32,
            mx.bfloat16,
            mx.complex64,
        ]
        for x_t, y_t in permutations(dtypes, 2):
            # check type promotion and numeric correctness
            x, y = mx.array([1.0], x_t), mx.array([2.0], y_t)
            z = mx.array([x, y])
            expected = mx.stack([x, y], axis=0)
            self.assertEqualArray(z, expected)

            # check heterogeneous construction with mlx arrays and python primitive
            # types
            x, y = mx.array([True], x_t), mx.array([False], y_t)
            z = mx.array([[x, [2.0]], [[3.0], y]])
            expected = mx.array([[[x.item()], [2.0]], [[3.0], [y.item()]]], z.dtype)
            self.assertEqualArray(z, expected)

        # check when create from an array which does not contain memory to the raw data
        x = mx.array([1.0]).astype(mx.bfloat16)  # x does not hold raw data
        for y_t in dtypes:
            y = mx.array([2.0], y_t)
            z = mx.array([x, y])
            expected = mx.stack([x, y], axis=0)
            self.assertEqualArray(z, expected)

        # shape check from `stack()`
        with self.assertRaises(ValueError) as e:
            mx.array([x, 1.0])
        self.assertEqual(
            str(e.exception), "Initialization encountered non-uniform length."
        )

        # shape check from `validate_shape`
        with self.assertRaises(ValueError) as e:
            mx.array([1.0, x])
        self.assertEqual(
            str(e.exception), "Initialization encountered non-uniform length."
        )

        # check that `[mx.array, ...]` retains the `mx.array` in the graph
        def f(x):
            y = mx.array([x, mx.array([2.0])])
            return (2 * y).sum()

        x = mx.array([1.0])
        dfdx = mx.grad(f)
        self.assertEqual(dfdx(x).item(), 2.0)

    def test_init_from_array(self):
        x = mx.array(3.0)
        y = mx.array(x)

        self.assertTrue(mx.array_equal(x, y))

        y = mx.array(x, mx.int32)
        self.assertEqual(y.dtype, mx.int32)
        self.assertEqual(y.item(), 3)

        y = mx.array(x, mx.bool_)
        self.assertEqual(y.dtype, mx.bool_)
        self.assertEqual(y.item(), True)

        y = mx.array(x, mx.complex64)
        self.assertEqual(y.dtype, mx.complex64)
        self.assertEqual(y.item(), 3.0 + 0j)

    def test_array_repr(self):
        x = mx.array(True)
        self.assertEqual(str(x), "array(True, dtype=bool)")
        x = mx.array(1)
        self.assertEqual(str(x), "array(1, dtype=int32)")
        x = mx.array(1.0)
        self.assertEqual(str(x), "array(1, dtype=float32)")

        x = mx.array([1, 0, 1])
        self.assertEqual(str(x), "array([1, 0, 1], dtype=int32)")

        x = mx.array([1] * 6)
        expected = "array([1, 1, 1, 1, 1, 1], dtype=int32)"
        self.assertEqual(str(x), expected)

        x = mx.array([1] * 7)
        expected = "array([1, 1, 1, ..., 1, 1, 1], dtype=int32)"
        self.assertEqual(str(x), expected)

        x = mx.array([[1, 2], [1, 2], [1, 2]])
        expected = "array([[1, 2],\n       [1, 2],\n       [1, 2]], dtype=int32)"
        self.assertEqual(str(x), expected)

        x = mx.array([[[1, 2], [1, 2]], [[1, 2], [1, 2]]])
        expected = (
            "array([[[1, 2],\n"
            "        [1, 2]],\n"
            "       [[1, 2],\n"
            "        [1, 2]]], dtype=int32)"
        )
        self.assertEqual(str(x), expected)

        x = mx.array([[1, 2]] * 6)
        expected = (
            "array([[1, 2],\n"
            "       [1, 2],\n"
            "       [1, 2],\n"
            "       [1, 2],\n"
            "       [1, 2],\n"
            "       [1, 2]], dtype=int32)"
        )
        self.assertEqual(str(x), expected)
        x = mx.array([[1, 2]] * 7)
        expected = (
            "array([[1, 2],\n"
            "       [1, 2],\n"
            "       [1, 2],\n"
            "       ...,\n"
            "       [1, 2],\n"
            "       [1, 2],\n"
            "       [1, 2]], dtype=int32)"
        )
        self.assertEqual(str(x), expected)

        x = mx.array([1], dtype=mx.int8)
        expected = "array([1], dtype=int8)"
        self.assertEqual(str(x), expected)
        x = mx.array([1], dtype=mx.int16)
        expected = "array([1], dtype=int16)"
        self.assertEqual(str(x), expected)
        x = mx.array([1], dtype=mx.uint8)
        expected = "array([1], dtype=uint8)"
        self.assertEqual(str(x), expected)

        # Fp16 is not supported in all platforms
        x = mx.array([1.2], dtype=mx.float16)
        expected = "array([1.2002], dtype=float16)"
        self.assertEqual(str(x), expected)

        x = mx.array([1 + 1j], dtype=mx.complex64)
        expected = "array([1+1j], dtype=complex64)"
        self.assertEqual(str(x), expected)
        x = mx.array([1 - 1j], dtype=mx.complex64)
        expected = "array([1-1j], dtype=complex64)"

        x = mx.array([1 + 1j], dtype=mx.complex64)
        expected = "array([1+1j], dtype=complex64)"
        self.assertEqual(str(x), expected)
        x = mx.array([1 - 1j], dtype=mx.complex64)
        expected = "array([1-1j], dtype=complex64)"

    def test_array_repr_precision(self):
        x = mx.array([1.123456789], dtype=mx.float32)
        expected = "array([1.12346], dtype=float32)"
        self.assertEqual(str(x), expected)

        with mx.printoptions(precision=4):
            expected = "array([1.1235], dtype=float32)"
            self.assertEqual(str(x), expected)
        mx.set_printoptions(precision=2)
        expected = "array([1.12], dtype=float32)"
        self.assertEqual(str(x), expected)

        x = mx.sin(x)
        expected = "array([0.90], dtype=float32)"
        self.assertEqual(str(x), expected)

        with mx.printoptions(precision=4):
            expected = "array([0.9016], dtype=float32)"
            self.assertEqual(str(x), expected)

    def test_array_to_list(self):
        types = [mx.bool_, mx.uint32, mx.int32, mx.int64, mx.float32]
        for t in types:
            x = mx.array(1, t)
            self.assertEqual(x.tolist(), 1)

        vals = [1, 2, 3, 4]
        x = mx.array(vals)
        self.assertEqual(x.tolist(), vals)

        vals = [[1, 2], [3, 4]]
        x = mx.array(vals)
        self.assertEqual(x.tolist(), vals)

        vals = [[1, 0], [0, 1]]
        x = mx.array(vals, mx.bool_)
        self.assertEqual(x.tolist(), vals)

        vals = [[1.5, 2.5], [3.5, 4.5]]
        x = mx.array(vals)
        self.assertEqual(x.tolist(), vals)

        vals = [[[0.5, 1.5], [2.5, 3.5]], [[4.5, 5.5], [6.5, 7.5]]]
        x = mx.array(vals)
        self.assertEqual(x.tolist(), vals)

        # Empty arrays
        vals = []
        x = mx.array(vals)
        self.assertEqual(x.tolist(), vals)

        vals = [[], []]
        x = mx.array(vals)
        self.assertEqual(x.tolist(), vals)

        # Complex arrays
        vals = [0.5 + 0j, 1.5 + 1j, 2.5 + 0j, 3.5 + 1j]
        x = mx.array(vals)
        self.assertEqual(x.tolist(), vals)

        # Half types
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        x = mx.array(vals, dtype=mx.float16)
        self.assertEqual(x.tolist(), vals)

        x = mx.array(vals, dtype=mx.bfloat16)
        self.assertEqual(x.tolist(), vals)

    def test_array_np_conversion(self):
        # Shape test
        a = np.array([])
        x = mx.array(a)
        self.assertEqual(x.size, 0)
        self.assertEqual(x.shape, (0,))
        self.assertEqual(x.dtype, mx.float32)

        a = np.array([[], [], []])
        x = mx.array(a)
        self.assertEqual(x.size, 0)
        self.assertEqual(x.shape, (3, 0))
        self.assertEqual(x.dtype, mx.float32)

        a = np.array([[[], []], [[], []], [[], []]])
        x = mx.array(a)
        self.assertEqual(x.size, 0)
        self.assertEqual(x.shape, (3, 2, 0))
        self.assertEqual(x.dtype, mx.float32)

        # Content test
        a = 2.0 * np.ones((3, 5, 4))
        x = mx.array(a)
        self.assertEqual(x.dtype, mx.float32)
        self.assertEqual(x.ndim, 3)
        self.assertEqual(x.shape, (3, 5, 4))

        y = np.asarray(x)
        self.assertTrue(np.allclose(a, y))

        a = np.array(3, dtype=np.int32)
        x = mx.array(a)
        self.assertEqual(x.dtype, mx.int32)
        self.assertEqual(x.ndim, 0)
        self.assertEqual(x.shape, ())
        self.assertEqual(x.item(), 3)

        # mlx to numpy test
        x = mx.array([True, False, True])
        y = np.asarray(x)
        self.assertEqual(y.dtype, np.bool_)
        self.assertEqual(y.ndim, 1)
        self.assertEqual(y.shape, (3,))
        self.assertEqual(y[0], True)
        self.assertEqual(y[1], False)
        self.assertEqual(y[2], True)

        # complex64 mx <-> np
        cvals = [0j, 1, 1 + 1j]
        x = np.array(cvals)
        y = mx.array(x)
        self.assertEqual(y.dtype, mx.complex64)
        self.assertEqual(y.shape, (3,))
        self.assertEqual(y.tolist(), cvals)

        y = mx.array([0j, 1, 1 + 1j])
        x = np.asarray(y)
        self.assertEqual(x.dtype, np.complex64)
        self.assertEqual(x.shape, (3,))
        self.assertEqual(x.tolist(), cvals)

    def test_array_np_dtype_conversion(self):
        dtypes_list = [
            (mx.bool_, np.bool_),
            (mx.uint8, np.uint8),
            (mx.uint16, np.uint16),
            (mx.uint32, np.uint32),
            (mx.uint64, np.uint64),
            (mx.int8, np.int8),
            (mx.int16, np.int16),
            (mx.int32, np.int32),
            (mx.int64, np.int64),
            (mx.float16, np.float16),
            (mx.float32, np.float32),
            (mx.complex64, np.complex64),
        ]

        for mlx_dtype, np_dtype in dtypes_list:
            a_npy = np.random.uniform(low=0, high=100, size=(32,)).astype(np_dtype)
            a_mlx = mx.array(a_npy)

            self.assertEqual(a_mlx.dtype, mlx_dtype)
            self.assertTrue(np.allclose(a_mlx, a_npy))

            b_mlx = mx.random.uniform(
                low=0,
                high=10,
                shape=(32,),
            ).astype(mlx_dtype)
            b_npy = np.array(b_mlx)

            self.assertEqual(b_npy.dtype, np_dtype)

    def test_array_from_noncontiguous_np(self):
        for t in [np.int8, np.int32, np.float16, np.float32, np.complex64]:
            np_arr = np.random.uniform(size=(10, 10)).astype(np.complex64)
            np_arr = np_arr.T
            mx_arr = mx.array(np_arr)
            self.assertTrue(mx.array_equal(np_arr, mx_arr))

    def test_array_np_shape_dim_check(self):
        a_npy = np.empty(2**31, dtype=np.bool_)
        with self.assertRaises(OverflowError) as e:
            mx.array(a_npy)
        self.assertEqual(
            str(e.exception),
            "Shape dimension 2147483648 is outside the supported range "
            "[-2147483648, 2147483647]. MLX currently uses 32-bit integers "
            "for shape dimensions.",
        )

    def test_dtype_promotion(self):
        dtypes_list = [
            (mx.bool_, np.bool_),
            (mx.uint8, np.uint8),
            (mx.uint16, np.uint16),
            (mx.uint32, np.uint32),
            (mx.uint64, np.uint64),
            (mx.int8, np.int8),
            (mx.int16, np.int16),
            (mx.int32, np.int32),
            (mx.int64, np.int64),
            (mx.float32, np.float32),
        ]

        promotion_pairs = permutations(dtypes_list, 2)

        for (mlx_dt_1, np_dt_1), (mlx_dt_2, np_dt_2) in promotion_pairs:
            with self.subTest(dtype1=np_dt_1, dtype2=np_dt_2):
                a_npy = np.ones((3,), dtype=np_dt_1)
                b_npy = np.ones((3,), dtype=np_dt_2)

                c_npy = a_npy + b_npy

                a_mlx = mx.ones((3,), dtype=mlx_dt_1)
                b_mlx = mx.ones((3,), dtype=mlx_dt_2)

                c_mlx = a_mlx + b_mlx

                self.assertEqual(c_mlx.dtype, mx.array(c_npy).dtype)

        a_mlx = mx.ones((3,), dtype=mx.float16)
        b_mlx = mx.ones((3,), dtype=mx.float32)
        c_mlx = a_mlx + b_mlx

        self.assertEqual(c_mlx.dtype, mx.float32)

        b_mlx = mx.ones((3,), dtype=mx.int32)
        c_mlx = a_mlx + b_mlx

        self.assertEqual(c_mlx.dtype, mx.float16)

    def test_dtype_python_scalar_promotion(self):
        tests = [
            (mx.bool_, operator.mul, False, mx.bool_),
            (mx.bool_, operator.mul, 0, mx.int32),
            (mx.bool_, operator.mul, 1.0, mx.float32),
            (mx.int8, operator.mul, False, mx.int8),
            (mx.int8, operator.mul, 0, mx.int8),
            (mx.int8, operator.mul, 1.0, mx.float32),
            (mx.int16, operator.mul, False, mx.int16),
            (mx.int16, operator.mul, 0, mx.int16),
            (mx.int16, operator.mul, 1.0, mx.float32),
            (mx.int32, operator.mul, False, mx.int32),
            (mx.int32, operator.mul, 0, mx.int32),
            (mx.int32, operator.mul, 1.0, mx.float32),
            (mx.int64, operator.mul, False, mx.int64),
            (mx.int64, operator.mul, 0, mx.int64),
            (mx.int64, operator.mul, 1.0, mx.float32),
            (mx.uint8, operator.mul, False, mx.uint8),
            (mx.uint8, operator.mul, 0, mx.uint8),
            (mx.uint8, operator.mul, 1.0, mx.float32),
            (mx.uint16, operator.mul, False, mx.uint16),
            (mx.uint16, operator.mul, 0, mx.uint16),
            (mx.uint16, operator.mul, 1.0, mx.float32),
            (mx.uint32, operator.mul, False, mx.uint32),
            (mx.uint32, operator.mul, 0, mx.uint32),
            (mx.uint32, operator.mul, 1.0, mx.float32),
            (mx.uint64, operator.mul, False, mx.uint64),
            (mx.uint64, operator.mul, 0, mx.uint64),
            (mx.uint64, operator.mul, 1.0, mx.float32),
            (mx.float32, operator.mul, False, mx.float32),
            (mx.float32, operator.mul, 0, mx.float32),
            (mx.float32, operator.mul, 1.0, mx.float32),
            (mx.float16, operator.mul, False, mx.float16),
            (mx.float16, operator.mul, 0, mx.float16),
            (mx.float16, operator.mul, 1.0, mx.float16),
        ]

        for dtype_in, f, v, dtype_out in tests:
            x = mx.array(0, dtype_in)
            y = f(x, v)
            self.assertEqual(y.dtype, dtype_out)

    def test_array_comparison(self):
        a = mx.array([0.0, 1.0, 5.0])
        b = mx.array([-1.0, 2.0, 5.0])

        self.assertEqual((a < b).tolist(), [False, True, False])
        self.assertEqual((a <= b).tolist(), [False, True, True])
        self.assertEqual((a > b).tolist(), [True, False, False])
        self.assertEqual((a >= b).tolist(), [True, False, True])

        self.assertEqual((a < 5).tolist(), [True, True, False])
        self.assertEqual((5 < a).tolist(), [False, False, False])
        self.assertEqual((5 <= a).tolist(), [False, False, True])
        self.assertEqual((a > 1).tolist(), [False, False, True])
        self.assertEqual((a >= 1).tolist(), [False, True, True])

    def test_array_unary_ops(self):
        a = mx.array([-1.0, 4.0, 0.0])

        self.assertEqual((-a).tolist(), [1.0, -4.0, 0.0])

        self.assertEqual((+a).tolist(), [-1.0, 4.0, 0.0])
        assert +a is not a

    def test_array_type_cast(self):
        a = mx.array([0.1, 2.3, -1.3])
        b = [0, 2, -1]

        self.assertEqual(a.astype(mx.int32).tolist(), b)
        self.assertEqual(a.astype(mx.int32).dtype, mx.int32)

        b = mx.array(b).astype(mx.float32)
        self.assertEqual(b.dtype, mx.float32)

    def test_array_iteration(self):
        a = mx.array([0, 1, 2])

        for i, x in enumerate(a):
            self.assertEqual(x.item(), i)

        a = mx.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        x, y, z = a
        self.assertEqual(x.tolist(), [1.0, 2.0])
        self.assertEqual(y.tolist(), [3.0, 4.0])
        self.assertEqual(z.tolist(), [5.0, 6.0])

        a = mx.array(3)
        with self.assertRaises(TypeError):
            list(a)

    def test_array_pickle(self):
        dtypes = [
            mx.int8,
            mx.int16,
            mx.int32,
            mx.int64,
            mx.uint8,
            mx.uint16,
            mx.uint32,
            mx.uint64,
            mx.float16,
            mx.float32,
            mx.bfloat16,
            mx.complex64,
        ]

        for dtype in dtypes:
            x = mx.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=dtype)
            state = pickle.dumps(x)
            y = pickle.loads(state)
            self.assertEqualArray(y, x)
            # F-contiguous
            x = x.T
            y = pickle.loads(pickle.dumps(x))
            self.assertEqualArray(y, x)

        # float64 is CPU only
        with mx.stream(mx.cpu):
            x = mx.array([0.1, 0.2], dtype=mx.float64)
            y = pickle.loads(pickle.dumps(x))
            self.assertEqualArray(y, x)
            self.assertEqual(y.tolist(), x.tolist())

    def test_array_copy(self):
        dtypes = [
            mx.int8,
            mx.int16,
            mx.int32,
            mx.int64,
            mx.uint8,
            mx.uint16,
            mx.uint32,
            mx.uint64,
            mx.float16,
            mx.float32,
            mx.bfloat16,
            mx.complex64,
        ]

        for copy_function in [copy, deepcopy]:
            for dtype in dtypes:
                x = mx.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=dtype)
                y = copy_function(x)
                self.assertEqualArray(y, x)

                y -= 1
                self.assertEqualArray(y, x - 1)

    def test_indexing(self):
        # Only ellipsis is a no-op
        a_mlx = mx.array([1])[...]
        self.assertEqual(a_mlx.shape, (1,))
        self.assertEqual(a_mlx.item(), 1)

        # Basic content check, slice indexing
        a_npy = np.arange(64, dtype=np.float32)
        a_mlx = mx.array(a_npy)
        a_sliced_mlx = a_mlx[2:50:4]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[2:50:4]))

        # Basic content check, mlx array indexing
        a_npy = np.arange(64, dtype=np.int32)
        a_npy = a_npy.reshape((8, 8))
        a_mlx = mx.array(a_npy)
        idx_npy = np.array([0, 1, 2, 7, 5], dtype=np.uint32)
        idx_mlx = mx.array(idx_npy)
        a_sliced_mlx = a_mlx[idx_mlx]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[idx_npy]))

        # Basic content check, int indexing
        a_sliced_mlx = a_mlx[5]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[5]))
        self.assertEqual(len(a_sliced_npy.shape), len(a_npy[5].shape))
        self.assertEqual(len(a_sliced_npy.shape), 1)
        self.assertEqual(a_sliced_npy.shape[0], a_npy[5].shape[0])

        # Basic content check, negative indexing
        a_sliced_mlx = a_mlx[-1]
        self.assertTrue(np.array_equal(a_sliced_mlx, a_npy[-1]))

        # NumPy integer scalar indexing
        a_sliced_mlx = a_mlx[np.int64(5)]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[np.int64(5)]))

        # Basic content check, empty index
        a_sliced_mlx = a_mlx[()]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[()]))

        # Basic content check, new axis
        a_sliced_mlx = a_mlx[None]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[None]))

        a_sliced_mlx = a_mlx[:, None]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[:, None]))

        # Multi dim indexing, all ints
        self.assertEqual(a_mlx[0, 0].item(), 0)
        self.assertEqual(a_mlx[0, 0].ndim, 0)

        # Multi dim indexing, all slices
        a_sliced_mlx = a_mlx[2:4, 5:]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[2:4, 5:]))

        a_sliced_mlx = a_mlx[:, 0:5]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[:, 0:5]))

        # Slicing, strides
        a_sliced_mlx = a_mlx[:, ::2]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[:, ::2]))

        # Slicing, -ve index
        a_sliced_mlx = a_mlx[-2:, :-1]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[-2:, :-1]))

        # Slicing, start > end
        a_sliced_mlx = a_mlx[8:3]
        self.assertEqual(a_sliced_mlx.size, 0)

        # Slicing, Clipping past the end
        a_sliced_mlx = a_mlx[7:10]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[7:10]))

        # Multi dim indexing, int and slices
        a_sliced_mlx = a_mlx[0, :5]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[0, :5]))

        a_sliced_mlx = a_mlx[:, -1]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[:, -1]))

        # Multi dim indexing, int and array
        a_sliced_mlx = a_mlx[idx_mlx, 0]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[idx_npy, 0]))

        # Multi dim indexing, array and slices
        a_sliced_mlx = a_mlx[idx_mlx, :5]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[idx_npy, :5]))

        a_sliced_mlx = a_mlx[:, idx_mlx]
        a_sliced_npy = np.asarray(a_sliced_mlx)
        self.assertTrue(np.array_equal(a_sliced_npy, a_npy[:, idx_npy]))

        # Multi dim indexing with multiple arrays
        def check_slices(arr_np, *idx_np):
            arr_mlx = mx.array(arr_np)
            idx_mlx = [
                mx.array(idx) if isinstance(idx, np.ndarray) else idx for idx in idx_np
            ]
            _slice_mlx = arr_mlx[tuple(idx_mlx)]
            self.assertTrue(
                np.array_equal(arr_np[tuple(idx_np)], arr_mlx[tuple(idx_mlx)])
            )

        a_np = np.arange(16).reshape(4, 4)
        check_slices(a_np, np.array([0, 1, 2, 3]), np.array([0, 1, 2, 3]))
        check_slices(a_np, np.array([0, 1, 2, 3]), np.array([1, 0, 3, 3]))
        check_slices(a_np, np.array([[0, 1]]), np.array([[0], [1], [3]]))

        a_np = np.arange(64).reshape(2, 4, 2, 4)
        check_slices(a_np, 0, np.array([0, 1, 2]))
        check_slices(a_np, slice(0, 1), np.array([0, 1, 2]))
        check_slices(
            a_np, slice(0, 1), np.array([0, 1, 2]), slice(None), slice(0, 4, 2)
        )
        check_slices(
            a_np, slice(0, 1), np.array([0, 1, 2]), slice(None), np.array([1, 2, 0])
        )
        check_slices(a_np, slice(0, 1), np.array([0, 1, 2]), 1, np.array([1, 2, 0]))
        check_slices(
            a_np, slice(0, 1), np.array([0, 1, 2]), np.array([1, 0, 0]), slice(0, 1)
        )
        check_slices(
            a_np,
            slice(0, 1),
            np.array([[0], [1], [2]]),
            np.array([[1, 0, 0]]),
            slice(0, 1),
        )
        check_slices(
            a_np,
            slice(0, 2),
            np.array([[0], [1], [2]]),
            slice(0, 2),
            np.array([[1, 0, 0]]),
        )
        for p in permutations([slice(None), slice(None), 0, np.array([1, 0])]):
            check_slices(a_np, *p)
        for p in permutations(
            [slice(None), slice(None), 0, np.array([1, 0]), None, None]
        ):
            check_slices(a_np, *p)
        for p in permutations([0, np.array([1, 0]), None, Ellipsis, slice(None)]):
            check_slices(a_np, *p)

        # Non-contiguous arrays in slicing
        a_mlx = mx.reshape(mx.arange(128), (16, 8))
        a_mlx = a_mlx[::2, :]
        a_np = np.array(a_mlx)
        idx_np = np.arange(8)[::2]
        idx_mlx = mx.arange(8)[::2]
        self.assertTrue(
            np.array_equal(a_np[idx_np, idx_np], np.array(a_mlx[idx_mlx, idx_mlx]))
        )

        # Slicing with negative indices and integer
        a_np = np.arange(10).reshape(5, 2)
        a_mlx = mx.array(a_np)
        self.assertTrue(np.array_equal(a_np[2:-1, 0], np.array(a_mlx[2:-1, 0])))

        # Ellipsis with more trailing indices than dimensions
        a_mlx = mx.array([1, 2, 3])
        with self.assertRaises(ValueError):
            a_mlx[..., 0, 0]
        with self.assertRaises(ValueError):
            a_mlx[..., 0, 0] = 5

    def test_indexing_grad(self):
        x = mx.array([[1, 2], [3, 4]]).astype(mx.float32)
        ind = mx.array([0, 1, 0]).astype(mx.float32)

        def index_fn(x, ind):
            return x[mx.stop_gradient(ind.astype(mx.int32))].sum()

        grad_x, grad_ind = mx.grad(index_fn, argnums=(0, 1))(x, ind)
        expected = mx.array([[2, 2], [1, 1]])

        self.assertTrue(mx.array_equal(grad_x, expected))
        self.assertTrue(mx.array_equal(grad_ind, mx.zeros(ind.shape)))

    def test_setitem(self):
        a = mx.array(0)
        a[None] = 1
        self.assertEqual(a.item(), 1)

        a = mx.array([1, 2, 3])
        a[0] = 2
        self.assertEqual(a.tolist(), [2, 2, 3])

        a[-1] = 2
        self.assertEqual(a.tolist(), [2, 2, 2])

        a[np.int64(1)] = 9
        self.assertEqual(a.tolist(), [2, 9, 2])

        a[0] = mx.array([[[1]]])
        self.assertEqual(a.tolist(), [1, 9, 2])

        a[:] = 0
        self.assertEqual(a.tolist(), [0, 0, 0])

        a[None] = 1
        self.assertEqual(a.tolist(), [1, 1, 1])

        a[0:1] = 2
        self.assertEqual(a.tolist(), [2, 1, 1])

        a[0:2] = 3
        self.assertEqual(a.tolist(), [3, 3, 1])

        # Assigning through a bare Ellipsis, like a[:] and a[(...,)]
        e = mx.zeros((2, 3), mx.int32)
        e[...] = 5
        self.assertEqual(e.tolist(), [[5, 5, 5], [5, 5, 5]])

        # Broadcasting an array update through Ellipsis
        e[...] = mx.array([1, 2, 3])
        self.assertEqual(e.tolist(), [[1, 2, 3], [1, 2, 3]])

        e[...] = mx.zeros((2, 3), mx.int32)
        self.assertEqual(e.tolist(), [[0, 0, 0], [0, 0, 0]])

        # Leading singleton dimensions of the update are squeezed
        e[...] = mx.array([[[1, 2, 3], [4, 5, 6]]])
        self.assertEqual(e.tolist(), [[1, 2, 3], [4, 5, 6]])

        # The target keeps its leading dimension of size 1
        h = mx.zeros((1, 3), mx.int32)
        h[...] = mx.array([[[1, 2, 3]]])
        self.assertEqual(h.tolist(), [[1, 2, 3]])

        # a[...] assigns the same values as a[(...,)]
        f = mx.zeros((3,), mx.int32)
        g = mx.zeros((3,), mx.int32)
        f[...] = mx.array([[1, 2, 3]])
        g[(...,)] = mx.array([[1, 2, 3]])
        self.assertEqual(f.tolist(), [1, 2, 3])
        self.assertEqual(f.tolist(), g.tolist())

        # Scalar array
        e = mx.array(0)
        e[...] = 7
        self.assertEqual(e.item(), 7)

        e[...] = mx.array([[9]])
        self.assertEqual(e.tolist(), 9)

        # Shapes that cannot broadcast are still rejected
        e = mx.zeros((2, 3), mx.int32)
        with self.assertRaises(ValueError):
            e[...] = mx.array([1, 2])

        # The squeeze stops at the first dimension that is not 1
        with self.assertRaises(ValueError):
            e[...] = mx.zeros((2, 1, 3), mx.int32)

        # A squeezed update that still does not broadcast is rejected
        with self.assertRaises(ValueError):
            e[...] = mx.zeros((1, 4), mx.int32)

        a[0:3] = 4
        self.assertEqual(a.tolist(), [4, 4, 4])

        a[0:1] = mx.array(0)
        self.assertEqual(a.tolist(), [0, 4, 4])

        a[0:1] = mx.array([1])
        self.assertEqual(a.tolist(), [1, 4, 4])

        # Regression test: a negative integer index after a None
        # (newaxis) used to be normalized against the wrong axis size,
        # silently writing nothing instead of updating the last row.
        b = mx.zeros((3, 4))
        b[None, -1] = 9
        self.assertEqual(b.tolist(), [[0, 0, 0, 0], [0, 0, 0, 0], [9, 9, 9, 9]])

        with self.assertRaises(ValueError):
            a[0:1] = mx.array([2, 3])

        a[0:2] = mx.array([2, 2])
        self.assertEqual(a.tolist(), [2, 2, 4])

        a[:] = mx.array([[[[1, 1, 1]]]])
        self.assertEqual(a.tolist(), [1, 1, 1])

        # Array slices
        def check_slices(arr_np, update_np, *idx_np):
            arr_mlx = mx.array(arr_np)
            update_mlx = mx.array(update_np)
            idx_mlx = [
                mx.array(idx) if isinstance(idx, np.ndarray) else idx for idx in idx_np
            ]
            if len(idx_np) > 1:
                idx_np = tuple(idx_np)
                idx_mlx = tuple(idx_mlx)
            else:
                idx_np = idx_np[0]
                idx_mlx = idx_mlx[0]
            arr_np[idx_np] = update_np
            arr_mlx[idx_mlx] = update_mlx
            self.assertTrue(np.array_equal(arr_np, arr_mlx))

        check_slices(np.zeros((3, 3)), 1, 0)
        check_slices(np.zeros((3, 3)), 1, -1)
        check_slices(np.zeros((3, 3)), 1, slice(0, 2))
        check_slices(np.zeros((3, 3)), np.array([[0, 1, 2], [3, 4, 5]]), slice(0, 2))

        with self.assertRaises(ValueError):
            a = mx.array(0)
            a[0] = mx.array(1)

        check_slices(np.zeros((3, 3)), 1, np.array([0, 1, 2]))
        check_slices(np.zeros((3, 3)), np.array(3), np.array([0, 1, 2]))
        check_slices(np.zeros((3, 3)), np.array([3]), np.array([0, 1, 2]))
        check_slices(np.zeros((3, 3)), np.array([3]), np.array([0, 1]))
        check_slices(np.zeros((3, 2)), np.array([[3, 3], [4, 4]]), np.array([0, 1]))
        check_slices(np.zeros((3, 2)), np.array([[3, 3], [4, 4]]), np.array([0, 1]))
        check_slices(
            np.zeros((3, 2)), np.array([[3, 3], [4, 4], [5, 5]]), np.array([0, 2, 1])
        )

        # Multiple slices
        a = mx.array(0)
        a[None, None] = 1
        self.assertEqual(a.item(), 1)

        a[None, None] = mx.array(2)
        self.assertEqual(a.item(), 2)

        a[None, None] = mx.array([[[3]]])
        self.assertEqual(a.item(), 3)

        a[()] = 4
        self.assertEqual(a.item(), 4)

        a_np = np.zeros((2, 3, 4, 5))
        check_slices(a_np, 1, np.array([0, 0]), slice(0, 2), slice(0, 3), 4)
        check_slices(
            a_np,
            np.arange(10).reshape(2, 5),
            np.array([0, 0]),
            np.array([0, 1]),
            np.array([2, 3]),
        )
        check_slices(
            a_np,
            np.array([[3], [4]]),
            np.array([0, 0]),
            np.array([0, 1]),
            np.array([2, 3]),
        )
        check_slices(
            a_np, np.arange(5), np.array([0, 0]), np.array([0, 1]), np.array([2, 3])
        )
        check_slices(np.zeros(5), np.arange(2), None, None, np.array([2, 3]))
        check_slices(
            np.zeros((4, 3, 4)),
            np.arange(3),
            np.array([2, 3]),
            slice(0, 3),
            np.array([2, 3]),
        )

        with self.assertRaises(ValueError):
            a = mx.zeros((4, 3, 4))
            a[mx.array([2, 3]), None, mx.array([2, 3])] = mx.arange(2)

        with self.assertRaises(ValueError):
            a = mx.zeros((4, 3, 4))
            a[mx.array([2, 3]), None, mx.array([2, 3])] = mx.arange(3)

        check_slices(np.zeros((4, 3, 4)), 1, np.array([2, 3]), None, np.array([2, 1]))
        check_slices(
            np.zeros((4, 3, 4)), np.arange(4), np.array([2, 3]), None, np.array([2, 1])
        )
        check_slices(
            np.zeros((4, 3, 4)),
            np.arange(2 * 4).reshape(2, 1, 4),
            np.array([2, 3]),
            None,
            np.array([2, 1]),
        )

        check_slices(np.zeros((4, 4)), 1, slice(0, 2), slice(0, 2))
        check_slices(np.zeros((4, 4)), np.arange(2), slice(0, 2), slice(0, 2))
        check_slices(
            np.zeros((4, 4)), np.arange(2).reshape(2, 1), slice(0, 2), slice(0, 2)
        )
        check_slices(
            np.zeros((4, 4)), np.arange(4).reshape(2, 2), slice(0, 2), slice(0, 2)
        )

        with self.assertRaises(ValueError):
            a = mx.zeros((2, 2, 2))
            a[..., ...] = 1

        with self.assertRaises(ValueError):
            a = mx.zeros((2, 2, 2, 2, 2))
            a[0, ..., 0, ..., 0] = 1

        with self.assertRaises(ValueError):
            a = mx.zeros((2, 2))
            a[0, 0, 0] = 1

        with self.assertRaises(ValueError):
            a = mx.zeros((5, 4, 3))
            a[:, 0] = mx.ones((5, 1, 3))

        check_slices(np.zeros((2, 2, 2, 2)), 1, None, Ellipsis, None)
        check_slices(
            np.zeros((2, 2, 2, 2)), 1, np.array([0, 1]), Ellipsis, np.array([0, 1])
        )
        check_slices(
            np.zeros((2, 2, 2, 2)),
            np.arange(2 * 2 * 2).reshape(2, 2, 2),
            np.array([0, 1]),
            Ellipsis,
            np.array([0, 1]),
        )

        # Check slice assign with negative indices works
        a = mx.zeros((5, 5), mx.int32)
        a[2:-2, 2:-2] = 4
        self.assertEqual(a[2, 2].item(), 4)

        # Check slice array slice
        check_slices(
            np.zeros((5, 4, 4)),
            np.arange(4 * 2 * 3).reshape(4, 2, 3),
            slice(0, 4),
            np.array([1, 3]),
            slice(None, -1),
        )
        check_slices(
            np.zeros((5, 4, 4)),
            np.arange(4 * 2 * 2).reshape(4, 2, 2),
            slice(0, 4),
            np.array([1, 3]),
            slice(0, 4, 2),
        )

        check_slices(
            np.zeros((1, 10, 4)),
            np.arange(2 * 4).reshape(1, 2, 4),
            slice(None, None, None),
            np.array([1, 3]),
        )

        check_slices(
            np.zeros((3, 4, 5, 3)),
            np.arange(2 * 4 * 3 * 3).reshape(2, 4, 3, 3),
            np.array([2, 1]),
            slice(None, None, None),
            slice(None, None, 2),
            slice(None, None, None),
        )

        check_slices(
            np.zeros((3, 4, 5, 3)),
            np.arange(2 * 4 * 3 * 3).reshape(2, 4, 3, 3),
            np.array([2, 1]),
            slice(None, None, None),
            slice(None, None, 2),
        )

        check_slices(np.zeros((5, 4, 3)), np.ones((5, 3)), slice(None), 0)

        check_slices(np.zeros((5, 4, 3)), np.ones((5, 1, 3)), slice(None), slice(0, 1))
        check_slices(
            np.ones((3, 4, 4, 4)), np.zeros((4, 4)), 0, slice(0, 4), 3, slice(0, 4)
        )

        x = mx.zeros((2, 3, 4, 5, 3))
        x[..., 0] = 1.0
        self.assertTrue(mx.array_equal(x[..., 0], mx.ones((2, 3, 4, 5))))

        x = mx.zeros((2, 3, 4, 5, 3))
        x[:, 0] = 1.0
        self.assertTrue(mx.array_equal(x[:, 0], mx.ones((2, 4, 5, 3))))

        x = mx.zeros((2, 2, 2, 2, 2, 2))
        x[0, 0] = 1
        self.assertTrue(mx.array_equal(x[0, 0], mx.ones((2, 2, 2, 2))))

        a = mx.zeros((2, 2, 2))
        with self.assertRaises(ValueError):
            a[:, None, :] = mx.ones((2, 2, 2))

        # Ok, doesn't throw
        a[:, None, :] = mx.ones((2, 1, 2, 2))
        a[:, None, :] = mx.ones((2, 2))
        a[:, None, 0] = mx.ones((2,))
        a[:, None, 0] = mx.ones((1, 2))

    def test_setitem_scalar_and_array_index(self):
        # Ints next to arrays are advanced indices, as in NumPy
        a1 = np.array([0, 2])
        a2 = np.array([[1], [3]])
        cases = [
            (1, slice(0, 2), a1),
            (-1, slice(None), a2),
            (slice(0, 2), a1, slice(None), 1),
            (slice(0, 2), 1, None, a2),
            (a2, slice(None), 1, None),
            (None, a1, slice(None), -2),
            (a1, slice(None, None, 2), 1),
            (1, slice(None, None, -1), a1, 2),
            (a1, slice(1, None), a2),
            (a1, slice(0, 2), 0, slice(None)),
            (1, slice(None), a1, slice(1, 3)),
            (a1, slice(None), a2, slice(None)),
            (1, a1, slice(None)),
            (slice(None), 1, a1),
            (a1, 1, slice(None, None, 2)),
            (a1, None, slice(None)),
            (slice(0, 2), a1, None),
            (np.int64(1), slice(None), a1),
        ]
        base = np.arange(4 * 5 * 6 * 7, dtype=np.float32).reshape(4, 5, 6, 7)
        for idx_np in cases:
            idx_mx = tuple(
                mx.array(i) if isinstance(i, np.ndarray) else i for i in idx_np
            )
            with self.subTest(idx=idx_np):
                expected = base[idx_np]
                self.assertTrue(np.array_equal(mx.array(base)[idx_mx], expected))

                val = np.arange(expected.size, dtype=np.float32) + 1000
                val = val.reshape(expected.shape)

                a_np = base.copy()
                a_np[idx_np] = val
                a_mx = mx.array(base)
                a_mx[idx_mx] = mx.array(val)
                self.assertTrue(np.array_equal(a_mx, a_np))

                a_np = base.copy()
                a_np[idx_np] += val
                a_mx = mx.array(base).at[idx_mx].add(mx.array(val))
                self.assertTrue(np.array_equal(a_mx, a_np))

    def test_array_at(self):
        a = mx.array(1)
        with self.assertRaises(ValueError):
            a.at.add(1)

        a = a.at[None].add(1)
        self.assertEqual(a.item(), 2)

        a = mx.array([0, 1, 2])
        a = a.at[1].add(2)
        self.assertEqual(a.tolist(), [0, 3, 2])

        a = a.at[mx.array([0, 0, 0, 0])].add(1)
        self.assertEqual(a.tolist(), [4, 3, 2])

        a = mx.zeros((10, 10))
        a = a.at[0].add(mx.arange(10))
        self.assertEqual(a[0].tolist(), list(range(10)))

        a = mx.zeros((10, 10))
        index_x = mx.array([0, 2, 3, 7])
        index_y = mx.array([3, 3, 1, 2])
        u = mx.random.uniform(shape=(4,))
        a = a.at[index_x, index_y].add(u)
        self.assertTrue(mx.allclose(a.sum(), u.sum()))
        self.assertEqualArray(a.sum(), u.sum(), atol=1e-6, rtol=1e-5)
        self.assertEqual(a[index_x, index_y].tolist(), u.tolist())

        # Test all array.at ops
        a = mx.random.uniform(shape=(10, 5, 2))
        idx_x = mx.array([0, 4])
        update = mx.ones((2, 5))
        a[idx_x, :, 0] = 0
        a = a.at[idx_x, :, 0].add(update)
        self.assertEqualArray(a[idx_x, :, 0], update)
        a = a.at[idx_x, :, 0].subtract(update)
        self.assertEqualArray(a[idx_x, :, 0], mx.zeros_like(update))
        a = a.at[idx_x, :, 0].add(2 * update)
        self.assertEqualArray(a[idx_x, :, 0], 2 * update)
        a = a.at[idx_x, :, 0].multiply(2 * update)
        self.assertEqualArray(a[idx_x, :, 0], 4 * update)
        a = a.at[idx_x, :, 0].divide(3 * update)
        self.assertEqualArray(a[idx_x, :, 0], (4 / 3) * update)
        a[idx_x, :, 0] = 5
        update = mx.arange(10).reshape(2, 5)
        a = a.at[idx_x, :, 0].maximum(update)
        self.assertEqualArray(a[idx_x, :, 0], mx.maximum(a[idx_x, :, 0], update))
        a[idx_x, :, 0] = 5
        a = a.at[idx_x, :, 0].minimum(update)
        self.assertEqualArray(a[idx_x, :, 0], mx.minimum(a[idx_x, :, 0], update))

        update = mx.array([1.0, 2.0])[None, None, None]
        src = mx.array([1.0, 2.0])[None, :]
        src = src.at[0:1].add(update)
        self.assertTrue(mx.array_equal(src, mx.array([[2.0, 4.0]])))

        # Test all array.at ops with slice-only indices
        a = mx.random.uniform(shape=(10, 5, 2))
        update = mx.ones((2, 5))
        a[1:3, :, 0] = 0
        a = a.at[1:3, :, 0].add(update)
        self.assertEqualArray(a[1:3, :, 0], update)
        a = a.at[1:3, :, 0].subtract(update)
        self.assertEqualArray(a[1:3, :, 0], mx.zeros_like(update))
        a = a.at[1:3, :, 0].add(2 * update)
        self.assertEqualArray(a[1:3, :, 0], 2 * update)
        a = a.at[1:3, :, 0].multiply(2 * update)
        self.assertEqualArray(a[1:3, :, 0], 4 * update)
        a = a.at[1:3, :, 0].divide(3 * update)
        self.assertEqualArray(a[1:3, :, 0], (4 / 3) * update)
        a[1:3, :, 0] = 5
        update = mx.arange(10).reshape(2, 5)
        a = a.at[1:3, :, 0].maximum(update)
        self.assertEqualArray(a[1:3, :, 0], mx.maximum(a[1:3, :, 0], update))
        a[1:3, :, 0] = 5
        a = a.at[1:3, :, 0].minimum(update)
        self.assertEqualArray(a[1:3, :, 0], mx.minimum(a[1:3, :, 0], update))

        # Indices and updates with negative strides
        idx = mx.array([0, 1, 2, 3])
        upd = mx.array([1.0, 2.0, 3.0, 4.0])
        expected = [4.0, 3.0, 2.0, 1.0]
        self.assertEqual(mx.zeros(4).at[idx[::-1]].add(upd).tolist(), expected)
        self.assertEqual(mx.zeros(4).at[idx].add(upd[::-1]).tolist(), expected)

    def test_array_at_add_rows_half(self):
        idx = mx.array([0, 2, 2, 5, -1, 0])
        for dtype, atol in ((mx.float16, 1e-2), (mx.bfloat16, 1e-1)):
            # Rows of part of a block, of several loop steps, of odd width, and
            # updates that are offset by one element or reversed.
            upds = [mx.random.normal((6, w)).astype(dtype) for w in (64, 66, 1026, 7)]
            flat = mx.random.normal((6 * 64 + 1,)).astype(dtype)
            upds += [flat[1:].reshape(6, 64), upds[0][::-1]]
            for upd in upds:
                a = mx.random.normal((8, upd.shape[1])).astype(dtype)
                out = a.at[idx].add(upd).astype(mx.float32)
                expected = a.astype(mx.float32).at[idx].add(upd.astype(mx.float32))
                self.assertTrue(mx.allclose(out, expected, atol=atol))

            # Many blocks add to the same rows (2-D uint32 indices), and a wide
            # row is split over blocks. The sums of ones are exact.
            ones_idx = mx.array([0, 3] * 128, mx.uint32).reshape(16, 16)
            out = mx.zeros((4, 130), dtype)
            out = out.at[ones_idx].add(mx.ones((16, 16, 130), dtype))
            expected = mx.array([[128], [0], [0], [128]], dtype)
            self.assertTrue(mx.array_equal(out, mx.broadcast_to(expected, out.shape)))
            out = mx.zeros((2, 64, 1024), dtype)
            out = out.at[mx.array([1, 1, 1, 1])].add(mx.ones((4, 64, 1024), dtype))
            expected = mx.array([0, 4], dtype).reshape(2, 1, 1)
            self.assertTrue(mx.array_equal(out, mx.broadcast_to(expected, out.shape)))

    @unittest.skipIf(not mx.is_available(mx.gpu), "No GPU available")
    def test_array_at_complex_add_gpu(self):
        n = 4096
        base = [1 + 10j, 2 + 20j, 3 + 30j, 4 + 40j]

        with mx.stream(mx.gpu):
            a = mx.array(base, dtype=mx.complex64)
            update_indices = mx.full((n,), 3, dtype=mx.int32)
            updates = mx.full((n,), 1 + 3j, dtype=mx.complex64)
            out = a.at[update_indices].add(updates)
            mx.eval(out)

            indices = mx.array([1, 1, 3])
            x = mx.array([1 + 0j, 3 + 4j, 6 + 8j, 5 + 12j], dtype=mx.complex64)

            def loss(z):
                return mx.square(mx.abs(z[indices])).sum()

            _, gradient = mx.value_and_grad(loss)(x)
            mx.eval(gradient)

        expected = base.copy()
        expected[-1] += n * (1 + 3j)
        self.assertEqual(out.tolist(), expected)
        np.testing.assert_allclose(
            np.array(gradient),
            np.array([0, 12 + 16j, 0, 10 + 24j], dtype=np.complex64),
            rtol=0,
            atol=1e-5,
        )

    def test_array_at_slice_update_extensive(self):
        # Test with transposed inputs
        a = mx.zeros((4, 5))
        update = mx.ones((5, 2)).T  # Shape (2, 5)
        a = a.at[1:3, :].add(update)
        self.assertEqualArray(a[1:3, :], update)

        # Test with transposed updates on transposed slice
        a = mx.zeros((5, 4))
        update = mx.ones((2, 5))
        a = a.at[:, 1:3].add(update.T)
        self.assertEqualArray(a[:, 1:3], update.T)

        # Test with slice of another array as update
        source = mx.arange(20, dtype=mx.float32).reshape(4, 5)
        a = mx.zeros((4, 5))
        update = source[1:3, :]  # Shape (2, 5)
        a = a.at[0:2, :].add(update)
        self.assertEqualArray(a[0:2, :], source[1:3, :])

        # Test with both input and update being slices
        source = mx.arange(30, dtype=mx.float32).reshape(5, 6)
        a = mx.zeros((5, 6))
        a = a.at[1:4, 1:5].add(source[0:3, 0:4])
        self.assertEqualArray(a[1:4, 1:5], source[0:3, 0:4])

        # Test with transposed slice of another array
        source = mx.arange(20, dtype=mx.float32).reshape(4, 5)
        a = mx.zeros((5, 4))
        update = source[1:3, :].T  # Shape (5, 2)
        a = a.at[:, 1:3].add(update)
        self.assertEqualArray(a[:, 1:3], update)

        # Test with negative indexing in slices
        a = mx.zeros((5, 5))
        update = mx.ones((2, 5))
        a = a.at[-3:-1, :].add(update)
        self.assertEqualArray(a[-3:-1, :], update)

        # Test with strided slices
        a = mx.zeros((6, 6))
        update = mx.ones((2, 3))
        a = a.at[1:5:2, 0:6:2].add(update)
        self.assertEqualArray(a[1:5:2, 0:6:2], update)

        # Test with slice of transposed array
        source = mx.arange(20, dtype=mx.float32).reshape(4, 5)
        a = mx.zeros((5, 4))
        update = source.T[:, 1:3]  # Shape (5, 2)
        a = a.at[:, 1:3].add(update)
        self.assertEqualArray(a[:, 1:3], update)

        # Test with 3D arrays and transposed updates
        a = mx.zeros((3, 4, 5))
        update = mx.ones((4, 3, 5)).transpose(1, 0, 2)  # Shape (3, 4, 5)
        a = a.at[:, :, :].add(update)
        self.assertEqualArray(a, update)

        # Test with slice of 3D array
        source = mx.arange(60, dtype=mx.float32).reshape(3, 4, 5)
        a = mx.zeros((3, 4, 5))
        update = source[0:2, :, :]
        a = a.at[1:3, :, :].add(update)
        self.assertEqualArray(a[1:3, :, :], source[0:2, :, :])

        # Test with mixed slice and index
        a = mx.zeros((4, 5, 6))
        update = mx.ones((2, 6))
        a = a.at[1:3, 2, :].add(update)
        self.assertEqualArray(a[1:3, 2, :], update)

        # Test with update from strided slice
        source = mx.arange(60, dtype=mx.float32).reshape(3, 4, 5)
        a = mx.zeros((3, 2, 5))
        update = source[:, ::2, :]  # Shape (3, 2, 5)
        a = a.at[:, :, :].add(update)
        self.assertEqualArray(a, update)

    def test_slice_update_contiguous_2d(self):
        for shape in [(32, 32), (64, 64), (17, 33), (128, 128)]:
            for upd_shape in [(16, 16), (8, 8), (4, 4)]:
                if upd_shape[0] > shape[0] or upd_shape[1] > shape[1]:
                    continue
                y = mx.zeros(shape)
                x = mx.random.normal(upd_shape)
                z = y.at[: upd_shape[0], : upd_shape[1]].add(x)
                diff = z[: upd_shape[0], : upd_shape[1]] - x
                self.assertTrue(mx.allclose(diff, mx.zeros_like(diff)))

        # Test non-zero offset slice update
        y = mx.zeros((32, 32))
        x = mx.random.normal((16, 16))
        z = y.at[16:, 16:].add(x)
        self.assertTrue(mx.allclose(z[16:, 16:] - x, mx.zeros_like(x)))

        # Test with size divisible by 4, 2, and odd
        for cols in [32, 18, 15]:
            y = mx.zeros((32, cols))
            x = mx.random.normal((16, cols))
            z = y.at[:16, :].add(x)
            self.assertTrue(mx.allclose(z[:16, :] - x, mx.zeros_like(x)))

    def test_slice_negative_step(self):
        a_np = np.arange(20)
        a_mx = mx.array(a_np)

        # Basic negative slice
        b_np = a_np[::-1]
        b_mx = a_mx[::-1]
        self.assertTrue(np.array_equal(b_np, b_mx))

        # Bounds negative slice
        b_np = a_np[-3:3:-1]
        b_mx = a_mx[-3:3:-1]
        self.assertTrue(np.array_equal(b_np, b_mx))

        # Bounds negative slice
        b_np = a_np[25:-50:-1]
        b_mx = a_mx[25:-50:-1]
        self.assertTrue(np.array_equal(b_np, b_mx))

        # Jumping negative slice
        b_np = a_np[::-3]
        b_mx = a_mx[::-3]
        self.assertTrue(np.array_equal(b_np, b_mx))

        # Bounds and negative slice
        b_np = a_np[-3:3:-3]
        b_mx = a_mx[-3:3:-3]
        self.assertTrue(np.array_equal(b_np, b_mx))

        # Bounds and negative slice
        b_np = a_np[25:-50:-3]
        b_mx = a_mx[25:-50:-3]
        self.assertTrue(np.array_equal(b_np, b_mx))

        # Negative slice and ascending bounds
        b_np = a_np[0:20:-3]
        b_mx = a_mx[0:20:-3]
        self.assertTrue(np.array_equal(b_np, b_mx))

        # Multi-dim negative slices
        a_np = np.arange(3 * 6 * 4).reshape(3, 6, 4)
        a_mx = mx.array(a_np)

        # Flip each dim
        b_np = a_np[..., ::-1]
        b_mx = a_mx[..., ::-1]
        self.assertTrue(np.array_equal(b_np, b_mx))

        b_np = a_np[:, ::-1, :]
        b_mx = a_mx[:, ::-1, :]
        self.assertTrue(np.array_equal(b_np, b_mx))

        b_np = a_np[::-1, ...]
        b_mx = a_mx[::-1, ...]
        self.assertTrue(np.array_equal(b_np, b_mx))

        # Flip pairs of dims
        b_np = a_np[::-1, 1:5:2, ::-2]
        b_mx = a_mx[::-1, 1:5:2, ::-2]
        self.assertTrue(np.array_equal(b_np, b_mx))

        b_np = a_np[::-1, ::-2, 1:5:2]
        b_mx = a_mx[::-1, ::-2, 1:5:2]
        self.assertTrue(np.array_equal(b_np, b_mx))

        # Flip all dims
        b_np = a_np[::-1, ::-3, ::-2]
        b_mx = a_mx[::-1, ::-3, ::-2]
        self.assertTrue(np.array_equal(b_np, b_mx))

    def test_slice_bounds_with_array_index(self):
        # Out-of-range slice bounds must be clamped the same way NumPy clamps
        # them when the slice is combined with an array index.
        a_np = np.arange(20, dtype=np.int32).reshape(4, 5)
        a_mx = mx.array(a_np)
        idx_np = np.array([0, 1])
        idx_mx = mx.array([0, 1], dtype=mx.uint32)

        bounds = [None, -100, -6, -4, -1, 0, 1, 3, 4, 6, 100]
        steps = [None, 1, 2, 3, -1, -2, -3]

        for start in bounds:
            for stop in bounds:
                for step in steps:
                    s = slice(start, stop, step)
                    with self.subTest(start=start, stop=stop, step=step):
                        self.assertTrue(
                            np.array_equal(a_np[s, idx_np], a_mx[s, idx_mx])
                        )

                        # Same clamping applies when assigning through the slice
                        u_np = a_np.copy()
                        u_mx = mx.array(a_np)
                        u_np[s, idx_np] = 0
                        u_mx[s, idx_mx] = 0
                        self.assertTrue(np.array_equal(u_np, u_mx))

    def test_api(self):
        x = mx.array(np.random.rand(10, 10, 10))
        ops = [
            ("reshape", (100, -1)),
            "square",
            "sqrt",
            "rsqrt",
            "reciprocal",
            "exp",
            "log",
            "sin",
            "cos",
            "log1p",
            "abs",
            "log10",
            "log2",
            "conj",
            ("all", 1),
            ("any", 1),
            ("transpose", (0, 2, 1)),
            ("sum", 1),
            ("prod", 1),
            ("min", 1),
            ("max", 1),
            ("logcumsumexp", 1),
            ("logsumexp", 1),
            ("mean", 1),
            ("var", 1),
            ("argmin", 1),
            ("argmax", 1),
            ("cummax", 1),
            ("cummin", 1),
            ("cumprod", 1),
            ("cumsum", 1),
            ("diagonal", 0, 0, 1),
            ("flatten", 0, -1),
            ("moveaxis", 1, 2),
            ("round", 2),
            ("std", 1, True, 0),
            ("swapaxes", 1, 2),
        ]
        for op in ops:
            if isinstance(op, tuple):
                op, *args = op
            else:
                args = tuple()
            y1 = getattr(mx, op)(x, *args)
            y2 = getattr(x, op)(*args)
            self.assertEqual(y1.dtype, y2.dtype)
            self.assertEqual(y1.shape, y2.shape)
            self.assertTrue(mx.array_equal(y1, y2))

        y1 = mx.split(x, 2)
        y2 = x.split(2)
        self.assertEqual(len(y1), 2)
        self.assertEqual(len(y1), len(y2))
        self.assertTrue(mx.array_equal(y1[0], y2[0]))
        self.assertTrue(mx.array_equal(y1[1], y2[1]))
        x = mx.array(np.random.rand(10, 10, 1))
        y1 = mx.squeeze(x, axis=2)
        y2 = x.squeeze(axis=2)
        self.assertEqual(y1.shape, y2.shape)
        self.assertTrue(mx.array_equal(y1, y2))

    def test_memoryless_copy(self):
        a_mx = mx.ones((2, 2))
        b_mx = mx.broadcast_to(a_mx, (5, 2, 2))

        # Make np arrays without copy
        a_np = np.array(a_mx, copy=False)
        b_np = np.array(b_mx, copy=False)

        # Check that we get read-only array that does not own the underlying data
        self.assertFalse(a_np.flags.owndata)
        self.assertTrue(a_np.flags.writeable)

        # Check contents
        self.assertTrue(np.array_equal(np.ones((2, 2), dtype=np.float32), a_np))
        self.assertTrue(np.array_equal(np.ones((5, 2, 2), dtype=np.float32), b_np))

        # Check strides
        self.assertSequenceEqual(b_np.strides, (0, 8, 4))

    def test_np_array_conversion_copies_by_default(self):
        a_mx = mx.ones((2, 2))
        a_np = np.array(a_mx)
        self.assertTrue(a_np.flags.owndata)
        self.assertTrue(a_np.flags.writeable)

    def test_buffer_protocol(self):
        dtypes_list = [
            (mx.bool_, np.bool_, None),
            (mx.uint8, np.uint8, np.iinfo),
            (mx.uint16, np.uint16, np.iinfo),
            (mx.uint32, np.uint32, np.iinfo),
            (mx.uint64, np.uint64, np.iinfo),
            (mx.int8, np.int8, np.iinfo),
            (mx.int16, np.int16, np.iinfo),
            (mx.int32, np.int32, np.iinfo),
            (mx.int64, np.int64, np.iinfo),
            (mx.float16, np.float16, np.finfo),
            (mx.float32, np.float32, np.finfo),
            (mx.complex64, np.complex64, np.finfo),
        ]

        for mlx_dtype, np_dtype, info_fn in dtypes_list:
            a_np = np.random.uniform(low=0, high=100, size=(3, 4)).astype(np_dtype)
            if info_fn is not None:
                info = info_fn(np_dtype)
                a_np[0, 0] = info.min
                a_np[0, 1] = info.max
            a_mx = mx.array(a_np)
            for f in [lambda x: x, lambda x: x.T]:
                mv_mx = memoryview(f(a_mx))
                mv_np = memoryview(f(a_np))
                self.assertEqual(mv_mx.strides, mv_np.strides, f"{mlx_dtype}{np_dtype}")
                self.assertEqual(mv_mx.shape, mv_np.shape, f"{mlx_dtype}{np_dtype}")
                # correct buffer format for 8 byte (unsigned) 'long long' is Q/q, see
                # https://docs.python.org/3.10/library/struct.html#format-characters
                # numpy returns L/l, as 'long' is equivalent to 'long long' on 64bit
                # machines, so q and l are equivalent
                # see https://github.com/pybind/pybind11/issues/1908
                if np_dtype == np.uint64:
                    self.assertEqual(mv_mx.format, "Q", f"{mlx_dtype}{np_dtype}")
                elif np_dtype == np.int64:
                    self.assertEqual(mv_mx.format, "q", f"{mlx_dtype}{np_dtype}")
                # for windows long is 32bit and numpy returns L/l.
                elif np_dtype == np.uint32 and platform.system() == "Windows":
                    self.assertEqual(mv_mx.format, "I", f"{mlx_dtype}{np_dtype}")
                elif np_dtype == np.int32 and platform.system() == "Windows":
                    self.assertEqual(mv_mx.format, "i", f"{mlx_dtype}{np_dtype}")
                else:
                    self.assertEqual(
                        mv_mx.format, mv_np.format, f"{mlx_dtype}{np_dtype}"
                    )
                self.assertFalse(mv_mx.readonly)
                back_to_npy = np.array(mv_mx, copy=False)
                self.assertEqualArray(
                    back_to_npy,
                    f(a_np),
                    atol=0,
                    rtol=0,
                )

        # extra test for bfloat16, which is not numpy convertible
        a_mx = mx.random.uniform(low=0, high=100, shape=(3, 4), dtype=mx.bfloat16)
        mv_mx = memoryview(a_mx)
        self.assertEqual(mv_mx.strides, (8, 2))
        self.assertEqual(mv_mx.shape, (3, 4))
        self.assertIn(mv_mx.format, "bfloat16")
        with self.assertRaises(ValueError) as cm:
            np.array(a_mx)
        self.assertIn("bfloat16", str(cm.exception))

        # Test buffer protocol with non-arrays ie bytes
        a = ord("a") * 257 + mx.arange(10).astype(mx.int16)
        ab = bytes(a)
        self.assertEqual(len(ab), 20)
        if sys.byteorder == "little":
            self.assertEqual(b"aaaaaaaaaa", ab[1::2])
            self.assertEqual(b"abcdefghij", ab[::2])
        else:
            self.assertEqual(b"aaaaaaaaaa", ab[::2])
            self.assertEqual(b"abcdefghij", ab[1::2])

        # Test bytes on non-contiguous arrays
        a = mx.arange(10, dtype=mx.uint8)
        self.assertEqual(bytes(a[::2]), b"\x00\x02\x04\x06\x08")
        self.assertEqual(bytes(a[::-1]), b"\x09\x08\x07\x06\x05\x04\x03\x02\x01\x00")
        b = mx.arange(6, dtype=mx.int32).reshape(2, 3).T
        self.assertEqual(bytes(b), np.array(b).tobytes())
        c = mx.broadcast_to(mx.array([1, 2], dtype=mx.uint8), (3, 2))
        self.assertEqual(bytes(c), np.array(c).tobytes())

    def test_buffer_protocol_ref_counting(self):
        a = mx.arange(3)
        wr = weakref.ref(a)
        self.assertIsNotNone(wr())
        mv = memoryview(a)
        a = None
        self.assertIsNotNone(wr())
        del mv
        self.assertIsNone(wr())

    def test_buffer_protocol_eval_error(self):
        # Errors from evaluating the array are raised instead of aborting
        a = mx.linalg.inv(mx.zeros((2, 2)), stream=mx.cpu)
        with self.assertRaises(RuntimeError):
            memoryview(a)

    def test_buffer_protocol_contiguity(self):
        a = mx.arange(16, dtype=mx.int32)
        self.assertEqual(zlib.crc32(a), zlib.crc32(np.array(a)))
        f = io.BytesIO()
        f.write(a)
        self.assertEqual(f.getvalue(), np.array(a).tobytes())

        non_contiguous = [
            a[::-1],
            a[::2],
            a.reshape(4, 4).T,
            mx.broadcast_to(mx.array([42], dtype=mx.int32), (256,)),
        ]
        for x in non_contiguous:
            with self.assertRaises(BufferError):
                zlib.crc32(x)
            with self.assertRaises(BufferError):
                io.BytesIO().write(x)
            self.assertEqual(memoryview(x).tolist(), x.tolist())

    def test_buffer_protocol_flags(self):
        class Py_buffer(ctypes.Structure):
            _fields_ = [
                ("buf", ctypes.c_void_p),
                ("obj", ctypes.py_object),
                ("len", ctypes.c_ssize_t),
                ("itemsize", ctypes.c_ssize_t),
                ("readonly", ctypes.c_int),
                ("ndim", ctypes.c_int),
                ("format", ctypes.c_char_p),
                ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
                ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
                ("suboffsets", ctypes.c_void_p),
                ("internal", ctypes.c_void_p),
            ]

        get_buffer = ctypes.PYFUNCTYPE(
            ctypes.c_int, ctypes.py_object, ctypes.c_void_p, ctypes.c_int
        )(("PyObject_GetBuffer", ctypes.pythonapi))
        release = ctypes.PYFUNCTYPE(None, ctypes.c_void_p)(
            ("PyBuffer_Release", ctypes.pythonapi)
        )

        def export(x, flags):
            view = Py_buffer()
            get_buffer(x, ctypes.byref(view), flags)
            ndim = view.ndim
            shape = [view.shape[i] for i in range(ndim)] if view.shape else None
            strides = [view.strides[i] for i in range(ndim)] if view.strides else None
            release(ctypes.byref(view))
            return ndim, shape, strides

        ND, STRIDES, C, F, ANY = 0x8, 0x18, 0x38, 0x58, 0x98
        a = mx.arange(6, dtype=mx.int32).reshape(2, 3)
        self.assertEqual(export(a, ND), (2, [2, 3], None))
        self.assertEqual(export(a, STRIDES), (2, [2, 3], [12, 4]))
        self.assertEqual(export(a, C), (2, [2, 3], [12, 4]))
        self.assertEqual(export(a, ANY), (2, [2, 3], [12, 4]))
        with self.assertRaises(BufferError):
            export(a, F)

        self.assertEqual(export(a.T, STRIDES), (2, [3, 2], [4, 12]))
        self.assertEqual(export(a.T, F), (2, [3, 2], [4, 12]))
        self.assertEqual(export(a.T, ANY), (2, [3, 2], [4, 12]))
        for flags in [ND, C]:
            with self.assertRaises(BufferError):
                export(a.T, flags)

        b = mx.arange(4, dtype=mx.int32)[::-1]
        self.assertEqual(export(b, STRIDES), (1, [4], [-4]))
        for flags in [0, ND, C, F, ANY]:
            with self.assertRaises(BufferError):
                export(b, flags)

    def test_buffer_protocol_keeps_data(self):
        a = mx.arange(4, dtype=mx.float32)
        mv = memoryview(a)
        a += 1
        mx.eval(a)
        self.assertEqual(mv.tolist(), [0, 1, 2, 3])
        self.assertEqual(a.tolist(), [1, 2, 3, 4])

        n = 1 << 20
        a = mx.arange(n, dtype=mx.float32)
        mv = memoryview(a)
        a += mx.zeros((2, n))
        mx.eval(a)
        b = mx.full((n,), 7.0)
        mx.eval(b)
        self.assertEqual(mv[:4].tolist(), [0, 1, 2, 3])
        mv[0] = 123
        self.assertEqual(b[0].item(), 7.0)

    def test_array_view_ref_counting(self):
        a = mx.arange(3)
        wr = weakref.ref(a)
        self.assertIsNotNone(wr())
        a_np = np.array(a, copy=False)
        a = None
        self.assertIsNotNone(wr())
        del a_np
        self.assertIsNone(wr())

    def test_create_from_buffer(self):
        x = mx.array(b"Hello")
        self.assertEqual(x.dtype, mx.uint8)
        self.assertEqual(x.tolist(), [72, 101, 108, 108, 111])

        x = mx.array(bytearray([1, 2, 3]))
        self.assertEqual(x.dtype, mx.uint8)
        self.assertEqual(x.tolist(), [1, 2, 3])

    @unittest.skipIf(not has_tf, "requires TensorFlow")
    def test_buffer_protocol_tf(self):
        dtypes_list = [
            (
                mx.bool_,
                tf.bool,
                np.bool_,
            ),
            (
                mx.uint8,
                tf.uint8,
                np.uint8,
            ),
            (
                mx.uint16,
                tf.uint16,
                np.uint16,
            ),
            (
                mx.uint32,
                tf.uint32,
                np.uint32,
            ),
            (mx.uint64, tf.uint64, np.uint64),
            (mx.int8, tf.int8, np.int8),
            (mx.int16, tf.int16, np.int16),
            (mx.int32, tf.int32, np.int32),
            (mx.int64, tf.int64, np.int64),
            (mx.float16, tf.float16, np.float16),
            (mx.float32, tf.float32, np.float32),
            (
                mx.complex64,
                tf.complex64,
                np.complex64,
            ),
        ]

        for mlx_dtype, tf_dtype, np_dtype in dtypes_list:
            a_np = np.random.uniform(low=0, high=100, size=(3, 4)).astype(np_dtype)
            a_tf = tf.constant(a_np, dtype=tf_dtype)
            a_mx = mx.array(np.array(a_tf))
            for f in [
                lambda x: x,
                lambda x: tf.transpose(x) if isinstance(x, tf.Tensor) else x.T,
            ]:
                mv_mx = memoryview(f(a_mx))
                mv_tf = memoryview(f(a_tf))
                if (mv_mx.c_contiguous and mv_tf.c_contiguous) or (
                    mv_mx.f_contiguous and mv_tf.f_contiguous
                ):
                    self.assertEqual(
                        mv_mx.strides, mv_tf.strides, f"{mlx_dtype}{tf_dtype}"
                    )
                self.assertEqual(mv_mx.shape, mv_tf.shape, f"{mlx_dtype}{tf_dtype}")
                self.assertFalse(mv_mx.readonly)
                back_to_npy = np.array(mv_mx)
                self.assertEqualArray(
                    back_to_npy,
                    f(a_tf),
                    atol=0,
                    rtol=0,
                )

    def test_logical_overloads(self):
        with self.assertRaises(ValueError):
            mx.array(1.0) & mx.array(1)
        with self.assertRaises(ValueError):
            mx.array(1.0) | mx.array(1)

        self.assertEqual((mx.array(True) & True).item(), True)
        self.assertEqual((mx.array(True) & False).item(), False)
        self.assertEqual((mx.array(True) | False).item(), True)
        self.assertEqual((mx.array(False) | False).item(), False)
        self.assertEqual((~mx.array(False)).item(), True)
        self.assertEqual((mx.array(False) ^ True).item(), True)

    def test_inplace(self):
        iops = [
            "__iadd__",
            "__isub__",
            "__imul__",
            "__ifloordiv__",
            "__imod__",
            "__ipow__",
            "__ixor__",
        ]

        for op in iops:
            a = mx.array([1, 2, 3])
            a_np = np.array(a)
            b = a
            b = getattr(a, op)(3)
            self.assertTrue(mx.array_equal(a, b))
            out_np = getattr(a_np, op)(3)
            self.assertTrue(np.array_equal(out_np, a))

        with self.assertRaises(ValueError):
            a = mx.array([1])
            a /= 1

        a = mx.array([2.0])
        b = a
        b /= 2
        self.assertEqual(b.item(), 1.0)
        self.assertEqual(b.item(), a.item())

        a = mx.array(True)
        b = a
        b &= False
        self.assertEqual(b.item(), False)
        self.assertEqual(b.item(), a.item())

        a = mx.array(False)
        b = a
        b |= True
        self.assertEqual(b.item(), True)
        self.assertEqual(b.item(), a.item())

        # In-place matmul on its own
        a = mx.array([[1.0, 2.0], [3.0, 4.0]])
        b = a
        b @= a
        self.assertTrue(mx.array_equal(a, b))

        a = mx.array(False)
        a ^= True
        self.assertEqual(a.item(), True)

    def test_inplace_preserves_ids(self):
        a = mx.array([1.0])
        orig_id = id(a)
        a += mx.array(2.0)
        self.assertEqual(id(a), orig_id)

        a[0] = 2.0
        self.assertEqual(id(a), orig_id)

        a -= mx.array(3.0)
        self.assertEqual(id(a), orig_id)

        a *= mx.array(3.0)
        self.assertEqual(id(a), orig_id)

    def test_load_from_pickled_np(self):
        a = np.array([1, 2, 3], dtype=np.int32)
        b = pickle.loads(pickle.dumps(a))
        self.assertTrue(mx.array_equal(mx.array(a), mx.array(b)))

        a = np.array([1.0, 2.0, 3.0], dtype=np.float16)
        b = pickle.loads(pickle.dumps(a))
        self.assertTrue(mx.array_equal(mx.array(a), mx.array(b)))

    def test_multi_output_leak(self):
        def fun():
            a = mx.zeros((2**20))
            mx.eval(a)
            b, c = mx.divmod(a, a)
            del b, c

        fun()
        mx.synchronize()
        peak_1 = mx.get_peak_memory()
        fun()
        mx.synchronize()
        peak_2 = mx.get_peak_memory()
        self.assertEqual(peak_1, peak_2)

        def fun():
            a = mx.array([1.0, 2.0, 3.0, 4.0])
            b, _ = mx.divmod(a, a)
            return mx.log(b)

        fun()
        mx.synchronize()
        peak_1 = mx.get_peak_memory()
        fun()
        mx.synchronize()
        peak_2 = mx.get_peak_memory()
        self.assertEqual(peak_1, peak_2)

    def test_add_numpy(self):
        x = mx.array(1)
        y = np.array(2, dtype=np.int32)
        z = x + y
        self.assertEqual(z.dtype, mx.int32)
        self.assertEqual(z.item(), 3)

    def test_dlpack(self):
        class CpuDLPack:
            def __init__(self, array):
                self.array = array

            def __dlpack_device__(self):
                return (1, 0)

            def __dlpack__(self, *args, **kwargs):
                kwargs["dl_device"] = (1, 0)
                return self.array.__dlpack__(*args, **kwargs)

        x = mx.array(1, dtype=mx.int32)
        y = np.from_dlpack(CpuDLPack(x))
        self.assertTrue(mx.array_equal(y, x))

        x = mx.array([[1.0, 2.0], [3.0, 4.0]])
        y = np.from_dlpack(CpuDLPack(x))
        self.assertTrue(mx.array_equal(y, x))

        x = mx.arange(16).reshape(4, 4)
        x = x[::2, ::2]
        y = np.from_dlpack(CpuDLPack(x))
        self.assertTrue(mx.array_equal(y, x))

    def test_from_dlpack_cpu(self):
        x = np.arange(3, dtype=np.float32)

        # copy=None may adopt the buffer or copy; either way the values match
        # the source at import time.
        y = mx.from_dlpack(x)
        self.assertEqual(y.tolist(), [0.0, 1.0, 2.0])

        # copy=True always copies, so later mutations of the source are not seen.
        y = mx.from_dlpack(x, copy=True)
        x += 10
        self.assertEqual(y.tolist(), [0.0, 1.0, 2.0])

        # copy=False adopts the buffer when possible and raises otherwise; it
        # must never silently copy.
        x = np.arange(3, dtype=np.float32)
        try:
            y = mx.from_dlpack(x, copy=False)
            x += 10
        except ValueError:
            pass
        else:
            self.assertEqual(y.tolist(), [10.0, 11.0, 12.0])

    def test_dlpack_cpu_dtype_mapping(self):
        class CpuDLPack:
            def __init__(self, array):
                self.array = array

            def __dlpack_device__(self):
                return (1, 0)

            def __dlpack__(self, *args, **kwargs):
                kwargs["dl_device"] = (1, 0)
                return self.array.__dlpack__(*args, **kwargs)

        dlpack_to_mlx = [
            (np.bool_, mx.bool_),
            (np.uint8, mx.uint8),
            (np.uint16, mx.uint16),
            (np.uint32, mx.uint32),
            (np.uint64, mx.uint64),
            (np.int8, mx.int8),
            (np.int16, mx.int16),
            (np.int32, mx.int32),
            (np.int64, mx.int64),
            (np.float16, mx.float16),
            (np.float32, mx.float32),
            (np.float64, mx.float32),
            (np.complex64, mx.complex64),
            (np.complex128, mx.complex64),
        ]
        for np_dtype, mlx_dtype in dlpack_to_mlx:
            with self.subTest(direction="import", dtype=np_dtype):
                x = np.ones(3, dtype=np_dtype)
                y = mx.from_dlpack(x)
                self.assertEqual(y.dtype, mlx_dtype)

        if torch is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                x = torch.ones(3, dtype=torch.complex32)
            with self.assertRaises(ValueError):
                mx.from_dlpack(x)

        mlx_to_dlpack = [
            (mx.bool_, np.bool_),
            (mx.uint8, np.uint8),
            (mx.uint16, np.uint16),
            (mx.uint32, np.uint32),
            (mx.uint64, np.uint64),
            (mx.int8, np.int8),
            (mx.int16, np.int16),
            (mx.int32, np.int32),
            (mx.int64, np.int64),
            (mx.float16, np.float16),
            (mx.float32, np.float32),
            (mx.complex64, np.complex64),
        ]
        for mlx_dtype, np_dtype in mlx_to_dlpack:
            with self.subTest(direction="export", dtype=mlx_dtype):
                x = mx.ones((3,), dtype=mlx_dtype)
                y = np.from_dlpack(CpuDLPack(x))
                self.assertEqual(y.dtype, np_dtype)

        if torch is not None and has_torch_mps:
            x = mx.ones((3,), dtype=mx.bfloat16)
            y = torch.from_dlpack(x)
            self.assertEqual(y.dtype, torch.bfloat16)

    def test_from_dlpack_cpu_strided(self):
        x = np.arange(12, dtype=np.float32).reshape(3, 4)
        view = x.T
        y = mx.from_dlpack(view)

        self.assertEqual(y.tolist(), view.tolist())
        self.assertFalse(memoryview(y).c_contiguous)
        self.assertEqual(memoryview(y).strides, view.strides)

        stepped = np.arange(20, dtype=np.int32)[2:10:2]
        y = mx.from_dlpack(stepped)
        self.assertEqual(y.tolist(), [2, 4, 6, 8])
        self.assertFalse(memoryview(y).c_contiguous)
        self.assertEqual(memoryview(y).strides, stepped.strides)

        broadcast = np.broadcast_to(np.array([7], dtype=np.int32), (3,))
        y = mx.from_dlpack(broadcast)
        self.assertEqual(y.tolist(), [7, 7, 7])
        self.assertFalse(memoryview(y).c_contiguous)
        self.assertEqual(memoryview(y).strides, broadcast.strides)

        negative_stride = np.arange(5, dtype=np.float32)[::-1]
        with self.assertRaises(ValueError):
            mx.from_dlpack(negative_stride)

    @unittest.skipUnless(mx.cuda.is_available(), "CUDA is required")
    def test_cuda_dlpack_round_trip(self):
        for shape in [(), (0, 3), (5,), (64, 128)]:
            for device in [mx.gpu, mx.cpu]:
                with self.subTest(shape=shape, device=device):
                    a = mx.full(shape, 3.0, stream=device)
                    expected = np.full(shape, 3.0).tolist()
                    self.assertEqual(a.__dlpack_device__(), (2, 0))
                    b = mx.from_dlpack(a, copy=False)
                    c = b + 1
                    self.assertEqual(a.tolist(), expected)
                    del a
                    self.assertEqual(b.tolist(), expected)
                    self.assertTrue(mx.array_equal(c, mx.full(shape, 4.0)))

        # A host read of one array does not change the other array.
        a = mx.arange(1 << 16)
        b = mx.from_dlpack(a)
        self.assertEqual(a[1].item(), 1)
        others = [mx.zeros((1 << 16,), mx.int32) for _ in range(4)]
        mx.eval(others)
        self.assertTrue(mx.array_equal(b, mx.arange(1 << 16)))

        with self.assertRaises(BufferError):
            a.__dlpack__(dl_device=(13, 0))

    @unittest.skipUnless(has_torch_cuda, "PyTorch CUDA is required")
    def test_torch_cuda_dlpack_import(self):
        x = torch.arange(12, device="cuda", dtype=torch.float32).reshape(3, 4)
        for view in [x, x.T, x[1:, 1:3], x[:, ::2], x[1, 2], x[:0]]:
            y = mx.asarray(view, copy=False)
            self.assertEqual((y + 1).tolist(), (view + 1).tolist())
            self.assertEqual(y.tolist(), view.tolist())

        self.assertEqual(mx.from_dlpack(x.bfloat16()).dtype, mx.bfloat16)

        # Zero-copy arrays see updates and never write to the tensor.
        shared = mx.asarray(x)
        copies = [mx.array(x), mx.asarray(x, copy=True), mx.asarray(x, mx.float16)]
        expected = x.tolist()
        x += 1
        torch.cuda.synchronize()
        self.assertEqual((shared + 0).tolist(), x.tolist())
        for c in copies:
            self.assertEqual(c.tolist(), expected)
        expected = x.tolist()
        shared += 1
        mx.eval(shared)
        self.assertEqual(x.tolist(), expected)
        with self.assertRaises(ValueError):
            mx.asarray(x, mx.float16, copy=False)
        with self.assertRaises(ValueError):
            mx.asarray(x.double())

    @unittest.skipUnless(has_torch_cuda, "PyTorch CUDA is required")
    def test_torch_cuda_dlpack_import_waits_for_torch_work(self):
        def set_with_mask(x):
            y = mx.zeros((1024,))
            y[x == 7] = 7
            return y

        imports = {
            "asarray": lambda x: mx.asarray(x) + 0,
            "copy": mx.array,
            "host read": lambda x: np.array(mx.from_dlpack(x)),
            "other stream": lambda x: mx.add(
                mx.asarray(x), 0, stream=mx.new_stream(mx.gpu)
            ),
            "cpu stream": lambda x: mx.add(mx.asarray(x), 0, stream=mx.cpu),
            "operand": lambda x: mx.zeros((1024,)) + x,
            "mask": set_with_mask,
            "capsule": lambda x: mx.asarray(x.__dlpack__()) + 0,
        }
        for stream in [torch.cuda.default_stream(), torch.cuda.Stream()]:
            for name, fn in imports.items():
                with self.subTest(stream=stream, name=name):
                    x = torch.zeros(1024, device="cuda")
                    torch.cuda.synchronize()
                    with torch.cuda.stream(stream):
                        x += slow_torch_cuda_zero() + 7
                        y = fn(x)
                    self.assertTrue(mx.array_equal(mx.array(y), mx.full((1024,), 7.0)))

    @unittest.skipUnless(has_torch_cuda, "PyTorch CUDA is required")
    def test_torch_cuda_dlpack_import_alive_during_mlx_work(self):
        x = torch.full((1 << 20,), 5.0, device="cuda")
        ref = weakref.ref(x)
        y = mx.random.normal((4096, 4096))
        for _ in range(100):
            y = mx.tanh(y @ y)
        z = mx.asarray(x) + y[0, 0] * 0
        mx.async_eval(z)
        del x, y
        for _ in range(4):
            torch.full((1 << 20,), -1.0, device="cuda")
        self.assertTrue(mx.all(z == 5).item())

        # The main thread releases the tensor after the work completes.
        del z
        mx.synchronize()
        for _ in range(1000):
            if ref() is None:
                break
            time.sleep(0.001)
        self.assertIsNone(ref())

    @unittest.skipUnless(has_torch_cuda, "PyTorch CUDA is required")
    def test_torch_cuda_dlpack_export(self):
        a = mx.random.normal((64, 128))
        t = torch.from_dlpack(a)
        self.assertEqual(t.device.type, "cuda")
        self.assertEqual(t.tolist(), a.tolist())
        view = torch.from_dlpack(a[2:, ::3])
        self.assertEqual(view.tolist(), a[2:, ::3].tolist())

        # All small and CPU arrays are in managed memory.
        for a in [mx.array(2.0), mx.array([1, 2]), mx.arange(9000, stream=mx.cpu)]:
            t = torch.from_dlpack(a)
            self.assertEqual(t.device.type, "cuda")
            self.assertEqual((t + 1).tolist(), (a + 1).tolist())

        a = mx.arange(8192)
        t = torch.from_dlpack(a)
        self.assertEqual(t.data_ptr(), torch.from_dlpack(a).data_ptr())
        self.assertNotEqual(t.data_ptr(), torch.from_dlpack(a, copy=True).data_ptr())

    @unittest.skipUnless(has_torch_cuda, "PyTorch CUDA is required")
    def test_torch_cuda_dlpack_export_not_reused_during_torch_work(self):
        # torch frees the tensor before its queued read runs. MLX must not write
        # to the buffer before that read.
        for stream in [torch.cuda.default_stream(), torch.cuda.Stream()]:
            for shape in [(), (1024,), (1 << 20,)]:
                for donate in [False, True]:
                    with self.subTest(stream=stream, shape=shape, donate=donate):
                        mx.synchronize()
                        mx.clear_cache()
                        a = mx.random.uniform(shape=shape) * 0 + 5
                        mx.eval(a)
                        with torch.cuda.stream(stream):
                            t = torch.from_dlpack(a)
                            out = slow_torch_cuda_zero() + t
                            del t
                            if donate:
                                b = a + 2
                                del a
                            else:
                                del a
                                b = [mx.full(shape, -1.0) for _ in range(4)]
                            mx.eval(b)
                            self.assertEqual(out.unique().tolist(), [5.0])

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_torch_mps_dlpack_import(self):
        assert torch is not None
        x = torch.arange(12, device="mps", dtype=torch.float32).reshape(3, 4)
        self.assertEqual(x.__dlpack_device__()[0], 8)

        y = mx.asarray(x)
        self.assertEqual(y.dtype, mx.float32)
        torch.mps.synchronize()
        self.assertEqual(y.tolist(), x.cpu().numpy().tolist())
        self.assertIn("array(", repr(y))
        mv = memoryview(y)
        self.assertEqual(mv.tolist(), x.cpu().numpy().tolist())

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_torch_mps_array_copies_dlpack_input(self):
        assert torch is not None
        x = torch.arange(3, device="mps", dtype=torch.float32)
        torch.mps.synchronize()
        y = mx.array(x)

        x.zero_()
        torch.mps.synchronize()
        self.assertEqual(y.tolist(), [0.0, 1.0, 2.0])

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_torch_mps_asarray_copy_true_copies_dlpack_input(self):
        assert torch is not None
        x = torch.arange(3, device="mps", dtype=torch.float32)
        torch.mps.synchronize()
        y = mx.asarray(x, copy=True)

        x.zero_()
        torch.mps.synchronize()
        self.assertEqual(y.tolist(), [0.0, 1.0, 2.0])

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_torch_mps_dlpack_zero_copy_one_way_updates(self):
        assert torch is not None
        x = torch.arange(12, device="mps", dtype=torch.float32).reshape(3, 4)
        torch.mps.synchronize()
        y = mx.asarray(x)

        x.zero_()
        torch.mps.synchronize()
        self.assertEqual(y.tolist(), x.cpu().numpy().tolist())

        y += 10
        mx.eval(y)
        self.assertEqual(y.tolist(), [[10.0] * 4] * 3)
        self.assertEqual(x.cpu().numpy().tolist(), [[0.0] * 4] * 3)

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_torch_mps_dlpack_matching_dtype_argument_shares_updates(self):
        assert torch is not None
        x = torch.arange(12, device="mps", dtype=torch.float32).reshape(3, 4)
        torch.mps.synchronize()
        y = mx.asarray(x, dtype=mx.float32, copy=False)
        self.assertEqual(y.dtype, mx.float32)

        x.zero_()
        torch.mps.synchronize()
        self.assertEqual(y.tolist(), x.cpu().numpy().tolist())

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_torch_mps_dlpack_different_dtype_argument_copies(self):
        assert torch is not None
        x = torch.arange(12, device="mps", dtype=torch.float32).reshape(3, 4)
        torch.mps.synchronize()
        z = mx.asarray(x, dtype=mx.float16)
        expected = x.to(torch.float16).cpu().numpy().tolist()

        self.assertEqual(z.dtype, mx.float16)
        self.assertEqual(z.tolist(), expected)

        x.zero_()
        torch.mps.synchronize()
        self.assertEqual(z.tolist(), expected)

        with self.assertRaises(ValueError):
            mx.asarray(x, dtype=mx.float16, copy=False)

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_torch_mps_dlpack_data_offset(self):
        assert torch is not None
        view = torch.arange(12, device="mps", dtype=torch.float32)[3:9]
        view_mx = mx.asarray(view)
        torch.mps.synchronize()
        self.assertEqual(view_mx.tolist(), view.cpu().numpy().tolist())

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_torch_mps_dlpack_strided_view(self):
        assert torch is not None
        x = torch.arange(12, device="mps", dtype=torch.float32).reshape(3, 4)
        view = x.T
        torch.mps.synchronize()
        y = mx.asarray(view, copy=False)
        self.assertEqual(y.tolist(), view.cpu().numpy().tolist())

        x[0, 1] = 99
        torch.mps.synchronize()
        self.assertEqual(y.tolist(), view.cpu().numpy().tolist())

        y_copy = mx.asarray(view, copy=True)
        expected = view.cpu().numpy().tolist()
        self.assertFalse(memoryview(y_copy).c_contiguous)
        self.assertEqual(
            memoryview(y_copy).strides,
            tuple(s * view.element_size() for s in view.stride()),
        )
        x[0, 2] = 77
        torch.mps.synchronize()
        self.assertEqual(y_copy.tolist(), expected)

        z = mx.asarray(view, dtype=mx.float16)
        self.assertEqual(z.dtype, mx.float16)
        self.assertFalse(memoryview(z).c_contiguous)
        self.assertEqual(memoryview(z).strides, tuple(s * 2 for s in view.stride()))

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_torch_mps_dlpack_stepped_view(self):
        x = torch.arange(20, device="mps", dtype=torch.int32)
        view = x[2:10:2]
        torch.mps.synchronize()
        y = mx.asarray(view, copy=False)
        self.assertEqual(y.tolist(), [2, 4, 6, 8])

        x[4] = 99
        torch.mps.synchronize()
        self.assertEqual(y.tolist(), [2, 99, 6, 8])

        y_copy = mx.asarray(view, copy=True)
        expected = y.tolist()
        x[6] = 77
        torch.mps.synchronize()
        self.assertEqual(y_copy.tolist(), expected)

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_torch_mps_dlpack_broadcast_stride(self):
        assert torch is not None
        x = torch.tensor([7], device="mps", dtype=torch.int32)
        view = x.expand(3)
        torch.mps.synchronize()
        y = mx.asarray(view, copy=False)
        self.assertEqual(y.tolist(), [7, 7, 7])

        x.zero_()
        torch.mps.synchronize()
        self.assertEqual(y.tolist(), [0, 0, 0])

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_torch_mps_dlpack_bfloat16(self):
        assert torch is not None
        x = torch.arange(12, device="mps", dtype=torch.float32).reshape(3, 4)
        bf = x.to(torch.bfloat16)
        bf_mx = mx.asarray(bf)

        self.assertEqual(bf_mx.dtype, mx.bfloat16)
        torch.mps.synchronize()
        self.assertEqual(
            bf_mx.astype(mx.float32).tolist(),
            bf.to(torch.float32).cpu().numpy().tolist(),
        )

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_torch_mps_array_operand(self):
        assert torch is not None
        a = mx.array([1])
        b = torch.tensor([2])
        self.assertTrue(mx.array_equal(a + b, mx.array([3])))

        b_mps = b.to("mps")
        torch.mps.synchronize()
        self.assertTrue(mx.array_equal(a + b_mps, mx.array([3])))

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_mlx_dlpack_exports_mps_tensor_to_torch(self):
        assert torch is not None
        x = mx.array([1]).astype(mx.float16)
        mx.eval(x)
        y = torch.utils.dlpack.from_dlpack(x)
        torch.mps.synchronize()

        self.assertEqual(y.device.type, "mps")
        self.assertEqual(y.dtype, torch.float16)
        self.assertEqual(y.cpu().numpy().tolist(), [1.0])

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_mlx_dlpack_exports_mps_tensor_to_torch_tensor(self):
        assert torch is not None
        x = mx.array([1]).astype(mx.float16)
        mx.eval(x)
        y = torch.tensor(x)
        torch.mps.synchronize()

        self.assertEqual(y.device.type, "mps")
        self.assertEqual(y.dtype, torch.float16)
        self.assertEqual(y.cpu().numpy().tolist(), [1.0])

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_mlx_dlpack_export_torch_update_writes_mlx_buffer(self):
        x = mx.arange(8, dtype=mx.float32)
        y = x[2:6]
        mx.eval(y)
        t = torch.utils.dlpack.from_dlpack(y)

        self.assertEqual(t.device.type, "mps")
        self.assertEqual(t.cpu().numpy().tolist(), [2.0, 3.0, 4.0, 5.0])

        t.zero_()
        torch.mps.synchronize()
        self.assertEqual(y.tolist(), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(x.tolist(), [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 6.0, 7.0])

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_mlx_dlpack_export_not_reused_during_torch_work(self):
        # torch frees the tensor before its queued read runs. MLX must not
        # reuse or donate the buffer before that read.
        def slow_zero():
            x = torch.randn(2048, 2048, device="mps")
            for _ in range(20):
                x = torch.tanh(x @ x)
            return x[0, 0] * 0

        for donate in [False, True]:
            with self.subTest(donate=donate):
                a = mx.full((1024,), 5.0)
                mx.eval(a)
                t = torch.utils.dlpack.from_dlpack(a)
                out = t + slow_zero()
                del t
                if donate:
                    b = a + 2.0
                    del a
                else:
                    del a
                    b = mx.full((1024,), -1.0)
                mx.eval(b)
                torch.mps.synchronize()
                self.assertEqual(out.cpu().unique().tolist(), [5.0])

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_from_dlpack_cpu_source_alive_during_torch_work(self):
        # A host buffer exported back to torch stays alive until the queued
        # torch work on it completes.
        storage = mmap.mmap(-1, mmap.PAGESIZE)
        x = np.frombuffer(storage, dtype=np.float32)
        a = mx.from_dlpack(x)
        x[0] = 1.0
        if a[0].item() != 1.0:
            self.skipTest("The host buffer was copied")
        t = torch.utils.dlpack.from_dlpack(a)
        self.assertEqual(t.device.type, "mps")

        y = torch.randn(2048, 2048, device="mps")
        for _ in range(20):
            y = torch.tanh(y @ y)
        t.copy_(torch.full((x.size,), 5.0, device="mps") + y[0, 0] * 0)
        ref = weakref.ref(x)
        del x, a, t
        self.assertIsNotNone(ref())

        torch.mps.synchronize()
        for _ in range(100):
            gc.collect()
            if ref() is None:
                break
            time.sleep(0.01)
        self.assertIsNone(ref())
        self.assertEqual(np.frombuffer(storage, dtype=np.float32)[1], 5.0)

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_from_dlpack_torch_mps_copy_none_one_way_updates(self):
        assert torch is not None
        x = torch.arange(3, device="mps", dtype=torch.float32)
        torch.mps.synchronize()
        y = mx.from_dlpack(x)

        x.zero_()
        torch.mps.synchronize()
        self.assertEqual(y.tolist(), [0.0, 0.0, 0.0])

        y += 10
        mx.eval(y)
        self.assertEqual(y.tolist(), [10.0, 10.0, 10.0])
        self.assertEqual(x.cpu().numpy().tolist(), [0.0, 0.0, 0.0])

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_from_dlpack_torch_mps_copy_false_shares_updates(self):
        assert torch is not None
        x = torch.arange(3, device="mps", dtype=torch.float32)
        torch.mps.synchronize()
        y = mx.from_dlpack(x, copy=False)

        x.zero_()
        torch.mps.synchronize()
        self.assertEqual(y.tolist(), [0.0, 0.0, 0.0])

    @unittest.skipUnless(has_torch_mps, "PyTorch MPS is required")
    def test_from_dlpack_torch_mps_copy_true_copies(self):
        assert torch is not None
        x = torch.arange(3, device="mps", dtype=torch.float32)
        torch.mps.synchronize()
        y = mx.from_dlpack(x, copy=True)

        x.zero_()
        torch.mps.synchronize()
        self.assertEqual(y.tolist(), [0.0, 1.0, 2.0])

    def test_getitem_with_list(self):
        a = mx.array([1, 2, 3, 4, 5])
        idx = [0, 2, 4]
        self.assertTrue(np.array_equal(a[idx], np.array(a)[idx]))

        a = mx.array([[1, 2], [3, 4], [5, 6]])
        idx = [0, 2]
        self.assertTrue(np.array_equal(a[idx], np.array(a)[idx]))

        a = mx.arange(10).reshape(5, 2)
        idx = [0, 2, 4]
        self.assertTrue(np.array_equal(a[idx], np.array(a)[idx]))

        idx = [0, 2]
        a = mx.arange(16).reshape(4, 4)
        anp = np.array(a)
        self.assertTrue(np.array_equal(a[idx, 0], anp[idx, 0]))
        self.assertTrue(np.array_equal(a[idx, :], anp[idx, :]))
        self.assertTrue(np.array_equal(a[0, idx], anp[0, idx]))
        self.assertTrue(np.array_equal(a[:, idx], anp[:, idx]))

    def test_setitem_with_list(self):
        a = mx.array([1, 2, 3, 4, 5])
        anp = np.array(a)
        idx = [0, 2, 4]
        a[idx] = 3
        anp[idx] = 3
        self.assertTrue(np.array_equal(a, anp))

        a = mx.array([[1, 2], [3, 4], [5, 6]])
        idx = [0, 2]
        anp = np.array(a)
        a[idx] = 3
        anp[idx] = 3
        self.assertTrue(np.array_equal(a, anp))

        a = mx.arange(10).reshape(5, 2)
        idx = [0, 2, 4]
        anp = np.array(a)
        a[idx] = 3
        anp[idx] = 3
        self.assertTrue(np.array_equal(a, anp))

        idx = [0, 2]
        a = mx.arange(16).reshape(4, 4)
        anp = np.array(a)
        a[idx, 0] = 1
        anp[idx, 0] = 1
        self.assertTrue(np.array_equal(a, anp))

        a[idx, :] = 2
        anp[idx, :] = 2
        self.assertTrue(np.array_equal(a, anp))

        a[0, idx] = 3
        anp[0, idx] = 3
        self.assertTrue(np.array_equal(a, anp))

        a[:, idx] = 4
        anp[:, idx] = 4
        self.assertTrue(np.array_equal(a, anp))

    def test_setitem_with_boolean_mask(self):
        # Python list mask
        a = mx.array([1.0, 2.0, 3.0])
        mask = [True, False, True]
        src = mx.array([5.0, 6.0])
        expected = mx.array([5.0, 2.0, 6.0])
        a[mask] = src
        self.assertTrue(mx.array_equal(a, expected))

        # mx.array scalar mask
        a = mx.array([1.0, 2.0, 3.0])
        mask = mx.array(True)
        expected = mx.array([5.0, 5.0, 5.0])
        a[mask] = 5.0
        self.assertTrue(mx.array_equal(a, expected))

        # scalar mask
        a = mx.array([1.0, 2.0, 3.0])
        mask = True
        expected = mx.array([5.0, 5.0, 5.0])
        a[mask] = 5.0
        self.assertTrue(mx.array_equal(a, expected))

        # Scalar target and scalar mask
        for selected in (False, True):
            a = mx.array(False)
            a[mx.array(selected)] = True
            self.assertEqual(a.shape, ())
            self.assertEqual(a.item(), selected)

        mask_np = np.zeros((1, 10, 10), dtype=bool)
        with self.assertRaises(ValueError):
            mx.arange(1000).reshape(10, 10, 10)[mask_np] = 0

        mask_np = np.zeros((10, 10, 1), dtype=bool)
        with self.assertRaises(ValueError):
            mx.arange(1000).reshape(10, 10, 10)[mask_np] = 0

    def test_array_namespace(self):
        a = mx.array(1.0)
        api = a.__array_namespace__()
        self.assertTrue(hasattr(api, "array"))
        self.assertTrue(hasattr(api, "add"))

    def test_array_namespace_asarray(self):
        xp = mx.array(1.0).__array_namespace__()
        self.assertTrue(hasattr(xp, "asarray"))

        arr = xp.asarray([1, 2, 3])
        self.assertEqual(arr.tolist(), [1, 2, 3])

        arr_f32 = xp.asarray([1, 2, 3], dtype=mx.float32)
        self.assertEqual(arr_f32.dtype, mx.float32)

        existing = mx.array([4, 5, 6])
        arr_pass = xp.asarray(existing)
        self.assertEqual(arr_pass.tolist(), [4, 5, 6])

    def test_asarray_copy(self):
        existing = mx.array([1, 2, 3])

        self.assertEqual(mx.asarray(existing, copy=True).tolist(), [1, 2, 3])
        self.assertEqual(
            mx.asarray(existing, dtype=mx.float32, copy=True).dtype, mx.float32
        )
        with self.assertRaises(ValueError):
            mx.asarray(existing, copy=False)
        with self.assertRaises(ValueError):
            mx.asarray(existing, dtype=mx.float32, copy=False)

    def test_asarray(self):
        # List inputs
        self.assertEqual(mx.asarray([1, 2, 3]).tolist(), [1, 2, 3])
        self.assertEqual(mx.asarray([[1, 2], [3, 4]]).tolist(), [[1, 2], [3, 4]])

        # Tuple inputs
        self.assertEqual(mx.asarray((1, 2, 3)).tolist(), [1, 2, 3])
        self.assertEqual(mx.asarray(((1, 2), (3, 4))).tolist(), [[1, 2], [3, 4]])

        # Mixed nesting
        self.assertEqual(mx.asarray([(1, 2), (3, 4)]).tolist(), [[1, 2], [3, 4]])
        self.assertEqual(mx.asarray(([1, 2], [3, 4])).tolist(), [[1, 2], [3, 4]])

        # Scalar inputs
        self.assertEqual(mx.asarray(42).item(), 42)
        self.assertEqual(mx.asarray(3.14).item(), 3.140000104904175)
        self.assertEqual(mx.asarray(True).item(), True)
        self.assertEqual(mx.asarray(1 + 2j).item(), (1 + 2j))

        # MLX array inputs
        arr = mx.array([1, 2, 3])
        self.assertEqual(mx.asarray(arr).tolist(), [1, 2, 3])
        self.assertEqual(mx.asarray(arr, copy=True).tolist(), [1, 2, 3])
        with self.assertRaises(ValueError):
            mx.asarray(arr, copy=False)

        arr_int = mx.array([1, 2, 3], dtype=mx.int32)
        arr_float = mx.asarray(arr_int, dtype=mx.float32)
        self.assertEqual(arr_float.dtype, mx.float32)
        self.assertEqual(arr_float.tolist(), [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            mx.asarray(arr_int, dtype=mx.float32, copy=False)

        # NumPy array inputs
        np_arr = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        mx_arr = mx.asarray(np_arr)
        self.assertEqual(mx_arr.tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(mx_arr.dtype, mx.float32)
        # copy=False adopts the buffer when possible and raises otherwise; it
        # must never silently copy.
        try:
            mx_arr = mx.asarray(np_arr, copy=False)
        except ValueError:
            pass
        else:
            self.assertEqual(mx_arr.tolist(), [1.0, 2.0, 3.0])

        with self.assertRaises(ValueError):
            mx.asarray([1, 2, 3], copy=False)

        # dtype parameter
        self.assertEqual(mx.asarray([1, 2, 3], dtype=mx.float32).dtype, mx.float32)
        self.assertEqual(mx.asarray(42, dtype=mx.float16).dtype, mx.float16)

    def test_to_scalar(self):
        a = mx.array(1)
        self.assertEqual(int(a), 1)
        self.assertEqual(float(a), 1)
        self.assertEqual(complex(a), 1 + 0j)

        a = mx.array(1.5)
        self.assertEqual(float(a), 1.5)
        self.assertEqual(int(a), 1)
        self.assertEqual(complex(a), 1.5 + 0j)

        a = mx.array(1 + 2j, dtype=mx.complex64)  # type: ignore
        self.assertEqual(complex(a), 1 + 2j)

        a = mx.zeros((2, 1))
        with self.assertRaises(ValueError):
            float(a)
        with self.assertRaises(ValueError):
            int(a)
        with self.assertRaises(ValueError):
            complex(a)

    def test_format(self):
        a = mx.arange(3)
        self.assertEqual(f"{a[0]:.2f}", "0.00")

        b = mx.array(0.35487)
        self.assertEqual(f"{b:.1f}", "0.4")

        with self.assertRaises(TypeError):
            f"{a:.2f}"

        a = mx.array([1, 2, 3])
        self.assertEqual(f"{a}", "array([1, 2, 3], dtype=int32)")

    def test_deep_graphs(self):
        # The following tests should simply run cleanly without a segfault or
        # crash due to exceeding recursion depth limits.

        # Deep graph destroyed without eval
        x = mx.array([1.0, 2.0])
        for _ in range(100_000):
            x = mx.sin(x)
        del x

        # Duplicate input deep graph destroyed without eval
        x = mx.array([1.0, 2.0])
        for _ in range(100_000):
            x = x + x

        # Deep graph with siblings destroyed without eval
        x = mx.array([1, 2])
        for _ in range(100_000):
            x = mx.concatenate(mx.split(x, 2))
        del x

        # Deep graph with eval
        x = mx.array([1.0, 2.0])
        for _ in range(100_000):
            x = mx.sin(x)
        mx.eval(x)

    def test_scalar_integer_conversion_overflow(self):
        y = mx.array(2000000000, dtype=mx.int32)
        x = 3000000000
        with self.assertRaises(ValueError):
            y + x
        with self.assertRaises(ValueError):
            mx.add(y, x)

    def test_real_imag(self):
        x = mx.array([1.0])
        self.assertEqual(x.real.item(), 1.0)
        self.assertEqual(x.imag.item(), 0.0)

        x = mx.array([1.0 + 1.0j])
        self.assertEqual(x.imag.item(), 1.0)
        self.assertEqual(x.real.item(), 1.0)

    def test_large_indices(self):
        x = mx.array([0, 1, 2])
        with self.assertRaises(ValueError):
            x[: 2**32]
        with self.assertRaises(ValueError):
            x[2**32]

    @unittest.skipUnless(sys.version_info >= (3, 15), "requires Python 3.15")
    def test_frozen_types(self):
        types = (
            mx.array,
            mx.Dtype,
            mx.finfo,
            mx.iinfo,
            mx.ArrayAt,
            mx.ArrayLike,
            mx.ArrayIterator,
            mx.Device,
            mx.Stream,
            mx.ThreadLocalStream,
            mx.StreamContext,
            mx.PrintOptions,
            mx.custom_function,
            mx.FunctionExporter,
            mx.distributed.Group,
        )
        for bound_type in types:
            with self.subTest(type=bound_type):
                with self.assertRaises(TypeError):
                    bound_type._test_attribute = None
                with self.assertRaises(TypeError):
                    bound_type.__doc__ = "modified"
                with self.assertRaises(TypeError):
                    del bound_type.__doc__

    def test_array_subclass(self):
        class Array(mx.array):
            def total(self):
                return self.sum().item()

        self.assertEqual(Array([1, 2, 3]).total(), 6)

    def test_mlx_array_protocol_binary(self):
        class ArrayLike:
            def __init__(self, x):
                self.x = x

            def __mlx_array__(self):
                return self.x

        x = mx.array([1.0, 2.0], mx.float16)
        a = ArrayLike(x)
        y = mx.array([3.0, 4.0], mx.float16)

        for args, expected in [
            ((a, 1.0), [2.0, 3.0]),
            ((1.0, a), [2.0, 3.0]),
            ((a, y), [4.0, 6.0]),
            ((y, a), [4.0, 6.0]),
            ((a, a), [2.0, 4.0]),
        ]:
            out = mx.add(*args)
            # A Python scalar must not change the dtype of the array
            self.assertEqual(out.dtype, mx.float16)
            self.assertEqual(out.tolist(), expected)


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
