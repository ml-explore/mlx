# Copyright © 2023-2024 Apple Inc.

import math
import os
import unittest
from itertools import permutations, product

import mlx.core as mx
import mlx_tests
import numpy as np


def np_wrap_between(x, a):
    """Wraps `x` between `[-a, a]`."""
    two_a = 2 * a
    zero = 0
    rem = np.remainder(np.add(x, a), two_a)
    if isinstance(rem, np.ndarray):
        rem = np.select(rem < zero, np.add(rem, two_a), rem)
    else:
        rem = np.add(rem, two_a) if rem < zero else rem
    return np.subtract(rem, a)


def np_logaddexp(x1: np.ndarray, x2: np.ndarray):
    amax = np.maximum(x1, x2)
    if np.issubdtype(x1.dtype, np.floating):
        delta = np.subtract(x1, x2)
        if isinstance(delta, np.ndarray):
            return np.select(
                np.isnan(delta),
                np.add(x1, x2),
                np.add(amax, np.log1p(np.exp(np.negative(np.abs(delta))))),
            )
        else:
            return (
                np.add(x1, x2)
                if np.isnan(delta)
                else np.add(amax, np.log1p(np.exp(np.negative(np.abs(delta)))))
            )
    else:
        delta = np.subtract(np.add(x1, x2), np.multiply(amax, 2))
        out = np.add(amax, np.log1p(np.exp(delta)))
        return np.real(out) + 1j * np_wrap_between(np.imag(out), np.pi)


def np_cumlogaddexp(x1: np.ndarray, axis: int = -1):
    out = x1.copy()
    for i in range(1, out.shape[axis]):
        out[i] = np_logaddexp(out[i], out[i - 1])
    return out


class TestOps(mlx_tests.MLXTestCase):
    def test_full_ones_zeros(self):
        x = mx.full(2, 3.0)
        self.assertEqual(x.shape, (2,))
        self.assertEqual(x.tolist(), [3.0, 3.0])

        x = mx.full((2, 3), 2.0)
        self.assertEqual(x.dtype, mx.float32)
        self.assertEqual(x.shape, (2, 3))
        self.assertEqual(x.tolist(), [[2, 2, 2], [2, 2, 2]])

        x = mx.full([3, 2], mx.array([False, True]))
        self.assertEqual(x.dtype, mx.bool_)
        self.assertEqual(x.tolist(), [[False, True], [False, True], [False, True]])

        x = mx.full([3, 2], mx.array([2.0, 3.0]))
        self.assertEqual(x.tolist(), [[2, 3], [2, 3], [2, 3]])

        x = mx.full((2,), mx.array(0.5), dtype=mx.bfloat16)
        self.assertEqual(x.dtype, mx.bfloat16)
        self.assertEqual(x.tolist(), [0.5, 0.5])

        x = mx.full((2,), mx.array(3), dtype=mx.float32)
        self.assertEqual(x.dtype, mx.float32)
        self.assertEqual(x.tolist(), [3.0, 3.0])

        x = mx.full((2,), 3.5, dtype=mx.int32)
        self.assertEqual(x.dtype, mx.int32)
        self.assertEqual(x.tolist(), [3, 3])

        x = mx.full((2,), mx.array(0.5, dtype=mx.float16))
        self.assertEqual(x.dtype, mx.float16)

        x = mx.zeros(2)
        self.assertEqual(x.shape, (2,))
        self.assertEqual(x.tolist(), [0.0, 0.0])

        x = mx.ones(2)
        self.assertEqual(x.shape, (2,))
        self.assertEqual(x.tolist(), [1.0, 1.0])

        for t in [mx.bool_, mx.int32, mx.float32]:
            x = mx.zeros([2, 2], t)
            self.assertEqual(x.dtype, t)
            self.assertTrue(mx.array_equal(x, mx.array([[0, 0], [0, 0]])))
            y = mx.zeros_like(x)
            self.assertEqual(y.dtype, t)
            self.assertTrue(mx.array_equal(y, x))

            x = mx.ones([2, 2], t)
            self.assertEqual(x.dtype, t)
            self.assertTrue(mx.array_equal(x, mx.array([[1, 1], [1, 1]])))
            y = mx.ones_like(x)
            self.assertEqual(y.dtype, t)
            self.assertTrue(mx.array_equal(y, x))

    def test_shape_overflow_error(self):
        # Shape dimensions that don't fit in int32 should raise a clear
        # OverflowError that names the offending value, rather than a generic
        # "incompatible function arguments" TypeError. The overflow check
        # lives in the mx::Shape type caster, so it applies to every op that
        # takes a shape. See issue #2681.
        too_big = 2**31

        # Array creation ops — also exercise the scalar shape path.
        for ctor in (mx.zeros, mx.ones):
            with self.assertRaises(OverflowError) as cm:
                ctor(too_big)
            self.assertIn(str(too_big), str(cm.exception))
            with self.assertRaises(OverflowError) as cm:
                ctor([too_big])
            self.assertIn(str(too_big), str(cm.exception))

        with self.assertRaises(OverflowError) as cm:
            mx.full(too_big, 0.0)
        self.assertIn(str(too_big), str(cm.exception))
        with self.assertRaises(OverflowError) as cm:
            mx.full([too_big], 0.0)
        self.assertIn(str(too_big), str(cm.exception))

        # Other shape-taking ops should surface the same clean error.
        a = mx.zeros(4)
        with self.assertRaises(OverflowError) as cm:
            mx.reshape(a, [too_big])
        self.assertIn(str(too_big), str(cm.exception))

        with self.assertRaises(OverflowError) as cm:
            mx.broadcast_to(a, [too_big, 1])
        self.assertIn(str(too_big), str(cm.exception))

        # A concatenation axis that does not fit is computed rather than given,
        # so it has to be reported instead of wrapping into a bogus dimension.
        # These stay lazy, so nothing near this size is allocated.
        big = mx.zeros(2**30)
        for parts in (3, 4, 5):
            with self.assertRaises(OverflowError) as cm:
                mx.concatenate([big] * parts)
            self.assertIn(str(2**30 * parts), str(cm.exception))

        # repeat and kron multiply a dimension, and used to wrap into a
        # negative or zero one that only surfaced later as a confusing reshape
        # error naming a shape the caller never asked for.
        for parts in (2, 3, 4):
            with self.assertRaises(OverflowError) as cm:
                mx.repeat(big, parts)
            self.assertIn(str(2**30 * parts), str(cm.exception))

        with self.assertRaises(OverflowError) as cm:
            mx.kron(mx.zeros(2**16), mx.zeros(2**16))
        self.assertIn(str(2**32), str(cm.exception))

        # Negative overflow (< int32 min) is caught too.
        too_negative = -(2**31) - 1
        with self.assertRaises(OverflowError) as cm:
            mx.zeros([too_negative])
        self.assertIn(str(too_negative), str(cm.exception))

        # Shapes that fit in int32 still go through unchanged.
        self.assertEqual(mx.zeros(4).shape, (4,))
        self.assertEqual(mx.zeros((2, 3)).shape, (2, 3))
        self.assertEqual(mx.ones([2, 3]).shape, (2, 3))
        self.assertEqual(mx.full((2, 3), 1.5).tolist(), [[1.5] * 3] * 2)

    def test_size_overflow_error(self):
        with self.assertRaises(OverflowError):
            mx.zeros([2**16] * 4)
        with self.assertRaises(OverflowError):
            mx.zeros([2**16, 2**16, 2**16, 2**14])
        with self.assertRaises(OverflowError):
            mx.broadcast_to(mx.zeros(1), [2**16] * 4)

    def test_integer_index_protocol(self):
        a = mx.arange(4)

        index = np.int32(2)
        self.assertEqual(mx.topk(a, index).shape, (2,))
        self.assertEqual(mx.reshape(a, [index, 2]).shape, (2, 2))

        for value in (np.float32(2), "2"):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    mx.topk(a, value)
                with self.assertRaises(TypeError):
                    mx.reshape(a, [value, 2])

    def test_scalar_inputs(self):
        # Check combinations of python types
        a = mx.add(False, True)
        self.assertEqual(a.dtype, mx.bool_)
        self.assertEqual(a.item(), True)

        a = mx.add(1, 2)
        self.assertEqual(a.dtype, mx.int32)
        self.assertEqual(a.item(), 3)

        a = mx.add(1.0, 2.0)
        self.assertEqual(a.dtype, mx.float32)
        self.assertEqual(a.item(), 3.0)

        a = mx.add(True, 2)
        self.assertEqual(a.dtype, mx.int32)
        self.assertEqual(a.item(), 3)

        a = mx.add(True, 2.0)
        self.assertEqual(a.dtype, mx.float32)
        self.assertEqual(a.item(), 3.0)

        a = mx.add(1, 2.0)
        self.assertEqual(a.dtype, mx.float32)
        self.assertEqual(a.item(), 3.0)

        a = mx.add(2, True)
        self.assertEqual(a.dtype, mx.int32)
        self.assertEqual(a.item(), 3)

        a = mx.add(2.0, True)
        self.assertEqual(a.dtype, mx.float32)
        self.assertEqual(a.item(), 3.0)

        a = mx.add(2.0, 1)
        self.assertEqual(a.dtype, mx.float32)
        self.assertEqual(a.item(), 3.0)

        # Check combinations with mlx arrays
        a = mx.add(mx.array(True), False)
        self.assertEqual(a.dtype, mx.bool_)
        self.assertEqual(a.item(), True)

        a = mx.add(mx.array(1), False)
        self.assertEqual(a.dtype, mx.int32)
        self.assertEqual(a.item(), 1.0)

        # Edge case: take the type of the scalar
        a = mx.add(mx.array(True), 1)
        self.assertEqual(a.dtype, mx.int32)
        self.assertEqual(a.item(), 2)

        a = mx.add(mx.array(1.0), 1)
        self.assertEqual(a.dtype, mx.float32)
        self.assertEqual(a.item(), 2.0)

        a = mx.add(1, mx.array(1.0))
        self.assertEqual(a.dtype, mx.float32)
        self.assertEqual(a.item(), 2.0)

        binary_ops = [
            "add",
            "subtract",
            "multiply",
            "divide",
            "floor_divide",
            "remainder",
            "equal",
            "not_equal",
            "less",
            "greater",
            "less_equal",
            "greater_equal",
            "maximum",
            "minimum",
        ]

        for op in binary_ops:
            npop = getattr(np, op)
            mlxop = getattr(mx, op)

            # Avoid subtract from bool and divide by 0
            for x in [-1, 0, 1, -1.0, 1.0]:
                for y in [True, -1, 1, -1.0, 1.0]:
                    self.assertEqual(npop(x, y).item(), mlxop(x, y).item())

    def test_add(self):
        x = mx.array(1)
        y = mx.array(1)
        z = mx.add(x, y)
        self.assertEqual(z.item(), 2)

        x = mx.array(False, mx.bool_)
        z = x + 1
        self.assertEqual(z.dtype, mx.int32)
        self.assertEqual(z.item(), 1)
        z = 2 + x
        self.assertEqual(z.dtype, mx.int32)
        self.assertEqual(z.item(), 2)

        x = mx.array(1, mx.uint32)
        z = x + 3
        self.assertEqual(z.dtype, mx.uint32)
        self.assertEqual(z.item(), 4)

        z = 3 + x
        self.assertEqual(z.dtype, mx.uint32)
        self.assertEqual(z.item(), 4)

        z = x + 3.0
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 4.0)

        z = 3.0 + x
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 4.0)

        x = mx.array(1, mx.int64)
        z = x + 3
        self.assertEqual(z.dtype, mx.int64)
        self.assertEqual(z.item(), 4)
        z = 3 + x
        self.assertEqual(z.dtype, mx.int64)
        self.assertEqual(z.item(), 4)
        z = x + 3.0
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 4.0)
        z = 3.0 + x
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 4.0)

        x = mx.array(1, mx.float32)
        z = x + 3
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 4)
        z = 3 + x
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 4)

    def test_subtract(self):
        x = mx.array(4.0)
        y = mx.array(3.0)

        z = mx.subtract(x, y)
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 1.0)

        z = x - 3.0
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 1.0)

        z = 5.0 - x
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 1.0)

    def test_multiply(self):
        x = mx.array(2.0)
        y = mx.array(3.0)

        z = mx.multiply(x, y)
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 6.0)

        z = x * 3.0
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 6.0)

        z = 3.0 * x
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 6.0)

    def test_divide(self):
        x = mx.array(2.0)
        y = mx.array(4.0)

        z = mx.divide(x, y)
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 0.5)

        z = x / 4.0
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 0.5)

        z = 1.0 / x
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 0.5)

        x = x.astype(mx.float16)
        z = x / 4.0
        self.assertEqual(z.dtype, mx.float16)

        x = x.astype(mx.float16)
        z = 4.0 / x
        self.assertEqual(z.dtype, mx.float16)

        x = mx.array(5)
        y = mx.array(2)
        z = x / y
        self.assertEqual(z.dtype, mx.float32)
        self.assertEqual(z.item(), 2.5)

        z = x // y
        self.assertEqual(z.dtype, mx.int32)
        self.assertEqual(z.item(), 2)

    def test_complex_divide_extreme_values(self):
        values = np.array(
            [1e20 + 1e20j, 1e-30 + 1e-30j, 1 + 0j, 1e20 + 0j, 3 + 4j],
            dtype=np.complex64,
        )
        divisors = np.array(
            [1e20 + 1e20j, 1e-30 + 1e-30j, 1e20 + 0j, 1 + 0j, 1 + 2j],
            dtype=np.complex64,
        )
        a, b = mx.array(values), mx.array(divisors)
        for result in [mx.divide(a, b), a / b]:
            np.testing.assert_allclose(result, values / divisors, rtol=1e-6, atol=0)
        for result in [1 / b, mx.reciprocal(b)]:
            np.testing.assert_allclose(result, 1 / divisors, rtol=1e-6, atol=0)

    def test_floor_divide(self):
        a = [4, 5, -1, -6]
        b = [-2, 3, 2, -3]

        mx_int_float_dtypes = mx.__array_namespace_info__().dtypes(
            kind=("signed integer", "real floating")
        )
        np_int_float_dtypes = np.__array_namespace_info__().dtypes(
            kind=("signed integer", "real floating")
        )

        for kind, dtype in mx_int_float_dtypes.items():
            with self.subTest(dtype=dtype):
                result = mx.floor_divide(
                    mx.array(a, dtype=dtype), mx.array(b, dtype=dtype)
                )
                expected = np.floor_divide(
                    np.array(a, dtype=np_int_float_dtypes[kind]),
                    np.array(b, dtype=np_int_float_dtypes[kind]),
                )
                self.assertEqual(result.tolist(), expected.tolist())
                self.assertEqual(result.dtype, dtype)

                result = mx.array(a, dtype=dtype) // mx.array(b, dtype=dtype)
                self.assertEqual(result.tolist(), expected.tolist())

        # Unsigned integers use the plain quotient.
        ua = [7, 0, 5]
        ub = [2, 2, 3]

        mx_uint_dtypes = mx.__array_namespace_info__().dtypes(
            kind=("unsigned integer",)
        )
        np_uint_dtypes = np.__array_namespace_info__().dtypes(
            kind=("unsigned integer",)
        )

        for kind, dtype in mx_uint_dtypes.items():
            with self.subTest(dtype=dtype):
                result = mx.floor_divide(
                    mx.array(ua, dtype=dtype), mx.array(ub, dtype=dtype)
                )
                expected = np.floor_divide(
                    np.array(ua, dtype=np_uint_dtypes[kind]),
                    np.array(ub, dtype=np_uint_dtypes[kind]),
                )
                self.assertEqual(result.tolist(), expected.tolist())
                self.assertEqual(result.dtype, dtype)

    def test_remainder(self):
        # Complex is not supported and has to say so rather than quietly
        # computing a componentwise remainder, which no other library defines
        z = mx.array([7 + 3j], mx.complex64)
        with self.assertRaises(ValueError):
            mx.remainder(z, z)
        with self.assertRaises(ValueError):
            z % z

        for dt in [mx.int32, mx.float32, mx.float16, mx.bfloat16]:
            x = mx.array(2, dtype=dt)
            y = mx.array(4, dtype=dt)

            z1 = mx.remainder(x, y)
            z2 = mx.remainder(y, x)
            self.assertEqual(z1.dtype, dt)
            self.assertEqual(z1.item(), 2)
            self.assertEqual(z2.item(), 0)

            z = x % 4
            self.assertEqual(z.dtype, dt)
            self.assertEqual(z.item(), 2)

            z = 1 % x
            self.assertEqual(z.dtype, dt)
            self.assertEqual(z.item(), 1)

            z = -1 % x
            self.assertEqual(z.dtype, dt)
            self.assertEqual(z.item(), 1)

            z = -1 % -x
            self.assertEqual(z.dtype, dt)
            self.assertEqual(z.item(), -1)

            # floored remainder takes the sign of the divisor; check both
            # correction directions (positive and negative divisor).
            av = [-1.0, -1.0, -1.0, -3.0, 1.0, 1.0, 1.0, 3.0]
            bv = [3.0, 5.0, 7.0, 8.0, -3.0, -5.0, -7.0, -8.0]
            got = np.array(
                mx.remainder(mx.array(av, dtype=dt), mx.array(bv, dtype=dt)).astype(
                    mx.float32
                )
            )
            expected = np.remainder(
                np.array(av, dtype=np.float32), np.array(bv, dtype=np.float32)
            )
            self.assertTrue(np.allclose(got, expected, atol=1e-2))

            x = mx.arange(10).astype(dt) - 5
            y = x % 5
            z = x % -5
            self.assertEqual(y.tolist(), [0, 1, 2, 3, 4, 0, 1, 2, 3, 4])
            self.assertEqual(z.tolist(), [0, -4, -3, -2, -1, 0, -4, -3, -2, -1])

        z = -mx.ones(64) % mx.full(64, 2)
        self.assertTrue(mx.array_equal(z, mx.ones(64)))

    def test_comparisons(self):
        a = mx.array([0.0, 1.0, 5.0])
        b = mx.array([-1.0, 2.0, 5.0])

        self.assertEqual(mx.less(a, b).tolist(), [False, True, False])
        self.assertEqual(mx.less_equal(a, b).tolist(), [False, True, True])
        self.assertEqual(mx.greater(a, b).tolist(), [True, False, False])
        self.assertEqual(mx.greater_equal(a, b).tolist(), [True, False, True])

        self.assertEqual(mx.less(a, 5).tolist(), [True, True, False])
        self.assertEqual(mx.less(5, a).tolist(), [False, False, False])
        self.assertEqual(mx.less_equal(5, a).tolist(), [False, False, True])
        self.assertEqual(mx.greater(a, 1).tolist(), [False, False, True])
        self.assertEqual(mx.greater_equal(a, 1).tolist(), [False, True, True])

        a = mx.array([0.0, 1.0, 5.0, -1.0])
        b = mx.array([0.0, 2.0, 5.0, 3.0])
        self.assertEqual(mx.equal(a, b).tolist(), [True, False, True, False])
        self.assertEqual(mx.not_equal(a, b).tolist(), [False, True, False, True])

    def test_array_equal(self):
        x = mx.array([1, 2, 3, 4])
        y = mx.array([1, 2, 3, 4])
        self.assertTrue(mx.array_equal(x, y))

        y = mx.array([1, 2, 4, 5])
        self.assertFalse(mx.array_equal(x, y))

        y = mx.array([1, 2, 3])
        self.assertFalse(mx.array_equal(x, y))

        # Can still be equal with different types
        y = mx.array([1.0, 2.0, 3.0, 4.0])
        self.assertTrue(mx.array_equal(x, y))

        x = mx.array([0.0, float("nan")])
        y = mx.array([0.0, float("nan")])
        self.assertFalse(mx.array_equal(x, y))
        self.assertTrue(mx.array_equal(x, y, equal_nan=True))

        for t in [mx.float32, mx.float16, mx.bfloat16, mx.complex64]:
            with self.subTest(type=t):
                x = mx.array([0.0, float("nan")]).astype(t)
                y = mx.array([0.0, float("nan")]).astype(t)
                self.assertFalse(mx.array_equal(x, y))
                self.assertTrue(mx.array_equal(x, y, equal_nan=True))

    def test_isnan(self):
        x = mx.array([0.0, float("nan")])
        self.assertEqual(mx.isnan(x).tolist(), [False, True])

        x = mx.array([0.0, float("nan")]).astype(mx.float16)
        self.assertEqual(mx.isnan(x).tolist(), [False, True])

        x = mx.array([0.0, float("nan")]).astype(mx.bfloat16)
        self.assertEqual(mx.isnan(x).tolist(), [False, True])

        x = mx.array([0.0, float("nan")]).astype(mx.complex64)
        self.assertEqual(mx.isnan(x).tolist(), [False, True])

        self.assertEqual(mx.isnan(0 * mx.array(float("inf"))).tolist(), True)

    def test_isinf(self):
        x = mx.array([0.0, float("inf")])
        self.assertEqual(mx.isinf(x).tolist(), [False, True])

        x = mx.array([0.0, float("inf")]).astype(mx.float16)
        self.assertEqual(mx.isinf(x).tolist(), [False, True])

        x = mx.array([0.0, float("inf")]).astype(mx.bfloat16)
        self.assertEqual(mx.isinf(x).tolist(), [False, True])

        x = mx.array([0.0, float("inf")]).astype(mx.complex64)
        self.assertEqual(mx.isinf(x).tolist(), [False, True])

        inf = float("inf")
        x = mx.array(
            [
                complex(0.0, inf),
                complex(inf, 0.0),
                complex(inf, inf),
                complex(0.0, -inf),
                complex(-inf, 0.0),
                complex(-inf, -inf),
                complex(3.0, 4.0),
                complex(0.0, 0.0),
            ],
            dtype=mx.complex64,
        )
        self.assertEqual(
            mx.isinf(x).tolist(),
            [True, True, True, True, True, True, False, False],
        )
        np.testing.assert_array_equal(np.isinf(np.array(x, copy=False)), mx.isinf(x))

        self.assertEqual(mx.isinf(0 * mx.array(float("inf"))).tolist(), False)

        x = mx.array([-2147483648, 0, 2147483647], dtype=mx.int32)
        result = mx.isinf(x)
        self.assertEqual(result.tolist(), [False, False, False])

        x = mx.array([-32768, 0, 32767], dtype=mx.int16)
        result = mx.isinf(x)
        self.assertEqual(result.tolist(), [False, False, False])

    def test_isfinite(self):
        x = mx.array([0.0, float("inf"), float("nan")])
        self.assertEqual(mx.isfinite(x).tolist(), [True, False, False])

        x = x.astype(mx.float16)
        self.assertEqual(mx.isfinite(x).tolist(), [True, False, False])

        x = x.astype(mx.bfloat16)
        self.assertEqual(mx.isfinite(x).tolist(), [True, False, False])

        inf = float("inf")
        x = mx.array(
            [complex(0.0, inf), complex(inf, 0.0), complex(3.0, 4.0)],
            dtype=mx.complex64,
        )
        self.assertEqual(mx.isfinite(x).tolist(), [False, False, True])
        np.testing.assert_array_equal(
            np.isfinite(np.array(x, copy=False)), mx.isfinite(x)
        )

    def test_tri(self):
        for shape in [[4], [4, 4], [2, 10]]:
            for diag in [-1, 0, 1, -2]:
                self.assertCmpNumpy(shape, mx.tri, np.tri, k=diag)
        self.assertEqual(mx.tri(1, 1).dtype, mx.float32)
        self.assertEqual(mx.tri(1, 1, dtype=mx.bfloat16).dtype, mx.bfloat16)

    def test_tril(self):
        for diag in [-1, 0, 1, -2]:
            self.assertCmpNumpy([(10, 10)], mx.tril, np.tril, k=diag)

        with self.assertRaises(Exception):
            mx.tril(mx.zeros((1)))

    def test_triu(self):
        for diag in [-1, 0, 1, -2]:
            self.assertCmpNumpy([(10, 10)], mx.triu, np.triu, k=diag)
        with self.assertRaises(Exception):
            mx.triu(mx.zeros((1)))

    def test_minimum(self):
        x = mx.array([0.0, -5, 10.0])
        y = mx.array([1.0, -7.0, 3.0])

        expected = [0, -7, 3]
        self.assertListEqual(mx.minimum(x, y).tolist(), expected)

        a = mx.array([float("nan")])
        b = mx.array([0.0])
        self.assertTrue(math.isnan(mx.minimum(a, b).item()))
        self.assertTrue(math.isnan(mx.minimum(b, a).item()))

        # A NaN in either part of the first argument propagates.
        a = mx.array([complex(3, float("nan"))])
        b = mx.array([2 + 0j])
        self.assertTrue(mx.array_equal(mx.minimum(a, b), a, equal_nan=True))

    def test_maximum(self):
        x = mx.array([0.0, -5, 10.0])
        y = mx.array([1.0, -7.0, 3.0])

        expected = [1, -5, 10]
        self.assertListEqual(mx.maximum(x, y).tolist(), expected)

        a = mx.array([float("nan")])
        b = mx.array([0.0])
        self.assertTrue(math.isnan(mx.maximum(a, b).item()))
        self.assertTrue(math.isnan(mx.maximum(b, a).item()))

        # A NaN in either part of the first argument propagates.
        a = mx.array([complex(1, float("nan"))])
        b = mx.array([2 + 0j])
        self.assertTrue(mx.array_equal(mx.maximum(a, b), a, equal_nan=True))

    def test_floor(self):
        x = mx.array([-22.03, 19.98, -27, 9, 0.0, -np.inf, np.inf])
        expected = [-23, 19, -27, 9, 0, -np.inf, np.inf]
        self.assertListEqual(mx.floor(x).tolist(), expected)

        with self.assertRaises(ValueError):
            mx.floor(mx.array([22 + 3j, 19 + 98j]))

    def test_ceil(self):
        x = mx.array([-22.03, 19.98, -27, 9, 0.0, -np.inf, np.inf])
        expected = [-22, 20, -27, 9, 0, -np.inf, np.inf]
        self.assertListEqual(mx.ceil(x).tolist(), expected)

        with self.assertRaises(ValueError):
            mx.ceil(mx.array([22 + 3j, 19 + 98j]))

    def test_isposinf(self):
        x = mx.array([0.0, float("-inf")])
        self.assertEqual(mx.isposinf(x).tolist(), [False, False])

        x = mx.array([0.0, float("-inf")]).astype(mx.float16)
        self.assertEqual(mx.isposinf(x).tolist(), [False, False])

        x = mx.array([0.0, float("-inf")]).astype(mx.bfloat16)
        self.assertEqual(mx.isposinf(x).tolist(), [False, False])

        x = mx.array([0.0, float("-inf")]).astype(mx.complex64)
        self.assertEqual(mx.isposinf(x).tolist(), [False, False])

        self.assertEqual(mx.isposinf(0 * mx.array(float("inf"))).tolist(), False)

        x = mx.array([-2147483648, 0, 2147483647], dtype=mx.int32)
        result = mx.isposinf(x)
        self.assertEqual(result.tolist(), [False, False, False])

        x = mx.array([-32768, 0, 32767], dtype=mx.int16)
        result = mx.isposinf(x)
        self.assertEqual(result.tolist(), [False, False, False])

    def test_isneginf(self):
        x = mx.array([0.0, float("-inf")])
        self.assertEqual(mx.isneginf(x).tolist(), [False, True])

        x = mx.array([0.0, float("-inf")]).astype(mx.float16)
        self.assertEqual(mx.isneginf(x).tolist(), [False, True])

        x = mx.array([0.0, float("-inf")]).astype(mx.bfloat16)
        self.assertEqual(mx.isneginf(x).tolist(), [False, True])

        x = mx.array([0.0, float("-inf")]).astype(mx.complex64)
        self.assertEqual(mx.isneginf(x).tolist(), [False, True])

        self.assertEqual(mx.isneginf(0 * mx.array(float("inf"))).tolist(), False)

        x = mx.array([-2147483648, 0, 2147483647], dtype=mx.int32)
        result = mx.isneginf(x)
        self.assertEqual(result.tolist(), [False, False, False])

        x = mx.array([-32768, 0, 32767], dtype=mx.int16)
        result = mx.isneginf(x)
        self.assertEqual(result.tolist(), [False, False, False])

    def test_round(self):
        # float
        x = mx.array(
            [0.5, -0.5, 1.5, -1.5, -21.03, 19.98, -27, 9, 0.0, -np.inf, np.inf]
        )
        expected = [0, -0, 2, -2, -21, 20, -27, 9, 0, -np.inf, np.inf]
        self.assertListEqual(mx.round(x).tolist(), expected)

        # complex
        y = mx.round(mx.array([22.2 + 3.6j, 18.5 + 98.2j]))
        self.assertListEqual(y.tolist(), [22 + 4j, 18 + 98j])

        # decimals
        y0 = mx.round(mx.array([15, 122], mx.int32), decimals=0)
        y1 = mx.round(mx.array([15, 122], mx.int32), decimals=-1)
        y2 = mx.round(mx.array([15, 122], mx.int32), decimals=-2)
        self.assertEqual(y0.dtype, mx.int32)
        self.assertEqual(y1.dtype, mx.int32)
        self.assertEqual(y2.dtype, mx.int32)
        self.assertListEqual(y0.tolist(), [15, 122])
        self.assertListEqual(y1.tolist(), [20, 120])
        self.assertListEqual(y2.tolist(), [0, 100])

        y1 = mx.round(mx.array([1.537, 1.471], mx.float32), decimals=1)
        y2 = mx.round(mx.array([1.537, 1.471], mx.float32), decimals=2)
        self.assertTrue(mx.allclose(y1, mx.array([1.5, 1.5])))
        self.assertTrue(mx.allclose(y2, mx.array([1.54, 1.47])))

        # check round to nearest for different types
        dtypes = [mx.bfloat16, mx.float16, mx.float32]
        for dtype in dtypes:
            x = mx.arange(10, dtype=dtype) - 4.5
            x = mx.round(x)
            self.assertEqual(
                x.astype(mx.float32).tolist(),
                [-4.0, -4.0, -2.0, -2.0, -0.0, 0.0, 2.0, 2.0, 4.0, 4.0],
            )

    def test_transpose_noargs(self):
        x = mx.array([[0, 1, 1], [1, 0, 0]])

        expected = [
            [0, 1],
            [1, 0],
            [1, 0],
        ]

        self.assertListEqual(mx.transpose(x).tolist(), expected)

    def test_transpose_axis(self):
        x = mx.array(
            [
                [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
                [[12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]],
            ]
        )
        expected = [
            [[0, 4, 8], [1, 5, 9], [2, 6, 10], [3, 7, 11]],
            [[12, 16, 20], [13, 17, 21], [14, 18, 22], [15, 19, 23]],
        ]

        self.assertListEqual(mx.transpose(x, axes=(0, 2, 1)).tolist(), expected)

    def test_move_swap_axes(self):
        x = mx.zeros((2, 3, 4))
        self.assertEqual(mx.moveaxis(x, 0, 2).shape, (3, 4, 2))
        self.assertEqual(x.moveaxis(0, 2).shape, (3, 4, 2))
        self.assertEqual(mx.swapaxes(x, 0, 2).shape, (4, 3, 2))
        self.assertEqual(x.swapaxes(0, 2).shape, (4, 3, 2))

        # Sequence source/destination
        x_np = np.arange(2 * 3 * 4 * 5).reshape((2, 3, 4, 5))
        x = mx.array(x_np)
        cases = [
            ((0, 1), (2, 3)),
            ((0, 1), (3, 2)),
            ((0, 2), (-1, -2)),
            ((-1, -3), (0, 2)),
            ([0, 3], [2, 0]),
            ((0, 1, 2, 3), (3, 2, 1, 0)),
            ((0, 1), (0, 1)),
            ((), ()),
            (0, (2,)),
            ((0,), 2),
        ]
        for src, dst in cases:
            expected = np.moveaxis(x_np, src, dst)
            self.assertTrue(
                np.array_equal(np.array(mx.moveaxis(x, src, dst)), expected)
            )
            self.assertTrue(np.array_equal(np.array(x.moveaxis(src, dst)), expected))

        # 0-D array with empty sequences
        x0 = mx.array(1.0)
        self.assertEqual(mx.moveaxis(x0, (), ()).shape, ())

        # Error cases
        with self.assertRaises(ValueError):
            mx.moveaxis(x, (0, 1), (0,))
        with self.assertRaises(ValueError):
            mx.moveaxis(x, 0, (0, 1))
        with self.assertRaises(ValueError):
            mx.moveaxis(x, (0, 0), (1, 2))
        with self.assertRaises(ValueError):
            mx.moveaxis(x, (0, -4), (1, 2))
        with self.assertRaises(ValueError):
            mx.moveaxis(x, (0, 1), (2, -2))
        with self.assertRaises(IndexError):
            mx.moveaxis(x, (0, 4), (1, 2))
        with self.assertRaises(IndexError):
            mx.moveaxis(x, (0, 1), (1, -5))

    def test_sum(self):
        x = mx.array(
            [
                [1, 2],
                [3, 3],
            ]
        )
        self.assertEqual(mx.sum(x).item(), 9)
        y = mx.sum(x, keepdims=True)
        self.assertEqual(y, mx.array(9))
        self.assertEqual(y.shape, (1, 1))

        self.assertEqual(mx.sum(x, axis=0).tolist(), [4, 5])
        self.assertEqual(mx.sum(x, axis=1).tolist(), [3, 6])

        x_npy = np.arange(3 * 5 * 4 * 7).astype(np.float32)
        x_npy = np.reshape(x_npy, (3, 5, 4, 7))
        x_mlx = mx.array(x_npy)

        for axis in (None, 0, 1, 2, 3, (0, 1), (2, 3), (1, 2, 3)):
            sum_npy = np.sum(x_npy, axis=axis)
            sum_mlx = np.asarray(mx.sum(x_mlx, axis=axis))
            self.assertListEqual(list(sum_npy.shape), list(sum_mlx.shape))
            self.assertTrue(np.all(sum_npy == sum_mlx))

        x_npy = np.array([1.0, 2.0, 3.0, 4.0]).astype(np.float32)
        x_mlx = mx.array(x_npy)

        y_npy = x_npy[0:4:2]
        y_npy = np.broadcast_to(y_npy, (2, 2))

        y_mlx = x_mlx[0:4:2]
        y_mlx = mx.broadcast_to(y_mlx, (2, 2))

        for axis in (None, 0, 1, (0, 1)):
            sum_npy = np.sum(y_npy, axis=axis)
            sum_mlx = np.asarray(mx.sum(y_mlx, axis=axis))
            self.assertListEqual(list(sum_npy.shape), list(sum_mlx.shape))
            self.assertTrue(np.all(sum_npy == sum_mlx))

        x_npy = (
            np.arange(3 * 2 * 3 * 3 * 3 * 3)
            .reshape(3, 2, 3, 3, 3, 3)
            .astype(np.float32)
        )
        x_mlx = mx.array(x_npy)

        y_mlx = x_mlx.sum(axis=(0, 1, 3, 4, 5))
        y_npy = x_npy.sum(axis=(0, 1, 3, 4, 5))

        self.assertTrue(np.array_equal(y_mlx, y_npy))

    def test_count_nonzero(self):
        c = mx.array([[0, 1, 0], [2, 3, 0]])
        self.assertEqual(mx.count_nonzero(c).item(), 3)
        self.assertEqual(mx.count_nonzero(c, axis=0).tolist(), [1, 2, 0])
        self.assertEqual(mx.count_nonzero(c, axis=1).tolist(), [1, 2])
        self.assertEqual(mx.count_nonzero(c).dtype, mx.int32)

    def test_prod(self):
        x = mx.array(
            [
                [1, 2],
                [3, 3],
            ]
        )
        self.assertEqual(mx.prod(x).item(), 18)
        y = mx.prod(x, keepdims=True)
        self.assertEqual(y, mx.array(18))
        self.assertEqual(y.shape, (1, 1))

        self.assertEqual(mx.prod(x, axis=0).tolist(), [3, 6])
        self.assertEqual(mx.prod(x, axis=1).tolist(), [2, 9])

        # dtype should not depend on the length of the reduced axis
        for dtype, expected in (
            (mx.bool_, mx.int32),
            (mx.int8, mx.int32),
            (mx.uint8, mx.uint32),
        ):
            self.assertEqual(
                mx.prod(mx.array([2], dtype=dtype), axis=0).dtype, expected
            )
            self.assertEqual(
                mx.prod(mx.array([2, 2], dtype=dtype), axis=0).dtype, expected
            )

    def test_min_and_max(self):
        x = mx.array(
            [
                [1, 2],
                [3, 4],
            ]
        )
        self.assertEqual(mx.min(x).item(), 1)
        self.assertEqual(mx.max(x).item(), 4)
        y = mx.min(x, keepdims=True)
        self.assertEqual(y.shape, (1, 1))
        self.assertEqual(y, mx.array(1))

        y = mx.max(x, keepdims=True)
        self.assertEqual(y.shape, (1, 1))
        self.assertEqual(y, mx.array(4))

        self.assertEqual(mx.min(x, axis=0).tolist(), [1, 2])
        self.assertEqual(mx.min(x, axis=1).tolist(), [1, 3])
        self.assertEqual(mx.max(x, axis=0).tolist(), [3, 4])
        self.assertEqual(mx.max(x, axis=1).tolist(), [2, 4])

    def test_argmin_argmax(self):
        data = np.random.rand(10, 12, 13)
        x = mx.array(data)
        for op in ["argmin", "argmax"]:
            for axis in range(3):
                for kd in [True, False]:
                    a = getattr(mx, op)(x, axis, kd)
                    b = getattr(np, op)(data, axis, keepdims=kd)
                    self.assertEqual(a.tolist(), b.tolist())

        for op in ["argmin", "argmax"]:
            a = getattr(mx, op)(x, keepdims=True)
            b = getattr(np, op)(data, keepdims=True)
            self.assertEqual(a.tolist(), b.tolist())
            a = getattr(mx, op)(x)
            b = getattr(np, op)(data)
            self.assertEqual(a.item(), b)

        # A 0-d input keeps no axes
        x = mx.array(3.0)
        for op in ["argmin", "argmax"]:
            for kd in [True, False]:
                a = getattr(mx, op)(x, keepdims=kd)
                b = getattr(np, op)(np.array(3.0), keepdims=kd)
                self.assertEqual(a.shape, b.shape)
                self.assertEqual(a.item(), b)

    def test_broadcast(self):
        a_npy = np.reshape(np.arange(200), (10, 20))
        a_mlx = mx.array(a_npy)

        b_npy = np.broadcast_to(a_npy, (30, 10, 20))
        b_mlx = mx.broadcast_to(a_mlx, (30, 10, 20))
        self.assertListEqual(list(b_npy.shape), list(b_mlx.shape))
        self.assertTrue(np.array_equal(b_npy, b_mlx))

        b_npy = np.broadcast_to(a_npy, (1, 10, 20))
        b_mlx = mx.broadcast_to(a_mlx, (1, 10, 20))
        self.assertListEqual(list(b_npy.shape), list(b_mlx.shape))
        self.assertTrue(np.array_equal(b_npy, b_mlx))

        b_npy = np.broadcast_to(1, (10, 20))
        b_mlx = mx.broadcast_to(1, (10, 20))
        self.assertListEqual(list(b_npy.shape), list(b_mlx.shape))
        self.assertTrue(np.array_equal(b_npy, b_mlx))

        with self.assertRaises(ValueError):
            mx.broadcast_to(a_mlx, (-1, 10, 20))

    def test_logsumexp(self):
        def logsumexp(x, axes=None):
            maxs = mx.max(x, axis=axes, keepdims=True)
            return mx.log(mx.sum(mx.exp(x - maxs), axis=axes, keepdims=True)) + maxs

        x = mx.array(
            [
                [1.0, 2.0],
                [3.0, 4.0],
            ]
        )
        self.assertTrue(math.isclose(mx.logsumexp(x).item(), logsumexp(x).item()))

        x = mx.random.uniform(shape=(1025,))
        self.assertTrue(mx.allclose(mx.logsumexp(x), logsumexp(x)))

        # Transposed
        x = mx.random.uniform(shape=(2, 2, 8))
        x = x.swapaxes(0, 1)
        self.assertTrue(mx.allclose(mx.logsumexp(x), logsumexp(x)))

        # Broadcast
        x = mx.broadcast_to(mx.random.uniform(shape=(2, 1, 8)), (2, 2, 8))
        self.assertTrue(mx.allclose(mx.logsumexp(x), logsumexp(x)))

        # Large
        x = mx.random.uniform(shape=(1025,))
        x = mx.broadcast_to(mx.random.uniform(shape=(2, 1, 8)), (2, 2, 8))
        self.assertTrue(mx.allclose(mx.logsumexp(x), logsumexp(x)))

    def test_logsumexp_shape(self):
        # A reduction over all axes with keepdims=False must yield a scalar
        # array (), consistent with every other reduction (sum, prod, max, ...).
        # Regression test: logsumexp's fast path used to squeeze only the last
        # axis, so inputs with size-1 leading dims returned (1,) instead of ().
        def logsumexp(x, axes=None):
            maxs = mx.max(x, axis=axes, keepdims=True)
            return mx.log(mx.sum(mx.exp(x - maxs), axis=axes, keepdims=True)) + maxs

        # Full reduction on size-1-leading-dim inputs -> scalar ().
        for shape in [(1, 2), (1, 1), (1, 5), (1, 1, 8), (1, 1, 1, 4)]:
            x = mx.random.uniform(shape=shape)
            out = mx.logsumexp(x)
            self.assertEqual(out.shape, (), f"shape {shape}")
            self.assertEqual(out.ndim, 0, f"shape {shape}")
            # Same shape as mx.sum and same value as the decomposition.
            self.assertEqual(out.shape, mx.sum(x).shape)
            self.assertTrue(mx.allclose(out, logsumexp(x)))

        # keepdims=True keeps every reduced axis as size 1.
        self.assertEqual(
            mx.logsumexp(mx.random.uniform(shape=(1, 5)), keepdims=True).shape, (1, 1)
        )
        self.assertEqual(
            mx.logsumexp(mx.random.uniform(shape=(1, 1, 8)), keepdims=True).shape,
            (1, 1, 1),
        )

        # Partial reductions over a contiguous suffix of axes with size-1
        # leading dims must squeeze every reduced axis, not only the last one.
        x = mx.random.uniform(shape=(5, 1, 8))
        self.assertEqual(mx.logsumexp(x, axis=[1, 2]).shape, (5,))
        self.assertEqual(mx.logsumexp(x, axis=[1, 2], keepdims=True).shape, (5, 1, 1))
        ref = np.logaddexp.reduce(np.array(x), axis=(1, 2))
        self.assertTrue(np.allclose(np.array(mx.logsumexp(x, axis=[1, 2])), ref))

        self.assertEqual(
            mx.logsumexp(mx.random.uniform(shape=(1, 1, 1, 8)), axis=[1, 2, 3]).shape,
            (1,),
        )

    def test_mean(self):
        x = mx.array(
            [
                [1, 2],
                [3, 4],
            ]
        )
        self.assertEqual(mx.mean(x).item(), 2.5)
        y = mx.mean(x, keepdims=True)
        self.assertEqual(y, mx.array(2.5))
        self.assertEqual(y.shape, (1, 1))

        self.assertEqual(mx.mean(x, axis=0).tolist(), [2, 3])
        self.assertEqual(mx.mean(x, axis=1).tolist(), [1.5, 3.5])

    def test_median(self):
        x = mx.array([])
        with self.assertRaises(ValueError):
            mx.median(x, axis=0)
        x = mx.array([0, 1, 2, 3, 4])
        with self.assertRaises(IndexError):
            mx.median(x, axis=(0, 1))
        with self.assertRaises(ValueError):
            mx.median(x, axis=(0, 0))

        out = mx.median(x)
        self.assertEqual(out.shape, ())
        self.assertEqual(out.item(), 2)
        out = mx.median(x, keepdims=True)
        self.assertEqual(out.shape, (1,))

        x = mx.array([0, 1, 2, 3, 4, 5])
        out = mx.median(x)
        self.assertEqual(out.item(), 2.5)

        x = mx.random.normal((5, 5, 5, 5))
        out = mx.median(x, axis=(0, 2), keepdims=True)
        out_np = np.median(x, axis=(0, 2), keepdims=True)
        self.assertTrue(np.allclose(out, out_np))

        out = mx.median(x, axis=(1, 3), keepdims=True)
        out_np = np.median(x, axis=(1, 3), keepdims=True)
        self.assertTrue(np.allclose(out, out_np))

        out = mx.median(x, axis=(0, 1, 3), keepdims=True)
        out_np = np.median(x, axis=(0, 1, 3), keepdims=True)
        self.assertTrue(np.allclose(out, out_np))

    def test_median_nan(self):
        nan = float("nan")

        # Odd and even lengths, with the NaN in a few different positions.
        for vals in ([1.0, nan, 0.0], [nan, 1.0, 0.0], [1.0, 2.0, nan, 4.0]):
            for dtype in (mx.float16, mx.bfloat16, mx.float32):
                out = mx.median(mx.array(vals, dtype=dtype))
                self.assertTrue(mx.isnan(out).item(), msg=f"{vals} {dtype}")

        x = mx.array([[1.0, nan, 3.0], [4.0, 5.0, 6.0]])
        self.assertTrue(
            np.array_equal(
                np.array(mx.median(x, axis=1)), np.median(x, axis=1), equal_nan=True
            )
        )
        self.assertTrue(
            np.array_equal(
                np.array(mx.median(x, axis=0)), np.median(x, axis=0), equal_nan=True
            )
        )
        self.assertTrue(mx.isnan(mx.median(x)).item())
        self.assertEqual(mx.median(x, axis=1, keepdims=True).shape, (2, 1))

        # Complex NaN propagates too, matching NumPy.
        out = mx.median(mx.array([complex(1, 0), complex(nan, 0), complex(0, 0)]))
        self.assertTrue(mx.isnan(out).item())

        # A NaN-free array is unaffected, and integers are never NaN.
        x = mx.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        self.assertTrue(np.allclose(mx.median(x, axis=1), np.median(x, axis=1)))
        self.assertEqual(mx.median(mx.array([0, 1, 2, 3, 4])).item(), 2)

    def test_var(self):
        x = mx.array(
            [
                [1, 2],
                [3, 4],
            ]
        )
        self.assertEqual(mx.var(x).item(), 1.25)
        y = mx.var(x, keepdims=True)
        self.assertEqual(y, mx.array(1.25))
        self.assertEqual(y.shape, (1, 1))

        self.assertEqual(mx.var(x, axis=0).tolist(), [1.0, 1.0])
        self.assertEqual(mx.var(x, axis=1).tolist(), [0.25, 0.25])

        x = mx.array([1.0, 2.0])
        out = mx.var(x, ddof=2)
        self.assertEqual(out.item(), float("inf"))

        x = mx.array([1.0, 2.0])
        out = mx.var(x, ddof=3)
        self.assertEqual(out.item(), float("inf"))

        x = mx.array([1 + 2j, -3 - 4j, 0.5 - 0.25j])
        x_np = np.array(x)
        self.assertEqual(mx.var(x).dtype, mx.float32)
        self.assertAlmostEqual(mx.var(x).item(), x_np.var().item(), places=5)

    def test_std(self):
        x = mx.random.uniform(shape=(5, 5))
        x_np = np.array(x)
        self.assertAlmostEqual(mx.std(x).item(), x_np.std().item(), places=6)

        x = mx.array([1 + 2j, -3 - 4j, 0.5 - 0.25j])
        x_np = np.array(x)
        self.assertEqual(mx.std(x).dtype, mx.float32)
        self.assertAlmostEqual(mx.std(x).item(), x_np.std().item(), places=5)

    def test_abs(self):
        a = mx.array([-1.0, 1.0, -2.0, 3.0])
        result = mx.abs(a)
        expected = np.abs(a, dtype=np.float32)
        self.assertTrue(np.allclose(result, expected))

        self.assertTrue(np.allclose(a.abs(), abs(a)))

    def test_negative(self):
        a = mx.array([-1.0, 1.0, -2.0, 3.0])
        result = mx.negative(a)
        expected = np.negative(a, dtype=np.float32)
        self.assertTrue(np.allclose(result, expected))

    def test_sign(self):
        a = mx.array([-1.0, 1.0, 0.0, -2.0, 3.0])
        result = mx.sign(a)
        expected = np.sign(a, dtype=np.float32)
        self.assertTrue(np.allclose(result, expected))

        a = mx.array([-1.0, 1.0, 0.0, -2.0, 3.0])
        b = mx.array([-4.0, -3.0, 1.0, 0.0, 3.0])
        c = a + b * 1j
        result = mx.sign(c)
        # np.sign differs in NumPy 1 and 2 so
        # we manually implement the NumPy 2 version here.
        expected = c / np.abs(c)
        self.assertTrue(np.allclose(result, expected))

        # NaN propagates for every floating point type
        for dtype in [mx.float16, mx.bfloat16, mx.float32]:
            x = mx.array([float("nan"), -2.0, -0.0, 0.0, 3.0], dtype=dtype)
            result = mx.sign(x)
            self.assertEqual(result.dtype, dtype)
            self.assertTrue(mx.isnan(result[0]).item())
            self.assertEqual(result[1:].tolist(), [-1.0, 0.0, 0.0, 1.0])

    def test_signbit(self):
        a = mx.array([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf, np.nan, -np.nan])
        result = mx.signbit(a)
        self.assertEqual(result.dtype, mx.bool_)
        self.assertTrue(np.array_equal(result, np.signbit(a)))

        # No NaN here, a cast can change the sign of a NaN.
        a = mx.array([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf])
        expected = np.signbit(a).tolist()
        for dtype in [mx.float16, mx.bfloat16, mx.float64]:
            b = a.astype(dtype, stream=mx.cpu)
            result = mx.signbit(b, stream=mx.cpu)
            self.assertEqual(result.tolist(), expected)

        with self.assertRaisesRegex(ValueError, "complex"):
            mx.signbit(mx.array(1, dtype=mx.complex64))

    def test_copysign(self):
        a = np.array([0.0, -0.0, 2.0, -3.0, np.inf, -np.inf, np.nan], np.float32)
        b = np.array([0.0, -0.0, 1.0, -1.0, np.inf, -np.inf], np.float32)[:, None]
        expected = np.copysign(a, b)
        for dtype in [mx.float16, mx.bfloat16, mx.float32]:
            result = mx.copysign(mx.array(a, dtype), mx.array(b, dtype))
            self.assertEqual(result.dtype, dtype)
            np.testing.assert_array_equal(result.astype(mx.float32), expected)
            np.testing.assert_array_equal(
                mx.signbit(result[:, :-1]), np.signbit(expected[:, :-1])
            )

        self.assertEqual(mx.copysign(mx.array(2.0), -0.0).item(), -2.0)
        self.assertEqual(mx.copysign(-2.0, mx.array(0.0)).item(), 2.0)
        result = mx.copysign(mx.array([1], mx.float16), mx.array([-1], mx.float32))
        self.assertEqual(result.dtype, mx.float32)

        with self.assertRaisesRegex(ValueError, "complex"):
            mx.copysign(mx.array(1j), 1.0)

    def test_logical_not(self):
        a = mx.array([-1.0, 1.0, 0.0, 1.0, -2.0, 3.0])
        result = mx.logical_not(a)
        expected = np.logical_not(a)
        self.assertTrue(np.array_equal(result, expected))

    def test_logical_and(self):
        a = mx.array([True, False, True, False])
        b = mx.array([True, True, False, False])
        result = mx.logical_and(a, b)
        expected = np.logical_and(a, b)
        self.assertTrue(np.array_equal(result, expected))

        # test overloaded operator
        result = a & b
        self.assertTrue(np.array_equal(result, expected))

    def test_logical_or(self):
        a = mx.array([True, False, True, False])
        b = mx.array([True, True, False, False])
        result = mx.logical_or(a, b)
        expected = np.logical_or(a, b)
        self.assertTrue(np.array_equal(result, expected))

        # test overloaded operator
        result = a | b
        self.assertTrue(np.array_equal(result, expected))

    def test_logical_xor(self):
        x = mx.array([True, True, False, False])
        y = mx.array([True, False, True, False])
        self.assertEqual(mx.logical_xor(x, y).tolist(), [False, True, True, False])

    def test_trunc(self):
        a = mx.array([-1.5, -0.5, 0.0, 0.5, 2.7])
        self.assertEqual(mx.trunc(a).tolist(), [-1.0, 0.0, 0.0, 0.0, 2.0])

    def test_square(self):
        a = mx.array([0.1, 0.5, 1.0, 10.0])
        result = mx.square(a)
        expected = np.square(a, dtype=np.float32)

        self.assertTrue(np.allclose(result, expected))

    def test_sqrt(self):
        a = mx.array([0.1, 0.5, 1.0, 10.0])
        result = mx.sqrt(a)
        expected = np.sqrt(a, dtype=np.float32)
        self.assertTrue(np.allclose(result, expected))

    def test_rsqrt(self):
        a = mx.array([0.1, 0.5, 1.0, 10.0])
        result = mx.rsqrt(a)
        expected = 1.0 / np.sqrt(a, dtype=np.float32)
        self.assertTrue(np.allclose(result, expected))

    def test_reciprocal(self):
        a = mx.array([0.1, 0.5, 1.0, 2.0])
        result = mx.reciprocal(a)
        expected = np.reciprocal(a, dtype=np.float32)
        self.assertTrue(np.allclose(result, expected))

    def test_logaddexp(self):
        a = mx.array([0, 1, 2, 9.0])
        b = mx.array([1, 0, 4, 2.5])

        result = mx.logaddexp(a, b)
        expected = np.logaddexp(a, b, dtype=np.float32)

        self.assertTrue(np.allclose(result, expected))

        # Complex test

        a = mx.array([0, 1, 2, 9.0]) + 1j
        b = mx.array([1, 0, 4, 2.5]) + 1j

        result = mx.logaddexp(a, b)
        expected = np_logaddexp(np.array(a), np.array(b))

        self.assertTrue(np.allclose(result, expected))

        a = mx.array([float("nan")])
        b = mx.array([0.0])
        self.assertTrue(math.isnan(mx.logaddexp(a, b).item()))

    def test_hypot(self):
        a = mx.array([3.0, -3.0, -3.0, 0.0, 5.0])
        b = mx.array([4.0, 4.0, -4.0, 0.0, 12.0])
        out = mx.hypot(a, b)
        self.assertTrue(np.allclose(out, np.hypot(np.array(a), np.array(b))))
        self.assertTrue(mx.array_equal(out, mx.hypot(b, a)))
        self.assertTrue(mx.array_equal(out, mx.hypot(-a, b)))
        self.assertTrue(mx.array_equal(out, mx.hypot(a, -b)))
        self.assertTrue(mx.array_equal(out, mx.hypot(-a, -b)))

        x = mx.array([[3.0], [5.0], [8.0]], dtype=mx.float32)
        y = mx.array([[4.0, 0.0, 12.0, 15.0]], dtype=mx.float32)
        rb = mx.hypot(x, y)
        self.assertEqual(rb.shape, (3, 4))
        self.assertTrue(np.allclose(rb, np.hypot(np.array(x), np.array(y))))
        self.assertTrue(np.allclose(mx.hypot(mx.array([3.0]), 4), [5.0]))
        self.assertTrue(np.allclose(mx.hypot(3, mx.array([4.0])), [5.0]))
        with self.assertRaises(ValueError):
            mx.hypot(mx.ones((2, 3)), mx.ones((4, 5)))

        for dt, rtol in [(mx.float16, 1e-3), (mx.bfloat16, 1e-2), (mx.float32, 1e-6)]:
            u = mx.array([3.0, 5.0], dtype=dt)
            v = mx.array([4.0, 12.0], dtype=dt)
            r = mx.hypot(u, v)
            rs = mx.hypot(u, 4.0)
            self.assertEqual(r.dtype, dt)
            self.assertEqual(rs.dtype, dt)
            self.assertTrue(np.allclose(r.astype(mx.float32), [5.0, 13.0], rtol=rtol))
            self.assertTrue(
                np.allclose(
                    rs.astype(mx.float32), [5.0, math.hypot(5.0, 4.0)], rtol=rtol
                )
            )
        r64 = mx.hypot(
            mx.array([3.0], mx.float64), mx.array([4.0], mx.float64), stream=mx.cpu
        )
        self.assertEqual(r64.dtype, mx.float64)
        self.assertTrue(np.allclose(r64, [5.0]))
        rmix = mx.hypot(mx.array([3.0], mx.float16), mx.array([4.0], mx.float32))
        self.assertEqual(rmix.dtype, mx.float32)
        self.assertTrue(np.allclose(rmix, [5.0]))
        ri = mx.hypot(mx.array([3], mx.int32), mx.array([4], mx.int32))
        self.assertEqual(ri.dtype, mx.float32)
        self.assertTrue(np.allclose(ri, [5.0]))

        inf, nan = float("inf"), float("nan")
        a_sp = mx.array([inf, nan, inf, -inf, -0.0, nan], dtype=mx.float32)
        b_sp = mx.array([nan, inf, inf, nan, -0.0, 4.0], dtype=mx.float32)
        r_sp = np.array(mx.hypot(a_sp, b_sp))
        self.assertTrue(np.all(np.isposinf(r_sp[:4])))
        self.assertEqual(r_sp[4], 0.0)
        self.assertFalse(np.signbit(r_sp[4]))
        self.assertTrue(np.isnan(r_sp[5]))

        for dt, vals, rtol in [
            (mx.float16, [40000.0, 1e-4], 2e-3),
            (mx.float32, [1e30, 1e-30], 1e-5),
        ]:
            v = mx.array(vals, dtype=dt)
            ref = np.hypot(
                np.array(vals, dtype=np.float64), np.array(vals, dtype=np.float64)
            )
            self.assertTrue(
                np.allclose(mx.hypot(v, v).astype(mx.float32), ref, rtol=rtol, atol=0)
            )

        z = mx.array([1 + 2j], dtype=mx.complex64)
        with self.assertRaises(ValueError):
            mx.hypot(z, z)

        @mx.compile
        def fused(u, v):
            return mx.hypot(u, v) + 1.0

        self.assertTrue(
            np.allclose(fused(mx.array([3.0, 5.0]), mx.array([4.0, 12.0])), [6.0, 14.0])
        )

    def test_log(self):
        a = mx.array([1, 0.5, 10, 100])
        result = mx.log(a)
        expected = np.log(a, dtype=np.float32)

        self.assertTrue(np.allclose(result, expected))

        a = mx.array(1.0) + 1j * mx.array(2.0)
        result = mx.log(a)
        expected = np.log(np.array(a))
        self.assertTrue(np.allclose(result, expected))

    def test_log2(self):
        a = mx.array([0.5, 1, 2, 10, 16])
        result = mx.log2(a)
        expected = np.log2(a, dtype=np.float32)

        self.assertTrue(np.allclose(result, expected))

        a = mx.array(1.0) + 1j * mx.array(2.0)
        result = mx.log2(a)
        expected = np.log2(np.array(a))
        self.assertTrue(np.allclose(result, expected))

    def test_log10(self):
        a = mx.array([0.1, 1, 10, 20, 100])
        result = mx.log10(a)
        expected = np.log10(a, dtype=np.float32)

        self.assertTrue(np.allclose(result, expected))

        a = mx.array(1.0) + 1j * mx.array(2.0)
        result = mx.log10(a)
        expected = np.log10(np.array(a))
        self.assertTrue(np.allclose(result, expected))

    def test_exp(self):
        a = mx.array([0, 0.5, -0.5, 5])
        result = mx.exp(a)
        expected = np.exp(a, dtype=np.float32)

        self.assertTrue(np.allclose(result, expected))

    def test_expm1(self):
        a = mx.array([-88, -87, 0, 0.5, -0.5, 5, 87, 88, 89, 90])
        result = mx.expm1(a)
        errs = np.seterr(over="ignore")
        expected = np.expm1(a)
        np.seterr(over=errs["over"])
        self.assertTrue(np.allclose(result, expected, rtol=1e-3, atol=1e-4))

        # Complex is not supported and has to say so rather than quietly
        # computing on the real part
        z = mx.array([1 + 2j], mx.complex64)
        with self.assertRaises(ValueError):
            mx.sigmoid(z)
        with self.assertRaises(ValueError):
            mx.arctan2(z, z)

    def test_expm1_argument_reduction(self):
        x = np.array([-10, -1, -0.5, 0, 0.5, 1, 3, 10], dtype=np.float32)
        expected = np.expm1(x.astype(np.float64))
        result = mx.expm1(mx.array(x))
        np.testing.assert_allclose(result, expected, rtol=2e-7, atol=0)

    def test_expm1_complex(self):
        z = np.array(
            [1 + 2j, -1 - 0.5j, 1e-4 + 1e-4j, -20 + 3j, 0.5j, 3 + 0j],
            dtype=np.complex64,
        )
        expected = np.expm1(z.astype(np.complex128)).astype(np.complex64)
        result = mx.expm1(mx.array(z))
        self.assertEqual(result.dtype, mx.complex64)
        np.testing.assert_allclose(result, expected, rtol=1e-6)

        inf, nan = float("inf"), float("nan")
        cases = [
            (complex(0.0, 0.0), complex(0.0, 0.0)),
            (complex(-0.0, 0.0), complex(0.0, 0.0)),
            (complex(1.0, inf), complex(nan, nan)),
            (complex(1.0, nan), complex(nan, nan)),
            (complex(inf, 0.0), complex(inf, 0.0)),
            (complex(nan, 0.0), complex(nan, 0.0)),
            (complex(nan, 1.0), complex(nan, nan)),
            (complex(nan, nan), complex(nan, nan)),
        ]
        for x, expected in cases:
            with self.subTest(x=x):
                out = mx.expm1(mx.array(x, mx.complex64)).item()
                np.testing.assert_array_equal(out.real, expected.real)
                np.testing.assert_array_equal(out.imag, expected.imag)
                if x == 0:
                    self.assertFalse(np.signbit(out.real))

        # Gradients of expm1 are the same as those of exp
        a = mx.array([0.3 + 0.2j], mx.complex64)
        for transform in (mx.vjp, mx.jvp):
            _, out = transform(mx.expm1, [a], [mx.ones_like(a)])
            _, expected = transform(mx.exp, [a], [mx.ones_like(a)])
            self.assertTrue(mx.allclose(out[0], expected[0]))

    def test_exp_argument_reduction(self):
        x = np.linspace(-87, 87, 10001, dtype=np.float32)
        expected = np.exp(x.astype(np.float64))
        result = mx.exp(mx.array(x))
        np.testing.assert_allclose(result, expected, rtol=2e-7, atol=0)

    def test_erf(self):
        inputs = [-5, 0.0, 0.5, 1.0, 2.0, 10.0]
        x = mx.array(inputs)
        expected = np.array([math.erf(i) for i in inputs])
        self.assertTrue(np.allclose(mx.erf(x), expected))

        # Complex is not supported and has to say so rather than abort
        z = mx.array([1 + 2j], mx.complex64)
        with self.assertRaises(ValueError):
            mx.erf(z)
        with self.assertRaises(ValueError):
            mx.erfinv(z)

    def test_erfinv(self):
        inputs = [-5.0, -1.0, 0.5, 0.0, 0.5, 1.0, 5.0]
        x = mx.array(inputs)
        # Output of:
        # scipy.special.erfinv([-5.0, -1.0, 0.5, 0.0, 0.5, 1.0, 5.0])
        expected = np.array(
            [
                float("nan"),
                -float("inf"),
                0.47693628,
                0.0,
                0.47693628,
                float("inf"),
                float("nan"),
            ]
        ).astype(np.float32)
        self.assertTrue(np.allclose(mx.erfinv(x), expected, equal_nan=True))

        result = mx.erfinv(mx.array([0.9999999403953552] * 8))
        expected = mx.array([3.8325066566467285] * 8)
        self.assertTrue(mx.allclose(result, expected))

    def test_sin(self):
        a = mx.array(
            [0, math.pi / 4, math.pi / 2, math.pi, 3 * math.pi / 4, 2 * math.pi]
        )
        result = mx.sin(a)
        expected = np.sin(a, dtype=np.float32)

        self.assertTrue(np.allclose(result, expected))

        # Large arguments still have to land in [-1, 1]
        big = np.array([1e8, 1e9, 1e10, 1e20, 1e30], dtype=np.float32)
        for op, npop in [(mx.sin, np.sin), (mx.cos, np.cos)]:
            out = np.array(op(mx.array(big)))
            self.assertTrue(np.all(np.abs(out) <= 1.0))
            self.assertTrue(np.allclose(out, npop(big), atol=1e-6))

    def test_cos(self):
        a = mx.array(
            [0, math.pi / 4, math.pi / 2, math.pi, 3 * math.pi / 4, 2 * math.pi]
        )
        result = mx.cos(a)
        expected = np.cos(a, dtype=np.float32)

        self.assertTrue(np.allclose(result, expected))

    def test_degrees(self):
        a = mx.array(
            [0, math.pi / 4, math.pi / 2, math.pi, 3 * math.pi / 4, 2 * math.pi]
        )
        result = mx.degrees(a)
        expected = np.degrees(a, dtype=np.float32)

        self.assertTrue(np.allclose(result, expected))

        a = math.pi
        result = mx.degrees(a)
        expected = np.degrees(a, dtype=np.float32)

        self.assertTrue(np.allclose(result, expected))

    def test_radians(self):
        a = mx.array([0.0, 45.0, 90.0, 180.0, 270.0, 360.0])
        result = mx.radians(a)
        expected = np.radians(a, dtype=np.float32)

        self.assertTrue(np.allclose(result, expected))

        a = 45.0
        result = mx.degrees(a)
        expected = np.degrees(a, dtype=np.float32)

        self.assertTrue(np.allclose(result, expected))

    def test_log1p(self):
        a = mx.array([1, 0.5, 10, 100])
        result = mx.log1p(a)
        expected = np.log1p(a, dtype=np.float32)

        self.assertTrue(np.allclose(result, expected))

        # Complex test
        a = mx.array([1, 0.5, 10, 100]) + 1j
        result = mx.log1p(a)
        expected = np.log1p(a, dtype=np.complex64)

        self.assertTrue(np.allclose(result, expected))

    def test_sigmoid(self):
        a = mx.array([0.0, 1.0, -1.0, 5.0, -5.0])
        result = mx.sigmoid(a)
        expected = 1 / (1 + np.exp(-a, dtype=np.float32))
        self.assertTrue(np.allclose(result, expected))

        # Low precision
        a = mx.array(-8.0).astype(mx.float16)
        self.assertNotEqual(mx.sigmoid(a).item(), 0.0)
        a = mx.array(8.0).astype(mx.float16)
        self.assertNotEqual(mx.sigmoid(a).item(), 1.0)

    def test_allclose(self):
        a = mx.array(1.0)
        b = mx.array(1.0)

        self.assertTrue(mx.allclose(a, b).item())

        b = mx.array(1.1)
        self.assertFalse(mx.allclose(a, b).item())
        self.assertTrue(mx.allclose(a, b, 0.1).item())
        self.assertFalse(mx.allclose(a, b, 0.01).item())
        self.assertTrue(mx.allclose(a, b, 0.01, 0.1).item())

        c = mx.array(float("inf"))
        self.assertTrue(mx.allclose(c, c).item())

    def test_isclose(self):
        a = mx.array([float("inf"), float("inf"), float("-inf")])
        b = mx.array([float("inf"), float("-inf"), float("-inf")])

        self.assertListEqual(mx.isclose(a, b).tolist(), [True, False, True])

        a = mx.array([np.nan])
        self.assertListEqual(mx.isclose(a, a).tolist(), [False])

        a = mx.array([np.nan])
        self.assertListEqual(mx.isclose(a, a, equal_nan=True).tolist(), [True])

    def test_isin(self):
        a = mx.array([[1, 2], [3, 4]])
        test_elements = mx.array([1, 4, 5])
        self.assertEqual(
            mx.isin(a, test_elements).tolist(), [[True, False], [False, True]]
        )
        self.assertEqual(
            mx.isin(a, test_elements, invert=True).tolist(),
            [[False, True], [True, False]],
        )

        # test_elements is flattened before the comparison
        self.assertEqual(
            mx.isin(a, mx.array([[2], [3]])).tolist(), [[False, True], [True, False]]
        )

        # an empty test set matches nothing
        self.assertEqual(
            mx.isin(a, mx.array([])).tolist(), [[False, False], [False, False]]
        )

        # matches numpy, including broadcasting over the shape of the first argument
        for el, te in [
            (np.arange(10), np.array([2, 3, 7, 11])),
            (np.array([1.5, 2.5, 3.5]), np.array([2.5, 4.5])),
            (np.array(3), np.array([1, 2, 3])),
        ]:
            for invert in (False, True):
                self.assertEqual(
                    mx.isin(mx.array(el), mx.array(te), invert=invert).tolist(),
                    np.isin(el, te, invert=invert).tolist(),
                )

    def test_all(self):
        a = mx.array([[True, False], [True, True]])

        self.assertFalse(mx.all(a).item())
        self.assertEqual(mx.all(a, keepdims=True).shape, (1, 1))
        self.assertFalse(mx.all(a, axis=[0, 1]).item())
        self.assertEqual(mx.all(a, axis=[0]).tolist(), [True, False])
        self.assertEqual(mx.all(a, axis=[1]).tolist(), [False, True])
        self.assertEqual(mx.all(a, axis=0).tolist(), [True, False])
        self.assertEqual(mx.all(a, axis=1).tolist(), [False, True])

    def test_any(self):
        a = mx.array([[True, False], [False, False]])

        self.assertTrue(mx.any(a).item())
        self.assertEqual(mx.any(a, keepdims=True).shape, (1, 1))
        self.assertTrue(mx.any(a, axis=[0, 1]).item())
        self.assertEqual(mx.any(a, axis=[0]).tolist(), [True, False])
        self.assertEqual(mx.any(a, axis=[1]).tolist(), [True, False])
        self.assertEqual(mx.any(a, axis=0).tolist(), [True, False])
        self.assertEqual(mx.any(a, axis=1).tolist(), [True, False])

    def test_subnormal_bool_cast(self):
        f32_sub = mx.array(np.array([0x00000001], dtype=np.uint32)).view(mx.float32)
        f16_sub = mx.array(np.array([0x0001], dtype=np.uint16)).view(mx.float16)
        bf16_sub = mx.array(np.array([0x0001], dtype=np.uint16)).view(mx.bfloat16)

        self.assertTrue(f32_sub.astype(mx.bool_).item())
        self.assertTrue(f16_sub.astype(mx.bool_).item())
        self.assertTrue(bf16_sub.astype(mx.bool_).item())
        self.assertTrue(mx.any(f32_sub).item())
        self.assertTrue(mx.any(f16_sub).item())
        self.assertTrue(mx.any(bf16_sub).item())
        self.assertTrue(mx.all(f32_sub).item())
        self.assertTrue(mx.all(f16_sub).item())
        self.assertTrue(mx.all(bf16_sub).item())

    def test_complex_bool_cast(self):
        # True if either part is nonzero, as in numpy
        x_np = np.array(
            [0j, 1j, 1 + 0j, complex(-0.0, -0.0), complex(np.nan, 0.0)],
            dtype=np.complex64,
        )
        x = mx.array(x_np)
        self.assertEqual(x.astype(mx.bool_).tolist(), x_np.astype(bool).tolist())
        self.assertEqual(mx.logical_not(x).tolist(), np.logical_not(x_np).tolist())
        self.assertTrue(mx.any(mx.array([0j, 1j])).item())
        self.assertTrue(mx.all(mx.array([1j, 1 + 0j])).item())
        self.assertFalse(mx.any(mx.array([complex(0.0, -0.0), 0j])).item())

        out = mx.array([True, False]).astype(mx.complex64)
        self.assertEqual(out.tolist(), [1 + 0j, 0j])

    def test_stop_gradient(self):
        def func(x):
            return mx.sum(2 * x + mx.stop_gradient(3 * x))

        x = mx.array([0.0, 0.1, -3])
        expected = [2, 2, 2]

        self.assertListEqual(mx.grad(func)(x).tolist(), expected)

    def test_kron(self):
        # Basic vector test
        x = mx.array([1, 2])
        y = mx.array([3, 4])
        z = mx.kron(x, y)
        self.assertEqual(z.tolist(), [3, 4, 6, 8])

        # Basic matrix test
        x = mx.array([[1, 2], [3, 4]])
        y = mx.array([[0, 5], [6, 7]])
        z = mx.kron(x, y)
        self.assertEqual(
            z.tolist(),
            [[0, 5, 0, 10], [6, 7, 12, 14], [0, 15, 0, 20], [18, 21, 24, 28]],
        )

        # Test with different dimensions
        x = mx.array([1, 2])  # (2,)
        y = mx.array([[3, 4], [5, 6]])  # (2, 2)
        z = mx.kron(x, y)
        self.assertEqual(z.tolist(), [[3, 4, 6, 8], [5, 6, 10, 12]])

        # Test with empty array
        x = mx.array([])
        y = mx.array([1, 2])
        with self.assertRaises(ValueError):
            mx.kron(x, y)

    def test_take(self):
        # Shape: 4 x 3 x 2
        values = [
            [[1, 3], [-2, -2], [-3, -2]],
            [[2, 4], [-3, 2], [-4, -2]],
            [[2, 3], [2, 4], [2, 1]],
            [[1, -5], [3, -1], [2, 3]],
        ]

        a = mx.array(values)
        a_npy = np.array(values)

        indices = [0, -1]
        flatten_take = mx.take(a, mx.array(indices)).tolist()
        flatten_take_expected = np.take(a_npy, np.array(indices)).tolist()
        self.assertListEqual(flatten_take, flatten_take_expected)

        indices = [-1, 2, 0]
        axis_take = mx.take(a, mx.array(indices), axis=0).tolist()
        axis_take_expected = np.take(a_npy, np.array(indices), axis=0).tolist()
        self.assertListEqual(axis_take, axis_take_expected)

        indices = [0, 0, -2]
        axis_take = mx.take(a, mx.array(indices), axis=1).tolist()
        axis_take_expected = np.take(a_npy, np.array(indices), axis=1).tolist()
        self.assertListEqual(axis_take, axis_take_expected)

        indices = [0, -1, -1]
        axis_take = mx.take(a, mx.array(indices), axis=-1).tolist()
        axis_take_expected = np.take(a_npy, np.array(indices), axis=-1).tolist()
        self.assertListEqual(axis_take, axis_take_expected)

        a_npy = np.arange(8 * 8 * 8, dtype=np.int32)
        a_npy = a_npy.reshape((8, 8, 8))
        idx_npy = np.arange(6, dtype=np.uint32)
        idx_npy = idx_npy.reshape((2, 3))
        a_mlx = mx.array(a_npy)
        idx_mlx = mx.array(idx_npy)

        a_npy_taken = np.take(a_npy, idx_npy)
        a_mlx_taken = mx.take(a_mlx, idx_mlx)
        self.assertEqual(a_npy_taken.shape, a_mlx_taken.shape)
        self.assertListEqual(a_npy_taken.tolist(), a_mlx_taken.tolist())

        a_npy_taken = np.take(a_npy, idx_npy, axis=0)
        a_mlx_taken = mx.take(a_mlx, idx_mlx, axis=0)
        self.assertEqual(a_npy_taken.shape, a_mlx_taken.shape)
        self.assertListEqual(a_npy_taken.tolist(), a_mlx_taken.tolist())

        a_npy_taken = np.take(a_npy, idx_npy, axis=1)
        a_mlx_taken = mx.take(a_mlx, idx_mlx, axis=1)
        self.assertEqual(a_npy_taken.shape, a_mlx_taken.shape)
        self.assertListEqual(a_npy_taken.tolist(), a_mlx_taken.tolist())

        a_npy_taken = np.take(a_npy, idx_npy, axis=2)
        a_mlx_taken = mx.take(a_mlx, idx_mlx, axis=2)
        self.assertEqual(a_npy_taken.shape, a_mlx_taken.shape)
        self.assertListEqual(a_npy_taken.tolist(), a_mlx_taken.tolist())

        # Take with integer index
        a = mx.arange(8).reshape(2, 4)
        out = mx.take(a, 1, axis=0)
        self.assertTrue(mx.array_equal(out, mx.array([4, 5, 6, 7])))
        out = mx.take(a, 1, axis=1)
        self.assertTrue(mx.array_equal(out, mx.array([1, 5])))
        out = mx.take(a, -1, axis=0)
        self.assertTrue(mx.array_equal(out, mx.array([4, 5, 6, 7])))
        self.assertEqual(mx.take(a, -1).item(), 7)

        # Take with multi-dim scalar preserves dims
        out = mx.take(a, mx.array(1), axis=0)
        self.assertEqual(out.shape, (4,))

        out = mx.take(a, mx.array([1]), axis=0)
        self.assertEqual(out.shape, (1, 4))

        out = mx.take(a, mx.array([[1]]), axis=0)
        self.assertEqual(out.shape, (1, 1, 4))

        # Take from empty array works in some cases
        a = mx.zeros((4, 0))
        out = mx.take(a, mx.array([1, 2]), axis=0)
        self.assertEqual(out.shape, (2, 0))
        self.assertEqual(out.dtype, a.dtype)
        with self.assertRaises(ValueError):
            mx.take(a, mx.array([[1]]), axis=1)

    def test_take_along_axis_negative_narrow_index(self):
        for idx_dt, n in [(np.int8, 200), (np.int16, 40000)]:
            a_np = np.arange(n)
            idx_np = np.array([-1, -2, 5], dtype=idx_dt)
            out = mx.take_along_axis(mx.array(a_np), mx.array(idx_np), axis=0)
            self.assertTrue(np.array_equal(np.take_along_axis(a_np, idx_np, 0), out))

    def test_take_along_axis(self):
        a_np = np.arange(8).reshape(2, 2, 2)
        a_mlx = mx.array(a_np)
        idx_np = np.array([1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0])
        idx_mlx = mx.array(idx_np)

        for ax in [None, 0, 1, 2]:
            if ax is None:
                shape = [-1]
            else:
                shape = [2] * 3
                shape[ax] = 3
            out_np = np.take_along_axis(a_np, idx_np.reshape(shape), axis=ax)
            out_mlx = mx.take_along_axis(a_mlx, mx.reshape(idx_mlx, shape), axis=ax)
            self.assertTrue(np.array_equal(out_np, np.array(out_mlx)))

        # Take along an empty axis works only with empty indices
        a = mx.zeros((3, 0))
        with self.assertRaises(ValueError):
            mx.take_along_axis(a, mx.zeros((3, 2), mx.int32), axis=1)
        with self.assertRaises(ValueError):
            mx.take_along_axis(a, mx.zeros((2,), mx.int32), axis=None)
        out = mx.take_along_axis(a, mx.zeros((3, 0), mx.int32), axis=1)
        mx.eval(out)
        self.assertEqual(out.shape, (3, 0))
        out = mx.take_along_axis(mx.zeros((0, 0)), mx.zeros((1, 2), mx.int32), axis=1)
        mx.eval(out)
        self.assertEqual(out.shape, (0, 2))

    def test_indexing_large_strided_view(self):
        # A strided view whose logical size fits int32 can still reach past
        # INT32_MAX elements through its strides; indexing ops must use 64-bit
        # offsets for the source/update span.
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
            return

        rows, stride, cols = 2**20, 2**11 + 64, 16
        a = (mx.arange(rows) % 251 + 1).astype(mx.uint8)[:, None] + mx.zeros(
            (1, stride), mx.uint8
        )
        mx.eval(a)
        v = a[:, :cols]

        boundary = (2**31 - 1) // stride
        ids = mx.array([0, boundary + 1, boundary + 3, rows - 1])
        expected = (ids.astype(mx.uint32) % 251 + 1).astype(mx.uint8)
        expected = mx.broadcast_to(expected[:, None], (ids.size, cols))

        self.assertTrue(mx.array_equal(mx.take(v, ids, axis=0), expected))

        idx = mx.broadcast_to(ids[:, None], (ids.size, cols))
        self.assertTrue(mx.array_equal(mx.take_along_axis(v, idx, axis=0), expected))

        # Slice update writing the strided view into a contiguous target.
        t = mx.zeros((rows, cols), mx.uint8)
        t[:, :] = v
        mx.eval(t)
        self.assertTrue(mx.array_equal(t[ids], expected))

        # Scatter with the strided view as the update array.
        t = mx.zeros((rows, cols), mx.uint8).at[mx.arange(rows)].add(v)
        mx.eval(t)
        self.assertTrue(mx.array_equal(t[ids], expected))

        # Slice update with reduction into a large target.
        t = mx.zeros((rows, stride), mx.uint8).at[:, :cols].add(v)
        mx.eval(t)
        self.assertTrue(mx.array_equal(t[ids, :cols], expected))

    def test_along_axis_invalid_axis(self):
        # Negative out of bounds axes used to slip past the bounds check
        # (unsigned arithmetic made it dead code) and either raise an internal
        # error or segfault. See also expand_dims in test_expand_dims.
        a = mx.arange(24).reshape(2, 3, 4)
        idx = mx.zeros(a.shape, dtype=mx.int32)
        values = mx.ones(a.shape, dtype=a.dtype)

        for ax in [3, 4, 100, -4, -5, -100]:
            with self.assertRaises(IndexError):
                mx.take_along_axis(a, idx, axis=ax)
            with self.assertRaises(IndexError):
                mx.put_along_axis(a, idx, values, axis=ax)

        # Valid negative axes still work
        for ax in [-1, -2, -3]:
            self.assertEqual(mx.take_along_axis(a, idx, axis=ax).shape, a.shape)
            self.assertEqual(mx.put_along_axis(a, idx, values, axis=ax).shape, a.shape)

    def test_cross_invalid_axis(self):
        a = mx.array([1.0, 2.0, 3.0])
        b = mx.array([4.0, 5.0, 6.0])
        for ax in [1, 2, -2, -50]:
            with self.assertRaises(IndexError):
                mx.linalg.cross(a, b, axis=ax)

    def test_put_along_axis_negative_narrow_index(self):
        for idx_dt, n in [(np.int8, 200), (np.int16, 40000)]:
            a_np = np.arange(n, dtype=np.int32)
            idx_np = np.array([-1, -2, 5], dtype=idx_dt)
            vals_np = np.array([-10, -20, -30], dtype=np.int32)
            out = mx.put_along_axis(
                mx.array(a_np), mx.array(idx_np), mx.array(vals_np), axis=0
            )
            np.put_along_axis(a_np, idx_np, vals_np, axis=0)
            self.assertTrue(np.array_equal(a_np, out))

    def test_put_along_axis(self):
        for ax in [None, 0, 1, 2]:
            a_np = np.arange(16).reshape(2, 2, 4).astype(np.int32)
            a_mlx = mx.array(a_np)

            if ax is None:
                idx_np = np.random.permutation(a_np.size)
                values_np = np.random.randint(low=0, high=100, size=(16,))
            else:
                shape = list(a_np.shape)
                shape[ax] = 2
                idx_np = np.random.choice(a_np.shape[ax], replace=False, size=(2,))
                idx_np = np.expand_dims(idx_np, list(range(1, 2 - ax + 1)))
                idx_np = np.broadcast_to(idx_np, shape)
                values_np = np.random.randint(low=0, high=100, size=shape)

            idx_np.astype(np.int32)
            values_np.astype(a_np.dtype)

            idx_mlx = mx.array(idx_np)
            values_mlx = mx.array(values_np)

            np.put_along_axis(a_np, idx_np, values_np, axis=ax)
            out_mlx = mx.put_along_axis(a_mlx, idx_mlx, values_mlx, axis=ax)
            self.assertTrue(np.array_equal(a_np, out_mlx))

        source = mx.zeros((1, 1, 8, 32))
        indices = mx.array([0, 2, 4, 5]).reshape((1, 1, 4, 1))
        update = mx.array(1.0)

        out_mlx = mx.put_along_axis(source, indices, update, axis=-2)
        out_np = np.array(source)
        np.put_along_axis(out_np, np.array(indices), np.array(update), axis=-2)
        self.assertTrue(np.array_equal(out_np, np.array(out_mlx)))

        a = mx.array([], mx.float32)
        b = mx.put_along_axis(a, a, a, axis=None)
        mx.eval(b)
        self.assertEqual(b.size, 0)
        self.assertEqual(b.shape, a.shape)

        # Put along an empty axis works only with empty indices
        a = mx.zeros((3, 0))
        with self.assertRaises(ValueError):
            mx.put_along_axis(a, mx.zeros((3, 2), mx.int32), mx.array(1.0), axis=1)
        with self.assertRaises(ValueError):
            mx.put_along_axis(a, mx.zeros((2,), mx.int32), mx.array(1.0), axis=None)
        out = mx.put_along_axis(a, mx.zeros((3, 0), mx.int32), mx.array(1.0), axis=1)
        mx.eval(out)
        self.assertEqual(out.shape, (3, 0))
        a = mx.zeros((0, 0))
        out = mx.put_along_axis(a, mx.zeros((1, 2), mx.int32), mx.array(1.0), axis=1)
        mx.eval(out)
        self.assertEqual(out.shape, (0, 0))

        # 64-bit outputs are not supported by the Metal scatter and should
        # raise a clean error rather than failing the Metal JIT build. The CPU
        # and CUDA backends handle them fine.
        idx = mx.array([[0], [1], [2], [3]])
        for dt in (mx.int64, mx.uint64):
            x = mx.zeros((4, 8), dtype=dt)
            upd = mx.ones((4, 1), dtype=dt)
            if mx.metal.is_available():
                with self.assertRaises(ValueError):
                    mx.eval(mx.put_along_axis(x, idx, upd, axis=1, stream=mx.gpu))
            out = mx.put_along_axis(x, idx, upd, axis=1, stream=mx.cpu)
            self.assertEqual(out.dtype, dt)
            mx.eval(out)

    def test_split(self):
        a = mx.array([1, 2, 3])
        splits = mx.split(a, 3)
        for e, x in enumerate(splits):
            self.assertEqual(x.item(), e + 1)

        a = mx.array([[1, 2], [3, 4], [5, 6]])
        x, y, z = mx.split(a, 3, axis=0)
        self.assertEqual(x.tolist(), [[1, 2]])
        self.assertEqual(y.tolist(), [[3, 4]])
        self.assertEqual(z.tolist(), [[5, 6]])

        with self.assertRaises(IndexError):
            mx.split(a, 3, axis=2)

        a = mx.arange(8)
        x, y, z = mx.split(a, [1, 5])
        self.assertEqual(x.tolist(), [0])
        self.assertEqual(y.tolist(), [1, 2, 3, 4])
        self.assertEqual(z.tolist(), [5, 6, 7])

    def test_flip(self):
        a_np = np.arange(6).reshape(2, 3)
        a = mx.array(a_np)
        for axis in [None, 0, 1, -1, (0, 1)]:
            self.assertTrue(
                np.array_equal(mx.flip(a, axis=axis), np.flip(a_np, axis=axis)),
                msg=f"axis={axis}",
            )

        # 1D
        b_np = np.array([1, 2, 3, 4])
        self.assertTrue(np.array_equal(mx.flip(mx.array(b_np)), np.flip(b_np)))

        with self.assertRaises(IndexError):
            mx.flip(a, axis=2)

    def test_unstack(self):
        a_np = np.arange(6).reshape(3, 2)
        a = mx.array(a_np)

        self.assertIsInstance(mx.unstack(a), tuple)
        self.assertIsInstance(mx.unstack(a, axis=1), tuple)
        self.assertEqual(mx.unstack(mx.zeros((0, 2)), axis=0), ())

        for axis in [0, 1, -1]:
            parts = mx.unstack(a, axis=axis)
            expected = np.unstack(a_np, axis=axis)
            self.assertEqual(len(parts), len(expected))
            for p, e in zip(parts, expected):
                self.assertTrue(np.array_equal(p, e))
                self.assertEqual(p.shape, e.shape)

        # Default axis is 0.
        self.assertTrue(np.array_equal(mx.unstack(a)[1], np.unstack(a_np)[1]))

        # stack is the inverse of unstack.
        self.assertTrue(mx.array_equal(mx.stack(mx.unstack(a, axis=1), axis=1), a))

        with self.assertRaises(IndexError):
            mx.unstack(a, axis=2)

    def test_split_invalid_num_splits(self):
        """Regression: split with num_splits <= 0 should raise, not crash."""
        a = mx.arange(6)

        # num_splits = 0: should raise cleanly (was UB via divide-by-zero)
        with self.assertRaises(ValueError):
            mx.split(a, 0)

        # num_splits = -1: should raise cleanly (was SIGBUS via huge allocation)
        with self.assertRaises(ValueError):
            mx.split(a, -1)

        # Also check with explicit axis
        b = mx.zeros((4, 6))
        with self.assertRaises(ValueError):
            mx.split(b, 0, axis=1)
        with self.assertRaises(ValueError):
            mx.split(b, -2, axis=0)

    def test_arange_overload_dispatch(self):
        with self.assertRaises(ValueError):
            a = mx.arange(float("nan"), 1, 5)
        with self.assertRaises(ValueError):
            a = mx.arange(0, float("nan"), 5)
        with self.assertRaises(ValueError):
            a = mx.arange(0, 2, float("nan"))
        with self.assertRaises(ValueError):
            a = mx.arange(0, float("inf"), float("inf"))
        with self.assertRaises(ValueError):
            a = mx.arange(float("inf"), 1, float("inf"))
        with self.assertRaises(ValueError):
            a = mx.arange(float("inf"), 1, 5)
        with self.assertRaises(ValueError):
            INT_MAX = 2147483647
            a = mx.arange(0, INT_MAX + 1, 1)
        with self.assertRaises(ValueError):
            a = mx.arange(0, 2**40)

        a = mx.arange(5)
        expected = [0, 1, 2, 3, 4]
        self.assertListEqual(a.tolist(), expected)

        a = mx.arange(1, 5)
        expected = [1, 2, 3, 4]
        self.assertListEqual(a.tolist(), expected)

        a = mx.arange(-3, step=-1)
        expected = [0, -1, -2]
        self.assertListEqual(a.tolist(), expected)

        a = mx.arange(-3, None, -1)
        expected = [0, -1, -2]
        self.assertListEqual(a.tolist(), expected)

        a = mx.arange(stop=2, step=0.5)
        expected = [0, 0.5, 1.0, 1.5]
        self.assertListEqual(a.tolist(), expected)

        with self.assertRaises(TypeError):
            mx.arange(start=1, step=2)

        a = mx.arange(stop=3)
        expected = [0, 1, 2]
        self.assertListEqual(a.tolist(), expected)

        # A zero step has no defined length; it must raise rather than divide by
        # zero and cast the resulting nan/inf to int (undefined behavior).
        with self.assertRaises(ValueError):
            mx.arange(2, 2, 0)
        with self.assertRaises(ValueError):
            mx.arange(0, 5, 0)

    def test_arange_inferred_dtype(self):
        a = mx.arange(5)
        self.assertEqual(a.dtype, mx.int32)

        a = mx.arange(5.0)
        self.assertEqual(a.dtype, mx.float32)

        a = mx.arange(1, 3.0)
        self.assertEqual(a.dtype, mx.float32)

        a = mx.arange(1, 3, dtype=mx.float32)
        self.assertEqual(a.dtype, mx.float32)

        a = mx.arange(1, 5, 1)
        self.assertEqual(a.dtype, mx.int32)

        a = mx.arange(1.0, 5, 1)
        self.assertEqual(a.dtype, mx.float32)

        a = mx.arange(1, 5.0, 1)
        self.assertEqual(a.dtype, mx.float32)

        a = mx.arange(1, 5, 1.0)
        self.assertEqual(a.dtype, mx.float32)

        a = mx.arange(1.0, 3.0, 0.2, dtype=mx.int32)
        self.assertEqual(a.dtype, mx.int32)

        # Integers that do not fit in int32 widen the inferred dtype to int64,
        # matching the scalar inference of mx.array and numpy.
        a = mx.arange(2**40, 2**40 + 3)
        self.assertEqual(a.dtype, mx.int64)
        self.assertListEqual(a.tolist(), [2**40, 2**40 + 1, 2**40 + 2])

        a = mx.arange(-(2**40), -(2**40) + 3)
        self.assertEqual(a.dtype, mx.int64)
        self.assertListEqual(a.tolist(), [-(2**40), -(2**40) + 1, -(2**40) + 2])

        # int32 boundaries themselves still infer int32.
        a = mx.arange(2**31 - 3, 2**31 - 1)
        self.assertEqual(a.dtype, mx.int32)
        self.assertListEqual(a.tolist(), [2**31 - 3, 2**31 - 2])

        a = mx.arange(-(2**31), -(2**31) + 2)
        self.assertEqual(a.dtype, mx.int32)
        self.assertListEqual(a.tolist(), [-(2**31), -(2**31) + 1])

        # The first values that no longer fit widen as well.
        a = mx.arange(-(2**31) - 1, -(2**31) + 1)
        self.assertEqual(a.dtype, mx.int64)
        self.assertListEqual(a.tolist(), [-(2**31) - 1, -(2**31)])

        # A large step also widens the inferred dtype.
        a = mx.arange(2**40, 2**40 + 3, 2**40)
        self.assertEqual(a.dtype, mx.int64)
        self.assertListEqual(a.tolist(), [2**40])

        a = mx.arange(stop=2, step=2**40)
        self.assertEqual(a.dtype, mx.int64)
        self.assertListEqual(a.tolist(), [0])

        # A negative step with widened values.
        a = mx.arange(2**40 + 3, 2**40, -1)
        self.assertEqual(a.dtype, mx.int64)
        self.assertListEqual(a.tolist(), [2**40 + 3, 2**40 + 2, 2**40 + 1])

        # The stop-only overload widens too, even for an empty result.
        a = mx.arange(stop=2**40, step=-1)
        self.assertEqual(a.dtype, mx.int64)
        self.assertEqual(a.shape, (0,))

        # An explicit dtype takes precedence over the widened inference.
        a = mx.arange(2**40, 2**40 + 3, dtype=mx.int32)
        self.assertEqual(a.dtype, mx.int32)

        # A float in the mix still infers float32.
        a = mx.arange(0.5, 2**40, 2**39)
        self.assertEqual(a.dtype, mx.float32)

    def test_arange_corner_cases_cast(self):
        a = mx.arange(0, 3, 0.2, dtype=mx.int32)
        expected = [0] * 15
        self.assertListEqual(a.tolist(), expected)
        self.assertEqual(a.dtype, mx.int32)

        a = mx.arange(-1, -4, -0.9, dtype=mx.int32)
        expected = [-1] * 4
        self.assertListEqual(a.tolist(), expected)
        self.assertEqual(a.dtype, mx.int32)

        a = mx.arange(-1, -20, -1.2, dtype=mx.int32)
        expected = [
            -1,
            -2,
            -3,
            -4,
            -5,
            -6,
            -7,
            -8,
            -9,
            -10,
            -11,
            -12,
            -13,
            -14,
            -15,
            -16,
        ]
        self.assertListEqual(a.tolist(), expected)
        self.assertEqual(a.dtype, mx.int32)

        a = mx.arange(0, 10, 100)
        expected = [0]
        self.assertListEqual(a.tolist(), expected)
        self.assertEqual(a.dtype, mx.int32)

        a = mx.arange(10, 0, 1)
        expected = []
        self.assertListEqual(a.tolist(), expected)

        a = mx.arange(10, 0, float("inf"))
        expected = []
        self.assertListEqual(a.tolist(), expected)

        a = mx.arange(0, 10, float("inf"))
        expected = [0]
        self.assertListEqual(a.tolist(), expected)

        a = mx.arange(0, -10, float("-inf"))
        expected = [0]
        self.assertListEqual(a.tolist(), expected)

        # The range crossing the int32 limit widens the dtype to int64 instead
        # of saturating or wrapping.
        n = mx.iinfo(mx.int32).max
        result = mx.arange(n - 1, n + 3)
        self.assertEqual(result.shape, (4,))
        self.assertEqual(result.dtype, mx.int64)
        self.assertEqual(result.tolist(), [n - 1, n, n + 1, n + 2])

        # An explicit dtype keeps the previous wrapping behaviour.
        result = mx.arange(n - 1, n + 3, dtype=mx.int32)
        self.assertEqual(result.shape, (4,))
        self.assertEqual(result.dtype, mx.int32)
        self.assertEqual(result.tolist(), [n - 1, n, -2147483648, -2147483647])

    def test_hanning_general(self):
        a = mx.hanning(10)
        expected = np.hanning(10)
        self.assertTrue(np.allclose(a, expected, atol=1e-5))

        a = mx.hanning(1)
        self.assertEqual(a.item(), 1.0)

        a = mx.hanning(0)
        self.assertEqual(a.size, 0)
        self.assertEqual(a.dtype, mx.float32)

    def test_hamming_general(self):
        a = mx.hamming(10)
        expected = np.hamming(10)
        self.assertTrue(np.allclose(a, expected, atol=1e-5))

        a = mx.hamming(1)
        self.assertEqual(a.item(), 1.0)

        a = mx.hamming(0)
        self.assertEqual(a.size, 0)
        self.assertEqual(a.dtype, mx.float32)

    def test_bartlett_general(self):
        a = mx.bartlett(10)
        expected = np.bartlett(10)
        self.assertTrue(np.allclose(a, expected, atol=1e-5))

        a = mx.bartlett(1)
        self.assertEqual(a.item(), 1.0)

        a = mx.bartlett(0)
        self.assertEqual(a.size, 0)
        self.assertEqual(a.dtype, mx.float32)

    def test_blackman_general(self):
        a = mx.blackman(10)
        expected = np.blackman(10)
        self.assertTrue(np.allclose(a, expected, atol=1e-5))

        a = mx.blackman(1)
        self.assertEqual(a.item(), 1.0)

        a = mx.blackman(0)
        self.assertEqual(a.size, 0)
        self.assertEqual(a.dtype, mx.float32)

    def test_unary_ops(self):
        def test_ops(npop, mlxop, x, y, atol, rtol):
            r_np = npop(x)
            r_mlx = mlxop(y)
            mx.eval(r_mlx)
            self.assertTrue(np.allclose(r_np, r_mlx, atol=atol, rtol=rtol))

        x = np.random.rand(18, 28, 38)
        for op in ["abs", "exp", "log", "square", "sqrt"]:
            with self.subTest(op=op):
                float_dtypes = [("float16", 1e-3, 1e-3), ("float32", 1e-6, 1e-5)]

                for dtype, atol, rtol in float_dtypes:
                    with self.subTest(dtype=dtype):
                        x_ = x.astype(getattr(np, dtype))
                        y_ = mx.array(x_)
                        test_ops(getattr(np, op), getattr(mx, op), x_, y_, atol, rtol)

    def test_unary_ops_from_non_array(self):
        unary_ops = [
            "abs",
            "exp",
            "log",
            "square",
            "sqrt",
            "sin",
            "cos",
            "tan",
            "sinh",
            "cosh",
            "tanh",
            "sign",
            "negative",
            "expm1",
            "arcsin",
            "arccos",
            "arctan",
            "arcsinh",
            "arctanh",
            "degrees",
            "radians",
            "log2",
            "log10",
            "log1p",
            "floor",
            "ceil",
            "conjugate",
        ]

        x = 0.5
        x_np = np.random.rand(10).astype(np.float32)
        for op in unary_ops:
            with self.subTest(op=op):
                # Test from scalar
                expected = getattr(np, op)(x)
                out = getattr(mx, op)(x)

                # Check close
                self.assertTrue(np.allclose(expected, out, equal_nan=True))

                # Test from NumPy
                expected = getattr(np, op)(x_np)
                out = getattr(mx, op)(x_np)

                # Check close
                self.assertTrue(np.allclose(expected, np.array(out), equal_nan=True))

    def test_trig_ops(self):
        def test_ops(npop, mlxop, x, y, atol, rtol):
            r_np = npop(x)
            r_mlx = mlxop(y)
            mx.eval(r_mlx)

            self.assertTrue(
                np.allclose(r_np, r_mlx, atol=atol, rtol=rtol, equal_nan=True)
            )

        x = np.random.rand(9, 12, 18)
        xi = np.random.rand(9, 12, 18)
        base_ops = ["sin", "cos", "tan"]
        hyperbolic_ops = ["sinh", "cosh", "tanh"]
        all_fwd_ops = base_ops + hyperbolic_ops

        for op in all_fwd_ops:
            with self.subTest(op=op):
                float_dtypes = [("float16", 1e-3, 1e-3), ("float32", 1e-6, 1e-5)]

                for dtype, atol, rtol in float_dtypes:
                    with self.subTest(dtype=dtype):
                        x_ = x.astype(getattr(np, dtype))
                        y_ = mx.array(x_)
                        test_ops(getattr(np, op), getattr(mx, op), x_, y_, atol, rtol)

            with self.subTest(op=op):
                dtype = "complex64"
                with self.subTest(dtype=dtype):
                    x_ = x + 1.0j * xi
                    x_ = x_.astype(getattr(np, dtype))
                    y_ = mx.array(x_)
                    test_ops(getattr(np, op), getattr(mx, op), x_, y_, 1e-5, 1e-5)

            with self.subTest(op="arc" + op):
                float_dtypes = [("float16", 1e-3, 1e-3), ("float32", 1e-6, 1e-5)]
                op_inv = "arc" + op

                for dtype, atol, rtol in float_dtypes:
                    with self.subTest(dtype=dtype):
                        np_op_fwd = getattr(np, op)
                        x_ = np_op_fwd(x).astype(getattr(np, dtype))
                        y_ = mx.array(x_)
                        test_ops(
                            getattr(np, op_inv), getattr(mx, op_inv), x_, y_, atol, rtol
                        )

        # Test grads
        np_vjp_funcs = {
            "sin": lambda primal, cotan: cotan * np.cos(primal),
            "cos": lambda primal, cotan: -cotan * np.sin(primal),
            "tan": lambda primal, cotan: cotan / (np.cos(primal) ** 2),
            "sinh": lambda primal, cotan: cotan * np.cosh(primal),
            "cosh": lambda primal, cotan: cotan * np.sinh(primal),
            "tanh": lambda primal, cotan: cotan / (np.cosh(primal) ** 2),
            "arcsin": lambda primal, cotan: cotan / np.sqrt(1.0 - primal**2),
            "arccos": lambda primal, cotan: -cotan / np.sqrt(1.0 - primal**2),
            "arctan": lambda primal, cotan: cotan / (1.0 + primal**2),
            "arctan2": lambda primal, cotan: cotan / (1.0 + primal**2),
            "arcsinh": lambda primal, cotan: cotan / np.sqrt(primal**2 + 1),
            "arccosh": lambda primal, cotan: cotan / np.sqrt(primal**2 - 1),
            "arctanh": lambda primal, cotan: cotan / (1.0 - primal**2),
        }
        with self.subTest(name="grads"):
            for op in all_fwd_ops:
                with self.subTest(op=op):
                    primal_np = xi.astype(np.float32)
                    primal_mx = mx.array(primal_np)
                    x_ = x.astype(np.float32)
                    y_ = mx.array(x_)
                    op_ = op

                    def np_vjp(x):
                        return np_vjp_funcs[op_](primal_np, x)

                    def mx_vjp(x):
                        return mx.vjp(getattr(mx, op_), [primal_mx], [x])[1][0]

                    test_ops(np_vjp, mx_vjp, x_, y_, 1e-5, 1e-5)

                with self.subTest(op="arc" + op):
                    np_op_fwd = getattr(np, op)
                    primal_np = np_op_fwd(xi).astype(np.float32)

                    # To avoid divide by zero error
                    if op == "cosh":
                        primal_np[np.isclose(primal_np, 1.0)] += 1e-3
                    elif op == "cos":
                        primal_np[np.isclose(primal_np, 1.0)] -= 1e-3

                    primal_mx = mx.array(primal_np)
                    x_ = x.astype(np.float32)
                    y_ = mx.array(x_)
                    op_ = "arc" + op

                    def np_vjp(x):
                        return np_vjp_funcs[op_](primal_np, x)

                    def mx_vjp(x):
                        return mx.vjp(getattr(mx, op_), [primal_mx], [x])[1][0]

                    test_ops(np_vjp, mx_vjp, x_, y_, 1e-5, 1e-5)

    def test_binary_ops(self):
        def test_ops(npop, mlxop, x1, x2, y1, y2, atol):
            r_np = npop(x1, x2)
            r_mlx = mlxop(y1, y2)
            mx.eval(r_mlx)
            self.assertTrue(np.allclose(r_np, r_mlx, atol=atol))

            r_np = npop(x1[:1], x2)
            r_mlx = mlxop(y1[:1], y2)
            mx.eval(r_mlx)
            self.assertTrue(np.allclose(r_np, r_mlx, atol=atol))

            r_np = npop(x1[:, :1], x2)
            r_mlx = mlxop(y1[:, :1], y2)
            mx.eval(r_mlx)
            self.assertTrue(np.allclose(r_np, r_mlx, atol=atol))

            r_np = npop(x1[:, :, :1], x2)
            r_mlx = mlxop(y1[:, :, :1], y2)
            mx.eval(r_mlx)
            self.assertTrue(np.allclose(r_np, r_mlx, atol=atol))

        x1 = np.maximum(np.random.rand(18, 28, 38), 0.1)
        x2 = np.maximum(np.random.rand(18, 28, 38), 0.1)
        y1 = mx.array(x1)
        y2 = mx.array(x2)
        mx.eval(y1, y2)
        for op in [
            "add",
            "subtract",
            "multiply",
            "divide",
            "floor_divide",
            "maximum",
            "minimum",
            "power",
        ]:
            with self.subTest(op=op):
                int_dtypes = [
                    "int8",
                    "int16",
                    "int32",
                    "int64",
                    "uint8",
                    "uint16",
                    "uint32",
                    "uint64",
                ]
                float_dtypes = ["float16", "float32"]

                dtypes = {
                    "divide": float_dtypes,
                    "power": float_dtypes,
                    "floor_divide": ["float32"] + int_dtypes,
                }
                dtypes = dtypes.get(op, int_dtypes + float_dtypes)

                for dtype in dtypes:
                    atol = 1e-3 if dtype == "float16" else 1e-6
                    with self.subTest(dtype=dtype):
                        m = 10 if dtype in int_dtypes else 1
                        x1_ = (x1 * m).astype(getattr(np, dtype))
                        x2_ = (x2 * m).astype(getattr(np, dtype))
                        y1_ = mx.array(x1_)
                        y2_ = mx.array(x2_)
                        test_ops(
                            getattr(np, op), getattr(mx, op), x1_, x2_, y1_, y2_, atol
                        )

    def test_irregular_binary_ops(self):
        # Check transposed binary ops
        dims = [2, 3, 4, 5]
        size = 3
        trial_mul = 2
        np.random.seed(0)
        for d in dims:
            anp = np.random.randint(-20, 20, (size**d,)).reshape([size] * d)
            bnp = np.random.randint(-20, 20, (size**d,)).reshape([size] * d)
            for _ in range(trial_mul * d):
                amlx = mx.array(anp)
                bmlx = mx.array(bnp)
                a_t = np.random.permutation(d).tolist()
                b_t = np.random.permutation(d).tolist()
                outnp = np.add(anp.transpose(a_t), bnp.transpose(b_t))
                outmlx = mx.add(mx.transpose(amlx, a_t), mx.transpose(bmlx, b_t))
                self.assertTrue(np.array_equal(outnp, outmlx))

        # Check broadcast binary ops
        for d in dims:
            anp = np.random.randint(-20, 20, (size**d,)).reshape([size] * d)
            for n_bsx in range(d):
                bnp = np.random.randint(-20, 20, (size**n_bsx,)).reshape([size] * n_bsx)
                for _ in range(trial_mul * d):
                    amlx = mx.array(anp)
                    bmlx = mx.array(bnp)
                    b_shape = [1] * (d - n_bsx) + [size] * n_bsx
                    np.random.shuffle(b_shape)
                    outnp = np.add(anp, bnp.reshape(b_shape))
                    outmlx = mx.add(amlx, mx.reshape(bmlx, b_shape))
                    self.assertTrue(np.array_equal(outnp, outmlx))

        # Check strided binary ops
        for d in dims:
            a = np.random.randint(-20, 20, (10,) * d)
            b = np.random.randint(-20, 20, (10,) * d)
            a_ = mx.array(a)
            b_ = mx.array(b)
            for t in permutations(range(d)):
                for s in range(d):
                    idx = tuple(
                        [slice(None)] * s
                        + [slice(None, None, 2)]
                        + [slice(None)] * (d - s - 1)
                    )
                    c = a.transpose(t)[idx] + b[idx]
                    c_ = mx.transpose(a_, t)[idx] + b_[idx]
                    self.assertTrue(np.array_equal(c, c_))

    def test_softmax(self):
        cases = [(np.float32, 1e-6, 1e-5), (np.float16, 1e-3, 2e-3)]

        for dtype, atol, rtol in cases:
            a_npy = np.random.randn(16, 8, 32).astype(dtype)
            a_mlx = mx.array(a_npy)

            def np_softmax(x, axis):
                x = x.astype(np.float32)
                ex = np.exp(x - np.max(x, axis=axis, keepdims=True))
                return ex / np.sum(ex, axis=axis, keepdims=True)

            for axes in (None, 0, 1, 2, (0, 1), (1, 2), (0, 2), (0, 1, 2)):
                b_npy = np_softmax(a_npy, axes)
                b_mlx = mx.softmax(a_mlx, axes)
                self.assertTrue(np.allclose(b_npy, b_mlx, atol=atol, rtol=rtol))

        for s in [100, 2049, 4097, 8193]:
            a = np.full(s, -np.inf)
            a[-1] = 0.0
            a = mx.softmax(mx.array(a))
            self.assertFalse(np.any(np.isnan(a)))
            self.assertTrue((a[:-1] < 1e-9).all())
            self.assertEqual(a[-1], 1)

        # Sliced inputs
        y = mx.random.uniform(shape=(8, 4))
        out = mx.softmax(y[:, 0:2], axis=-1)
        self.assertAlmostEqual(out.sum().item(), 8.0, 5)

        # Precise
        for t in [mx.float16, mx.bfloat16]:
            a = (10 * mx.random.normal(shape=(1024,))).astype(t)
            out_expect = mx.softmax(a.astype(mx.float32)).astype(t)
            out = mx.softmax(a, axis=-1, precise=True)
            self.assertTrue(mx.allclose(out_expect, out, atol=1e-6))

        # All Infs give NaNs
        for n in [127, 128, 129]:
            x = mx.full((n,), vals=-float("inf"))
            self.assertTrue(mx.all(mx.isnan(mx.softmax(x))))

        # Transposed inputs
        a = mx.random.uniform(shape=(32, 32, 32))
        b = mx.softmax(a, axis=-1)
        c = mx.softmax(a.swapaxes(0, 1), axis=-1).swapaxes(0, 1)
        self.assertEqual((b - c).abs().max().item(), 0.0)

        with self.assertRaises(ValueError):
            mx.softmax(mx.array(1.0), axis=-1)

    def test_softmax_integer(self):
        a = [[1, 2], [3, 4]]
        for dtype in (mx.uint8, mx.int32):
            for axis in (None, 0, 1):
                out = mx.softmax(mx.array(a, dtype), axis=axis)
                expected = mx.softmax(mx.array(a, mx.float32), axis=axis)
                self.assertEqual(out.dtype, mx.float32)
                self.assertTrue(mx.allclose(out, expected))

                empty = mx.softmax(mx.zeros((2, 0), dtype), axis=axis)
                self.assertEqual(empty.dtype, mx.float32)
                self.assertEqual(empty.shape, (2, 0))

    def test_concatenate(self):
        a_npy = np.random.randn(32, 32, 32)
        b_npy = np.random.randn(32, 32, 32)
        a_mlx = mx.array(a_npy)
        b_mlx = mx.array(b_npy)

        for axis in (None, 0, 1, 2):
            for p in permutations([0, 1, 2]):
                c_npy = np.concatenate([a_npy, np.transpose(b_npy, p)], axis=axis)
                c_mlx = mx.concatenate([a_mlx, mx.transpose(b_mlx, p)], axis=axis)
                self.assertEqual(list(c_npy.shape), list(c_mlx.shape))
                self.assertTrue(np.allclose(c_npy, c_mlx, atol=1e-6))

        with self.assertRaises(ValueError):
            a = mx.array([[1, 2], [1, 2], [1, 2]])
            b = mx.array([1, 2])
            mx.concatenate([a, b], axis=0)

        # Cocnatenate with 0-sized array
        a = mx.zeros((2, 0, 2))
        b = mx.zeros((2, 2, 2))
        out = mx.concatenate([a, b], axis=1)
        self.assertTrue(mx.array_equal(out, b))

    def test_concatenate_large_offsets(self):
        # Row 2**27 of the output starts at offset 2**31
        rows = 2**27 + 1
        a = mx.broadcast_to(mx.array([[1, 2, 3]], mx.uint8), (rows, 3))
        b = mx.broadcast_to(mx.array([[4] * 13], mx.uint8), (rows, 13))
        y = mx.concatenate([a, b], axis=1)
        self.assertEqual(y[-1].tolist(), [1, 2, 3] + [4] * 13)

    def test_meshgrid(self):
        x = mx.array([1, 2, 3], dtype=mx.int32)
        y = np.array([1, 2, 3], dtype=np.int32)

        # Test return type is a tuple
        self.assertIsInstance(mx.meshgrid(x), tuple)
        self.assertIsInstance(mx.meshgrid(x, x), tuple)
        self.assertIsInstance(mx.meshgrid(x, x, x, sparse=True), tuple)

        # Test single input
        a_mlx = mx.meshgrid(x)
        a_np = np.meshgrid(y)
        self.assertEqualArray(a_mlx[0], mx.array(a_np[0]))

        # Test sparse
        a_mlx, b_mlx, c_mlx = mx.meshgrid(x, x, x, sparse=True)
        a_np, b_np, c_np = np.meshgrid(y, y, y, sparse=True)
        self.assertEqualArray(a_mlx, mx.array(a_np))
        self.assertEqualArray(b_mlx, mx.array(b_np))
        self.assertEqualArray(c_mlx, mx.array(c_np))

        # Test different lengths
        x = mx.array([1, 2], dtype=mx.int32)
        y = mx.array([1, 2, 3], dtype=mx.int32)
        z = np.array([1, 2], dtype=np.int32)
        w = np.array([1, 2, 3], dtype=np.int32)
        a_mlx, b_mlx = mx.meshgrid(x, y)
        a_np, b_np = np.meshgrid(z, w)
        self.assertEqualArray(a_mlx, mx.array(a_np))
        self.assertEqualArray(b_mlx, mx.array(b_np))

        # Test empty input
        x = mx.array([], dtype=mx.int32)
        y = np.array([], dtype=np.int32)
        a_mlx = mx.meshgrid(x)
        a_np = np.meshgrid(y)
        self.assertEqualArray(a_mlx[0], mx.array(a_np[0]))

        # Test float32 input
        x = mx.array([1.1, 2.2, 3.3], dtype=mx.float32)
        y = np.array([1.1, 2.2, 3.3], dtype=np.float32)
        a_mlx = mx.meshgrid(x, x, x)
        a_np = np.meshgrid(y, y, y)
        self.assertEqualArray(a_mlx[0], mx.array(a_np[0]))
        self.assertEqualArray(a_mlx[1], mx.array(a_np[1]))
        self.assertEqualArray(a_mlx[2], mx.array(a_np[2]))

        # Test ij indexing
        x = mx.array([1.1, 2.2, 3.3, 4.4, 5.5], dtype=mx.float32)
        y = np.array([1.1, 2.2, 3.3, 4.4, 5.5], dtype=np.float32)
        a_mlx = mx.meshgrid(x, x, indexing="ij")
        a_np = np.meshgrid(y, y, indexing="ij")
        self.assertEqualArray(a_mlx[0], mx.array(a_np[0]))
        self.assertEqualArray(a_mlx[1], mx.array(a_np[1]))

        # Test different lengths, sparse, and ij indexing
        a = mx.array([1, 2], dtype=mx.int64)
        b = mx.array([1, 2, 3], dtype=mx.int64)
        c = mx.array([1, 2, 3, 4], dtype=mx.int64)
        x = np.array([1, 2], dtype=np.int64)
        y = np.array([1, 2, 3], dtype=np.int64)
        z = np.array([1, 2, 3, 4], dtype=np.int64)
        a_mlx, b_mlx, c_mlx = mx.meshgrid(a, b, c, sparse=True, indexing="ij")
        a_np, b_np, c_np = np.meshgrid(x, y, z, sparse=True, indexing="ij")
        self.assertEqualArray(a_mlx, mx.array(a_np))
        self.assertEqualArray(b_mlx, mx.array(b_np))
        self.assertEqualArray(c_mlx, mx.array(c_np))

    def test_pad(self):
        pad_width_and_values = [
            ([(1, 1), (1, 1), (1, 1)], 0),
            ([(1, 1), (1, 1), (1, 1)], 5),
            ([(3, 0), (0, 2), (5, 7)], 0),
            ([(3, 0), (0, 2), (5, 7)], -7),
            ([(0, 0), (0, 0), (0, 0)], 0),
        ]

        for pw, v in pad_width_and_values:
            with self.subTest(pad_width=pw, value=v):
                a_npy = np.random.randn(16, 16, 16).astype(np.float32)
                a_mlx = mx.array(a_npy)

                b_npy = np.pad(a_npy, pw, constant_values=v)
                b_mlx = mx.pad(a_mlx, pw, constant_values=v)

                self.assertEqual(list(b_npy.shape), list(b_mlx.shape))
                self.assertTrue(np.allclose(b_npy, b_mlx, atol=1e-6))

                b_npy = np.pad(a_npy, pw, mode="edge")
                b_mlx = mx.pad(a_mlx, pw, mode="edge")

                self.assertEqual(list(b_npy.shape), list(b_mlx.shape))
                self.assertTrue(np.allclose(b_npy, b_mlx, atol=1e-6))

        a = mx.zeros((1, 1, 1))
        self.assertEqual(mx.pad(a, 1).shape, (3, 3, 3))
        self.assertEqual(mx.pad(a, (1,)).shape, (3, 3, 3))
        self.assertEqual(mx.pad(a, [1]).shape, (3, 3, 3))
        self.assertEqual(mx.pad(a, (1, 2)).shape, (4, 4, 4))
        self.assertEqual(mx.pad(a, [(1, 2)]).shape, (4, 4, 4))
        self.assertEqual(mx.pad(a, ((1, 2),)).shape, (4, 4, 4))
        self.assertEqual(mx.pad(a, ((1, 2), (2, 1), (2, 2))).shape, (4, 4, 5))

        # Test grads
        a_fwd = mx.array(np.random.rand(16, 16).astype(np.float32))
        a_bwd = mx.ones((22, 22))

        def f(x):
            return mx.pad(x, ((4, 2), (2, 4)))

        _, df = mx.vjp(f, [a_fwd], [a_bwd])
        self.assertTrue(mx.allclose(a_bwd[4:-2, 2:-4], df[0]).item())

    def test_pad_large_offsets(self):
        # Row 2**27 of the output starts at offset 2**31
        rows = 2**27 + 1
        x = mx.broadcast_to(mx.array([[1, 2, 3]], mx.uint8), (rows, 3))
        y = mx.pad(x, ((0, 0), (0, 13)))
        self.assertEqual(y[-1].tolist(), [1, 2, 3] + [0] * 13)

    def test_where(self):
        self.assertCmpNumpy([True, mx.array([[1, 2], [3, 4]]), 1], mx.where, np.where)
        self.assertCmpNumpy([True, 1, mx.array([[1, 2], [3, 4]])], mx.where, np.where)
        self.assertCmpNumpy(
            [
                mx.array([[True, False], [False, True]]),
                mx.array([[1, 2], [3, 4]]),
                mx.array([5, 6]),
            ],
            mx.where,
            np.where,
        )

        # Check non-contiguous input with several dimensions
        shape = [1, 2, 2, 3, 3, 1]
        strides = [16, 4, 1, 4, 1, 1]
        x = mx.ones(shape=(1, 4, 4, 1))
        x = mx.as_strided(x, shape, strides)
        out = mx.where(mx.isnan(x), mx.nan, x)
        self.assertTrue(mx.allclose(out, mx.ones_like(out)))

    def test_nan_to_num(self):
        a = mx.array([6, float("inf"), 2, 0])
        out_mx = mx.nan_to_num(a)
        out_np = np.nan_to_num(a)
        self.assertTrue(np.allclose(out_mx, out_np))

        for t in [mx.float32, mx.float16]:
            a = mx.array([float("inf"), 6.9, float("nan"), float("-inf")]).astype(t)
            out_mx = mx.nan_to_num(a)
            out_np = np.nan_to_num(a)
            self.assertTrue(np.allclose(out_mx, out_np))

            a = mx.array([float("inf"), 6.9, float("nan"), float("-inf")]).astype(t)
            out_np = np.nan_to_num(a, nan=0.0, posinf=1000, neginf=-1000)
            out_mx = mx.nan_to_num(a, nan=0.0, posinf=1000, neginf=-1000)
            self.assertTrue(np.allclose(out_mx, out_np))

        # bfloat16 has no numpy analogue; infinities should clamp to the
        # dtype's largest finite value, not 0
        a = mx.array([float("inf"), 6.9, float("nan"), float("-inf")]).astype(
            mx.bfloat16
        )
        out_mx = mx.nan_to_num(a)
        bf_max = mx.finfo(mx.bfloat16).max
        expected = mx.array([bf_max, 6.9, 0.0, -bf_max]).astype(mx.bfloat16)
        self.assertTrue(mx.array_equal(out_mx, expected))

        # float64 (CPU only)
        a = mx.array([float("nan"), float("inf"), -float("inf"), 1.5], dtype=mx.float64)
        out = mx.nan_to_num(a, stream=mx.cpu)
        self.assertEqual(out.dtype, mx.float64)
        expected = np.nan_to_num(np.array(a.tolist(), dtype=np.float64))
        self.assertTrue(np.array_equal(np.array(out.tolist()), expected))

    def test_pad_reflect_symmetric(self):
        # mx.pad reflect/symmetric must match numpy.pad exactly. Covers
        # in-bounds, multi-reflect (pad larger than the axis, exercising the
        # tiling loop), asymmetric
        # per-axis widths, zero-width sides, and degenerate axes (n == 1, n == 2).
        cases = [
            ((8,), [(2, 3)]),
            ((8,), [(0, 4)]),
            ((8,), [(3, 0)]),
            ((8,), [(7, 8)]),
            ((4,), [(10, 7)]),  # multi-reflect
            ((4,), [(20, 20)]),  # multi-reflect, both sides
            ((3,), [(9, 1)]),  # multi-reflect
            ((1,), [(3, 2)]),  # degenerate axis
            ((2,), [(5, 6)]),  # smallest non-trivial, multi-reflect
            ((5, 6), [(2, 3), (1, 2)]),
            ((5, 6), [(9, 9), (11, 0)]),  # both axes multi-reflect
            ((3, 4, 5), [(1, 1), (0, 0), (2, 2)]),
            ((3, 4, 5), [(4, 4), (0, 0), (7, 3)]),
        ]
        for mode in ("reflect", "symmetric"):
            for shape, pw in cases:
                a_npy = np.random.randn(*shape).astype(np.float32)
                a_mlx = mx.array(a_npy)
                b_npy = np.pad(a_npy, pw, mode=mode)
                b_mlx = mx.pad(a_mlx, pw, mode=mode)
                self.assertEqual(b_mlx.shape, tuple(b_npy.shape))
                self.assertTrue(
                    np.array_equal(np.array(b_mlx), b_npy),
                    msg=f"mismatch mode={mode} shape={shape} pad={pw}",
                )
                self.assertEqual(b_mlx.dtype, mx.float32)

        # An empty axis cannot be extended; numpy raises for these too.
        # Used to hang in an infinite loop rather than raise.
        for mode in ("reflect", "symmetric"):
            with self.assertRaises(ValueError):
                mx.pad(mx.array([]), 2, mode=mode)
            with self.assertRaises(ValueError):
                mx.pad(mx.zeros((0, 3)), [(1, 1), (0, 0)], mode=mode)
            # A zero-width pad on the empty axis stays allowed
            out = mx.pad(mx.zeros((0, 3)), [(0, 0), (2, 1)], mode=mode)
            self.assertEqual(out.shape, (0, 6))

    def test_as_strided(self):
        x_npy = np.random.randn(128).astype(np.float32)
        x_mlx = mx.array(x_npy)

        shapes = [(10, 10), (5, 5), (2, 20), (10,)]
        strides = [(3, 3), (7, 1), (1, 5), (4,)]
        for shape, stride in zip(shapes, strides):
            for offset in [0, 1, 3]:
                y_npy = np.lib.stride_tricks.as_strided(
                    x_npy[offset:], shape, np.multiply(stride, 4)
                )
                y_mlx = mx.as_strided(x_mlx, shape, stride, offset)
                self.assertTrue(np.array_equal(y_npy, y_mlx))

        x = mx.random.uniform(shape=(32,))
        y = mx.as_strided(x, (x.size,), (-1,), x.size - 1)
        self.assertTrue(mx.array_equal(y, x[::-1]))

        with self.assertRaises(ValueError):
            mx.as_strided(x, (-2, 3), (3, 1), 0)

    def test_logcumsumexp(self):
        npop = np.logaddexp.accumulate
        mxop = mx.logcumsumexp

        a_npy = np.random.randn(32, 32, 32).astype(np.float32)
        a_mlx = mx.array(a_npy)

        for axis in (0, 1, 2):
            c_npy = npop(a_npy, axis=axis)
            c_mlx = mxop(a_mlx, axis=axis)
            self.assertTrue(np.allclose(c_npy, c_mlx, rtol=1e-3, atol=1e-3))

        edge_cases_npy = [
            np.float32([-float("inf")] * 8),
            np.float32([-float("inf"), 0, -float("inf")]),
            np.float32([-float("inf"), float("inf"), -float("inf")]),
        ]
        edge_cases_mlx = [mx.array(a) for a in edge_cases_npy]

        for a_npy, a_mlx in zip(edge_cases_npy, edge_cases_mlx):
            c_npy = npop(a_npy, axis=0)
            c_mlx = mxop(a_mlx, axis=0)
            self.assertTrue(np.allclose(c_npy, c_mlx, rtol=1e-3, atol=1e-3))

        # Complex tests

        a_npy = np.array([1, 2, 3]).astype(np.float32) + 1j
        a_mlx = mx.array(a_npy)
        c_npy = np_cumlogaddexp(a_npy, axis=-1)
        c_mlx = mxop(a_mlx, axis=-1)
        self.assertTrue(np.allclose(c_npy, c_mlx, rtol=1e-3, atol=1e-3))

    def test_scan_invalid_axis(self):
        a = mx.arange(24).reshape(2, 3, 4)

        for op in ["cumsum", "cumprod", "cummax", "cummin", "logcumsumexp"]:
            mxop = getattr(mx, op)
            for ax in [3, 4, 100, -4, -5, -100]:
                with self.assertRaises(IndexError):
                    mxop(a, axis=ax)

            # Valid negative axes still work and agree with the positive one
            for ax in [-1, -2, -3]:
                out_neg = mxop(a, axis=ax)
                out_pos = mxop(a, axis=ax + a.ndim)
                self.assertTrue(mx.array_equal(out_neg, out_pos))

    def test_scans(self):
        a_npy = np.random.randn(32, 32, 32).astype(np.float32)
        a_mlx = mx.array(a_npy)

        for op in ["cumsum", "cumprod"]:
            npop = getattr(np, op)
            mxop = getattr(mx, op)
            for axis in (None, 0, 1, 2):
                c_npy = npop(a_npy, axis=axis)
                c_mlx = mxop(a_mlx, axis=axis)
                self.assertTrue(np.allclose(c_npy, c_mlx, rtol=1e-3, atol=1e-3))

        # Complex test

        a_npy = np.random.randn(32, 32, 32).astype(np.float32) + 0.5j
        a_mlx = mx.array(a_npy)

        for op in ["cumsum", "cumprod"]:
            npop = getattr(np, op)
            mxop = getattr(mx, op)
            for axis in (None, 0, 1, 2):
                c_npy = npop(a_npy, axis=axis)
                c_mlx = mxop(a_mlx, axis=axis)
                self.assertTrue(np.allclose(c_npy, c_mlx, rtol=1e-3, atol=1e-3))

        a_mlx = mx.random.randint(shape=(32, 32, 32), low=-100, high=100)
        for dt in [mx.int32, mx.int64]:
            mxx = a_mlx.astype(dt)
            npx = np.array(mxx)
            for op in ["cumsum", "cumprod"]:
                npop = getattr(np, op)
                mxop = getattr(mx, op)
                for axis in (None, 0, 1, 2):
                    c_npy = npop(npx, axis=axis, dtype=npx.dtype)
                    c_mlx = mxop(mxx, axis=axis)
                    self.assertTrue(np.array_equal(c_npy, c_mlx))

        a_mlx = mx.random.randint(shape=(32, 32, 32), low=-100, high=100)
        for op in ["cumsum", "cumprod", "cummax", "cummin"]:
            mxop = getattr(mx, op)
            c1 = mxop(a_mlx, axis=2)
            c2 = mxop(a_mlx, axis=2, inclusive=False, reverse=False)
            self.assertTrue(mx.array_equal(c1[:, :, :-1], c2[:, :, 1:]))
            c1 = mxop(a_mlx, axis=1)
            c2 = mxop(a_mlx, axis=1, inclusive=False, reverse=False)
            self.assertTrue(mx.array_equal(c1[:, :-1, :], c2[:, 1:, :]))
            c1 = mxop(a_mlx, axis=0)
            c2 = mxop(a_mlx, axis=0, inclusive=False, reverse=False)
            self.assertTrue(mx.array_equal(c1[:-1, :, :], c2[1:, :, :]))

            rev_idx = mx.arange(31, -1, -1)
            c1 = mxop(a_mlx[:, :, rev_idx], axis=2)[:, :, rev_idx]
            c2 = mxop(a_mlx, axis=2, inclusive=True, reverse=True)
            self.assertTrue(mx.array_equal(c1, c2))
            c1 = mxop(a_mlx[:, rev_idx, :], axis=1)[:, rev_idx, :]
            c2 = mxop(a_mlx, axis=1, inclusive=True, reverse=True)
            self.assertTrue(mx.array_equal(c1, c2))
            c1 = mxop(a_mlx[rev_idx, :, :], axis=0)[rev_idx, :, :]
            c2 = mxop(a_mlx, axis=0, inclusive=True, reverse=True)
            self.assertTrue(mx.array_equal(c1, c2))

            rev_idx = mx.arange(31, -1, -1)
            c1 = mxop(a_mlx[:, :, rev_idx], axis=2)[:, :, rev_idx][:, :, 1:]
            c2 = mxop(a_mlx, axis=2, inclusive=False, reverse=True)[:, :, :-1]
            self.assertTrue(mx.array_equal(c1, c2))
            c1 = mxop(a_mlx[:, rev_idx, :], axis=1)[:, rev_idx, :][:, 1:, :]
            c2 = mxop(a_mlx, axis=1, inclusive=False, reverse=True)[:, :-1, :]
            self.assertTrue(mx.array_equal(c1, c2))
            c1 = mxop(a_mlx[rev_idx, :, :], axis=0)[rev_idx, :, :][1:, :, :]
            c2 = mxop(a_mlx, axis=0, inclusive=False, reverse=True)[:-1, :, :]
            self.assertTrue(mx.array_equal(c1, c2))

        a = mx.random.uniform(shape=(8, 32))
        mat = mx.tri(32)
        for t in [mx.float16, mx.bfloat16]:
            a_t = a.astype(t)
            mat_t = mat.astype(t)
            out = mx.cumsum(a_t, axis=-1)
            expected = (mat_t * a_t[:, None, :]).sum(axis=-1)
            self.assertTrue(mx.allclose(out, expected, rtol=0.02, atol=1e-3))
        sizes = [1023, 1024, 1025, 2047, 2048, 2049]
        for s in sizes:
            a = mx.ones((s,), mx.int32)
            out = mx.cumsum(a)
            expected = mx.arange(1, s + 1, dtype=mx.int32)
            self.assertTrue(mx.array_equal(expected, out))

            # non-contiguous scan
            a = mx.ones((s, 2), mx.int32)
            out = mx.cumsum(a, axis=0)
            expected = mx.repeat(expected[:, None], 2, axis=1)
            self.assertTrue(mx.array_equal(expected, out))

        # Test donation
        def fn(its):
            x = mx.ones((32,))
            for _ in range(its):
                x = mx.cumsum(x)
            return x

        mx.synchronize()
        mx.eval(fn(2))
        mx.synchronize()
        mem2 = mx.get_peak_memory()
        mx.eval(fn(4))
        mx.synchronize()
        mem4 = mx.get_peak_memory()
        self.assertEqual(mem2, mem4)

        # Scanning an empty axis is a no-op
        for a in (mx.array([]), mx.zeros((2, 0)), mx.zeros((0, 2))):
            for op in ("cumsum", "cumprod", "cummax", "cummin", "logcumsumexp"):
                for axis in range(a.ndim):
                    out = getattr(mx, op)(a, axis=axis)
                    mx.eval(out)
                    self.assertEqual(out.shape, a.shape)

    def test_cumulative_include_initial(self):
        # cumulative_sum / cumulative_prod match numpy, including the Array API
        # `include_initial` argument which prepends the identity along the axis.
        a2d = np.arange(1, 7).reshape(2, 3)
        for mx_fn, np_fn, ident in [
            (mx.cumulative_sum, np.cumulative_sum, 0),
            (mx.cumulative_prod, np.cumulative_prod, 1),
        ]:
            # flattened (axis unspecified)
            a = np.array([1, 2, 3, 4])
            self.assertEqual(
                mx_fn(mx.array(a), include_initial=True).tolist(),
                [ident] + np_fn(a).tolist(),
            )
            # along an axis, 2-D
            for axis in (0, 1, -1):
                self.assertEqual(
                    mx_fn(mx.array(a2d), axis=axis, include_initial=True).tolist(),
                    np_fn(a2d, axis=axis, include_initial=True).tolist(),
                )
            # default (include_initial=False) is unchanged
            self.assertEqual(
                mx_fn(mx.array(a2d), axis=1).tolist(),
                np_fn(a2d, axis=1).tolist(),
            )

        # with reverse, the identity is appended instead of prepended
        self.assertEqual(
            mx.cumulative_sum(
                mx.array([1, 2, 3]), reverse=True, include_initial=True
            ).tolist(),
            [6, 5, 3, 0],
        )

    def test_scan_size_one_axis(self):
        # A size one axis can carry any stride and still be row contiguous, so
        # the scan must not take its row count from that stride.
        for op in ["cumsum", "cumprod", "cummax", "cummin"]:
            for start in (1, 2, 3):
                with self.subTest(op=op, start=start):
                    base = mx.arange(1, 11, dtype=mx.float32).reshape(1, 10)
                    a = base[:, start:]
                    mx.eval(a)
                    # The axis has size one, so an inclusive scan is the identity
                    expected = np.array(a).copy()
                    out = getattr(mx, op)(a, axis=0)
                    self.assertTrue(np.array_equal(np.array(out), expected))

    def test_scan_strided_bool(self):
        a_np = np.arange(16384) % 3 != 0
        # Non-contiguous input
        a = mx.array(a_np)[::2]
        self.assertTrue(np.array_equal(mx.cumsum(a), np.cumsum(a_np[::2])))

    def test_exclusive_scan_in_place(self):
        # Non-contiguous inputs are scanned in place, over more than one block.
        for shape, axis in (((2, 10000), 1), ((34, 16), 0)):
            for dtype in (np.float32, np.int64):
                a_np = np.random.randint(-5, 6, shape).astype(dtype)
                a = mx.array(a_np)[:, ::2]
                a_np = a_np[:, ::2]
                for reverse in (False, True):
                    with self.subTest(shape=shape, dtype=dtype, reverse=reverse):
                        out = mx.cumsum(a, axis=axis, reverse=reverse, inclusive=False)
                        x = np.flip(a_np, axis) if reverse else a_np
                        expected = np.cumsum(x, axis) - x
                        if reverse:
                            expected = np.flip(expected, axis)
                        self.assertTrue(np.array_equal(out, expected))

    def test_scans_complex_exclusive(self):
        a = mx.array([-3 + 1j, -1 + 2j, -4 + 0j, 0 + 5j, 2 - 1j])
        for op in ("cummax", "cummin", "logcumsumexp"):
            mxop = getattr(mx, op)
            for reverse in (False, True):
                inclusive = mxop(a, axis=0, inclusive=True, reverse=reverse)
                exclusive = mxop(a, axis=0, inclusive=False, reverse=reverse)
                if reverse:
                    got, want = exclusive[:-1], inclusive[1:]
                else:
                    got, want = exclusive[1:], inclusive[:-1]
                self.assertTrue(
                    mx.allclose(got, want),
                    msg=f"{op} reverse={reverse}",
                )

    def test_scan_does_not_write_past_the_output(self):
        for n, off in ((64, 63), (512, 400)):
            with self.subTest(n=n, off=off):
                base = mx.arange(1, n + 1, dtype=mx.float32).reshape(1, n)
                canaries = [mx.zeros((16,)) + i for i in range(12)]
                mx.eval(base, *canaries)
                before = [np.array(x) for x in [base] + canaries]
                mx.eval(mx.cumsum(base[:, off:], axis=0))
                after = [np.array(x) for x in [base] + canaries]
                for b, a in zip(before, after):
                    self.assertTrue(np.array_equal(b, a))

    def test_cummax_cummin_nan(self):
        nan = float("nan")
        cases = [
            [1.0, 3.0, nan, 5.0, 4.0],
            [nan, 3.0, 2.0, 5.0, 4.0],
            [1.0, 2.0, 3.0, nan, 4.0],
            [nan, nan, 1.0],
            [5.0, 4.0, nan, 1.0, 0.0],
        ]
        for op, npop, init in (
            ("cummax", np.maximum, float("-inf")),
            ("cummin", np.minimum, float("inf")),
        ):
            for arr in cases:
                a_np = np.array(arr, dtype=np.float32)
                a_mx = mx.array(a_np)
                inc_fwd = npop.accumulate(a_np)
                inc_rev = npop.accumulate(a_np[::-1])[::-1]
                exc_fwd = np.concatenate([[init], inc_fwd[:-1]])
                exc_rev = np.concatenate([inc_rev[1:], [init]])
                refs = {
                    (False, True): inc_fwd,
                    (True, True): inc_rev,
                    (False, False): exc_fwd,
                    (True, False): exc_rev,
                }
                for (reverse, inclusive), expected in refs.items():
                    got = np.array(
                        getattr(mx, op)(a_mx, reverse=reverse, inclusive=inclusive)
                    )
                    self.assertTrue(
                        np.array_equal(got, expected, equal_nan=True),
                        msg=f"{op} reverse={reverse} inclusive={inclusive} "
                        f"arr={arr}\ngot={got}\nexp={expected}",
                    )
                    for dtype in (mx.float16, mx.bfloat16):
                        got = getattr(mx, op)(
                            a_mx.astype(dtype), reverse=reverse, inclusive=inclusive
                        )
                        self.assertEqual(got.dtype, dtype)
                        self.assertTrue(
                            np.array_equal(
                                np.array(got.astype(mx.float32)),
                                expected,
                                equal_nan=True,
                            ),
                            msg=f"{op} {dtype} reverse={reverse} "
                            f"inclusive={inclusive} arr={arr}",
                        )

    def test_diff(self):
        a = mx.array([1, 2, 4, 7, 0])
        self.assertEqual(mx.diff(a).tolist(), [1, 2, 3, -7])
        self.assertEqual(mx.diff(a, n=2).tolist(), [1, 1, -10])
        self.assertEqual(mx.diff(a, n=0).tolist(), a.tolist())

        m = mx.array([[1, 3, 6], [0, 5, 6]])
        self.assertEqual(mx.diff(m, axis=0).tolist(), [[-1, 2, 0]])
        self.assertEqual(mx.diff(m, axis=1).tolist(), [[2, 3], [5, 1]])

        with self.assertRaises(IndexError):
            mx.diff(a, axis=1)

        pre = mx.array([[9], [8]])
        app = mx.array([[1, 2], [3, 4]])
        out = mx.diff(m, axis=1, n=2, prepend=pre, append=app)
        expected = np.diff(
            np.array(m), axis=1, n=2, prepend=np.array(pre), append=np.array(app)
        )
        self.assertEqual(out.tolist(), expected.tolist())

        with self.assertRaises(ValueError):
            mx.diff(m, axis=1, prepend=mx.zeros((3, 1)))

    def test_squeeze_expand(self):
        a = mx.zeros((2, 1, 2, 1))
        self.assertEqual(mx.squeeze(a).shape, (2, 2))
        self.assertEqual(mx.squeeze(a, 1).shape, (2, 2, 1))
        self.assertEqual(mx.squeeze(a, [1, 3]).shape, (2, 2))
        self.assertEqual(a.squeeze().shape, (2, 2))
        self.assertEqual(a.squeeze(1).shape, (2, 2, 1))
        self.assertEqual(a.squeeze([1, 3]).shape, (2, 2))

        a = mx.zeros((2, 2))
        self.assertEqual(mx.squeeze(a).shape, (2, 2))

        self.assertEqual(mx.expand_dims(a, 0).shape, (1, 2, 2))
        self.assertEqual(mx.expand_dims(a, (0, 1)).shape, (1, 1, 2, 2))
        self.assertEqual(mx.expand_dims(a, [0, -1]).shape, (1, 2, 2, 1))
        self.assertEqual(mx.expand_dims(a, [-1, -4]).shape, (1, 2, 2, 1))

    def test_squeeze_expand_invalid_axes(self):
        # Out of bounds negative axes must raise instead of wrapping around
        a = mx.zeros(())
        self.assertEqual(mx.expand_dims(a, (-2, -1)).shape, (1, 1))
        with self.assertRaises(IndexError):
            mx.expand_dims(a, (-3, -2))

        a = mx.zeros((2, 2))
        for axes in [(-5, -4), (-6, 0), (0, 5)]:
            with self.assertRaises(IndexError):
                mx.expand_dims(a, axes)

        a = mx.zeros((1, 1, 1))
        for axes in [(-4,), (-5, 0), (0, 4)]:
            with self.assertRaises(IndexError):
                mx.squeeze(a, axes)

    def test_out_of_bounds_axis_raises_index_error(self):
        # An out of bounds axis is an indexing error, not a value error, so
        # every op agrees on IndexError (numpy raises AxisError, which is a
        # subclass of both).
        a = mx.zeros((2, 3))
        cases = [
            lambda: mx.sum(a, axis=5),
            lambda: mx.mean(a, axis=5),
            lambda: mx.median(a, axis=5),
            lambda: mx.expand_dims(a, 5),
            lambda: mx.squeeze(mx.zeros((1, 1)), 5),
            lambda: mx.moveaxis(a, 5, 0),
            lambda: mx.swapaxes(a, 5, 0),
            lambda: mx.transpose(a, (5, 0)),
            lambda: mx.roll(a, 1, 5),
            lambda: mx.diagonal(a, 0, 5, 1),
            lambda: mx.take(a, mx.array([0]), axis=5),
            lambda: mx.vecdot(a, a, axis=5),
            lambda: mx.diff(a, axis=5),
            lambda: mx.take_along_axis(a, mx.zeros((2, 3), mx.int32), axis=5),
            lambda: mx.cumsum(a, axis=5),
            lambda: mx.argsort(a, axis=5),
            lambda: mx.split(a, 2, axis=5),
            lambda: mx.flip(a, axis=5),
            lambda: mx.fft.fft(a, axis=5),
            lambda: mx.fft.fftshift(a, axes=[5]),
            lambda: mx.random.categorical(a, axis=5),
            lambda: mx.unflatten(a, 5, (1, -1)),
            lambda: mx.slice(a, mx.array([0]), [5], (1,)),
            lambda: mx.slice_update(a, mx.zeros((1, 1)), mx.array([0]), [5]),
            lambda: mx.vmap(mx.exp, in_axes=5)(a),
        ]
        for case in cases:
            with self.assertRaises(IndexError):
                case()

        # Duplicate or mismatched axes stay ValueError, they are not a
        # bounds problem.
        with self.assertRaises(ValueError):
            mx.transpose(a, (0, 0))
        with self.assertRaises(ValueError):
            mx.transpose(a, (0,))
        with self.assertRaises(ValueError):
            mx.sum(a, axis=(0, 0))

    def test_sort(self):
        shape = (6, 4, 10)
        tests = product(
            ("int32", "float32", "complex64"),  # type
            (None, 0, 1, 2),  # axis
            (True, False),  # strided
        )
        for dtype, axis, strided in tests:
            with self.subTest(dtype=dtype, axis=axis, strided=strided):
                np.random.seed(0)
                np_dtype = getattr(np, dtype)
                if np.issubdtype(np_dtype, np.complexfloating):
                    a_np = (
                        np.random.uniform(0, 100, size=shape)
                        + 1j * np.random.uniform(0, 100, size=shape)
                    ).astype(np_dtype)
                else:
                    a_np = np.random.uniform(0, 100, size=shape).astype(np_dtype)
                a_mx = mx.array(a_np)
                if strided:
                    a_mx = a_mx[::2, :, ::2]
                    a_np = a_np[::2, :, ::2]

                b_np = np.sort(a_np, axis=axis)
                b_mx = mx.sort(a_mx, axis=axis)

                self.assertTrue(np.array_equal(b_np, b_mx))
                self.assertEqual(b_mx.dtype, a_mx.dtype)

                c_np = np.argsort(a_np, axis=axis)
                c_mx = mx.argsort(a_mx, axis=axis)
                d_np = np.take_along_axis(a_np, c_np, axis=axis)
                d_mx = mx.take_along_axis(a_mx, c_mx, axis=axis)

                self.assertTrue(np.array_equal(d_np, d_mx))
                self.assertEqual(c_mx.dtype, mx.uint32)

        # Set random seed
        np.random.seed(0)

        # Test multi-block sort
        for strided in (False, True):
            with self.subTest(strided=strided):
                a_np = np.random.normal(size=(32769,)).astype(np.float32)
                a_mx = mx.array(a_np)

                if strided:
                    a_mx = a_mx[::3]
                    a_np = a_np[::3]

                b_np = np.sort(a_np)
                b_mx = mx.sort(a_mx)

                self.assertTrue(np.array_equal(b_np, b_mx))
                self.assertEqual(b_mx.dtype, a_mx.dtype)

                # Test multi-dum multi-block sort
                a_np = np.random.normal(size=(2, 4, 32769)).astype(np.float32)
                a_mx = mx.array(a_np)

                if strided:
                    a_mx = a_mx[..., ::3]
                    a_np = a_np[..., ::3]

                b_np = np.sort(a_np, axis=-1)
                b_mx = mx.sort(a_mx, axis=-1)

                self.assertTrue(np.array_equal(b_np, b_mx))
                self.assertEqual(b_mx.dtype, a_mx.dtype)

                a_np = np.random.normal(size=(2, 32769, 4)).astype(np.float32)
                a_mx = mx.array(a_np)

                if strided:
                    a_mx = a_mx[:, ::3]
                    a_np = a_np[:, ::3]

                b_np = np.sort(a_np, axis=1)
                b_mx = mx.sort(a_mx, axis=1)

                self.assertTrue(np.array_equal(b_np, b_mx))
                self.assertEqual(b_mx.dtype, a_mx.dtype)

        # test 0 strides
        a_np = np.array([1, 0, 2, 1, 3, 0, 4, 0])
        a_mx = mx.array(a_np)
        b_np = np.broadcast_to(a_np, (16, 8))
        b_mx = mx.broadcast_to(a_mx, (16, 8))
        mx.eval(b_mx)
        for axis in (0, 1):
            c_np = np.sort(b_np, axis=axis)
            c_mx = mx.sort(b_mx, axis=axis)
            self.assertTrue(np.array_equal(c_np, c_mx))
            self.assertEqual(b_mx.dtype, c_mx.dtype)

        # Test very large array
        if mx.default_device() == mx.gpu:
            a_np = np.random.normal(20, 20, size=(2**22)).astype(np.float32)
            a_mx = mx.array(a_np)

            b_np = np.sort(a_np)
            b_mx = mx.sort(a_mx)
            self.assertTrue(np.array_equal(b_np, b_mx))

            # Several rows that each need more than 1024 blocks
            a_np = np.random.normal(20, 20, size=(2, 2**22)).astype(np.float32)
            a_mx = mx.array(a_np)

            b_np = np.sort(a_np, axis=-1)
            b_mx = mx.sort(a_mx, axis=-1)
            self.assertTrue(np.array_equal(b_np, b_mx))

            c_mx = mx.argsort(a_mx, axis=-1)
            c_np = np.take_along_axis(a_np, np.array(c_mx), axis=-1)
            self.assertTrue(np.array_equal(b_np, c_np))

        # 1D strided sort
        a = mx.array([[4, 3], [2, 1], [5, 4], [3, 2]])
        out = mx.argsort(a[:, 1])
        expected = mx.array([1, 3, 0, 2], dtype=mx.uint32)
        self.assertTrue(mx.array_equal(out, expected))

        # Test array with singleton dim
        out = mx.sort(mx.array([1, 2, 3]), axis=0)
        self.assertTrue(mx.array_equal(out, mx.array([1, 2, 3])))

        x = np.random.uniform(size=(1, 4, 8, 1)).astype(np.float32)
        y_np = np.sort(x, axis=-2)
        y_mx = mx.sort(mx.array(x), axis=-2)
        self.assertTrue(np.array_equal(y_np, y_mx))

        # Test many segments
        a = mx.random.uniform(shape=(512, 128))
        y_mx = mx.sort(a, axis=-1)
        y_np = np.sort(np.array(a), axis=-1)
        self.assertTrue(np.array_equal(y_np, y_mx))

        # Negative stride on an axis that is not sorted, single and multi block
        np.random.seed(0)
        for dtype in ("int32", "float32"):
            for size in (4, 32769):
                with self.subTest(dtype=dtype, size=size):
                    a_np = np.random.uniform(0, 100, size=(3, size))
                    a_np = a_np.astype(getattr(np, dtype))
                    a_mx = mx.array(a_np)[::-1, :]
                    a_np = a_np[::-1, :]

                    b_np = np.sort(a_np, axis=-1)
                    self.assertTrue(np.array_equal(b_np, mx.sort(a_mx, axis=-1)))

                    idx = mx.argsort(a_mx, axis=-1)
                    self.assertTrue(
                        np.array_equal(b_np, mx.take_along_axis(a_mx, idx, axis=-1))
                    )

                    b_mx = mx.partition(a_mx, 1, axis=-1)
                    self.assertTrue(np.array_equal(b_np[:, 1], np.array(b_mx)[:, 1]))

        # Sorting an empty axis is a no-op
        for a in (mx.array([]), mx.zeros((2, 0)), mx.zeros((0, 2))):
            for axis in range(a.ndim):
                out = mx.sort(a, axis=axis)
                mx.eval(out)
                self.assertEqual(out.shape, a.shape)
                out = mx.argsort(a, axis=axis)
                mx.eval(out)
                self.assertEqual(out.shape, a.shape)

    def test_partition(self):
        shape = (3, 4, 5)
        for dtype in ("int32", "float32"):
            for axis in (None, 0, 1, 2):
                for kth in (-2, 0, 2):
                    with self.subTest(dtype=dtype, axis=axis, kth=kth):
                        np.random.seed(0)
                        np_dtype = getattr(np, dtype)
                        a_np = np.random.uniform(0, 100, size=shape).astype(np_dtype)
                        a_mx = mx.array(a_np)

                        b_np = np.partition(a_np, kth, axis=axis)
                        b_mx = mx.partition(a_mx, kth, axis=axis)

                        c_np = np.take(b_np, (kth,), axis=axis)
                        c_mx = np.take(np.array(b_mx), (kth,), axis=axis)

                        self.assertTrue(np.array_equal(c_np, c_mx))
                        self.assertEqual(b_mx.dtype, a_mx.dtype)

                        if kth >= 0:
                            top_k_mx = mx.topk(a_mx, kth, axis=axis)
                            top_k_np = np.take(
                                np.partition(a_np, -kth, axis=axis), (-kth,), axis=axis
                            )
                            self.assertTrue(np.all(top_k_np <= top_k_mx))
                            self.assertEqual(top_k_mx.dtype, a_mx.dtype)
                            N = a_mx.shape[axis] if axis is not None else a_mx.size
                            M = top_k_mx.shape[axis or 0]
                            self.assertEqual(M, (kth + N) % N)

    def test_argpartition(self):
        x = mx.broadcast_to(mx.array([1, 2, 3]), (2, 3))
        out = mx.argpartition(x, kth=1, axis=0)
        expected = mx.array([[0, 0, 0], [1, 1, 1]])
        self.assertTrue(mx.array_equal(out, expected))

        x = mx.array([[1, 2], [3, 4]]).T
        out = mx.argpartition(x, kth=1, axis=0)
        expected = mx.array([[0, 0], [1, 1]])
        self.assertTrue(mx.array_equal(out, expected))

    def test_searchsorted(self):
        def expect(out, want):
            self.assertTrue(mx.array_equal(out, mx.array(want)), f"got {out}")

        a = mx.array([1, 2, 2, 4], mx.float32)
        v = mx.array([0, 1, 2, 3, 5], mx.float32)
        expect(mx.searchsorted(a, v), [0, 0, 1, 3, 4])
        expect(mx.searchsorted(a, v, side="right"), [0, 1, 3, 3, 4])
        self.assertEqual(mx.searchsorted(a, v).dtype, mx.uint32)

        # a local generator, so this stays deterministic without shifting the
        # global numpy stream that later tests draw from
        rng = np.random.RandomState(0)
        for n in (1, 2, 7, 8, 9, 33, 1000):
            for m in (1, 5, 64, 257):
                for side in ("left", "right"):
                    a_np = np.sort(rng.randn(n).astype(np.float32))
                    v_np = (rng.randn(m) * 2).astype(np.float32)
                    out = mx.searchsorted(mx.array(a_np), mx.array(v_np), side=side)
                    expected = np.searchsorted(a_np, v_np, side=side)
                    self.assertTrue(np.array_equal(np.array(out), expected))

        # output takes the shape of the values. Compare values too, since
        # checking .shape alone never forces an eval, and the 0-d case is the
        # one both GPU backends special case.
        a = mx.arange(16, dtype=mx.float32)
        for shape in [(), (1,), (3, 4), (2, 3, 4)]:
            v_np = np.asarray(rng.rand(*shape) * 20, dtype=np.float32)
            out = mx.searchsorted(a, mx.array(v_np))
            self.assertEqual(out.shape, shape)
            self.assertTrue(
                np.array_equal(np.array(out), np.searchsorted(np.array(a), v_np))
            )

        # non row contiguous values: transposed, sliced and broadcast views all
        # have to be read in the output's order rather than the buffer's
        base_np = (rng.rand(4, 6) * 20).astype(np.float32)
        base = mx.array(base_np)
        for v_mx, v_np in [
            (base.T, base_np.T),
            (base[::2], base_np[::2]),
            (base[:, ::3], base_np[:, ::3]),
            (mx.broadcast_to(base[0], (3, 6)), np.broadcast_to(base_np[0], (3, 6))),
        ]:
            out = mx.searchsorted(a, v_mx)
            expected = np.searchsorted(np.array(a), np.ascontiguousarray(v_np))
            self.assertTrue(np.array_equal(np.array(out), expected))

        # a strided sorted sequence, including a reversed view
        wide = mx.array(np.repeat(np.arange(8, dtype=np.float32) * 3, 2))
        v = mx.array([-1.0, 3.0, 7.0, 100.0])
        for a_mx in [wide[::2], wide[1::2]]:
            out = mx.searchsorted(a_mx, v)
            expected = np.searchsorted(np.array(a_mx), np.array(v))
            self.assertTrue(np.array_equal(np.array(out), expected))

        desc = mx.array(np.arange(8, dtype=np.float32)[::-1].copy())
        out = mx.searchsorted(desc[::-1], v)
        self.assertTrue(
            np.array_equal(np.array(out), np.searchsorted(np.arange(8), np.array(v)))
        )

        # integer and mixed dtypes
        ai = mx.array([1, 3, 5, 7], mx.int32)
        expect(mx.searchsorted(ai, mx.array([0, 4, 8], mx.int32)), [0, 2, 4])
        # promoted, not truncated: the sequence has a 4, so 4.5 lands after it
        # at 3 while a truncated 4 would land before it at 2
        expect(
            mx.searchsorted(
                mx.array([1, 3, 4, 7], mx.int32), mx.array([4.5], mx.float32)
            ),
            [3],
        )

        # empty inputs on either side
        empty = mx.array([], mx.float32)
        expect(mx.searchsorted(empty, mx.array([1.0, -1.0])), [0, 0])
        self.assertEqual(mx.searchsorted(mx.arange(4, dtype=mx.float32), empty).size, 0)

        # ordering follows sort, so NaN compares greater than everything
        nan = mx.array([float("nan")])
        expect(mx.searchsorted(mx.array([1, 2, 3], mx.float32), nan), [3])
        a = mx.array([1, 2, float("nan")], mx.float32)
        expect(mx.searchsorted(a, nan), [2])
        expect(mx.searchsorted(a, nan, side="right"), [3])

        # vmap over the values, which is the elementwise argument
        va = mx.arange(8, dtype=mx.float32)
        vs = mx.random.uniform(0, 10, (3, 5))
        out = mx.vmap(lambda x: mx.searchsorted(va, x))(vs)
        self.assertTrue(mx.array_equal(out, mx.searchsorted(va, vs)))

        with self.assertRaises(ValueError):
            mx.vmap(lambda s: mx.searchsorted(s, mx.array([1.0])))(
                mx.zeros((3, 4), mx.float32)
            )

        with self.assertRaises(ValueError):
            mx.searchsorted(mx.zeros((3, 4)), mx.array([1.0]))
        with self.assertRaises(ValueError):
            mx.searchsorted(mx.array(1.0), mx.array([1.0]))
        with self.assertRaises(ValueError):
            mx.searchsorted(mx.array([1.0, 2.0]), mx.array([1.0]), side="middle")

        # sorter support (keyword and positional)
        unsorted = mx.array([4, 1, 2, 2], mx.float32)
        sorter = mx.argsort(unsorted)
        v = mx.array([0, 1, 2, 3, 5], mx.float32)
        expect(mx.searchsorted(unsorted, v, sorter=sorter), [0, 0, 1, 3, 4])
        expect(
            mx.searchsorted(unsorted, v, side="right", sorter=sorter),
            [0, 1, 3, 3, 4],
        )
        expect(mx.searchsorted(unsorted, v, "right", sorter), [0, 1, 3, 3, 4])
        # empty with empty sorter
        expect(
            mx.searchsorted(
                mx.array([], mx.float32),
                mx.array([1.0]),
                sorter=mx.array([], mx.int32),
            ),
            [0],
        )
        self.assertEqual(
            mx.searchsorted(
                mx.array([], mx.float32),
                mx.array([], mx.float32),
                sorter=mx.array([], mx.int32),
            ).size,
            0,
        )
        # vmap over values with sorter
        out = mx.vmap(lambda x: mx.searchsorted(unsorted, x, sorter=sorter))(
            mx.array([[0.0, 2.0], [3.0, 5.0]])
        )
        self.assertTrue(
            mx.array_equal(
                out,
                mx.searchsorted(
                    unsorted, mx.array([[0.0, 2.0], [3.0, 5.0]]), sorter=sorter
                ),
            )
        )
        # scalar values (with and without sorter)
        out = mx.searchsorted(mx.array([1, 2, 2, 4], mx.int32), 2)
        self.assertEqual(out.shape, ())
        self.assertEqual(out.dtype, mx.uint32)
        self.assertEqual(out.item(), 1)
        out = mx.searchsorted(unsorted, 2.0, side="right", sorter=sorter)
        self.assertEqual(out.shape, ())
        self.assertEqual(out.item(), 3)
        # int sequence with float scalar promotes rather than truncating
        out = mx.searchsorted(mx.array([1, 3, 4, 7], mx.int32), 4.5)
        self.assertEqual(out.item(), 3)
        # integer sequences with large Python scalars
        self.assertEqual(
            mx.searchsorted(mx.array([2**24, 2**24 + 1], mx.uint64), 2**24 + 1).item(),
            1,
        )
        self.assertEqual(
            mx.searchsorted(mx.array([2**60, 2**60 + 1], mx.uint64), 2**60 + 1).item(),
            1,
        )
        self.assertEqual(
            mx.searchsorted(mx.array([2**60, 2**60 + 1], mx.int64), 2**60 + 1).item(),
            1,
        )
        # non-int32 sorter dtypes
        expect(
            mx.searchsorted(unsorted, v, sorter=sorter.astype(mx.uint64)),
            [0, 0, 1, 3, 4],
        )
        expect(
            mx.searchsorted(unsorted, v, sorter=sorter.astype(mx.int8)),
            [0, 0, 1, 3, 4],
        )
        # invalid sorter
        with self.assertRaises(ValueError):
            mx.searchsorted(unsorted, v, sorter=mx.zeros((2, 2), mx.int32))
        with self.assertRaises(ValueError):
            mx.searchsorted(unsorted, v, sorter=mx.array(0, mx.int32))
        with self.assertRaises(ValueError):
            mx.searchsorted(unsorted, v, sorter=mx.array([0.0, 1.0, 2.0, 3.0]))
        with self.assertRaises(ValueError):
            mx.searchsorted(unsorted, v, sorter=mx.array([True, False, True, False]))
        with self.assertRaises(ValueError):
            mx.searchsorted(unsorted, v, sorter=mx.array([0, 1, 2], mx.int32))

    def test_unique(self):
        def expect(out, want):
            self.assertTrue(mx.array_equal(out, mx.array(want)), f"got {out}")

        a = mx.array([2, 1, 2, 3, 1])  # three unique values
        b = mx.array([[3, 1, 3], [2, 1, 4]])  # four unique values when flat

        # size is required and cannot be negative
        with self.assertRaises(TypeError):
            mx.unique(a)
        with self.assertRaises(ValueError):
            mx.unique(a, -1)

        # size decides whether the output is exact, padded or truncated, and a
        # truncated output keeps the smallest unique values
        expect(mx.unique(a, 3), [1, 2, 3])
        expect(mx.unique(a, 5), [1, 2, 3, 1, 1])
        expect(mx.unique(a, 2), [1, 2])
        self.assertEqual(mx.unique(a, 3).dtype, a.dtype)

        # only the requested extras come back, ordered values, inverse, counts
        self.assertEqual(len(mx.unique(a, 3, return_inverse=True)), 2)
        self.assertEqual(len(mx.unique(a, 3, return_counts=True)), 2)
        values, inverse, counts = mx.unique(
            a, 4, return_inverse=True, return_counts=True, fill_value=0
        )
        expect(values, [1, 2, 3, 0])
        expect(inverse, [1, 0, 1, 2, 0])
        expect(counts, [2, 2, 1, 0])
        self.assertEqual(inverse.dtype, mx.uint32)
        self.assertEqual(counts.dtype, mx.int32)

        # return_index gives the first occurrence of each unique element in the
        # flattened input, and pads with the index of the smallest one
        expect(mx.unique(a, 3, return_index=True)[1], [1, 0, 3])
        expect(mx.unique(a, 5, return_index=True)[1], [1, 0, 3, 1, 1])
        expect(mx.unique(a, 2, return_index=True)[1], [1, 0])
        # the fill value applies to the values, never to the indices
        expect(mx.unique(a, 5, return_index=True, fill_value=99)[1], [1, 0, 3, 1, 1])
        # the sort is stable, so a leading duplicate wins
        expect(mx.unique(mx.array([5, 1, 5, 1]), 4, return_index=True)[1], [1, 0, 1, 1])
        # the index refers to the flattened input
        expect(mx.unique(b, 4, return_index=True)[1], [1, 3, 0, 5])

        # all four outputs at once, in the order values, index, inverse, counts
        values, index, inverse, counts = mx.unique(
            a, 4, return_index=True, return_inverse=True, return_counts=True
        )
        expect(values, [1, 2, 3, 1])
        expect(index, [1, 0, 3, 1])
        expect(inverse, [1, 0, 1, 2, 0])
        expect(counts, [2, 2, 1, 0])
        self.assertEqual(index.dtype, mx.uint32)
        self.assertEqual(len(mx.unique(a, 3, return_index=True)), 2)

        # the fill value defaults to the smallest unique element, and any one
        # element array works whatever its rank
        expect(mx.unique(a, 5, fill_value=None), [1, 2, 3, 1, 1])
        expect(mx.unique(a, 7, fill_value=-1), [1, 2, 3, -1, -1, -1, -1])
        for fv in (7, mx.array(7), mx.array([7]), mx.array([[7]])):
            expect(mx.unique(a, 4, fill_value=fv), [1, 2, 3, 7])
        with self.assertRaises(ValueError):
            mx.unique(a, 3, fill_value=mx.array([1, 2]))

        # floats, including negatives and a repeated zero, and a fill value
        # cast to the input dtype
        f = mx.array([0.0, -1.5, 2.25, -1.5, 0.0], mx.float32)
        expect(mx.unique(f, 3), [-1.5, 0.0, 2.25])
        self.assertEqual(mx.unique(f, 4, fill_value=1).dtype, mx.float32)

        # padding counts are zero, so counts sum to a.size unless the output
        # was truncated, and their non zero entries count the unique values
        for size in (3, 4, 5, 7):
            self.assertEqual(
                mx.sum(mx.unique(a, size, return_counts=True)[1]).item(), a.size
            )
        for size in (1, 2):
            self.assertLess(
                mx.sum(mx.unique(a, size, return_counts=True)[1]).item(), a.size
            )
        self.assertEqual(
            mx.sum(mx.unique(a, a.size, return_counts=True)[1] > 0).item(), 3
        )
        expect(mx.unique(a, 2, return_counts=True)[1], [2, 2])

        # the inverse has the shape of the input and indexes into the output,
        # so values[inverse] rebuilds the input when nothing was truncated
        values, inverse = mx.unique(b, 4, return_inverse=True)
        expect(values, [1, 2, 3, 4])
        self.assertEqual(inverse.shape, b.shape)
        expect(values[inverse], [[3, 1, 3], [2, 1, 4]])

        # truncation clamps the inverse to keep it in range, so a dropped value
        # comes back as the largest kept one instead of reading past the output
        values, inverse = mx.unique(a, 2, return_inverse=True)
        self.assertTrue(bool(mx.all(inverse < values.size)))
        expect(values[inverse], [2, 1, 2, 2, 1])

        # a size of zero leaves no index to clamp to, the only case where the
        # reconstruction is not a valid array
        for x in (a, mx.zeros((2, 3), mx.int32), mx.array(5)):
            values, inverse = mx.unique(x, 0, return_inverse=True)
            self.assertEqual(values.size, 0)
            self.assertTrue(mx.array_equal(inverse, mx.zeros(x.shape, mx.uint32)))
            with self.assertRaises(ValueError):
                mx.eval(values[inverse])

        # a 0-d input is flattened like any other
        values, inverse = mx.unique(mx.array(5), 1, return_inverse=True)
        expect(values, [5])
        self.assertEqual(inverse.shape, ())

        # an empty input needs a fill value if size > 0
        e = mx.array([], mx.float32)
        values, inverse, counts = mx.unique(
            e, 0, return_inverse=True, return_counts=True
        )
        self.assertEqual(values.dtype, mx.float32)
        self.assertEqual((values.shape, inverse.shape, counts.shape), ((0,),) * 3)
        with self.assertRaises(ValueError):
            mx.unique(e, 3)
        # the reconstruction stays valid even with size 0
        for size, want in ((0, []), (3, [7.0, 7.0, 7.0])):
            values, inverse = mx.unique(e, size, return_inverse=True, fill_value=7)
            expect(values, want)
            rebuilt = values[inverse]
            mx.eval(rebuilt)
            self.assertEqual(rebuilt.shape, (0,))

        # every element identical, and every element distinct
        values, counts = mx.unique(mx.full((7,), 4, mx.int32), 7, return_counts=True)
        expect(values, [4] * 7)
        expect(counts, [7] + [0] * 6)
        expect(mx.unique(mx.arange(6), 6), [0, 1, 2, 3, 4, 5])

        # check 64 bit types work
        for dtype in (mx.int64, mx.uint64, mx.complex64):
            with self.subTest(dtype=dtype):
                values, inverse, counts = mx.unique(
                    mx.array([3, 1, 2, 1], dtype),
                    4,
                    return_inverse=True,
                    return_counts=True,
                )
                self.assertEqual(values.dtype, dtype)
                self.assertTrue(mx.array_equal(values, mx.array([1, 2, 3, 1], dtype)))
                expect(inverse, [2, 0, 1, 0])
                expect(counts, [2, 1, 1, 0])
        # in particular the int64 numpy hands over by default
        expect(mx.unique(mx.array(np.arange(5)), 5), [0, 1, 2, 3, 4])

        # bool only works on the cpu stream, the metal sort has no bool kernel
        values, inverse, counts = mx.unique(
            mx.array([True, False, True]),
            2,
            return_inverse=True,
            return_counts=True,
            stream=mx.cpu,
        )
        expect(values, [False, True])
        expect(inverse, [1, 0, 1])
        expect(counts, [1, 2])

        # NaN sorts last and never equals itself, so each one is kept, and none
        # is ever picked as the default fill even though mx.min would return it
        nan = float("nan")
        values = mx.unique(mx.array([1.0, nan, 2.0, nan], mx.float32), 4)
        expect(values[:2], [1.0, 2.0])
        self.assertTrue(bool(mx.all(mx.isnan(values[2:]))))
        values = mx.unique(mx.array([3.0, 1.0, nan, 2.0], mx.float32), 6)
        expect(values[:3], [1.0, 2.0, 3.0])
        self.assertTrue(bool(mx.isnan(values[3])))
        expect(values[4:], [1.0, 1.0])
        # with nothing but NaN there is no other element to fall back on, so
        # the default fill is NaN as well
        values = mx.unique(mx.array([nan, nan], mx.float32), 5)
        self.assertTrue(bool(mx.all(mx.isnan(values))))

        # the gradient credits the first occurrence of each unique value, and
        # padding routes to that same element
        for size, data, want in (
            (3, [3.0, 1.0, 2.0, 1.0], [1.0, 1.0, 1.0, 0.0]),
            (4, [3.0, 1.0, 2.0, 1.0], [1.0, 2.0, 1.0, 0.0]),
            (2, [1.0, 1.0, 2.0], [1.0, 0.0, 1.0]),
        ):
            with self.subTest(size=size, data=data):
                grad = mx.grad(lambda x: mx.sum(mx.unique(x, size)))(mx.array(data))
                expect(grad, want)

        # the output shape does not depend on the values, so this composes with
        # the function transforms
        self.assertTrue(
            mx.array_equal(mx.compile(lambda x: mx.unique(x, 3))(a), mx.unique(a, 3))
        )

        # every optional output and a fill value have to survive compilation too
        def all_outputs(x):
            return mx.unique(
                x,
                5,
                return_index=True,
                return_inverse=True,
                return_counts=True,
                fill_value=-1,
            )

        for got, want in zip(mx.compile(all_outputs)(a), all_outputs(a)):
            self.assertTrue(mx.array_equal(got, want))
            self.assertEqual(got.dtype, want.dtype)
        # the batch rows must have different unique sets, otherwise broadcasting
        # one row over the batch would pass
        rows = mx.array([[2, 1, 2, 3, 1], [7, 7, 5, 5, 9]])
        values, inverse, counts = mx.vmap(
            lambda x: mx.unique(x, 3, return_inverse=True, return_counts=True)
        )(rows)
        expect(values, [[1, 2, 3], [5, 7, 9]])
        expect(inverse, [[1, 0, 1, 2, 0], [1, 1, 0, 0, 2]])
        expect(counts, [[2, 2, 1], [2, 2, 1]])

        # compare against numpy on random inputs
        rng = np.random.RandomState(0)
        for n in (1, 2, 17, 1000, 5000):
            with self.subTest(n=n):
                a_np = rng.randint(-20, 20, size=n).astype(np.int32)
                a_mx = mx.array(a_np)
                v_np, i_np, c_np = np.unique(
                    a_np, return_inverse=True, return_counts=True
                )
                values, inverse, counts = mx.unique(
                    a_mx, len(v_np), return_inverse=True, return_counts=True
                )
                self.assertTrue(np.array_equal(np.array(values), v_np))
                self.assertTrue(
                    np.array_equal(np.array(inverse).reshape(-1), i_np.reshape(-1))
                )
                self.assertTrue(np.array_equal(np.array(counts), c_np))
                self.assertTrue(mx.array_equal(values[inverse], a_mx))
                # a padded output holds the same values up front
                padded, pad_counts = mx.unique(a_mx, n, return_counts=True)
                self.assertEqual(padded.shape, (n,))
                self.assertTrue(np.array_equal(np.array(padded)[: len(v_np)], v_np))
                self.assertEqual(mx.sum(pad_counts > 0).item(), len(v_np))

        # non contiguous inputs are flattened over their logical elements,
        # broadcast multiplicity included, not over their backing memory
        base_np = rng.randint(0, 5, size=(4, 6)).astype(np.int32)
        base = mx.array(base_np)
        for v_mx, v_np in (
            (base.T, base_np.T),
            (base[::2], base_np[::2]),
            (base[::-1], base_np[::-1]),
            (base[:, ::-1], base_np[:, ::-1]),
            (mx.broadcast_to(base[0], (3, 6)), np.broadcast_to(base_np[0], (3, 6))),
        ):
            want = np.unique(v_np)
            values, inverse = mx.unique(v_mx, len(want), return_inverse=True)
            self.assertTrue(np.array_equal(np.array(values), want))
            # the inverse follows the shape of the view, not of its backing array
            self.assertEqual(inverse.shape, v_mx.shape)
            self.assertTrue(np.array_equal(np.array(values[inverse]), v_np))

    def test_large_binary(self):
        a = mx.ones([1000, 2147484], mx.int8)
        b = mx.ones([2147484], mx.int8)
        self.assertEqual((a + b)[0, 0].item(), 2)

    def test_eye(self):
        self.assertCmpNumpy([3], mx.eye, np.eye)
        # Test for zero rows and columns
        self.assertCmpNumpy([0], mx.eye, np.eye)
        # Test for non-square matrix
        self.assertCmpNumpy([3, 4], mx.eye, np.eye)
        # Test for zero rows
        self.assertCmpNumpy([0, 4], mx.eye, np.eye)
        # Test with positive k parameter
        self.assertCmpNumpy([3, 4], mx.eye, np.eye, k=1)
        # Test with negative k parameter
        self.assertCmpNumpy([5, 6], mx.eye, np.eye, k=-2)

    def test_stack(self):
        a = mx.ones((2,))
        np_a = np.ones((2,))
        b = mx.ones((2,))
        np_b = np.ones((2,))

        # One dimensional stack axis=0
        c = mx.stack([a, b])
        np_c = np.stack([np_a, np_b])
        self.assertTrue(np.array_equal(c, np_c))

        # One dimensional stack axis=1
        c = mx.stack([a, b], axis=1)
        np_c = np.stack([np_a, np_b], axis=1)
        self.assertTrue(np.array_equal(c, np_c))

        a = mx.ones((1, 2))
        np_a = np.ones((1, 2))
        b = mx.ones((1, 2))
        np_b = np.ones((1, 2))

        # Two dimensional stack axis=0
        c = mx.stack([a, b])
        np_c = np.stack([np_a, np_b])
        self.assertTrue(np.array_equal(c, np_c))

        # Two dimensional stack axis=1
        c = mx.stack([a, b], axis=1)
        np_c = np.stack([np_a, np_b], axis=1)
        self.assertTrue(np.array_equal(c, np_c))

    def test_flatten(self):
        x = mx.zeros([2, 3, 4])
        self.assertEqual(mx.flatten(x).shape, (2 * 3 * 4,))
        self.assertEqual(mx.flatten(x, start_axis=1).shape, (2, 3 * 4))
        self.assertEqual(mx.flatten(x, end_axis=1).shape, (2 * 3, 4))
        self.assertEqual(x.flatten().shape, (2 * 3 * 4,))
        self.assertEqual(x.flatten(start_axis=1).shape, (2, 3 * 4))
        self.assertEqual(x.flatten(end_axis=1).shape, (2 * 3, 4))

    def test_reshape_col_contiguous(self):
        # Reshape without a copy
        a = mx.arange(12).reshape(3, 4).T.reshape(2, 2, 3)
        b = mx.arange(12).reshape(3, 2, 2).T
        a_np = np.arange(12).reshape(3, 4).T.reshape(2, 2, 3)
        b_np = np.arange(12).reshape(3, 2, 2).T
        self.assertTrue(np.array_equal(a + b, a_np + b_np))

    def test_clip(self):
        a = np.array([1, 4, 3, 8, 5], np.int32)
        expected = np.clip(a, 2, 6)
        clipped = mx.clip(mx.array(a), 2, 6)
        self.assertTrue(np.array_equal(clipped, expected))

        a = np.array([-1, 1, 0, 5], np.int32)
        expected = np.clip(a, 0, None)
        clipped = mx.clip(mx.array(a), 0, None)
        self.assertTrue(np.array_equal(clipped, expected))

        a = np.array([2, 3, 4, 5], np.int32)
        expected = np.clip(a, None, 4)
        clipped = mx.clip(mx.array(a), None, 4)
        self.assertTrue(np.array_equal(clipped, expected))

        mins = np.array([3, 1, 5, 5])
        a = np.array([2, 3, 4, 5], np.int32)
        expected = np.clip(a, mins, 4)
        clipped = mx.clip(mx.array(a), mx.array(mins), 4)
        self.assertTrue(np.array_equal(clipped, expected))

        maxs = np.array([5, -1, 2, 9])
        a = np.array([2, 3, 4, 5], np.int32)
        expected = np.clip(a, mins, maxs)
        clipped = mx.clip(mx.array(a), mx.array(mins), mx.array(maxs))
        self.assertTrue(np.array_equal(clipped, expected))

        # Check clip output types
        a = mx.array([1, 2, 3], mx.int16)
        out_t = mx.clip(a, a_min=0, a_max=5).dtype
        self.assertEqual(out_t, mx.int16)

        out_t = mx.clip(a, a_min=0.0, a_max=5).dtype
        self.assertEqual(out_t, mx.float32)

        a = mx.array([1, 2, 3], mx.float16)
        out_t = mx.clip(a, a_min=0.0, a_max=5).dtype
        self.assertEqual(out_t, mx.float16)

        a = mx.array([1, 2, 3], mx.float16)
        out_t = mx.clip(a, a_min=0.0, a_max=mx.array(1.0)).dtype
        self.assertEqual(out_t, mx.float32)

    def test_linspace(self):
        # Test default num = 50
        a = mx.linspace(0, 1)
        expected = mx.array(np.linspace(0, 1))
        self.assertEqualArray(a, expected)

        # Test int64 dtype
        b = mx.linspace(0, 10, 5, dtype=mx.int64)
        expected = mx.array(np.linspace(0, 10, 5, dtype=int))
        self.assertEqualArray(b, expected)

        # Test negative sequence with float start and stop
        c = mx.linspace(-2.7, -0.7, 7)
        expected = mx.array(np.linspace(-2.7, -0.7, 7))
        self.assertEqualArray(c, expected)

        # Test irrational step size of 1/9
        d = mx.linspace(0, 1, 10)
        expected = mx.array(np.linspace(0, 1, 10))
        self.assertEqualArray(d, expected)

        # Test num equal to 1
        d = mx.linspace(1, 10, 1)
        expected = mx.array(np.linspace(1, 10, 1))
        self.assertEqualArray(d, expected)

        # Ensure that the start and stop are always the ones provided
        ranges = mx.random.normal((16, 2)).tolist()
        nums = (2 + mx.random.uniform(shape=(16,)) * 10).astype(mx.uint32).tolist()
        for (a, b), n in zip(ranges, nums):
            d = mx.linspace(a, b, n).tolist()
            self.assertEqual(d[0], a)
            self.assertEqual(d[-1], b)

    def test_linspace_endpoint(self):
        # endpoint=True is the default and matches the old behaviour
        a = mx.linspace(0, 1, 5, endpoint=True)
        self.assertEqualArray(a, mx.array(np.linspace(0, 1, 5, endpoint=True)))
        self.assertEqualArray(a, mx.linspace(0, 1, 5))

        # endpoint=False drops the stop value and uses a step of
        # (stop - start) / num instead of (stop - start) / (num - 1)
        for num in [0, 1, 2, 5, 50]:
            b = mx.linspace(0, 10, num, endpoint=False)
            expected = mx.array(np.linspace(0, 10, num, endpoint=False))
            self.assertEqualArray(b, expected)

        c = mx.linspace(-2.7, -0.7, 7, endpoint=False)
        self.assertEqualArray(c, mx.array(np.linspace(-2.7, -0.7, 7, endpoint=False)))

        # endpoint is the fourth positional argument, before dtype, as in numpy
        self.assertEqualArray(
            mx.linspace(0, 10, 5, False), mx.array(np.linspace(0, 10, 5, False))
        )

        # dtype still applies
        d = mx.linspace(0, 10, 5, False, mx.int64)
        self.assertEqual(d.dtype, mx.int64)
        self.assertEqualArray(
            d, mx.array(np.linspace(0, 10, 5, endpoint=False, dtype=int))
        )

        # the start is kept and the stop is excluded
        e = mx.linspace(3.0, 4.0, 4, endpoint=False).tolist()
        self.assertEqual(e[0], 3.0)
        self.assertNotIn(4.0, e)

        # decreasing ranges drop the stop value too
        f = mx.linspace(10, 0, 5, endpoint=False)
        self.assertEqualArray(f, mx.array(np.linspace(10, 0, 5, endpoint=False)))

        # start == stop keeps every sample at that value
        g = mx.linspace(5, 5, 4, endpoint=False)
        self.assertEqualArray(g, mx.array(np.linspace(5, 5, 4, endpoint=False)))

        # integer dtype truncates fractional steps, as in numpy
        h = mx.linspace(0, 10, 3, endpoint=False, dtype=mx.int32)
        self.assertEqualArray(
            h, mx.array(np.linspace(0, 10, 3, endpoint=False, dtype=np.int32))
        )

        # num must still be non-negative
        with self.assertRaises(ValueError):
            mx.linspace(0, 1, -1, endpoint=False)

    def test_repeat(self):
        # Setup data for the tests
        data = mx.array([[[13, 3], [16, 6]], [[14, 4], [15, 5]], [[11, 1], [12, 2]]])
        # Test repeat 0 times
        self.assertCmpNumpy([data, 0], mx.repeat, np.repeat)
        # Test repeat 0 times along an axis preserves the unrepeated dimensions
        self.assertCmpNumpy([data, 0], mx.repeat, np.repeat, axis=0)
        self.assertCmpNumpy([data, 0], mx.repeat, np.repeat, axis=1)
        # Test repeat along axis 0
        self.assertCmpNumpy([data, 2], mx.repeat, np.repeat, axis=0)
        # Test repeat along axis 1
        self.assertCmpNumpy([data, 2], mx.repeat, np.repeat, axis=1)
        # Test repeat along the last axis (default)
        self.assertCmpNumpy([data, 2], mx.repeat, np.repeat)
        # Test repeat with a 1D array along axis 0
        self.assertCmpNumpy([mx.array([1, 3, 2]), 3], mx.repeat, np.repeat, axis=0)
        # Test repeat with a 2D array along axis 0
        self.assertCmpNumpy(
            [mx.array([[1, 2, 3], [4, 5, 4], [0, 1, 2]]), 2],
            mx.repeat,
            np.repeat,
            axis=0,
        )

    def test_tensordot(self):
        # No fp16 matmuls on common cpu backend
        if not self.is_apple_silicon:
            dtypes = [mx.float32]
        else:
            dtypes = [mx.float16, mx.float32]
        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                self.assertCmpNumpy(
                    [(3, 4, 5), (4, 3, 2)],
                    mx.tensordot,
                    np.tensordot,
                    dtype=dtype,
                    axes=([1, 0], [0, 1]),
                )
                self.assertCmpNumpy(
                    [(3, 4, 5), (4, 5, 6)],
                    mx.tensordot,
                    np.tensordot,
                    dtype=dtype,
                    axes=2,
                )
                self.assertCmpNumpy(
                    [(3, 5, 4, 6), (6, 4, 5, 3)],
                    mx.tensordot,
                    np.tensordot,
                    dtype=dtype,
                    axes=([2, 1, 3], [1, 2, 0]),
                )

    def test_inner(self):
        self.assertCmpNumpy([(3,), (3,)], mx.inner, np.inner)
        self.assertCmpNumpy([(1, 1, 2), (3, 2)], mx.inner, np.inner)
        self.assertCmpNumpy([(2, 3, 4), (4,)], mx.inner, np.inner)

    def test_vecdot(self):
        a = mx.array([[1, 2, 3], [4, 5, 6]])
        b = mx.array([[7, 8, 9], [10, 11, 12]])
        self.assertEqual(mx.vecdot(a, b).tolist(), [50, 167])
        self.assertEqual(mx.vecdot(a, b, axis=0).tolist(), [47, 71, 99])

        a = mx.array([1 + 2j, 3 + 4j])
        b = mx.array([5 + 6j, 7 + 8j])
        expected = np.vdot(np.array([1 + 2j, 3 + 4j]), np.array([5 + 6j, 7 + 8j]))
        self.assertTrue(np.allclose(mx.vecdot(a, b), expected))

        xp = mx.array(1.0).__array_namespace__()
        self.assertEqual(xp.vecdot(mx.array([1, 2]), mx.array([3, 4])).item(), 11)

        with self.assertRaises(ValueError):
            mx.vecdot(mx.array(1), mx.array([1]))
        with self.assertRaises(IndexError):
            mx.vecdot(mx.array([1, 2]), mx.array([1, 2]), axis=1)
        with self.assertRaises(ValueError):
            mx.vecdot(mx.array([1, 2]), mx.array([1]))

    def test_outer(self):
        self.assertCmpNumpy([(3,), (3,)], mx.outer, np.outer)
        self.assertCmpNumpy(
            [
                mx.ones(
                    5,
                ),
                mx.linspace(-2, 2, 5),
            ],
            mx.outer,
            np.outer,
        )
        self.assertCmpNumpy(
            [
                1j * mx.linspace(2, -2, 5),
                mx.ones(
                    5,
                ),
            ],
            mx.outer,
            np.outer,
        )

    def test_divmod(self):
        # A few sizes for the inputs with and without broadcasting
        sizes = [
            ((1,), (1,)),
            ((1,), (10,)),
            ((10,), (1,)),
            ((3,), (3,)),
            ((2, 2, 2), (1, 2, 1)),
            ((2, 1, 2), (1, 2, 1)),
            ((2, 2, 2, 2), (2, 2, 2, 2)),
        ]
        types = [np.uint16, np.uint32, np.int32, np.float16, np.float32]
        for s1, s2 in sizes:
            for t in types:
                a_np = np.random.uniform(1, 100, size=s1).astype(t)
                b_np = np.random.uniform(1, 100, size=s2).astype(t)
                np_out = np.divmod(a_np, b_np)
                mx_out = mx.divmod(mx.array(a_np), mx.array(b_np))
                self.assertTrue(
                    np.allclose(np_out[0], mx_out[0]), msg=f"Shapes {s1} {s2}, Type {t}"
                )

        # Mixed signs floor, matching python's divmod and numpy, so
        # q * b + r == a holds
        av = [-7, 7, -7, 7, -1, 1, -5, 5, 6, -6]
        bv = [2, 2, -2, -2, 3, -3, 3, -3, 3, 3]
        a, b = mx.array(av), mx.array(bv)
        q, r = mx.divmod(a, b)
        self.assertEqual(q.tolist(), [x // y for x, y in zip(av, bv)])
        self.assertEqual(r.tolist(), [x % y for x, y in zip(av, bv)])
        self.assertTrue(mx.array_equal(q * b + r, a))

        af = mx.array([-7.0, 7.0, -7.5, 7.5])
        bf = mx.array([2.0, -2.0, 2.0, -2.0])
        q, r = mx.divmod(af, bf)
        self.assertTrue(mx.array_equal(q, mx.array([-4.0, -4.0, -4.0, -4.0])))
        self.assertTrue(mx.array_equal(q * bf + r, af))

    def test_tile(self):
        self.assertCmpNumpy([(2,), [2]], mx.tile, np.tile)
        self.assertCmpNumpy([(2, 3, 4), [2]], mx.tile, np.tile)
        self.assertCmpNumpy([(2, 3, 4), [2, 1]], mx.tile, np.tile)
        self.assertCmpNumpy(
            [
                (2, 3, 4),
                [
                    2,
                    2,
                ],
            ],
            mx.tile,
            np.tile,
        )
        self.assertCmpNumpy([(3,), [2, 2, 2]], mx.tile, np.tile)

    def test_empty_matmuls(self):
        a = mx.array([])
        b = mx.array([])
        self.assertEqual(mx.inner(a, b).item(), 0.0)

        a = mx.zeros((10, 0))
        b = mx.zeros((0, 10))
        out = a @ b
        self.assertTrue(mx.array_equal(out, mx.zeros((10, 10))))

    def test_diagonal(self):
        x = mx.array(
            [
                [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]],
                [[12, 13, 14, 15], [16, 17, 18, 19], [20, 21, 22, 23]],
            ]
        )
        expected = [[0, 13], [4, 17], [8, 21]]

        self.assertListEqual(mx.diagonal(x, 0, -1, 0).tolist(), expected)

        expected = [[1, 14], [5, 18], [9, 22]]
        self.assertListEqual(mx.diagonal(x, -1, 2, 0).tolist(), expected)

    def test_diag(self):
        # Test 1D input
        x = mx.array([1, 2, 3, 4])
        expected = mx.array([[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 3, 0], [0, 0, 0, 4]])
        result = mx.diag(x)
        self.assertTrue(mx.array_equal(result, expected))

        # Test 1D with offset
        x = mx.array([2, 6])
        result = mx.diag(x, k=5)
        expected = mx.array(np.diag(x, k=5))
        self.assertTrue(mx.array_equal(result, expected))

        # Test 2D input
        x = mx.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        expected = mx.array([1, 5, 9])
        result = mx.diag(x)
        self.assertTrue(mx.array_equal(result, expected))

        # Test with offset
        expected = mx.array([2, 6])
        result = mx.diag(x, 1)
        self.assertTrue(mx.array_equal(result, expected))

        # Test non-square
        x = mx.array([[1, 2, 3], [4, 5, 6]])
        result = mx.diag(x)
        expected = mx.array(np.diag(x))
        self.assertTrue(mx.array_equal(result, expected))

        result = mx.diag(x, k=10)
        expected = mx.array(np.diag(x, k=10))
        self.assertTrue(mx.array_equal(result, expected))

        result = mx.diag(x, k=-10)
        expected = mx.array(np.diag(x, k=-10))
        self.assertTrue(mx.array_equal(result, expected))

        result = mx.diag(x, k=-1)
        expected = mx.array(np.diag(x, k=-1))
        self.assertTrue(mx.array_equal(result, expected))

    def test_diag_zero_size(self):
        # A zero-size 1-D input builds a |k| x |k| matrix of zeros. k = 0 makes
        # that 0 x 0, which used to fail while every other k worked.
        for k in (-2, -1, 0, 1, 2):
            for dtype, nptype in (
                (mx.float32, np.float32),
                (mx.int32, np.int32),
                (mx.complex64, np.complex64),
            ):
                result = mx.diag(mx.zeros((0,), dtype=dtype), k=k)
                expected = np.diag(np.zeros((0,), dtype=nptype), k=k)
                self.assertEqual(result.shape, expected.shape, msg=f"k={k} {dtype}")
                self.assertEqual(result.dtype, dtype)
                self.assertTrue(np.array_equal(np.array(result), expected))

        # A zero-size 2-D input already worked; keep it covered.
        for shape in ((0, 0), (0, 3), (3, 0)):
            result = mx.diag(mx.zeros(shape))
            expected = np.diag(np.zeros(shape, dtype=np.float32))
            self.assertEqual(result.shape, expected.shape, msg=f"{shape}")

    def test_trace(self):
        a_mx = mx.arange(9, dtype=mx.int64).reshape((3, 3))
        a_np = np.arange(9, dtype=np.int64).reshape((3, 3))

        # Test 2D array
        result = mx.trace(a_mx)
        expected = np.trace(a_np)
        self.assertEqualArray(result, mx.array(expected))

        # Test dtype
        result = mx.trace(a_mx, dtype=mx.float16)
        expected = np.trace(a_np, dtype=np.float16)
        self.assertEqualArray(result, mx.array(expected))

        # Test offset
        result = mx.trace(a_mx, offset=1)
        expected = np.trace(a_np, offset=1)
        self.assertEqualArray(result, mx.array(expected))

        # Test axis1 and axis2
        b_mx = mx.arange(27, dtype=mx.int64).reshape(3, 3, 3)
        b_np = np.arange(27, dtype=np.int64).reshape(3, 3, 3)

        result = mx.trace(b_mx, axis1=1, axis2=2)
        expected = np.trace(b_np, axis1=1, axis2=2)
        self.assertEqualArray(result, mx.array(expected))

        # Test offset, axis1, axis2, and dtype
        result = mx.trace(b_mx, offset=1, axis1=1, axis2=2, dtype=mx.float32)
        expected = np.trace(b_np, offset=1, axis1=1, axis2=2, dtype=np.float32)
        self.assertEqualArray(result, mx.array(expected))

    def test_atleast_1d(self):
        # Test 1D input
        arrays = [
            [1],
            [1, 2, 3],
            [1, 2, 3, 4],
            [[1], [2], [3]],
            [[1, 2], [3, 4]],
            [[1, 2, 3], [4, 5, 6]],
            [[[[1]], [[2]], [[3]]]],
        ]

        mx_arrays = [mx.atleast_1d(mx.array(x)) for x in arrays]
        atleast_arrays = mx.atleast_1d(*mx_arrays)

        for i, array in enumerate(arrays):
            mx_res = mx.atleast_1d(mx.array(array))
            np_res = np.atleast_1d(np.array(array))
            self.assertEqual(mx_res.shape, np_res.shape)
            self.assertEqual(mx_res.ndim, np_res.ndim)
            self.assertTrue(mx.array_equal(mx_res, atleast_arrays[i]))

    def test_atleast_2d(self):
        # Test 1D input
        arrays = [
            [1],
            [1, 2, 3],
            [1, 2, 3, 4],
            [[1], [2], [3]],
            [[1, 2], [3, 4]],
            [[1, 2, 3], [4, 5, 6]],
            [[[[1]], [[2]], [[3]]]],
        ]

        mx_arrays = [mx.atleast_2d(mx.array(x)) for x in arrays]
        atleast_arrays = mx.atleast_2d(*mx_arrays)

        for i, array in enumerate(arrays):
            mx_res = mx.atleast_2d(mx.array(array))
            np_res = np.atleast_2d(np.array(array))
            self.assertEqual(mx_res.shape, np_res.shape)
            self.assertEqual(mx_res.ndim, np_res.ndim)
            self.assertTrue(mx.array_equal(mx_res, atleast_arrays[i]))

    def test_atleast_3d(self):
        # Test 1D input
        arrays = [
            [1],
            [1, 2, 3],
            [1, 2, 3, 4],
            [[1], [2], [3]],
            [[1, 2], [3, 4]],
            [[1, 2, 3], [4, 5, 6]],
            [[[[1]], [[2]], [[3]]]],
        ]

        mx_arrays = [mx.atleast_3d(mx.array(x)) for x in arrays]
        atleast_arrays = mx.atleast_3d(*mx_arrays)

        for i, array in enumerate(arrays):
            mx_res = mx.atleast_3d(mx.array(array))
            np_res = np.atleast_3d(np.array(array))
            self.assertEqual(mx_res.shape, np_res.shape)
            self.assertEqual(mx_res.ndim, np_res.ndim)
            self.assertTrue(mx.array_equal(mx_res, atleast_arrays[i]))

    def test_issubdtype(self):
        self.assertTrue(mx.issubdtype(mx.bfloat16, mx.inexact))

        cats = [
            "complexfloating",
            "floating",
            "inexact",
            "signedinteger",
            "unsignedinteger",
            "integer",
            "number",
            "generic",
            "bool_",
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

        for a in cats:
            for b in cats:
                self.assertEqual(
                    mx.issubdtype(getattr(mx, a), getattr(mx, b)),
                    np.issubdtype(getattr(np, a), getattr(np, b)),
                    f"mx and np don't aggree on {a}, {b}",
                )

    def test_bitwise_ops(self):
        types = [
            mx.uint8,
            mx.uint16,
            mx.uint32,
            mx.uint64,
            mx.int8,
            mx.int16,
            mx.int32,
            mx.int64,
        ]
        a = mx.random.randint(0, 4096, (1000,))
        b = mx.random.randint(0, 4096, (1000,))
        for op in ["bitwise_and", "bitwise_or", "bitwise_xor"]:
            for t in types:
                a_mlx = a.astype(t)
                b_mlx = b.astype(t)
                a_np = np.array(a_mlx)
                b_np = np.array(b_mlx)
                out_mlx = getattr(mx, op)(a_mlx, b_mlx)
                out_np = getattr(np, op)(a_np, b_np)
                self.assertTrue(np.array_equal(np.array(out_mlx), out_np))
        for t in types:
            width = t.size * 8
            signed = mx.issubdtype(t, mx.signedinteger)
            counts = [0, 1, width - 1, width, width + 1]
            if signed:
                counts.extend([-1, -width + 1, -width, -width - 1])
            values = [0, 1, 5, -1, -5] if signed else [0, 1, 5]
            cases = [
                (a.astype(t), mx.random.randint(0, width, (1000,)).astype(t)),
                (
                    mx.array(values, dtype=t)[:, None],
                    mx.array(counts, dtype=t)[None, :],
                ),
            ]
            for case, (a_mlx, b_mlx) in enumerate(cases):
                a_np = np.array(a_mlx)
                b_np = np.array(b_mlx)
                for op in ["left_shift", "right_shift"]:
                    with self.subTest(dtype=t, op=op, case=case):
                        expected = getattr(np, op)(a_np, b_np)
                        actual = getattr(mx, op)(a_mlx, b_mlx)
                        self.assertEqual(actual.dtype, t)
                        np.testing.assert_array_equal(np.array(actual), expected)

        for t in types:
            a_mlx = a.astype(t)
            a_np = np.array(a_mlx)

            out_mlx = ~a_mlx
            out_np = ~a_np
            self.assertTrue(np.array_equal(np.array(out_mlx), out_np))

            out_mlx = mx.bitwise_invert(a_mlx)
            out_np = mx.bitwise_invert(a_np)
            self.assertTrue(np.array_equal(np.array(out_mlx), out_np))

        # Check broadcasting
        a = mx.ones((3, 1, 5), dtype=mx.bool_)
        b = mx.zeros((1, 2, 5), dtype=mx.bool_)
        c = a | b
        self.assertEqual(c.shape, (3, 2, 5))
        self.assertTrue(mx.array_equal(c, mx.ones((3, 2, 5), dtype=mx.bool_)))

        x = mx.array([1, -1, 1, -1])
        y = mx.array([1, 1, -1, -1])
        out = (x > 0) ^ (y > 0)
        self.assertEqual(out.tolist(), [False, True, True, False])

    def test_bitwise_grad(self):
        a = np.random.randint(0, 10, size=(4, 3))
        b = np.random.randint(0, 10, size=(4, 3))
        cotangent = np.random.randint(0, 10, size=(4, 3))
        a = mx.array(a)
        b = mx.array(b)
        cotangent = mx.array(cotangent)

        def bitwise(a, b):
            return a.astype(mx.int32) & b.astype(mx.int32)

        _, vjps = mx.vjp(bitwise, [a, b], [cotangent])
        for vjp in vjps:
            self.assertFalse(np.any(np.array(vjp)))

    def test_conjugate(self):
        shape = (3, 5, 7)
        a = np.random.normal(size=shape) + 1j * np.random.normal(size=shape)
        a = a.astype(np.complex64)
        ops = ["conjugate", "conj"]
        for op in ops:
            out_mlx = getattr(mx, op)(mx.array(a))
            out_np = getattr(np, op)(a)
            self.assertTrue(np.array_equal(np.array(out_mlx), out_np))
        out_mlx = mx.array(a).conj()
        out_np = a.conj()
        self.assertTrue(np.array_equal(np.array(out_mlx), out_np))

        b = np.random.normal(size=shape) + 1j * np.random.normal(size=shape)
        b = b.astype(np.complex64)

        _, vjps = mx.vjp(mx.conj, [mx.array(a)], [mx.array(b)])
        self.assertTrue(np.array_equal(np.array(vjps[0]), b.conj()))

        out_mlx, jvps = mx.jvp(mx.conj, [mx.array(a)], [mx.array(b)])
        self.assertTrue(np.array_equal(np.array(out_mlx[0]), a.conj()))
        self.assertTrue(np.array_equal(np.array(jvps[0]), b.conj()))

    def test_view(self):
        # Check scalar
        out = mx.array(1, mx.int8).view(mx.uint8).item()
        self.assertEqual(out, 1)

        a = mx.random.randint(shape=(4, 2, 4), low=-100, high=100)
        a_np = np.array(a)

        for t in ["bool_", "int16", "float32", "int64"]:
            out = a.view(getattr(mx, t))
            expected = a_np.view(getattr(np, t))
            self.assertTrue(np.array_equal(out, expected, equal_nan=True))

        # Irregular strides
        a = mx.random.randint(shape=(2, 4), low=-100, high=100)
        a = mx.broadcast_to(a, shape=(4, 2, 4))

        for t in ["bool_", "int16", "float32", "int64"]:
            out = a.view(getattr(mx, t))
            a_out = out.view(mx.int32)
            self.assertTrue(mx.array_equal(a_out, a, equal_nan=True))

        a = mx.random.randint(shape=(4, 4), low=-100, high=100).T
        for t in ["bool_", "int16", "float32", "int64"]:
            out = a.view(getattr(mx, t))
            a_out = out.view(mx.int32)
            self.assertTrue(mx.array_equal(a_out, a, equal_nan=True))

        # Size one last axis
        a = mx.arange(4, dtype=mx.int32).reshape(1, 4).T
        expected = np.arange(4, dtype=np.int32).reshape(4, 1).view(np.int16)
        self.assertTrue(np.array_equal(a.view(mx.int16), expected))

        # Byte offsets that are not a multiple of the new item size
        a = mx.arange(64, dtype=mx.uint8)
        a_np = np.arange(64, dtype=np.uint8)
        for start in range(8):
            out = a[start : start + 16].view(mx.int32)
            expected = a_np[start : start + 16].view(np.int32)
            self.assertTrue(np.array_equal(out + 0, expected))  # read in a kernel

        # View of an (n, 1) array
        a = mx.arange(4, dtype=mx.int32).reshape(4, 1).view(mx.int16)
        b = mx.arange(8, dtype=mx.int16).reshape(2, 4).T
        expected = np.arange(4, dtype=np.int32).reshape(4, 1).view(np.int16)
        expected = expected + np.arange(8, dtype=np.int16).reshape(2, 4).T
        self.assertTrue(np.array_equal(a + b, expected))

    def _hadamard(self, N):
        # Matches scipy.linalg.hadamard
        H = np.array([[1]], dtype=np.int64)
        for i in range(0, np.log2(N).astype(np.int64)):
            H = np.vstack((np.hstack((H, H)), np.hstack((H, -H))))
        return H

    @unittest.skipIf("CI" in os.environ, "too slow in CI")
    def test_hadamard(self):
        with self.assertRaises(ValueError):
            mx.hadamard_transform(mx.array([]))

        h28_str = """
        +------++----++-+--+-+--++--
        -+-----+++-----+-+--+-+--++-
        --+-----+++---+-+-+----+--++
        ---+-----+++---+-+-+-+--+--+
        ----+-----+++---+-+-+++--+--
        -----+-----++++--+-+--++--+-
        ------++----++-+--+-+--++--+
        --++++-+-------++--+++-+--+-
        ---++++-+-----+-++--+-+-+--+
        +---+++--+----++-++--+-+-+--
        ++---++---+----++-++--+-+-+-
        +++---+----+----++-++--+-+-+
        ++++--------+-+--++-++--+-+-
        -++++--------+++--++--+--+-+
        -+-++-++--++--+--------++++-
        +-+-++--+--++--+--------++++
        -+-+-++--+--++--+----+---+++
        +-+-+-++--+--+---+---++---++
        ++-+-+-++--+------+--+++---+
        -++-+-+-++--+------+-++++---
        +-++-+---++--+------+-++++--
        -++--++-+-++-+++----++------
        +-++--++-+-++-+++-----+-----
        ++-++---+-+-++-+++-----+----
        -++-++-+-+-+-+--+++-----+---
        --++-++++-+-+----+++-----+--
        +--++-+-++-+-+----+++-----+-
        ++--++-+-++-+-+----++------+
        """

        def parse_h_string(h_str):
            return np.array(
                [[1 if s == "+" else -1 for s in row] for row in h_str.split()]
            )

        h28 = parse_h_string(h28_str)

        x = mx.array(5)
        y = mx.hadamard_transform(x)
        self.assertEqual(y.item(), 5)

        x = mx.array(5)
        y = mx.hadamard_transform(x, scale=0.2)
        self.assertEqual(y.item(), 1)

        x = mx.random.normal((8, 8, 1))
        y = mx.hadamard_transform(x)
        self.assertTrue(mx.all(y == x).item())

        # Too slow to compare to numpy so let's compare CPU to GPU
        if mx.default_device() == mx.gpu:
            rk = mx.random.key(42)
            for k in range(14, 17):
                for m in [1, 3, 5, 7]:
                    x = mx.random.normal((4, m * 2**k), key=rk)
                    y1 = mx.hadamard_transform(x, stream=mx.cpu)
                    y2 = mx.hadamard_transform(x, stream=mx.gpu)
                    self.assertLess(mx.abs(y1 - y2).max().item(), 5e-6)

        np.random.seed(7)
        tests = product([np.float32, np.float16, np.int32], [1, 28], range(1, 14))
        for dtype, m, k in tests:
            # skip large m=28 cases because they're very slow in NumPy
            if m > 1 and k > 8:
                continue
            with self.subTest(dtype=dtype, m=m, k=k):
                n = m * 2**k
                b = 4
                scale = 0.34
                x = np.random.normal(size=(b, n)).astype(dtype)
                # contiguity check
                x = mx.array(x)[::2]
                y = mx.hadamard_transform(x, scale=scale)
                mx.eval(y)
                h = (
                    self._hadamard(2**k)
                    if m == 1
                    else np.kron(h28, self._hadamard(2**k))
                )
                y_np = np.einsum("ij,bj->bi", h, x) * scale
                atol = 2e-4 if dtype == np.float32 else 5e-2 * k
                np.testing.assert_allclose(y, y_np, atol=atol)

                # bfloat16 emulation on M1 means 2**14 doesn't fit in threadgroup memory
                if dtype == np.float16 and k < 14:
                    y_bf16 = mx.hadamard_transform(x.astype(mx.bfloat16), scale=scale)
                    np.testing.assert_allclose(
                        y_bf16.astype(mx.float16), y, atol=atol * 2
                    )

    def test_hadamard_cpu_accumulation(self):
        for dtype in (mx.float16, mx.bfloat16):
            with self.subTest(dtype=dtype):
                x = mx.array([2048, 1, 2048] + [0] * 21, dtype)
                y = mx.hadamard_transform(x, scale=1, stream=mx.cpu)
                # The first output is (2048 + 1) - (2048 + 0).
                self.assertEqual(y[0].item(), 1)

    @unittest.skipIf(not mx.metal.is_available(), "Metal only")
    def test_hadamard_m_only(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("requires GPU")

        # n = m * 2^0, so only the m stage runs. test_hadamard sweeps k from 1.
        tests = product(
            (12, 20, 28),  # m
            (None, 0.25),  # scale
        )
        for m, scale in tests:
            for shape in ((m,), (4, m), (3, 5, m)):
                with self.subTest(m=m, shape=shape, scale=scale):
                    x = mx.array(
                        np.random.RandomState(3).normal(size=shape).astype(np.float32)
                    )
                    kwargs = {} if scale is None else {"scale": scale}
                    y_cpu = mx.hadamard_transform(x, stream=mx.cpu, **kwargs)
                    y_gpu = mx.hadamard_transform(x, stream=mx.gpu, **kwargs)
                    mx.eval(y_cpu, y_gpu)
                    self.assertEqual(y_gpu.shape, x.shape)
                    self.assertLess(mx.abs(y_cpu - y_gpu).max().item(), 1e-5)
                    # non-donatable input: the malloc'd-output path
                    y_nd = mx.hadamard_transform(x + 0.0, stream=mx.gpu, **kwargs)
                    mx.eval(y_nd)
                    self.assertLess(mx.abs(y_cpu - y_nd).max().item(), 1e-5)

    @unittest.skipIf(not mx.metal.is_available(), "Metal only")
    def test_hadamard_half_precision(self):
        if mx.default_device() == mx.cpu:
            self.skipTest("requires GPU")

        # A transform in one kernel must round only once, as float32 does
        sizes = [2**k for k in range(1, 14)] + [12, 20, 28]
        tests = product(sizes, (mx.float16, mx.bfloat16), (None, 0.25))
        for n, dtype, scale in tests:
            with self.subTest(n=n, dtype=dtype, scale=scale):
                x = mx.random.normal((3, 5, n), key=mx.random.key(n)).astype(dtype)
                y = mx.hadamard_transform(x, scale=scale)
                y_f32 = mx.hadamard_transform(x.astype(mx.float32), scale=scale)
                self.assertTrue(mx.array_equal(y, y_f32.astype(dtype)))

    def test_hadamard_grad_vmap(self):
        np.random.seed(4)

        for k in range(2, 8):
            n = 2**k
            x = np.random.normal(size=(n,))
            h = self._hadamard(n)
            c = np.random.normal(size=(n,))
            x = mx.array(x).astype(mx.float32)
            h = mx.array(h).astype(mx.float32)
            c = mx.array(c).astype(mx.float32)

            def hadamard_transform(x):
                return h @ x / mx.sqrt(x.shape[-1])

            out = mx.vjp(hadamard_transform, [x], [c])
            out_t = mx.vjp(mx.hadamard_transform, [x], [c])
            np.testing.assert_allclose(out, out_t, atol=1e-4)

            for axis in (0, 1, 2):
                vht = mx.vmap(mx.vmap(hadamard_transform, 0, 0), axis, axis)
                vht_t = mx.vmap(mx.vmap(mx.hadamard_transform, 0, 0), axis, axis)

                xb = mx.array(np.random.normal(size=(n, n, n)))
                out = vht(xb)
                out_t = vht_t(xb)
                np.testing.assert_allclose(out, out_t, atol=1e-4)

    def test_roll(self):
        x = mx.arange(10).reshape(2, 5)

        for s in [-2, -1, 0, 1, 2]:
            y1 = np.roll(x, s)
            y2 = mx.roll(x, s)
            self.assertTrue(mx.array_equal(y1, y2).item())

            y1 = np.roll(x, (s, s, s))
            y2 = mx.roll(x, (s, s, s))
            self.assertTrue(mx.array_equal(y1, y2).item())

        shifts = [
            1,
            2,
            -1,
            -2,
            (1, 1),
            (-1, 2),
            (33, 33),
        ]
        axes = [
            0,
            1,
            (1, 0),
            (0, 1),
            (0, 0),
            (1, 1),
        ]
        for s, a in product(shifts, axes):
            y1 = np.roll(x, s, a)
            y2 = mx.roll(x, s, a)
            self.assertTrue(mx.array_equal(y1, y2).item())

    def test_roll_errors(self):
        x = mx.array([])
        result = mx.roll(x, [0], [0])
        self.assertTrue(mx.array_equal(result, x))

    def test_real_imag(self):
        x = mx.random.uniform(shape=(4, 4))
        out = mx.real(x)
        self.assertTrue(mx.array_equal(x, out))

        out = mx.imag(x)
        self.assertTrue(mx.array_equal(mx.zeros_like(x), out))

        y = mx.random.uniform(shape=(4, 4))
        z = x + 1j * y
        self.assertEqual(mx.real(z).dtype, mx.float32)
        self.assertTrue(mx.array_equal(mx.real(z), x))
        self.assertEqual(mx.imag(z).dtype, mx.float32)
        self.assertTrue(mx.array_equal(mx.imag(z), y))

    def test_dynamic_slicing(self):
        x = mx.random.randint(0, 100, shape=(4, 4, 4))
        expected = x[1:, 2:, 3:]
        out = mx.slice(x, mx.array([1, 2, 3]), (0, 1, 2), (3, 2, 1))
        self.assertTrue(mx.array_equal(expected, out))

        x = mx.arange(5 * 6 * 7 * 8).reshape(5, 6, 7, 8)
        expected = x[1:3, 2:4, 3:5, 4:6]
        out = mx.slice(x, mx.array([1, 2, 3, 4]), (0, 1, 2, 3), (2, 2, 2, 2))
        self.assertTrue(mx.array_equal(expected, out))

        x = mx.zeros(shape=(4, 4, 4))
        update = mx.random.randint(0, 100, shape=(3, 2, 1))
        out = mx.slice_update(x, update, mx.array([1, 2, 3]), (0, 1, 2))
        expected = mx.zeros_like(x)
        expected[1:, 2:, 3:] = update
        self.assertTrue(mx.array_equal(expected, out))

        # Strided, broadcast and reversed start indices
        x = mx.arange(64).reshape(8, 8)
        update = mx.zeros((2, 2), dtype=x.dtype)
        starts = [
            (mx.array([1, 5, 2, 5])[::2], (1, 2)),
            (mx.broadcast_to(mx.array([2]), (2,)), (2, 2)),
            (mx.array([4, 1])[::-1], (1, 4)),
        ]
        for start, (i, j) in starts:
            out = mx.slice(x, start, (0, 1), (2, 2))
            self.assertTrue(mx.array_equal(out, x[i : i + 2, j : j + 2]))

            out = mx.slice_update(x, update, start, (0, 1))
            expected = mx.arange(64).reshape(8, 8)
            expected[i : i + 2, j : j + 2] = update
            self.assertTrue(mx.array_equal(out, expected))

    def test_dynamic_slice_update_partial(self):
        x = mx.full((32, 1025), -1)
        row = mx.arange(1025).reshape(1, 1025)
        out = mx.slice_update(x, row, mx.array([17]), (0,))
        expected = np.full(x.shape, -1, dtype=np.int32)
        expected[17] = np.arange(1025)
        np.testing.assert_array_equal(np.asarray(out), expected)

        x = mx.full((4, 6, 8, 48), -1)
        values = mx.arange(3 * 5 * 37).reshape(3, 5, 37)
        update = mx.broadcast_to(values, (2, 3, 5, 37))
        out = mx.slice_update(x, update, mx.array([1, 2, 1, 3]), (0, 1, 2, 3))
        expected = np.full(x.shape, -1, dtype=np.int32)
        expected[1:3, 2:5, 1:6, 3:40] = np.arange(3 * 5 * 37).reshape(3, 5, 37)
        np.testing.assert_array_equal(np.asarray(out), expected)

    def test_broadcast_arrays(self):
        a = mx.array(1)
        b = mx.array(1.0)
        a, b = mx.broadcast_arrays(a, b)
        self.assertEqual(a.shape, ())
        self.assertEqual(a.dtype, mx.int32)
        self.assertEqual(b.shape, ())
        self.assertEqual(b.dtype, mx.float32)

        out = mx.broadcast_arrays(mx.zeros((3, 1, 2)), mx.zeros((4, 1)))
        self.assertIsInstance(out, tuple)
        a, b = out
        self.assertEqual(a.shape, (3, 4, 2))
        self.assertEqual(b.shape, (3, 4, 2))

    def test_slice_update_reversed(self):
        a = mx.array([1, 2, 3, 4])
        b = a[::-1]
        b[::2] = 0
        self.assertTrue(mx.array_equal(b, mx.array([0, 3, 0, 1])))

    def test_slice_with_negative_stride(self):
        a = mx.random.uniform(shape=(128, 4))
        out = a[::-1]
        self.assertTrue(mx.array_equal(out[-1, :], a[0, :]))

        a = mx.arange(8)
        for _ in range(4):
            a = a[::-1]
        self.assertTrue(mx.array_equal(a, mx.arange(8)))

    def test_complex_ops(self):
        x = mx.array(
            [
                3.0 + 4.0j,
                -5.0 + 12.0j,
                -8.0 + 0.0j,
                0.0 + 9.0j,
                0.0 + 0.0j,
            ]
        )

        ops = ["arccos", "arcsin", "arctan", "square", "sqrt"]
        if mx.default_device() == mx.cpu or mx.metal.is_available():
            ops.append("arctanh")
        for op in ops:
            with self.subTest(op=op):
                np_op = getattr(np, op)
                mx_op = getattr(mx, op)
                self.assertTrue(np.allclose(mx_op(x), np_op(x)))

        if mx.metal.is_available() and mx.default_device() == mx.gpu:
            with self.subTest(op="arctanh"):
                x = np.array(
                    [
                        complex(2, 0.0),
                        complex(2, -0.0),
                        1e20 + 1e20j,
                        1 + 1e-30j,
                        complex(-1, -np.finfo(np.float32).smallest_subnormal),
                    ],
                    dtype=np.complex64,
                )
                out = np.asarray(mx.arctanh(mx.array(x)))
                expected = np.arctanh(x)
                # A complex comparison can miss a tiny real part next to pi/2.
                np.testing.assert_allclose(out.real, expected.real, rtol=1e-6, atol=0)
                np.testing.assert_allclose(out.imag, expected.imag, rtol=1e-6, atol=0)

                pole = mx.arctanh(mx.array(complex(-1, -0.0))).item()
                self.assertEqual(pole, complex(-np.inf, -0.0))
                self.assertTrue(np.signbit(pole.imag))

            x = mx.array(
                [1e20 + 1e20j, 2.5e-20 - 3e-20j, 3e38 + 0j, 1e-19j], mx.complex64
            )
            for op in ["abs", "log"]:
                with self.subTest(op=op):
                    np_op = getattr(np, op)
                    mx_op = getattr(mx, op)
                    self.assertTrue(np.allclose(mx_op(x), np_op(x), rtol=1e-5))

        x = mx.array(
            [
                3.0 + 4.0j,
                -5.0 + 12.0j,
                -8.0 + 0.0j,
                0.0 + 9.0j,
                9.0 + 1.0j,
            ]
        )
        self.assertTrue(np.allclose(mx.rsqrt(x), 1.0 / np.sqrt(x)))

    def test_complex_power(self):
        out = mx.power(mx.array(0j), 2)
        self.assertEqual(out.item(), 0j)

        out = mx.power(mx.array(0j), float("nan"))
        self.assertTrue(mx.isnan(out))

    def test_irregular_alignments(self):
        # Unaligned unary op
        a = mx.ones((64, 1))
        b = -a[1:]
        self.assertTrue(mx.all(b == -1.0))

        # Unaligned binary op
        a = mx.ones((64, 1))
        b = a[1:]
        c = b + b
        self.assertTrue(mx.all(c == 2.0))

        # Unaligned ternary op
        a = mx.ones((64, 1))
        b = mx.zeros((63, 1))
        c = mx.ones((63, 1)).astype(mx.bool_)
        d = mx.where(c, a[1:], b)
        self.assertTrue(mx.all(d == 1.0))

    def test_integer_power(self):
        x = mx.power(2, mx.array([8, 8, 8, 8, 8, 8, 8, 8]))
        self.assertTrue(mx.all(x == 256))

        # Doesn't hang.
        x = mx.power(2, -1)
        self.assertEqual(x.item(), 0)

        for dtype in [mx.int8, mx.int16, mx.int32, mx.int64]:
            x = mx.power(mx.array([2, -2, 1], dtype), mx.array([-1, -3, -9], dtype))
            self.assertEqual(x.tolist(), [0, 0, 0])

        # A single negative exponent must only zero its own element, not the
        # whole SIMD vector. Use enough elements to span a vector lane.
        with mx.stream(mx.cpu):
            base = mx.array([2] * 16, mx.int32)
            exp = mx.array([3] * 3 + [-1] + [3] * 12, mx.int32)
            expected = [8] * 3 + [0] + [8] * 12
            self.assertEqual(mx.power(base, exp).tolist(), expected)

    def test_depends(self):
        a = mx.array([1.0, 2.0, 3.0])
        b = mx.exp(a)
        c = mx.log(a)
        out = mx.depends([b], [c])[0]
        self.assertTrue(mx.array_equal(out, b))

        a = mx.array([1.0, 2.0, 3.0])
        b = mx.exp(a)
        c = mx.log(a)
        out = mx.depends(b, c)
        self.assertTrue(mx.array_equal(out, b))

    def test_masked_scatter(self):
        # boolean mask updates matching numpy semantics
        a = mx.array([1.0, 2.0, 3.0])
        mask = mx.array([True, False, True])
        src = mx.array([5.0, 6.0])
        expected = mx.array([5.0, 2.0, 6.0])
        a[mask] = src
        self.assertTrue(mx.array_equal(a, expected))

        # non-boolean mask raises
        b = mx.array([1.0, 2.0, 3.0])
        bad_mask = mx.array([1, 0, 1])
        src = mx.array([4.0, 5.0])
        with self.assertRaises((TypeError, ValueError)):
            b[bad_mask] = src

        # mask matching leading dimension selects entire trailing slices
        c = mx.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        mask = mx.array([True, False])
        src = mx.array([2.0, 3.0, 4.0])
        expected = mx.array([[2.0, 3.0, 4.0], [1.0, 1.0, 1.0]])
        c[mask] = src
        self.assertTrue(mx.array_equal(c, expected))

        # scalar source applies to all selected entries
        c = mx.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        mask = mx.array([True, False])
        src = 2.0
        expected = mx.array([[2.0, 2.0, 2.0], [1.0, 1.0, 1.0]])
        c[mask] = src
        self.assertTrue(mx.array_equal(c, expected))

        # mask with no updates leaves values unchanged
        d = mx.array([[7.0, 8.0], [9.0, 10.0]])
        mask = mx.zeros_like(d).astype(mx.bool_)
        src = mx.array([1.0])
        d[mask] = src
        self.assertTrue(mx.array_equal(d, mx.array([[7.0, 8.0], [9.0, 10.0]])))

        # empty mask leaves array unchanged
        e = mx.zeros((0,), dtype=mx.float32)
        mask = mx.zeros((0,), dtype=mx.bool_)
        src = mx.zeros((0,), dtype=mx.float32)
        e[mask] = src
        self.assertTrue(mx.array_equal(e, mx.zeros((0,), dtype=mx.float32)))

        # strided target, mask, and source derived from slices
        target = mx.arange(10.0, dtype=mx.float32)[1::2]
        mask = mx.array(
            [False, True, False, False, True, False, False, True, False, False],
            dtype=mx.bool_,
        )[1::2]
        src = mx.arange(-4.0, 0.0, dtype=mx.float32)[::2]

        target[mask] = src
        self.assertTrue(
            mx.array_equal(
                target, mx.array([-4.0, 3.0, 5.0, -2.0, 9.0], dtype=mx.float32)
            )
        )

        # source with a negative stride
        a = mx.zeros((4,))
        mask = mx.array([True, False, True, True])
        a[mask] = mx.array([1.0, 2.0, 3.0, 4.0])[::-1]
        self.assertTrue(mx.array_equal(a, mx.array([4.0, 0.0, 3.0, 2.0])))

    def test_broadcast_shapes(self):
        # Basic broadcasting
        self.assertEqual(mx.broadcast_shapes((1, 2, 3), (3,)), (1, 2, 3))
        self.assertEqual(mx.broadcast_shapes((4, 1, 6), (5, 6)), (4, 5, 6))
        self.assertEqual(mx.broadcast_shapes((5, 1, 4), (1, 3, 4)), (5, 3, 4))

        # Multiple arguments
        self.assertEqual(mx.broadcast_shapes((1, 1), (1, 8), (7, 1)), (7, 8))
        self.assertEqual(
            mx.broadcast_shapes((6, 1, 5), (1, 7, 1), (6, 7, 5)), (6, 7, 5)
        )

        # Same shapes
        self.assertEqual(mx.broadcast_shapes((3, 4, 5), (3, 4, 5)), (3, 4, 5))

        # Single argument
        self.assertEqual(mx.broadcast_shapes((2, 3)), (2, 3))

        # Empty shapes
        self.assertEqual(mx.broadcast_shapes(), ())
        self.assertEqual(mx.broadcast_shapes((), ()), ())
        self.assertEqual(mx.broadcast_shapes((), (1,)), (1,))
        self.assertEqual(mx.broadcast_shapes((1,), ()), (1,))

        # Broadcasting with zeroes
        self.assertEqual(mx.broadcast_shapes((0,), (0,)), (0,))
        self.assertEqual(mx.broadcast_shapes((1, 0, 5), (3, 1, 5)), (3, 0, 5))
        self.assertEqual(mx.broadcast_shapes((5, 0), (0, 5, 0)), (0, 5, 0))

        # Error cases
        with self.assertRaises(ValueError):
            mx.broadcast_shapes((3, 4), (4, 3))

        with self.assertRaises(ValueError):
            mx.broadcast_shapes((2, 3, 4), (2, 5, 4))

    def test_sort_transposed(self):
        # The sorted axis can keep the smallest or largest stride while the
        # axes that are not sorted are no longer a row major block, which is
        # what the contiguous kernel's row enumeration assumes.
        np.random.seed(0)
        for shape in [(3, 4, 8), (2, 1, 6), (2, 3, 4, 2), (2, 1, 3, 4)]:
            a_np = np.random.uniform(0, 100, size=shape).astype(np.float32)
            a_mx = mx.array(a_np)
            for perm in permutations(range(len(shape))):
                b_np = np.transpose(a_np, perm)
                b_mx = mx.transpose(a_mx, perm)
                for axis in range(len(shape)):
                    with self.subTest(shape=shape, perm=perm, axis=axis):
                        s_np = np.sort(b_np, axis=axis)
                        self.assertTrue(np.array_equal(s_np, mx.sort(b_mx, axis=axis)))
                        idx = np.array(mx.argsort(b_mx, axis=axis))
                        self.assertTrue(
                            np.array_equal(
                                s_np, np.take_along_axis(b_np, idx, axis=axis)
                            )
                        )

    def test_sort_nan(self):
        for dtype in [mx.float32, mx.float16, mx.bfloat16]:
            with self.subTest(dtype=dtype):
                x = mx.array([3.0, mx.nan, 2.0, 0.0], dtype=dtype)
                expected = mx.array([0.0, 2.0, 3.0, mx.nan], dtype=dtype)
                self.assertTrue(mx.array_equal(mx.sort(x), expected, equal_nan=True))

        x = mx.array([3.0 + 1j, mx.nan + 2j, 2.0 + 1j, 0.0 + 1j])
        expected = mx.array([0.0 + 1j, 2.0 + 1j, 3.0 + 1j, mx.nan + 2j])
        self.assertTrue(mx.array_equal(mx.sort(x), expected, equal_nan=True))

        # A NaN in the imaginary part also sorts last.
        x = mx.array([3.0 + 1j, complex(1.0, mx.nan), 2.0 + 1j, 0.0 + 1j])
        expected = mx.array([0.0 + 1j, 2.0 + 1j, 3.0 + 1j, complex(1.0, mx.nan)])
        self.assertTrue(mx.array_equal(mx.sort(x), expected, equal_nan=True))

    def test_argsort_nan(self):
        for dtype in [mx.float32, mx.float16, mx.bfloat16]:
            with self.subTest(dtype=dtype):
                x = mx.array([3.0, mx.nan, 2.0, 0.0], dtype=dtype)
                expected = mx.array([0.0, 2.0, 3.0, mx.nan], dtype=dtype)
                indices = mx.argsort(x)
                sorted_x = mx.take(x, indices)
                self.assertTrue(mx.array_equal(sorted_x, expected, equal_nan=True))

        # Also test complex values
        for nan_val in [mx.nan + 2j, complex(1.0, mx.nan)]:
            x = mx.array([3.0 + 1j, nan_val, 2.0 + 1j, 0.0 + 1j])
            expected = mx.array([0.0 + 1j, 2.0 + 1j, 3.0 + 1j, nan_val])
            sorted_x = mx.take(x, mx.argsort(x))
            self.assertTrue(mx.array_equal(sorted_x, expected, equal_nan=True))

    def test_sort_bool(self):
        np.random.seed(0)
        # Small sizes use the single block sort, large sizes the multi-block sort
        for size in [10, 5000, 50000]:
            with self.subTest(size=size):
                a_np = np.random.uniform(size=size) < 0.5
                a_mx = mx.array(a_np)
                self.assertTrue(np.array_equal(mx.sort(a_mx), np.sort(a_np)))
                self.assertEqual(mx.sort(a_mx).dtype, mx.bool_)
                idx = mx.argsort(a_mx)
                self.assertTrue(np.array_equal(mx.take(a_mx, idx), np.sort(a_np)))

    def test_sort_stability_and_signed_zero(self):
        rng = np.random.default_rng(0)
        pool = np.array(
            [
                np.nan,
                -np.inf,
                -2.0,
                -1.0,
                -0.0,
                0.0,
                1.0,
                2.0,
                np.inf,
            ],
            dtype=np.float32,
        )
        for dtype, uint_dt, sign_bit in [
            (mx.float32, mx.uint32, 0x80000000),
            (mx.float16, mx.uint16, 0x8000),
            (mx.bfloat16, mx.uint16, 0x8000),
        ]:
            for size in [5, 127, 129, 1023, 2048, 3000, 32769]:
                with self.subTest(dtype=dtype, size=size):
                    x_f32 = rng.choice(pool, size=(2, size)).astype(np.float32)
                    # Force interleaved -0.0, +0.0, and NaNs at the start.
                    x_f32[:, :5] = np.array(
                        [0.0, -0.0, np.nan, -0.0, 0.0], dtype=np.float32
                    )
                    x_mx = mx.array(x_f32, dtype=dtype)

                    expected_idx = np.argsort(x_f32, axis=-1, kind="stable").astype(
                        np.uint32
                    )
                    got_idx = np.array(mx.argsort(x_mx, axis=-1))
                    self.assertTrue(np.array_equal(got_idx, expected_idx))

                    got_vals = mx.sort(x_mx, axis=-1)
                    expected_vals = np.take_along_axis(
                        x_f32, expected_idx.astype(np.int64), axis=-1
                    )
                    self.assertTrue(
                        mx.array_equal(
                            got_vals,
                            mx.array(expected_vals, dtype=dtype),
                            equal_nan=True,
                        )
                    )
                    # Check -0.0 sign-bit count is preserved.
                    in_bits = np.array(x_mx.view(uint_dt))
                    out_bits = np.array(got_vals.view(uint_dt))
                    self.assertTrue(
                        np.array_equal(
                            np.sum(in_bits == sign_bit, axis=-1),
                            np.sum(out_bits == sign_bit, axis=-1),
                        )
                    )

    def test_sort_extremum_padding_and_dtypes(self):
        rng = np.random.default_rng(1)
        dtypes = [
            (mx.bool_, np.bool_),
            (mx.uint8, np.uint8),
            (mx.int8, np.int8),
            (mx.uint16, np.uint16),
            (mx.int16, np.int16),
            (mx.uint32, np.uint32),
            (mx.int32, np.int32),
            (mx.uint64, np.uint64),
            (mx.int64, np.int64),
        ]
        for mx_dt, np_dt in dtypes:
            for size in [5, 127, 129, 511, 1023, 2048, 3000]:
                with self.subTest(dtype=mx_dt, size=size):
                    if np_dt == np.bool_:
                        pool = np.array([False, True], dtype=np.bool_)
                    else:
                        info = np.iinfo(np_dt)
                        pool = np.array([info.min, 0, 1, 7, info.max], dtype=np_dt)
                    x_np = rng.choice(pool, size=(2, size)).astype(np_dt)
                    x_mx = mx.array(x_np, dtype=mx_dt)

                    expected_vals = np.sort(x_np, axis=-1)
                    expected_idx = np.argsort(x_np, axis=-1, kind="stable").astype(
                        np.uint32
                    )
                    self.assertTrue(
                        np.array_equal(np.array(mx.sort(x_mx, axis=-1)), expected_vals)
                    )
                    self.assertTrue(
                        np.array_equal(
                            np.array(mx.argsort(x_mx, axis=-1)), expected_idx
                        )
                    )

    def test_sort_complex_partial_nan_padded(self):
        rng = np.random.default_rng(2)
        pool = np.array(
            [
                -1.0 + 0.0j,
                0.0 - 1.0j,
                0.0 + 1.0j,
                1.0 + 0.0j,
                complex(1.0, np.nan),
                complex(np.nan, 2.0),
                complex(-3.0, np.nan),
            ],
            dtype=np.complex64,
        )
        for size in [5, 127, 255, 1023, 3000]:
            with self.subTest(size=size):
                x_np = rng.choice(pool, size=size).astype(np.complex64)
                x_mx = mx.array(x_np)

                def key(i):
                    v = x_np[i]
                    if np.isnan(v.real) or np.isnan(v.imag):
                        return (1, 0.0, 0.0, i)
                    return (0, float(v.real), float(v.imag), i)

                expected_idx = np.array(sorted(range(size), key=key), dtype=np.uint32)
                expected_vals = x_np[expected_idx]

                got_idx = np.array(mx.argsort(x_mx))
                self.assertTrue(np.array_equal(got_idx, expected_idx))
                got_vals = mx.sort(x_mx)
                self.assertTrue(
                    mx.array_equal(got_vals, mx.array(expected_vals), equal_nan=True)
                )

    def test_to_from_fp8(self):
        vals = mx.array(
            [448, 256, 192, 128, 96, 64, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 0.015625]
        )
        self.assertTrue(mx.array_equal(mx.from_fp8(mx.to_fp8(vals)), vals))
        self.assertTrue(mx.array_equal(mx.from_fp8(mx.to_fp8(-vals)), -vals))

        # 0x7f and 0xff are NaN in E4M3FN. Arithmetic does not keep the sign of
        # a NaN, so only test for NaN. Use float32, numpy has no bfloat16.
        nan_encodings = mx.array([0x7F, 0xFF], dtype=mx.uint8)
        decoded_np = np.array(mx.from_fp8(nan_encodings, mx.float32))
        self.assertTrue(np.isnan(decoded_np[0]).item())
        self.assertTrue(np.isnan(decoded_np[1]).item())

        # The carry must not fire one byte early: 0x7e/0xfe stay finite
        finite = mx.from_fp8(mx.array([0x7E, 0xFE], dtype=mx.uint8), mx.float32)
        self.assertTrue(mx.array_equal(finite, mx.array([448.0, -448.0])))

        for dt in [mx.float32, mx.float16, mx.bfloat16]:
            nan_arr = mx.array([float("nan"), -float("nan")], dtype=dt)
            fp8_nan = mx.to_fp8(nan_arr)
            self.assertEqual(fp8_nan[0].item(), 0x7F)
            self.assertIn(fp8_nan[1].item(), [0x7F, 0xFF])

            back = mx.from_fp8(fp8_nan, dtype=dt)
            self.assertTrue(mx.isnan(back[0]).item())
            self.assertTrue(mx.isnan(back[1]).item())

            overflow_arr = mx.array([float("inf"), -float("inf"), 1e5, -1e5], dtype=dt)
            fp8_sat = mx.to_fp8(overflow_arr)
            self.assertTrue(
                mx.array_equal(
                    fp8_sat,
                    mx.array([0x7E, 0xFE, 0x7E, 0xFE], dtype=mx.uint8),
                )
            )

    def test_to_from_fp8_float64(self):
        # float64 is only supported on the CPU.
        with mx.stream(mx.cpu):
            vals = [448, 256, 192, 128, 96, 64, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2]
            vals += [0.015625, 0.001953125]
            x64 = mx.array(vals, dtype=mx.float64)
            x32 = mx.array(vals, dtype=mx.float32)
            self.assertTrue(mx.array_equal(mx.to_fp8(x64), mx.to_fp8(x32)))
            self.assertTrue(mx.array_equal(mx.to_fp8(-x64), mx.to_fp8(-x32)))

            codes = mx.array(list(range(256)), dtype=mx.uint8)
            d64 = mx.from_fp8(codes, dtype=mx.float64)
            d32 = mx.from_fp8(codes, dtype=mx.float32)
            self.assertEqual(d64.dtype, mx.float64)
            self.assertTrue(mx.array_equal(d64, d32.astype(mx.float64), equal_nan=True))

            # 1.0625 is the midpoint between 1.0 (0x38) and 1.125 (0x39).
            # Rounding to float32 first would move 1.0625 + eps onto the tie,
            # which then rounds to even (0x38) instead of up.
            eps = 2.0**-30
            x = mx.array(
                [1.0625 - eps, 1.0625, 1.0625 + eps, -(1.0625 + eps)],
                dtype=mx.float64,
            )
            self.assertEqual(mx.to_fp8(x).tolist(), [0x38, 0x38, 0x39, 0xB9])

            # Saturation and NaN behave as for the other float types.
            special = mx.array(
                [float("inf"), -float("inf"), 1e300, float("nan")], dtype=mx.float64
            )
            self.assertEqual(mx.to_fp8(special).tolist()[:3], [0x7E, 0xFE, 0x7E])
            self.assertIn(mx.to_fp8(special)[3].item(), [0x7F, 0xFF])

    def test_zeros_ones_empty_like_dtype(self):
        x = mx.array([1, 2, 3], dtype=mx.int32)

        # Default dtype (should match x)
        z = mx.zeros_like(x)
        self.assertEqual(z.dtype, mx.int32)
        o = mx.ones_like(x)
        self.assertEqual(o.dtype, mx.int32)
        e = mx.empty_like(x)
        self.assertEqual(e.dtype, mx.int32)

        # Positional dtype
        z = mx.zeros_like(x, mx.float16)
        self.assertEqual(z.dtype, mx.float16)
        self.assertTrue(mx.array_equal(z, mx.zeros((3,), mx.float16)))

        o = mx.ones_like(x, mx.float16)
        self.assertEqual(o.dtype, mx.float16)
        self.assertTrue(mx.array_equal(o, mx.ones((3,), mx.float16)))

        e = mx.empty_like(x, mx.float16)
        self.assertEqual(e.dtype, mx.float16)

        # Keyword dtype
        z = mx.zeros_like(x, dtype=mx.float32)
        self.assertEqual(z.dtype, mx.float32)
        self.assertTrue(mx.array_equal(z, mx.zeros((3,), mx.float32)))

        o = mx.ones_like(x, dtype=mx.float32)
        self.assertEqual(o.dtype, mx.float32)
        self.assertTrue(mx.array_equal(o, mx.ones((3,), mx.float32)))

        e = mx.empty_like(x, dtype=mx.float32)
        self.assertEqual(e.dtype, mx.float32)

    @unittest.skipUnless(mx.metal.is_available(), "requires Metal")
    def test_metal_sort_merge_buffer(self):
        cases = [((2, 3, n), -1, np.float16) for n in (2048, 2049, 4096)]
        cases += [((2, 3, 2049), 1, np.float16), ((0, 2049), -1, np.float16)]
        cases.append(((2, 3, 4096), -1, np.int64))
        with mx.stream(mx.gpu), mx.config.scoped_update(MLX_MAX_OPS_PER_BUFFER=1):
            for shape, axis, dtype in cases:
                data = (np.arange(np.prod(shape)).reshape(shape) % 17).astype(dtype)
                if dtype == np.float16:
                    data[..., ::101] = np.nan
                x = mx.array(data)
                if axis == 1:
                    x, data = x.swapaxes(1, 2), data.swapaxes(1, 2)

                expected = np.sort(data, axis=axis)
                out = mx.sort(x, axis=axis) + 1
                np.testing.assert_array_equal(np.asarray(out), expected + 1)
                indices = mx.argsort(x, axis=axis)
                out = mx.take_along_axis(x, indices, axis=axis)
                np.testing.assert_array_equal(np.asarray(out), expected)

                kth = x.shape[axis] // 2
                indices = mx.argpartition(x, kth, axis=axis)
                out = mx.take_along_axis(x, indices, axis=axis)
                cuts = (kth, kth + 1)
                expected_parts = np.split(expected, cuts, axis)
                for result in (mx.partition(x, kth, axis=axis), out):
                    parts = np.split(np.asarray(result), cuts, axis)
                    for part, ref in zip(parts, expected_parts):
                        np.testing.assert_array_equal(np.sort(part, axis=axis), ref)


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
