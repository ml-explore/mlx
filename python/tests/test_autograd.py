# Copyright © 2023 Apple Inc.

import gc
import itertools
import math
import unittest
import weakref

import mlx.core as mx
import mlx_tests
import numpy as np

try:
    import torch

    has_torch = True
except ImportError:
    has_torch = False


class TestAutograd(mlx_tests.MLXTestCase):
    def test_jvp(self):
        def fun(x):
            return 2 * x

        out, dout = mx.jvp(fun, [mx.array(1.0)], [mx.array(2.0)])
        self.assertEqual(out[0].item(), 2.0)
        self.assertEqual(dout[0].item(), 4.0)

        def fun(x, y):
            return x * y

        _, out = mx.jvp(
            fun, [mx.array(4.0), mx.array(2.0)], [mx.array(3.0), mx.array(2.0)]
        )
        self.assertEqual(out[0].item(), 4.0 * 2.0 + 2.0 * 3.0)

        def fun(x, y, z):
            return (x * y, y * z)

        _, out = mx.jvp(
            fun,
            [mx.array(2.0), mx.array(4.0), mx.array(6.0)],
            [mx.array(1.0), mx.array(3.0), mx.array(1.0)],
        )
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0].item(), 4.0 * 1.0 + 2.0 * 3.0)
        self.assertEqual(out[1].item(), 4.0 * 1.0 + 6.0 * 3.0)

    def test_logcumsumexp_jvp(self):
        x = mx.array([0.0, 0.0, 0.0])
        t = mx.array([1.0, 1.0, 1.0])

        for rev in (False, True):

            def f(z):
                return mx.logcumsumexp(z, axis=0, reverse=rev, inclusive=True)

            _, (dout,) = mx.jvp(f, [x], [t])
            self.assertTrue(mx.allclose(dout, mx.array([1.0, 1.0, 1.0])))

        def f(z):
            return mx.logcumsumexp(z, axis=0, reverse=False, inclusive=False)

        _, (dout,) = mx.jvp(f, [x], [t])
        self.assertTrue(mx.allclose(dout, mx.array([0.0, 1.0, 1.0])))

        def f(z):
            return mx.logcumsumexp(z, axis=0, reverse=True, inclusive=False)

        _, (dout,) = mx.jvp(f, [x], [t])
        self.assertTrue(mx.allclose(dout, mx.array([1.0, 1.0, 0.0])))

        x = mx.array([1000.0, 1000.0, 1000.0])

        def f(z):
            return mx.logcumsumexp(z, axis=0, reverse=False, inclusive=True)

        _, (dout,) = mx.jvp(f, [x], [t])
        self.assertTrue(mx.allclose(dout, mx.array([1.0, 1.0, 1.0])))

        x = mx.array([1.0, 2.0, 3.0])
        t = mx.array([1.0, -2.0, 0.5])
        eps = 1e-3

        def f(z):
            return mx.logcumsumexp(z, axis=0)

        _, (dout,) = mx.jvp(f, [x], [t])

        expected = (f(x + eps * t) - f(x - eps * t)) / (2 * eps)
        self.assertTrue(mx.allclose(dout, expected, atol=1e-3))

        x = mx.array([1.0, 2.0], dtype=mx.complex64)
        t = mx.array([1 + 1j, 2 - 1j])
        with self.assertRaises(ValueError):
            mx.jvp(f, [x], [t])

    def test_jvp_comparison_tangent_dtype(self):
        # Comparison op JVP tangents should preserve the input tangent's
        # dtype (e.g. float32), not return bool. Using bool tangents causes
        # downstream ops like negative to crash. (issue #3081)
        x = mx.array([1.0, -2.0, 3.0])
        t = mx.ones_like(x)

        for op in [
            mx.greater,
            mx.less,
            mx.equal,
            mx.greater_equal,
            mx.less_equal,
            mx.not_equal,
        ]:
            _, tangents = mx.jvp(lambda x, _op=op: _op(x, 0.0), [x], [t])
            self.assertEqual(tangents[0].dtype, mx.float32)

    def test_jvp_with_constant_inputs(self):
        # JVPs of primitives with only a subset of inputs traced used to
        # index tangents out of bounds and silently return wrong tangents
        # (issue #3627)

        # d/dt (t + 1)^2 = 2 at t = 0
        cases = [
            lambda t: mx.where((t + 1) ** 2 > -1, (t + 1) ** 2, 999.0),
            lambda t: mx.where((t + 1) ** 2 < -1, 999.0, (t + 1) ** 2),
            lambda t: mx.where(mx.array(True), (t + 1) ** 2, 999.0),
            lambda t: mx.where(mx.array(False), 999.0, (t + 1) ** 2),
        ]
        for fun in cases:
            _, (dout,) = mx.jvp(fun, [mx.array(0.0)], [mx.array(1.0)])
            self.assertEqual(dout.item(), 2.0)

        # Constant condition with both branches traced
        _, (dout,) = mx.jvp(
            lambda a, b: mx.where(mx.array([True, False]), a, b),
            [mx.zeros(2), mx.zeros(2)],
            [mx.array([1.0, 2.0]), mx.array([3.0, 4.0])],
        )
        self.assertTrue(mx.array_equal(dout, mx.array([1.0, 4.0])))

        # The tangent of a where with only the condition traced is zero
        # with the output's dtype
        _, (dout,) = mx.jvp(
            lambda c: mx.where(c > 0, 2.0, 3.0), [mx.array(1.0)], [mx.array(1.0)]
        )
        self.assertEqual(dout.item(), 0.0)
        self.assertEqual(dout.dtype, mx.float32)

        # d/dy atan2(y, x) = x / (x^2 + y^2)
        _, (dout,) = mx.jvp(
            lambda y: mx.arctan2(y, mx.array(2.0)), [mx.array(1.0)], [mx.array(1.0)]
        )
        self.assertAlmostEqual(dout.item(), 0.4, places=6)

        # d/dx atan2(y, x) = -y / (x^2 + y^2)
        _, (dout,) = mx.jvp(
            lambda x: mx.arctan2(mx.array(2.0), x), [mx.array(1.0)], [mx.array(1.0)]
        )
        self.assertAlmostEqual(dout.item(), -0.4, places=6)

        # masked_scatter with a constant destination
        mask = mx.array([True, False, True, False])

        def masked_set(src):
            dst = mx.zeros(4)
            dst[mask] = src
            return dst

        _, (dout,) = mx.jvp(masked_set, [mx.ones(2)], [mx.ones(2)])
        self.assertTrue(mx.array_equal(dout, mx.array([1.0, 0.0, 1.0, 0.0])))

    def test_jvp_through_bitwise_ops(self):
        # JVPs of bitwise ops returned one tangent per traced input instead
        # of one per output which corrupted the tangents of downstream
        # outputs (issue #3629). The corruption is out-of-bounds UB that can
        # go unnoticed in release builds; the assert in the jvp transform
        # catches it deterministically in debug builds.
        def fun(x):
            b = (x == 0) & (x > -1)
            return x + b.astype(mx.float32)

        x = mx.array([0.0, 1.0, 2.0])
        _, (dout,) = mx.jvp(fun, [x], [mx.ones_like(x)])
        self.assertTrue(mx.array_equal(dout, mx.ones_like(x)))

        def fun(x):
            b = (x == 0) | (x > 1)
            return x * b.astype(mx.float32)

        _, (dout,) = mx.jvp(fun, [x], [mx.ones_like(x)])
        self.assertTrue(mx.array_equal(dout, mx.array([1.0, 0.0, 1.0])))

    def test_vjp(self):
        def fun(x):
            return 2 * x

        out, dout = mx.vjp(fun, [mx.array(1.0)], [mx.array(2.0)])
        self.assertEqual(out[0].item(), 2.0)
        self.assertEqual(dout[0].item(), 4.0)

        def fun(x, y):
            return x * y

        _, dout = mx.vjp(fun, [mx.array(4.0), mx.array(2.0)], [mx.array(3.0)])
        self.assertEqual(dout[0].item(), 6.0)
        self.assertEqual(dout[1].item(), 12.0)

        def fun(x, y, z):
            return (x * y, y * z)

        _, out = mx.vjp(
            fun,
            [mx.array(2.0), mx.array(4.0), mx.array(6.0)],
            [mx.array(1.0), mx.array(3.0)],
        )
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0].item(), 4.0 * 1.0)
        self.assertEqual(out[1].item(), 2.0 * 1.0 + 6.0 * 3.0)
        self.assertEqual(out[2].item(), 4.0 * 3.0)

    def test_jvp_with_partly_traced_inputs(self):
        # power: each traced input must use its own tangent (issue #3634)
        def fun(a, b):
            return a**b

        primals = [mx.array(2.0), mx.array(3.0)]
        dyda = 12.0  # d/da a^b = b * a^(b - 1)
        dydb = math.log(2.0) * 8.0  # d/db a^b = ln(a) * a^b
        _, (j,) = mx.jvp(fun, primals, [mx.array(1.0), mx.array(0.0)])
        self.assertAlmostEqual(j.item(), dyda, places=4)
        _, (j,) = mx.jvp(fun, primals, [mx.array(0.0), mx.array(1.0)])
        self.assertAlmostEqual(j.item(), dydb, places=4)
        _, (j,) = mx.jvp(fun, primals, [mx.array(1.0), mx.array(1.0)])
        self.assertAlmostEqual(j.item(), dyda + dydb, places=4)

        def fun(a):
            return a ** mx.array(3.0)

        _, (j,) = mx.jvp(fun, [mx.array(2.0)], [mx.array(1.0)])
        self.assertAlmostEqual(j.item(), dyda, places=4)

        def fun(b):
            return mx.array(2.0) ** b

        _, (j,) = mx.jvp(fun, [mx.array(3.0)], [mx.array(1.0)])
        self.assertAlmostEqual(j.item(), dydb, places=4)

        # divmod: one tangent per output, and consuming the second output
        # used to crash (issue #3634)
        def fun(x):
            q, r = mx.divmod(x, mx.array(3.0))
            return q, -r

        _, (dq, dr) = mx.jvp(fun, [mx.array(7.0)], [mx.array(1.0)])
        self.assertEqual(dq.item(), 0.0)
        self.assertEqual(dr.item(), -1.0)

        # slice_update with dynamic start indices and a subset of traced
        # inputs (issue #3634)
        src = mx.zeros(4)
        upd = mx.ones(2)
        start = mx.array([1])

        def fun(u):
            return mx.slice_update(src, u, start, axes=[0])

        _, (j,) = mx.jvp(fun, [upd], [mx.ones(2)])
        self.assertEqual(j.tolist(), [0.0, 1.0, 1.0, 0.0])

        def fun(s):
            return mx.slice_update(s, upd, start, axes=[0])

        _, (j,) = mx.jvp(fun, [src], [mx.ones(4)])
        self.assertEqual(j.tolist(), [1.0, 0.0, 0.0, 1.0])

        def fun(s, u):
            return mx.slice_update(s, u, start, axes=[0])

        _, (j,) = mx.jvp(fun, [src, upd], [mx.ones(4), mx.full(2, 2.0)])
        self.assertEqual(j.tolist(), [1.0, 2.0, 2.0, 1.0])

    def test_divmod_grads(self):
        x = mx.array([5.5, -3.25, 7.0, -7.5, 0.5])
        y = mx.array([2.0, 1.5, -2.5, -2.0, 4.0])
        q, _ = mx.divmod(x, y)
        self.assertTrue(mx.array_equal(q, mx.floor_divide(x, y)))

        def rem(x, y):
            return mx.divmod(x, y)[1]

        def quo(x, y):
            return mx.divmod(x, y)[0]

        wq = mx.array([1.0, -2.0, 3.0, 0.5, 4.0])
        wr = mx.array([0.5, 2.0, -1.0, 3.0, 1.5])

        # vjp
        gx, gy = mx.vjp(lambda x, y: mx.divmod(x, y), [x, y], [wq, wr])[1]
        self.assertTrue(mx.allclose(gx, wr))
        self.assertTrue(mx.allclose(gy, -q * wr))

        gx, gy = mx.vjp(lambda x, y: mx.divmod(x, y), [x, y], [wq, mx.zeros_like(wr)])[
            1
        ]
        self.assertTrue(mx.array_equal(gx, mx.zeros_like(x)))
        self.assertTrue(mx.array_equal(gy, mx.zeros_like(y)))

        # Same gradients as remainder
        gx, gy = mx.grad(lambda x, y: rem(x, y).sum(), argnums=(0, 1))(x, y)
        ex, ey = mx.grad(lambda x, y: mx.remainder(x, y).sum(), argnums=(0, 1))(x, y)
        self.assertTrue(mx.allclose(gx, ex))
        self.assertTrue(mx.allclose(gy, ey))
        self.assertTrue(mx.allclose(gx, mx.ones_like(x)))
        gx, gy = mx.grad(lambda x, y: quo(x, y).sum(), argnums=(0, 1))(x, y)
        self.assertTrue(mx.array_equal(gx, mx.zeros_like(x)))
        self.assertTrue(mx.array_equal(gy, mx.zeros_like(y)))

        # jvp
        tx = mx.array([1.0, 2.0, -1.0, 0.5, 3.0])
        ty = mx.array([0.5, -1.0, 2.0, 1.0, -0.5])

        _, (dq, dr) = mx.jvp(lambda x, y: mx.divmod(x, y), [x, y], [tx, ty])
        self.assertTrue(mx.array_equal(dq, mx.zeros_like(x)))
        self.assertTrue(mx.allclose(dr, tx - q * ty))

        _, (dq, dr) = mx.jvp(lambda x: mx.divmod(x, y), [x], [tx])
        self.assertTrue(mx.array_equal(dq, mx.zeros_like(x)))
        self.assertTrue(mx.allclose(dr, tx))

        _, (dq, dr) = mx.jvp(lambda y: mx.divmod(x, y), [y], [ty])
        self.assertTrue(mx.array_equal(dq, mx.zeros_like(x)))
        self.assertTrue(mx.allclose(dr, -q * ty))

    def test_grad(self):
        def fun(x):
            return x * x

        value, dfdx = mx.value_and_grad(fun)(mx.array(0.5))
        self.assertEqual(value.item(), 0.25)
        self.assertEqual(dfdx.item(), 1.0)

        dfdx = mx.grad(fun)(mx.array(0.5))
        self.assertEqual(dfdx.item(), 1.0)

        df2dx2 = mx.grad(mx.grad(fun))(mx.array(0.5))
        self.assertEqual(df2dx2.item(), 2.0)
        df3dx3 = mx.grad(mx.grad(mx.grad(fun)))(mx.array(0.5))
        self.assertEqual(df3dx3.item(), 0.0)

        def fun(x, y):
            return x * y

        x = mx.array(2.0)
        y = mx.array(3.0)
        dfdx = mx.grad(fun, argnums=0)(x, y)
        self.assertEqual(dfdx.item(), 3.0)
        dfdx = mx.grad(fun, argnums=1)(x, y)
        self.assertEqual(dfdx.item(), 2.0)

        # Pass non array args to functions works
        def fun(x, y):
            return x

        value, dfdx = mx.value_and_grad(fun)(mx.array(2.0), "hello")
        self.assertEqual(value.item(), 2.0)
        self.assertEqual(dfdx.item(), 1.0)

        dfdx = mx.grad(fun)(mx.array(2.0), "hello")
        self.assertEqual(dfdx.item(), 1.0)

        # Raises when function does not return array
        def fun(x):
            return "hello"

        with self.assertRaises(ValueError):
            mx.grad(fun)(mx.array(2.0))

        # Raises for invalid argument number or argument type
        def fun(x):
            return x

        with self.assertRaises(ValueError):
            mx.grad(fun, argnums=2)(mx.array(2.0))
        with self.assertRaises(ValueError):
            mx.grad(fun, argnums=-2)(mx.array(2.0))
        with self.assertRaises(ValueError):
            mx.grad(fun)("hello")

        # Raises when output is not a scalar array
        def fun(x):
            return mx.sum(x, keepdims=True)

        with self.assertRaises(ValueError):
            mx.grad(fun)(mx.ones((2, 2)))

    def test_grad_trees(self):
        def fun(x, y):
            return x * y

        value, dfdx = mx.value_and_grad(fun, (0, 1))(mx.array(0.5), mx.array(2.0))
        self.assertEqual(value.item(), 1.0)
        self.assertTrue(isinstance(dfdx, tuple))
        self.assertEqual(dfdx[0].item(), 2.0)
        self.assertEqual(dfdx[1].item(), 0.5)

        def fun(x, y):
            return x * y

        value, dfdx = mx.value_and_grad(fun, 1)(mx.array(0.5), mx.array(2.0))
        self.assertEqual(value.item(), 1.0)
        self.assertEqual(dfdx.item(), 0.5)

        def fun(p):
            return p["x"] * p["y"]

        value, dfdx = mx.value_and_grad(fun)({"x": mx.array(0.5), "y": mx.array(2.0)})
        self.assertEqual(value.item(), 1.0)
        self.assertEqual(dfdx["x"].item(), 2.0)
        self.assertEqual(dfdx["y"].item(), 0.5)

        def fun(p):
            return p["x"] * p["y"]

        value, dfdx = mx.value_and_grad(fun)({"x": 0.5, "y": mx.array(2.0)})
        self.assertEqual(value.item(), 1.0)
        self.assertEqual(dfdx["x"].item(), 2.0)
        self.assertEqual(dfdx["y"].item(), 0.5)
        with self.assertRaises(ValueError):
            mx.value_and_grad(fun, (0, 1))({"x": mx.array(0.5), "y": mx.array(2.0)})

        def fun(p, b):
            return mx.square(p[0]["foo"][2]) * b

        value, dfdx = mx.value_and_grad(fun)(
            [{"foo": [[], [], mx.array(2.0)]}], mx.array(0.5)
        )
        self.assertEqual(value.item(), 2.0)
        self.assertEqual(dfdx[0]["foo"][2].item(), 2.0)

        def fun(x):
            return x

        with self.assertRaises(TypeError):
            mx.value_and_grad(fun, (None, None))
        with self.assertRaises(ValueError):
            mx.value_and_grad(fun, tuple())
        with self.assertRaises(ValueError):
            mx.grad(fun, argnums=(0, 0))

    def test_auxiliary_values(self):
        def fun(x, y):
            loss = (x * y).sum()
            extra = {
                "loss": loss,
                "foo": y.square() + x.square(),
                "bar": [1, 2, 3, y, x],
            }
            return loss, extra

        fun_value_grad = mx.value_and_grad(fun)
        fun_grad = mx.grad(fun)

        (loss, a), b = fun_value_grad(mx.ones((2, 2)), mx.ones((2, 2)))
        self.assertEqual(a["loss"].item(), 4)
        self.assertTrue(mx.array_equal(b, mx.ones((2, 2))))
        self.assertTrue(mx.array_equal(a["foo"], 2 * mx.ones((2, 2))))
        self.assertEqual(a["bar"][:3], [1, 2, 3])
        self.assertTrue(mx.array_equal(a["bar"][3], mx.ones((2, 2))))
        self.assertTrue(mx.array_equal(a["bar"][4], mx.ones((2, 2))))

        with self.assertRaises(ValueError):
            _ = fun_grad(mx.ones((2, 2)), mx.ones((2, 2)))

    def test_grad_scalars(self):
        value, grad = mx.value_and_grad(lambda x: x * x)(2.0)
        self.assertEqual(value.item(), 4.0)
        self.assertEqual(grad.item(), 4.0)
        self.assertEqual(grad.dtype, mx.float32)

        grad = mx.grad(lambda x: mx.sin(x))(0.5)
        self.assertAlmostEqual(grad.item(), math.cos(0.5), places=6)

        def fun(p):
            return p["a"] * p["b"]

        value, grad = mx.value_and_grad(fun)({"a": 0.5, "b": 3.0})
        self.assertEqual(value.item(), 1.5)
        self.assertEqual(grad["a"].item(), 3.0)
        self.assertEqual(grad["b"].item(), 0.5)

        def fun(p):
            return p[0] * p[1]["z"]

        value, grad = mx.value_and_grad(fun)([2.0, {"z": 5.0}])
        self.assertEqual(value.item(), 10.0)
        self.assertEqual(grad[0].item(), 5.0)
        self.assertEqual(grad[1]["z"].item(), 2.0)

        def fun(x, y):
            return x * y

        value, grad = mx.value_and_grad(fun, argnames="y")(mx.array(2.0), y=3.0)
        self.assertEqual(value.item(), 6.0)
        self.assertIsNone(grad[0])
        self.assertEqual(grad[1]["y"].item(), 2.0)

    def test_grad_kwargs(self):
        def fun(x, y):
            return x * y

        a, b = mx.array(0.5), mx.array(2.0)
        dfdx = mx.grad(fun)
        self.assertEqual(dfdx(a, b).item(), 2.0)
        self.assertEqual(dfdx(a, y=b).item(), 2.0)
        with self.assertRaises(ValueError):
            dfdx(x=a, y=b).item()

        dfdy = mx.grad(fun, argnums=[], argnames=["y"])
        with self.assertRaises(ValueError):
            dfdy(a, b)
        grads = dfdy(a, y=b)
        self.assertTrue(isinstance(grads, tuple))
        self.assertTrue(grads[0] is None)
        self.assertTrue(isinstance(grads[1], dict))
        self.assertEqual(grads[1]["y"].item(), 0.5)
        grads = dfdy(x=a, y=b)
        self.assertEqual(grads[1]["y"].item(), 0.5)
        self.assertEqual(len(grads[1]), 1)

        dfdxy = mx.grad(fun, argnums=[0], argnames=["y"])
        with self.assertRaises(ValueError):
            dfdxy(a, b)
        with self.assertRaises(ValueError):
            dfdxy(x=a, y=b)
        grads = dfdxy(a, y=b)
        self.assertTrue(isinstance(grads, tuple))
        self.assertEqual(grads[0].item(), 2.0)
        self.assertTrue(isinstance(grads[1], dict))
        self.assertEqual(grads[1]["y"].item(), 0.5)

        def fun(x, y, z):
            return x * y * z

        dfdxyz = mx.grad(fun, argnums=[0, 1], argnames=["z"])
        c = mx.array(4.0)
        grads = dfdxyz(a, b, z=c)
        self.assertTrue(isinstance(grads, tuple))
        self.assertTrue(isinstance(grads[0], tuple))
        self.assertEqual(grads[0][0].item(), 8.0)
        self.assertEqual(grads[0][1].item(), 2.0)
        self.assertTrue(isinstance(grads[1], dict))
        self.assertEqual(grads[1]["z"].item(), 1.0)

        def fun(x, y):
            return x * y

        dfdy = mx.grad(fun, argnames=["y"])
        grads = dfdy(a, y=b)
        self.assertTrue(isinstance(grads, tuple))
        self.assertTrue(grads[0] is None)
        self.assertTrue(isinstance(grads[1], dict))
        self.assertEqual(grads[1]["y"].item(), 0.5)

    def test_captured(self):
        a = mx.array(5.0)

        def f(x):
            return a + x

        def g(x):
            return a + a

        def h(x):
            return x + x

        dfdx = mx.grad(f)
        self.assertEqual(dfdx(a).item(), 1.0)

        dgdx = mx.grad(g)
        self.assertEqual(dgdx(a).item(), 0.0)

        dhdx = mx.grad(h)
        self.assertEqual(dhdx(a).item(), 2.0)

        d2fdx2 = mx.grad(dfdx)
        self.assertEqual(d2fdx2(a).item(), 0.0)

        d2gdx2 = mx.grad(dgdx)
        self.assertEqual(d2gdx2(a).item(), 0.0)

        d2hdx2 = mx.grad(dhdx)
        self.assertEqual(d2hdx2(a).item(), 0.0)

    def test_stop_gradient(self):
        shape_in = (4, 4)
        w_in = mx.ones(shape_in)
        x_in = mx.ones(shape_in)
        cotan = mx.ones(shape_in)

        def h(w, x):
            x1 = 2 * x
            y = mx.stop_gradient(x1)
            y1 = 3 * y
            return w @ y1

        vals, vjps = mx.vjp(h, [w_in, x_in], [cotan])
        mx.eval(vjps)

        self.assertTrue(mx.allclose(vjps[0], 24.0 * mx.ones(shape_in)))
        self.assertTrue(mx.allclose(vjps[1], mx.zeros(shape_in)))

        def g(x):
            return h(w_in, x)

        vals, vjps = mx.vjp(g, [x_in], [cotan])
        mx.eval(vjps)

        self.assertTrue(mx.allclose(vjps[0], mx.zeros(shape_in)))

    def test_update_state(self):
        y = mx.array([1.0])
        state = mx.zeros((2,))

        def fn(y, x):
            nonlocal state
            x = y * x
            state = state + x
            return x.sum()

        x = mx.ones((2,))
        mx.grad(fn)(y, x)
        mx.eval(state)
        self.assertTrue(mx.allclose(state, mx.ones((2,))))

    def test_scatter_vjp(self):
        def fun(x, idx):
            x[idx] = 2.0
            return x.sum()

        dfdx = mx.grad(fun)(mx.array([1.0, 2.0, 3.0, 4.0]), mx.array([1, 3]))
        self.assertTrue(mx.array_equal(dfdx, mx.array([1.0, 0.0, 1.0, 0.0])))
        self.assertEqual(dfdx.dtype, mx.float32)

        y = mx.array([0.0, 1.0, 2.0, 3.0])

        def fun(x, idx):
            y[idx] = x
            return y.sum()

        dfdx = mx.grad(fun)(mx.array([2.0, 3.0]), mx.array([1, 3]))
        self.assertTrue(mx.array_equal(dfdx, mx.array([1.0, 1.0])))
        self.assertEqual(dfdx.dtype, mx.float32)

    def test_index_vjp_requires_stop_gradient(self):
        msg = "stop_gradient"
        x = mx.array([1.0, 2.0, 3.0, 4.0])
        idx = mx.array([1, 3])
        updates = mx.array([5.0, 6.0])
        x_axis = x[:, None]
        idx_axis = idx[:, None]
        updates_axis = updates[:, None]

        def gather_fun(x, idx):
            return mx.take(x, idx)

        with self.assertRaisesRegex(ValueError, msg):
            mx.vjp(gather_fun, [x, idx], [mx.ones((2,))])

        def gather_axis_fun(x, idx):
            return mx.take_along_axis(x, idx, axis=0)

        with self.assertRaisesRegex(ValueError, msg):
            mx.vjp(gather_axis_fun, [x_axis, idx_axis], [mx.ones((2, 1))])

        def scatter_fun(x, idx, updates):
            return x.at[idx].add(updates)

        with self.assertRaisesRegex(ValueError, msg):
            mx.vjp(scatter_fun, [x, idx, updates], [mx.ones((4,))])

        def scatter_axis_fun(x, idx, updates):
            return mx.put_along_axis(x, idx, updates, axis=0)

        with self.assertRaisesRegex(ValueError, msg):
            mx.vjp(
                scatter_axis_fun,
                [x_axis, idx_axis, updates_axis],
                [mx.ones((4, 1))],
            )

    def test_stop_gradient_computed_indices(self):
        def gather_fun(w):
            idx = mx.stop_gradient(mx.argsort(w)[:2])
            return mx.take(w, idx).sum()

        grad = mx.grad(gather_fun)(mx.array([4.0, 3.0, 2.0, 1.0]))
        self.assertTrue(mx.array_equal(grad, mx.array([0.0, 0.0, 1.0, 1.0])))

        def gather_axis_fun(w):
            idx = mx.stop_gradient(mx.argsort(w, axis=1)[:, :1])
            return mx.take_along_axis(w, idx, axis=1).sum()

        grad = mx.grad(gather_axis_fun)(mx.array([[3.0, 2.0, 1.0], [1.0, 3.0, 2.0]]))
        self.assertTrue(
            mx.array_equal(
                grad,
                mx.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
            )
        )

        def scatter_fun(w):
            idx = mx.stop_gradient(mx.argsort(w)[:2])
            out = mx.zeros((4,))
            out[idx] = w[:2]
            return out.sum()

        grad = mx.grad(scatter_fun)(mx.array([4.0, 3.0, 2.0, 1.0]))
        self.assertTrue(mx.array_equal(grad, mx.array([1.0, 1.0, 0.0, 0.0])))

        def scatter_axis_fun(w):
            idx = mx.stop_gradient(mx.argsort(w, axis=1)[:, :1])
            updates = w.sum(axis=1, keepdims=True)
            out = mx.put_along_axis(mx.zeros((3, 3)), idx, updates, axis=1)
            return out.sum()

        grad = mx.grad(scatter_axis_fun)(mx.ones((3, 3)))
        self.assertTrue(mx.array_equal(grad, mx.ones((3, 3))))

    def test_take_along_axis_complex_vjp(self):
        x = mx.zeros((4,), dtype=mx.complex64)
        indices = mx.array([3, 3], dtype=mx.int32)
        cotangent = mx.array([1 + 2j, 3 + 4j], dtype=mx.complex64)
        _, (gradient,) = mx.vjp(
            lambda z: mx.take_along_axis(z, indices, axis=0),
            [x],
            [cotangent],
        )
        mx.eval(gradient)
        self.assertEqualArray(
            gradient,
            mx.array([0j, 0j, 0j, 4 + 6j], dtype=mx.complex64),
            atol=0,
            rtol=0,
        )

    def test_scatter_add_vjp(self):
        def fun(src, updates):
            x = src.at[mx.array([1, 3])].add(updates)
            return x

        cotan = mx.array([4.0, 5.0, 6.0, 7.0])
        updates = mx.array([1.0, 2.0])
        _, vjps = mx.vjp(fun, [mx.array([1.0, 2.0, 3.0, 4.0]), updates], [cotan])
        mx.eval(vjps)

        self.assertTrue(mx.allclose(vjps[0], mx.array([4.0, 5.0, 6.0, 7.0])))
        self.assertTrue(mx.allclose(vjps[1], mx.array([5.0, 7.0])))

    def test_scatter_max_vjp(self):
        def fun(src, updates):
            x = src.at[mx.array([1, 3])].maximum(updates)
            return x

        cotan = mx.array([4.0, 5.0, 6.0, 7.0])
        updates = mx.array([1.0, 2.0])
        _, vjps = mx.vjp(fun, [mx.array([1.0, 2.0, 3.0, 4.0]), updates], [cotan])
        mx.eval(vjps)

        self.assertTrue(mx.allclose(vjps[0], mx.array([4.0, 5.0, 6.0, 7.0])))
        self.assertTrue(mx.allclose(vjps[1], mx.array([0.0, 0.0])))

        updates = mx.array([5.0, 6.0])
        _, vjps = mx.vjp(fun, [mx.array([1.0, 2.0, 3.0, 4.0]), updates], [cotan])
        mx.eval(vjps)

        self.assertTrue(mx.allclose(vjps[0], mx.array([4.0, 0.0, 6.0, 0.0])))
        self.assertTrue(mx.allclose(vjps[1], mx.array([5.0, 7.0])))

    def test_scatter_min_vjp(self):
        def fun(src, updates):
            x = src.at[mx.array([1, 3])].minimum(updates)
            return x

        cotan = mx.array([4.0, 5.0, 6.0, 7.0])
        updates = mx.array([5.0, 6.0])
        _, vjps = mx.vjp(fun, [mx.array([1.0, 2.0, 3.0, 4.0]), updates], [cotan])
        mx.eval(vjps)

        self.assertTrue(mx.allclose(vjps[0], mx.array([4.0, 5.0, 6.0, 7.0])))
        self.assertTrue(mx.allclose(vjps[1], mx.array([0.0, 0.0])))

        updates = mx.array([1.0, 1.0])
        _, vjps = mx.vjp(fun, [mx.array([1.0, 2.0, 3.0, 4.0]), updates], [cotan])
        mx.eval(vjps)

        self.assertTrue(mx.allclose(vjps[0], mx.array([4.0, 0.0, 6.0, 0.0])))
        self.assertTrue(mx.allclose(vjps[1], mx.array([5.0, 7.0])))

    def test_slice_update_max_vjp(self):
        def fun(src, updates):
            x = src.at[1:3].maximum(updates)
            return x

        cotan = mx.array([4.0, 5.0, 6.0, 7.0])
        updates = mx.array([[1.0, 2.0]])
        _, vjps = mx.vjp(fun, [mx.array([1.0, 2.0, 3.0, 4.0]), updates], [cotan])
        mx.eval(vjps)

        self.assertTrue(mx.allclose(vjps[0], mx.array([4.0, 5.0, 6.0, 7.0])))
        self.assertTrue(mx.allclose(vjps[1], mx.array([[0.0, 0.0]])))

        updates = mx.array([[5.0, 6.0]])
        _, vjps = mx.vjp(fun, [mx.array([1.0, 2.0, 3.0, 4.0]), updates], [cotan])
        mx.eval(vjps)

        self.assertTrue(mx.allclose(vjps[0], mx.array([4.0, 0.0, 0.0, 7.0])))
        self.assertTrue(mx.allclose(vjps[1], mx.array([[5.0, 6.0]])))

    def test_slice_update_min_vjp(self):
        def fun(src, updates):
            x = src.at[1:3].minimum(updates)
            return x

        cotan = mx.array([4.0, 5.0, 6.0, 7.0])
        updates = mx.array([[5.0, 6.0]])
        _, vjps = mx.vjp(fun, [mx.array([1.0, 2.0, 3.0, 4.0]), updates], [cotan])
        mx.eval(vjps)

        self.assertTrue(mx.allclose(vjps[0], mx.array([4.0, 5.0, 6.0, 7.0])))
        self.assertTrue(mx.allclose(vjps[1], mx.array([[0.0, 0.0]])))

        updates = mx.array([[1.0, 1.0]])
        _, vjps = mx.vjp(fun, [mx.array([1.0, 2.0, 3.0, 4.0]), updates], [cotan])
        mx.eval(vjps)

        self.assertTrue(mx.allclose(vjps[0], mx.array([4.0, 0.0, 0.0, 7.0])))
        self.assertTrue(mx.allclose(vjps[1], mx.array([[5.0, 6.0]])))

    def test_slice_update_add_vjp(self):
        def fun(src, updates):
            x = src.at[1:3].add(updates)
            return x

        cotan = mx.array([4.0, 5.0, 6.0, 7.0])
        updates = mx.array([[1.0, 2.0]])
        _, vjps = mx.vjp(fun, [mx.array([1.0, 2.0, 3.0, 4.0]), updates], [cotan])
        mx.eval(vjps)

        self.assertTrue(mx.allclose(vjps[0], mx.array([4.0, 5.0, 6.0, 7.0])))
        self.assertTrue(mx.allclose(vjps[1], mx.array([[5.0, 6.0]])))

    def test_slice_update_multiply_vjp(self):
        def fun(src, updates):
            x = src.at[1:3].multiply(updates)
            return x

        cotan = mx.array([4.0, 5.0, 6.0, 7.0])
        updates = mx.array([[2.0, 3.0]])
        _, vjps = mx.vjp(fun, [mx.array([1.0, 2.0, 3.0, 4.0]), updates], [cotan])
        mx.eval(vjps)

        self.assertTrue(mx.allclose(vjps[0], mx.array([4.0, 10.0, 18.0, 7.0])))
        self.assertTrue(mx.allclose(vjps[1], mx.array([[10.0, 18.0]])))

    def test_split_against_slice(self):
        def f_split(x):
            a, _, b = x.split(3, -1)
            return (a * b).sum()

        def f_slice(x):
            step = x.shape[-1] // 3
            a = x[..., :step]
            b = x[..., -step:]
            return (a * b).sum()

        x = mx.random.uniform(shape=(100, 300))
        mx.eval(x)

        df1 = mx.grad(f_split)
        df2 = mx.grad(f_slice)

        self.assertTrue(mx.allclose(df1(x), df2(x)))

    def test_vjp_types(self):
        def fun(x):
            return x

        for t in [mx.float16, mx.bfloat16, mx.float32]:
            out = mx.grad(fun)(mx.array(1.0, t))
            self.assertEqual(out.dtype, t)

        def fun(x):
            return x.sum()

        for t in [mx.float16, mx.bfloat16, mx.float32]:
            out = mx.grad(fun)(mx.array(1.0, t))
            self.assertEqual(out.dtype, t)

        def fun(x, y):
            return (x + y).sum()

        for t in [mx.float16, mx.bfloat16, mx.float32]:
            out = mx.grad(fun)(mx.array(1.0, t), mx.array(1.0, t))
            self.assertEqual(out.dtype, t)

    def test_power_grad(self):
        x = mx.array(0.0)
        g = mx.grad(lambda x: x**2)(x)
        self.assertEqual(g.item(), 0.0)

        x = mx.array(0.0)
        g = mx.grad(lambda x: x**1.5)(x)
        self.assertEqual(g.item(), 0.0)

        x = mx.array(2.0)
        g = mx.grad(lambda x: x**2)(x)
        self.assertAlmostEqual(g.item(), 4.0)

    def test_eval_in_grad(self):
        arr = mx.array([1.0])
        cotan = mx.array([1.0, 1.0])
        y = mx.array([2.0, 2.0])

        def func(x):
            x = x + y
            cond = x < 1
            cond.tolist()
            return x**2

        _, vjps = mx.vjp(func, (arr,), (cotan,))
        self.assertEqual(vjps[0].item(), 12.0)

        def func(x):
            x = x + mx.array([1.0, 1.0])
            mx.eval(x)
            return x**2

        _, vjps = mx.vjp(func, (arr,), (cotan,))
        self.assertEqual(vjps[0].item(), 8.0)

    def test_power_grad(self):  # noqa: F811
        def fun(x, y):
            res = x - y
            return res**x

        grad = mx.grad(fun)(mx.array(1.0), mx.array(1.0))
        self.assertEqual(grad.item(), 1.0)

    def test_cumprod_grad(self):
        def fun(y):
            return mx.cumprod(y).sum()

        y = mx.array([2.0, 1.0, 2.0, 2.0, 3.0])
        out = mx.grad(fun)(y)
        expected = mx.array([20.0, 38.0, 18.0, 16.0, 8.0])
        self.assertTrue(mx.allclose(out, expected))

        y = mx.array([2.0, 0.0, 2.0, 2.0, 3.0])
        out = mx.grad(fun)(y)
        expected = mx.array([1.0, 38.0, 0.0, 0.0, 0.0])
        self.assertTrue(mx.allclose(out, expected))

        y = mx.array([2.0, 0.0, 2.0, 0.0, 3.0])
        out = mx.grad(fun)(y)
        expected = mx.array([1.0, 6.0, 0.0, 0.0, 0.0])
        self.assertTrue(mx.allclose(out, expected))

        def fun(y):
            return mx.cumprod(y, inclusive=False).sum()

        y = mx.array([2.0, 1.0, 2.0, 2.0, 3.0])
        out = mx.grad(fun)(y)
        expected = mx.array([8.0, 14.0, 6.0, 4.0, 0.0])
        self.assertTrue(mx.allclose(out, expected))

        y = mx.array([2.0, 0.0, 2.0, 2.0, 3.0])
        out = mx.grad(fun)(y)
        expected = mx.array([1.0, 14.0, 0.0, 0.0, 0.0])
        self.assertTrue(mx.allclose(out, expected))

        y = mx.array([2.0, 0.0, 2.0, 0.0, 3.0])
        out = mx.grad(fun)(y)
        expected = mx.array([1.0, 6.0, 0.0, 0.0, 0.0])
        self.assertTrue(mx.allclose(out, expected))

        def fun(y):
            return mx.cumprod(y, inclusive=False, reverse=True).sum()

        y = mx.array([2.0, 1.0, 2.0, 2.0, 3.0])
        out = mx.grad(fun)(y)
        expected = mx.array([0.0, 12.0, 12.0, 15.0, 11.0])
        self.assertTrue(mx.allclose(out, expected))

        y = mx.array([2.0, 0.0, 2.0, 2.0, 3.0])
        out = mx.grad(fun)(y)
        expected = mx.array([0.0, 12.0, 6.0, 9.0, 7.0])
        self.assertTrue(mx.allclose(out, expected))

        y = mx.array([2.0, 0.0, 2.0, 0.0, 3.0])
        out = mx.grad(fun)(y)
        expected = mx.array([0.0, 0.0, 0.0, 9.0, 1.0])
        self.assertTrue(mx.allclose(out, expected))

        def fun(y):
            return mx.cumprod(y, reverse=True).sum()

        y = mx.array([2.0, 1.0, 2.0, 2.0, 3.0])
        out = mx.grad(fun)(y)
        expected = mx.array([12.0, 36.0, 24.0, 27.0, 19.0])
        self.assertTrue(mx.allclose(out, expected))

        y = mx.array([2.0, 0.0, 2.0, 2.0, 3.0])
        out = mx.grad(fun)(y)
        expected = mx.array([0.0, 36.0, 6.0, 9.0, 7.0])
        self.assertTrue(mx.allclose(out, expected))

        y = mx.array([2.0, 0.0, 2.0, 0.0, 3.0])
        out = mx.grad(fun)(y)
        expected = mx.array([0.0, 0.0, 0.0, 9.0, 1.0])
        self.assertTrue(mx.allclose(out, expected))

    def test_cummax_grad(self):
        # Ties route to the latest occurrence, matching the cummax indices.
        a = mx.array([3.0, 3.0, 1.0, 5.0, 5.0])

        def fun(y):
            return mx.cummax(y).sum()

        self.assertTrue(
            mx.allclose(mx.grad(fun)(a), mx.array([1.0, 2.0, 0.0, 1.0, 1.0]))
        )

        def fun(y):
            return mx.cummax(y, inclusive=False).sum()

        self.assertTrue(
            mx.allclose(mx.grad(fun)(a), mx.array([1.0, 2.0, 0.0, 1.0, 0.0]))
        )

        def fun(y):
            return mx.cummax(y, reverse=True).sum()

        self.assertTrue(
            mx.allclose(mx.grad(fun)(a), mx.array([0.0, 0.0, 0.0, 4.0, 1.0]))
        )

        def fun(y):
            return mx.cummax(y, reverse=True, inclusive=False).sum()

        self.assertTrue(
            mx.allclose(mx.grad(fun)(a), mx.array([0.0, 0.0, 0.0, 3.0, 1.0]))
        )

        # Non-uniform cotangents are routed to the owning index.
        cot = mx.array([10.0, 1.0, 1.0, 100.0, 1000.0])
        _, vjps = mx.vjp(lambda y: mx.cummax(y), (a,), (cot,))
        self.assertTrue(mx.allclose(vjps[0], mx.array([10.0, 2.0, 0.0, 100.0, 1000.0])))

        # 2D along an inner axis.
        m = mx.array([[1.0, 3.0, 3.0], [4.0, 2.0, 4.0]])

        def fun(y):
            return mx.cummax(y, axis=1).sum()

        self.assertTrue(
            mx.allclose(mx.grad(fun)(m), mx.array([[1.0, 1.0, 1.0], [2.0, 0.0, 1.0]]))
        )

        def fun(y):
            return mx.cummax(y, axis=1, inclusive=False).sum()

        self.assertTrue(
            mx.allclose(mx.grad(fun)(m), mx.array([[1.0, 1.0, 0.0], [2.0, 0.0, 0.0]]))
        )

    def test_cummin_grad(self):
        a = mx.array([3.0, 3.0, 1.0, 5.0, 5.0])

        def fun(y):
            return mx.cummin(y).sum()

        self.assertTrue(
            mx.allclose(mx.grad(fun)(a), mx.array([1.0, 1.0, 3.0, 0.0, 0.0]))
        )

        def fun(y):
            return mx.cummin(y, inclusive=False).sum()

        self.assertTrue(
            mx.allclose(mx.grad(fun)(a), mx.array([1.0, 1.0, 2.0, 0.0, 0.0]))
        )

        def fun(y):
            return mx.cummin(y, reverse=True).sum()

        self.assertTrue(
            mx.allclose(mx.grad(fun)(a), mx.array([0.0, 0.0, 3.0, 1.0, 1.0]))
        )

        def fun(y):
            return mx.cummin(y, reverse=True, inclusive=False).sum()

        self.assertTrue(
            mx.allclose(mx.grad(fun)(a), mx.array([0.0, 0.0, 2.0, 1.0, 1.0]))
        )

        cot = mx.array([10.0, 1.0, 1.0, 100.0, 1000.0])
        _, vjps = mx.vjp(lambda y: mx.cummin(y), (a,), (cot,))
        self.assertTrue(mx.allclose(vjps[0], mx.array([10.0, 1.0, 1101.0, 0.0, 0.0])))

        # 2D along the outer axis.
        m = mx.array([[1.0, 3.0, 3.0], [4.0, 2.0, 4.0]])

        def fun(y):
            return mx.cummin(y, axis=0).sum()

        self.assertTrue(
            mx.allclose(mx.grad(fun)(m), mx.array([[2.0, 1.0, 2.0], [0.0, 1.0, 0.0]]))
        )

    @unittest.skipIf(not has_torch, "requires Torch")
    def test_cummax_cummin_grad_vs_torch(self):
        # Cross-check the cumulative max/min VJP against PyTorch autograd over
        # axes, scan direction, inclusive/exclusive modes, ties, and weighted
        # cotangents. Torch has no reverse or exclusive scan, so reverse is
        # emulated by flipping along the axis and exclusive by shifting the
        # inclusive scan one step (its leading element carries no gradient).
        def torch_scan(x, axis, reverse, inclusive, op):
            xf = torch.flip(x, [axis]) if reverse else x
            scan = torch.cummax if op == "max" else torch.cummin
            c = scan(xf, axis).values
            if not inclusive:
                n = c.size(axis)
                head = torch.zeros_like(c.narrow(axis, 0, 1))  # constant, no grad
                c = torch.cat([head, c.narrow(axis, 0, n - 1)], dim=axis)
            return torch.flip(c, [axis]) if reverse else c

        def mx_scan(z, axis, reverse, inclusive, op):
            scan = mx.cummax if op == "max" else mx.cummin
            return scan(z, axis=axis, reverse=reverse, inclusive=inclusive)

        inputs = [
            np.array([3.0, 3.0, 1.0, 5.0, 5.0, 1.0, 5.0, 2.0], dtype=np.float32),
            np.array(
                [[1.0, 3.0, 3.0, 2.0], [4.0, 2.0, 4.0, 4.0], [4.0, 3.0, 1.0, 4.0]],
                dtype=np.float32,
            ),
        ]
        rng = np.random.default_rng(0)
        for x_np in inputs:
            cotangents = {
                "ones": np.ones_like(x_np),
                "weighted": rng.uniform(1.0, 9.0, x_np.shape).astype(np.float32),
            }
            for axis in range(x_np.ndim):
                for op, reverse, inclusive in itertools.product(
                    ("max", "min"), (False, True), (True, False)
                ):
                    for cot_name, cot_np in cotangents.items():
                        with self.subTest(
                            shape=x_np.shape,
                            axis=axis,
                            op=op,
                            reverse=reverse,
                            inclusive=inclusive,
                            cotangent=cot_name,
                        ):
                            _, (mx_grad,) = mx.vjp(
                                lambda z: mx_scan(z, axis, reverse, inclusive, op),
                                (mx.array(x_np),),
                                (mx.array(cot_np),),
                            )

                            xt = torch.tensor(x_np, requires_grad=True)
                            out = torch_scan(xt, axis, reverse, inclusive, op)
                            (out * torch.tensor(cot_np)).sum().backward()

                            self.assertTrue(
                                np.allclose(
                                    np.array(mx_grad), xt.grad.numpy(), atol=1e-5
                                )
                            )

    def test_topk_grad(self):
        a = mx.array([[1, 2, 6, 4, 5], [9, 5, 6, 7, 8]], mx.float32)

        def fun(x):
            return mx.topk(x, 2)

        out = mx.vjp(fun, (a,), (mx.ones((2, 2)),))[1][0]
        expected = mx.array([[0, 0, 1, 0, 1], [1, 0, 0, 0, 1]], mx.float32)
        self.assertTrue(mx.array_equal(out, expected))

    def test_sort_grad(self):
        # Sort permutes the input, so its vjp must scatter the cotangents back
        # to the original positions (the transpose of the permutation), not
        # gather them forward. A non-involutive permutation exposes the bug.
        x = mx.array([3.0, 1.0, 2.0, 5.0, 4.0])
        cotan = mx.array([10.0, 20.0, 30.0, 40.0, 50.0])
        grad = mx.vjp(lambda a: mx.sort(a), (x,), (cotan,))[1][0]
        self.assertTrue(mx.array_equal(grad, mx.array([30.0, 10.0, 20.0, 50.0, 40.0])))

        # vjp must be the transpose of the jvp (adjoint test) along each axis.
        mx.random.seed(0)
        for axis in (0, 1, -1):
            a = mx.random.normal((4, 6))
            v = mx.random.normal(a.shape)
            w = mx.random.normal(a.shape)
            jv = mx.jvp(lambda z: mx.sort(z, axis=axis), (a,), (v,))[1][0]
            jtw = mx.vjp(lambda z: mx.sort(z, axis=axis), (a,), (w,))[1][0]
            self.assertAlmostEqual(
                mx.sum(w * jv).item(), mx.sum(v * jtw).item(), places=4
            )

    def test_logsumexp_grad(self):
        # The jvp of logsumexp reduces along the axis (sum of softmax * tangent),
        # so the tangent it returns must have the reduced output shape, not the
        # input shape.
        x = mx.array([[1.0, 2.0, 3.0], [4.0, 1.0, 0.0]])
        v = mx.array([[1.0, 0.0, -1.0], [2.0, 1.0, 0.0]])
        jv = mx.jvp(lambda z: mx.logsumexp(z, axis=-1, keepdims=True), (x,), (v,))[1][0]
        self.assertEqual(jv.shape, (2, 1))
        expected = mx.sum(mx.softmax(x, axis=-1) * v, axis=-1, keepdims=True)
        self.assertTrue(mx.allclose(jv, expected))

        # vjp must be the transpose of the jvp (adjoint test).
        mx.random.seed(0)
        for keepdims in (True, False):
            a = mx.random.normal((4, 6))
            v = mx.random.normal(a.shape)

            def fun(z):
                return mx.logsumexp(z, axis=-1, keepdims=keepdims)

            w = mx.random.normal(fun(a).shape)
            jv = mx.jvp(fun, (a,), (v,))[1][0]
            jtw = mx.vjp(fun, (a,), (w,))[1][0]
            self.assertAlmostEqual(
                mx.sum(w * jv).item(), mx.sum(v * jtw).item(), places=4
            )

    def test_custom_function(self):
        # Make a custom function
        my_exp = mx.custom_function(mx.exp)

        # Ensure everything works
        dy = mx.grad(my_exp)(mx.array(1.0))
        self.assertTrue(mx.allclose(dy, mx.exp(mx.array(1.0))))
        (ex,), (dex,) = mx.jvp(my_exp, [mx.array(1.0)], [mx.array(1.0)])
        self.assertTrue(mx.allclose(dex, mx.exp(mx.array(1.0))))
        self.assertTrue(mx.allclose(ex, dex))
        ex = mx.vmap(my_exp)(mx.ones(10))
        self.assertTrue(mx.allclose(ex, mx.exp(mx.ones(10))))

        # Ensure that the vjp is being overriden but everything else still
        # works.
        @my_exp.vjp
        def my_exp_vjp(x, dx, ex):
            return mx.ones_like(x) * 42

        dy = mx.grad(my_exp)(mx.array(1.0))
        self.assertTrue(mx.allclose(dy, mx.array(42.0)))
        (ex,), (dex,) = mx.jvp(my_exp, [mx.array(1.0)], [mx.array(1.0)])
        self.assertTrue(mx.allclose(dex, mx.exp(mx.array(1.0))))
        self.assertTrue(mx.allclose(ex, dex))
        ex = mx.vmap(my_exp)(mx.ones(10))
        self.assertTrue(mx.allclose(ex, mx.exp(mx.ones(10))))

        # Ensure that setting the jvp and vmap also works.
        @my_exp.jvp
        def my_exp_jvp(x, dx):
            return mx.ones_like(x) * 7 * dx

        @my_exp.vmap
        def my_exp_vmap(x, axis):
            return mx.ones_like(x) * 3, axis

        dy = mx.grad(my_exp)(mx.array(1.0))
        self.assertTrue(mx.allclose(dy, mx.array(42.0)))
        (ex,), (dex,) = mx.jvp(my_exp, [mx.array(1.0)], [mx.array(1.0)])
        self.assertTrue(mx.allclose(dex, mx.array(7.0)))
        self.assertTrue(mx.allclose(ex, mx.exp(mx.array(1.0))))
        ex = mx.vmap(my_exp)(mx.ones(10))
        self.assertTrue(mx.allclose(ex, 3 * mx.ones(10)))

        # Test pytrees
        @mx.custom_function
        def my_double(params):
            return {"out": 2 * params["x"] * params["y"]}

        dy = mx.grad(lambda p: my_double(p)["out"].sum())(
            {"x": mx.ones(2), "y": mx.ones(2)}
        )
        self.assertTrue(mx.allclose(dy["x"], mx.ones(2) * 2))
        self.assertTrue(mx.allclose(dy["y"], mx.ones(2) * 2))

        @my_double.vjp
        def random_grads(primals, cotangents, outputs):
            return {"x": mx.zeros_like(primals["x"]), "y": mx.ones_like(primals["y"])}

        dy = mx.grad(lambda p: my_double(p)["out"].sum())(
            {"x": mx.ones(2), "y": mx.ones(2)}
        )
        self.assertTrue(mx.allclose(dy["x"], mx.zeros(2)))
        self.assertTrue(mx.allclose(dy["y"], mx.ones(2)))

        def outer_f(a, b):
            return my_double({"x": a, "y": b})["out"]

        inputs = [mx.random.normal(shape=(2,)) for i in range(2)]
        tans = [mx.random.normal(shape=(2,)) for i in range(2)]
        out1, dout1 = mx.jvp(outer_f, inputs, tans)

        @my_double.jvp
        def random_grads(primals, tangents):  # noqa: F811
            return {
                "out": 2 * primals["x"] * tangents["y"]
                + 2 * primals["y"] * tangents["x"]
                + 1
            }

        out2, dout2 = mx.jvp(outer_f, inputs, tans)
        self.assertTrue(mx.allclose(out1[0], out2[0]))
        self.assertTrue(mx.allclose(dout1[0] + 1, dout2[0]))

    def test_complex_vjps(self):
        def fun(x):
            return (2.0 * mx.real(x)).sum()

        x = mx.array([0.0 + 1j, 1.0 + 0.0j, 0.5 + 0.5j])
        dfdx = mx.grad(fun)(x)
        self.assertTrue(mx.allclose(dfdx, 2 * mx.ones_like(x)))

        def fun(x):
            return (2.0 * mx.imag(x)).sum()

        x = mx.array([0.0 + 1j, 1.0 + 0.0j, 0.5 + 0.5j])
        dfdx = mx.grad(fun)(x)
        self.assertTrue(mx.allclose(dfdx, 2j * mx.ones_like(x)))

    def test_flatten_unflatten_vjps(self):
        def fun(x):
            y = mx.unflatten(x, 0, (2, 2))
            return y.sum()

        x = mx.zeros((4, 8))
        self.assertEqual(mx.grad(fun)(x).shape, (4, 8))

        def fun(x):
            y = mx.flatten(x, 0, 2)
            return y.sum()

        x = mx.zeros((2, 4, 8))
        self.assertEqual(mx.grad(fun)(x).shape, (2, 4, 8))

    def test_concatenate_vjps(self):
        def fun(x, y):
            return mx.concatenate([x, y])

        x = mx.array([1, 2, 3], mx.float32)
        y = mx.array([1, 2, 3], mx.float16)
        grads = mx.vjp(fun, (x, y), (mx.ones((6,)),))[1]
        self.assertTrue(mx.allclose(grads[0], mx.ones(3)))
        self.assertTrue(mx.allclose(grads[1], mx.ones(3)))
        self.assertEqual(grads[0].dtype, mx.float32)
        self.assertEqual(grads[1].dtype, mx.float16)

    def test_matmul_jvps(self):
        a = mx.random.uniform(shape=(4, 4))
        b = mx.random.uniform(shape=(4, 4))
        c = mx.random.uniform(shape=(4, 4))
        d = mx.random.uniform(shape=(4, 4))

        _, tangent = mx.jvp(lambda a: a @ b, (a,), (c,))
        self.assertTrue(mx.allclose(tangent[0], c @ b))

        _, tangent = mx.jvp(lambda b: a @ b, (b,), (d,))
        self.assertTrue(mx.allclose(tangent[0], a @ d))

        _, tangent = mx.jvp(lambda a, b: a @ b, (a, b), (c, d))
        self.assertTrue(mx.allclose(tangent[0], a @ d + c @ b))

        x = mx.random.uniform(shape=(4, 4))
        y = mx.random.uniform(shape=(4, 4))
        z = mx.random.uniform(shape=(4, 4))

        _, (tangent,) = mx.jvp(lambda a, b, c: a @ b + c, (a, b, c), (x, y, z))
        _, (expected,) = mx.jvp(lambda a, b, c: mx.addmm(c, a, b), (a, b, c), (x, y, z))
        self.assertTrue(mx.allclose(tangent, expected))

        _, (tangent,) = mx.jvp(lambda a, c: a @ b + c, (a, c), (x, z))
        _, (expected,) = mx.jvp(lambda a, c: mx.addmm(c, a, b), (a, c), (x, z))
        self.assertTrue(mx.allclose(tangent, expected))

        _, (tangent,) = mx.jvp(lambda b, c: a @ b + c, (b, c), (y, z))
        _, (expected,) = mx.jvp(lambda b, c: mx.addmm(c, a, b), (b, c), (y, z))
        self.assertTrue(mx.allclose(tangent, expected))

        _, (tangent,) = mx.jvp(lambda c: a @ b + c, (c,), (z,))
        _, (expected,) = mx.jvp(lambda c: mx.addmm(c, a, b), (c,), (z,))
        self.assertTrue(mx.allclose(tangent, expected))

        # Non-default alpha and beta
        alpha, beta = 0.7, 1.3
        tangents = {"a": x, "b": y, "c": z}
        for names in ["abc", "ab", "ac", "bc", "a", "b", "c"]:
            idx = [i for i, n in enumerate("abc") if n in names]
            primals = [(a, b, c)[i] for i in idx]
            tans = [tangents["abc"[i]] for i in idx]

            def addmm_fn(*args):
                full = [a, b, c]
                for i, arg in zip(idx, args):
                    full[i] = arg
                return mx.addmm(full[2], full[0], full[1], alpha=alpha, beta=beta)

            def expected_fn(*args):
                full = [a, b, c]
                for i, arg in zip(idx, args):
                    full[i] = arg
                return beta * full[2] + alpha * (full[0] @ full[1])

            _, (tangent,) = mx.jvp(addmm_fn, primals, tans)
            _, (expected,) = mx.jvp(expected_fn, primals, tans)
            self.assertTrue(mx.allclose(tangent, expected, atol=1e-5))

    def test_put_along_axis_grads(self):
        a = mx.zeros((5, 1))
        b = mx.ones((2, 1))

        def fun(a, b):
            idx = mx.array([[0], [3]])
            return mx.put_along_axis(a, idx, b, axis=0)

        # Test VJP
        cotan = mx.full((5, 1), 2.0)
        _, (da, db) = mx.vjp(fun, (a, b), (cotan,))
        expected_da = mx.array([0.0, 2.0, 2.0, 0.0, 2.0])[:, None]
        expected_db = mx.array([2.0, 2.0])[:, None]
        self.assertTrue(mx.allclose(expected_da, da))
        self.assertTrue(mx.allclose(expected_db, db))

        # Test JVP
        tan_a = mx.full((5, 1), 2.0)
        tan_b = mx.full((2, 1), 3.0)
        _, (jout,) = mx.jvp(fun, (a, b), (tan_a, tan_b))
        expected = mx.array([3.0, 2.0, 2.0, 3.0, 2.0])[:, None]
        self.assertTrue(mx.allclose(expected, jout))

        def fun(a):
            idx = mx.array([[0], [3]])
            return mx.put_along_axis(a, idx, b, axis=0)

        _, (jout,) = mx.jvp(fun, (a,), (tan_a,))
        expected = mx.array([0.0, 2.0, 2.0, 0.0, 2.0])[:, None]
        self.assertTrue(mx.allclose(expected, jout))

    def test_slice_grads(self):
        # Slice
        def fun(a):
            return a[5:-6:-1]

        a = mx.ones(shape=(5,))
        cotan = mx.random.uniform(shape=(5,))
        _, (grad,) = mx.vjp(fun, (a,), (cotan,))
        self.assertTrue(mx.allclose(grad, cotan[::-1]))

        tan = mx.random.uniform(shape=(5,))
        mx.eval(tan)
        _, (grad,) = mx.jvp(fun, (a,), (tan,))
        self.assertTrue(mx.allclose(grad, tan[::-1]))

        # Slice update
        def fun(a, b):
            a[4:-5:-2] = b
            return a

        a = mx.ones(shape=(4,))
        b = mx.zeros(shape=(2,))

        cotan = mx.random.uniform(shape=(4,))
        _, (grad_a, grad_b) = mx.vjp(fun, (a, b), (cotan,))
        expected_a = mx.array(cotan)
        expected_a[1::2] = 0.0
        self.assertTrue(mx.allclose(grad_a, expected_a))
        self.assertTrue(mx.allclose(grad_b, cotan[4:-5:-2]))

        tan_a = mx.random.uniform(shape=(4,))
        tan_b = mx.random.uniform(shape=(2,))
        _, (grad,) = mx.jvp(fun, (a, b), (tan_a, tan_b))
        expected = tan_a
        expected[4:-5:-2] = tan_b
        self.assertTrue(mx.allclose(grad, expected))

    def test_slice_grads_single_element(self):
        # A strided slice selecting exactly one element must place each
        # cotangent at the position the forward pass read it from, not over
        # the whole half-open span (regression: the stride was collapsed to 1
        # without narrowing stop, so the vjp re-derived a wider region).
        def grad_of(fun, x):
            return mx.grad(fun)(x)

        # positive stride, first element of a length-2 axis
        x = mx.zeros((2, 3))
        Wa = mx.ones((1, 3))
        Wb = mx.ones((1, 3)) * 2

        def fun(z):
            return (z[0::2] * Wa).sum() + (z[1::2] * Wb).sum()

        g = grad_of(fun, x)
        self.assertTrue(mx.allclose(g, mx.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])))

        # positive stride, single element in a longer span
        x = mx.zeros((8, 2))
        W = mx.ones((1, 2))
        g = grad_of(lambda z: (z[2:5:3] * W).sum(), x)
        expected = mx.zeros((8, 2))
        expected[2] = W
        self.assertTrue(mx.allclose(g, expected))

        # negative stride, single element
        x = mx.zeros((2, 2))
        W = mx.ones((1, 2))
        g = grad_of(lambda z: (z[::-2] * W).sum(), x)
        expected = mx.zeros((2, 2))
        expected[1] = W
        self.assertTrue(mx.allclose(g, expected))

        # negative stride with start == 0 (cannot be expressed as a
        # single-element negative-stride span; the unit-stride fallback must
        # still land the cotangent at index 0)
        x = mx.zeros((3, 2))
        W = mx.ones((1, 2))
        g = grad_of(lambda z: (z[0::-1] * W).sum(), x)
        expected = mx.zeros((3, 2))
        expected[0] = W
        self.assertTrue(mx.allclose(g, expected))

    def test_leaks(self):
        for transform in [
            mx.grad,
            mx.value_and_grad,
            mx.custom_function,
            mx.checkpoint,
        ]:
            mx.synchronize()
            gc.collect()
            mem_pre = mx.get_active_memory()

            def outer():
                d = {}

                def f(x):
                    return d["x"]

                d["f"] = transform(f)
                d["x"] = mx.array([0] * 1000)

            for _ in range(5):
                outer()
                gc.collect()
            mem_post = mx.get_active_memory()
            self.assertEqual(mem_pre, mem_post)

    def test_checkpoint_recurrence_memory(self):
        # Chunked recurrence with gradients for the per-step inputs (#4837)
        H, D, C = 4, 128, 32

        def step(s, q, k, v):
            ys = []
            for t in range(q.shape[0]):
                s = s * 0.95
                delta = v[t] - (s * k[t][:, None, :]).sum(-1)
                s = s + delta[:, :, None] * k[t][:, None, :]
                ys.append((s * q[t][:, None, :]).sum(-1))
            return s, mx.stack(ys)

        def loss(x0, chunks):
            s, total = x0, mx.array(0.0)
            for q, k, v in chunks:
                s, y = mx.checkpoint(step)(s, q, k, v)
                total = total + y.sum()
            return total

        def peak_memory(num_chunks):
            mx.random.seed(0)
            chunks = [
                (
                    mx.random.normal((C, H, D)),
                    0.05 * mx.random.normal((C, H, D)),
                    mx.random.normal((C, H, D)),
                )
                for _ in range(num_chunks)
            ]
            x0 = mx.zeros((H, D, D))
            mx.eval(chunks, x0)
            mx.synchronize()
            gc.collect()
            mx.reset_peak_memory()
            base = mx.get_active_memory()
            out = mx.value_and_grad(loss, argnums=(0, 1))(x0, chunks)
            mx.eval(out)
            return mx.get_peak_memory() - base

        # Without bounded recomputation, about one state per step stays alive
        state_size = H * D * D * 4
        growth = peak_memory(16) - peak_memory(4)
        self.assertLess(growth / (12 * C * state_size), 0.25)

    def test_checkpoint_captured_arrays(self):
        # Arrays read from the enclosing scope get the gradients they get
        # without checkpointing (#4914)
        mx.random.seed(0)
        x = mx.random.normal((8, 32))
        w1 = mx.random.normal((32, 32)) / 4
        w2 = mx.random.normal((32, 32)) / 4
        b = mx.random.normal((32,))

        def assert_grads_equal(f, fck, *args):
            argnums = list(range(len(args)))
            expected = mx.grad(f, argnums=argnums)(*args)
            actual = mx.grad(fck, argnums=argnums)(*args)
            for e, a in zip(expected, actual):
                self.assertGreater(mx.abs(e).max().item(), 0.0)
                self.assertTrue(mx.allclose(e, a, rtol=1e-5, atol=1e-5))

        # One captured array
        def f(x, w):
            for _ in range(3):
                x = mx.tanh(x @ w)
            return (x * x).sum()

        def fck(x, w):
            for _ in range(3):
                x = mx.checkpoint(lambda t: mx.tanh(t @ w))(x)
            return (x * x).sum()

        assert_grads_equal(f, fck, x, w1)

        # Several captured arrays, including arrays computed from them in
        # the checkpointed function
        def f(x, w1, w2, b):
            return (mx.sin(mx.tanh(x @ w1.T + b) @ (2 * w2)) ** 2).sum()

        def fck(x, w1, w2, b):
            y = mx.checkpoint(lambda t: mx.sin(mx.tanh(t @ w1.T + b) @ (2 * w2)))(x)
            return (y**2).sum()

        assert_grads_equal(f, fck, x, w1, w2, b)

        # Explicit arguments mixed with captured arrays
        def fck(x, w1, w2, b):
            def step(t, w1):
                return mx.sin(mx.tanh(t @ w1.T + b) @ (2 * w2))

            return (mx.checkpoint(step)(x, w1) ** 2).sum()

        assert_grads_equal(f, fck, x, w1, w2, b)

        # A captured array computed from an explicit argument
        def f(x, w1):
            y = x * 3
            return (mx.tanh((x + y) @ w1) ** 2).sum()

        def fck(x, w1):
            y = x * 3
            return (mx.checkpoint(lambda t: mx.tanh((t + y) @ w1))(x) ** 2).sum()

        assert_grads_equal(f, fck, x, w1)

        # Nested checkpoints
        def f(x, w1, w2):
            for _ in range(2):
                x = mx.tanh(mx.tanh(x @ w1) @ w2)
            return (x**2).sum()

        def fck(x, w1, w2):
            def block(t):
                t = mx.checkpoint(lambda s: mx.tanh(s @ w1))(t)
                return mx.checkpoint(lambda s: mx.tanh(s @ w2))(t)

            for _ in range(2):
                x = mx.checkpoint(block)(x)
            return (x**2).sum()

        assert_grads_equal(f, fck, x, w1, w2)

        # Gradients of the captured arrays with respect to an array that
        # does not affect the output are zero
        def fck(x, w1, w2):
            y = mx.checkpoint(lambda t: mx.tanh(t @ w1) + mx.stop_gradient(w2).sum())(x)
            return (y**2).sum()

        _, _, dw2 = mx.grad(fck, argnums=[0, 1, 2])(x, w1, w2)
        self.assertTrue(mx.array_equal(dw2, mx.zeros_like(w2)))

        # Inside compile
        def f(x, w1):
            return (mx.tanh(mx.tanh(x @ w1) @ w1) ** 2).sum()

        def fck(x, w1):
            y = mx.checkpoint(lambda t: mx.tanh(mx.tanh(t @ w1) @ w1))(x)
            return (y**2).sum()

        expected = mx.grad(f, argnums=[0, 1])(x, w1)
        actual = mx.compile(mx.grad(fck, argnums=[0, 1]))(x, w1)
        for e, a in zip(expected, actual):
            self.assertTrue(mx.allclose(e, a, rtol=1e-5, atol=1e-5))

    def test_checkpoint_captured_arrays_finite_differences(self):
        with mx.stream(mx.cpu):
            mx.random.seed(1)
            x = mx.random.normal((3, 4)).astype(mx.float64)
            w = mx.random.normal((4, 4)).astype(mx.float64)

            def loss(w):
                y = mx.checkpoint(lambda t: mx.tanh(t @ w))(x)
                y = mx.checkpoint(lambda t: mx.sin(t @ w.T))(y)
                return (y**2).sum()

            grad = mx.grad(loss)(w)
            eps = 1e-6
            numerical = np.zeros((4, 4))
            for i in range(4):
                for j in range(4):
                    d = np.zeros((4, 4))
                    d[i, j] = eps
                    d = mx.array(d, dtype=mx.float64)
                    numerical[i, j] = ((loss(w + d) - loss(w - d)) / (2 * eps)).item()
            self.assertGreater(np.abs(numerical).max(), 0.1)
            self.assertTrue(np.allclose(np.array(grad), numerical, atol=1e-7))

    def test_checkpoint_captured_module_parameters(self):
        import mlx.nn as nn
        from mlx.utils import tree_flatten

        mx.random.seed(0)
        model = nn.Sequential(*[nn.Linear(16, 16) for _ in range(4)])
        x = mx.random.normal((4, 16))

        def loss(model, x):
            return (mx.tanh(model(x)) ** 2).sum()

        def loss_checkpointed(model, x):
            for layer in model.layers:
                x = mx.checkpoint(layer)(x)
            return (mx.tanh(x) ** 2).sum()

        v1, g1 = nn.value_and_grad(model, loss)(model, x)
        v2, g2 = nn.value_and_grad(model, loss_checkpointed)(model, x)
        self.assertTrue(mx.allclose(v1, v2))
        g1, g2 = tree_flatten(g1), tree_flatten(g2)
        self.assertEqual(len(g1), 8)
        for (k1, a), (k2, b) in zip(g1, g2):
            self.assertEqual(k1, k2)
            self.assertGreater(mx.abs(a).max().item(), 0.0)
            self.assertTrue(mx.allclose(a, b, rtol=1e-5, atol=1e-5))

    def test_checkpoint_captured_jvp_vmap(self):
        mx.random.seed(0)
        x = mx.random.normal((4, 8))
        w = mx.random.normal((8, 8))
        t = mx.random.normal((8, 8))

        def f(w):
            return [mx.tanh(x @ w)]

        def fck(w):
            return [mx.checkpoint(lambda a: mx.tanh(a @ w))(x)]

        _, (expected,) = mx.jvp(f, [w], [t])
        _, (actual,) = mx.jvp(fck, [w], [t])
        self.assertTrue(mx.allclose(expected, actual, rtol=1e-5, atol=1e-5))

        ws = mx.random.normal((3, 8, 8))
        expected = mx.vmap(lambda w: f(w)[0])(ws)
        actual = mx.vmap(lambda w: fck(w)[0])(ws)
        self.assertTrue(mx.allclose(expected, actual, rtol=1e-5, atol=1e-5))

    def test_checkpoint_recomputes_same_randomness(self):
        # The recomputation sees the random keys of the forward pass
        mx.random.seed(0)
        x = mx.random.normal((16, 16))
        w = mx.random.normal((16, 16))

        def dropout(y):
            return y * mx.random.bernoulli(0.5, y.shape)

        def f(x, w):
            return (dropout(x @ w) ** 2).sum()

        def fck(x, w):
            return (mx.checkpoint(lambda a, b: dropout(a @ b))(x, w) ** 2).sum()

        mx.random.seed(3)
        expected = mx.grad(f, argnums=[0, 1])(x, w)
        mx.random.seed(3)
        actual = mx.grad(fck, argnums=[0, 1])(x, w)
        for e, a in zip(expected, actual):
            self.assertTrue(mx.allclose(e, a, rtol=1e-5, atol=1e-5))

    def test_checkpoint_integer_arguments(self):
        # Only the requested gradients are computed, so integer arguments and
        # integer arrays built in the function do not need a vjp
        x = mx.arange(12, dtype=mx.float32).reshape(4, 3)
        idx = mx.array([2, 0])

        def fck(x, idx):
            return mx.checkpoint(lambda a, i: a[i] ** 2 + a[1])(x, idx).sum()

        # By hand: rows 0 and 2 get 2a, row 1 is broadcast to both rows
        expected = mx.array(
            [[0, 2, 4], [2, 2, 2], [12, 14, 16], [0, 0, 0]], dtype=mx.float32
        )
        self.assertTrue(mx.array_equal(mx.grad(fck)(x, idx), expected))

    def test_checkpoint_jvp_nondifferentiable_inputs(self):
        # The derived jvp only differentiates the requested inputs, so integer
        # indices and quantized weights read by the function need no jvp
        import mlx.nn as nn

        mx.random.seed(0)
        x = mx.random.normal((4, 64))
        v = mx.random.normal((4, 64))
        idx = mx.array([3, 0, 2])
        cols = mx.random.randint(0, 64, (4, 8))
        layer = nn.QuantizedLinear.from_linear(nn.Linear(64, 64))
        w = mx.random.normal((64, 64)) / 8

        def jvp_x(f):
            return mx.jvp(f, [x], [v])[1][0]

        def hvp_x(f):
            return mx.jvp(mx.grad(lambda x: f(x)[0].sum()), [x], [v])[1][0]

        def grad_x(f):
            return mx.grad(lambda x: f(x)[0].sum())(x)

        cases = [
            (
                jvp_x,
                lambda x: [mx.sin(x[idx]) ** 2],
                lambda x: [mx.checkpoint(lambda t: mx.sin(t[idx]) ** 2)(x)],
            ),
            (
                jvp_x,
                lambda x: [mx.sin(mx.take_along_axis(x, cols, axis=1))],
                lambda x: [
                    mx.checkpoint(
                        lambda t: mx.sin(mx.take_along_axis(t, cols, axis=1))
                    )(x)
                ],
            ),
            (
                jvp_x,
                lambda x: [mx.sin(x[idx]) ** 2],
                lambda x: [mx.checkpoint(lambda t, i: mx.sin(t[i]) ** 2)(x, idx)],
            ),
            (
                lambda f: f(x)[0],
                lambda x: [mx.tanh(layer(x))],
                lambda x: [mx.tanh(mx.checkpoint(layer)(x))],
            ),
            (
                grad_x,
                lambda x: [mx.tanh(layer(x))],
                lambda x: [mx.tanh(mx.checkpoint(layer)(x))],
            ),
            (
                jvp_x,
                lambda x: [mx.tanh(layer(x))],
                lambda x: [mx.tanh(mx.checkpoint(layer)(x))],
            ),
            (
                hvp_x,
                lambda x: [mx.tanh(layer(x))],
                lambda x: [mx.tanh(mx.checkpoint(layer)(x))],
            ),
            (
                hvp_x,
                lambda x: [mx.sin(mx.tanh(x @ w) @ w)],
                lambda x: [mx.checkpoint(lambda t: mx.sin(mx.tanh(t @ w) @ w))(x)],
            ),
        ]
        for i, (run, f, fck) in enumerate(cases):
            with self.subTest(case=i):
                expected = run(f)
                self.assertGreater(mx.abs(expected).max().item(), 0.0)
                self.assertTrue(mx.allclose(expected, run(fck), rtol=1e-5, atol=1e-5))

    def test_checkpoint_random_arrays_are_recomputed(self):
        # Random masks are recomputed from the key instead of kept per block
        H, L, D = 8, 256, 64

        def block(x):
            s = (x @ x.swapaxes(-1, -2)) / D
            mask = mx.random.bernoulli(0.5, s.shape)
            return x + (s * mask) @ x / L

        def loss(x, n):
            for _ in range(n):
                x = mx.checkpoint(block)(x)
            return x.sum()

        def peak_memory(n):
            mx.random.seed(0)
            x = mx.random.normal((H, L, D))
            mx.eval(x)
            mx.synchronize()
            gc.collect()
            mx.reset_peak_memory()
            base = mx.get_active_memory()
            mx.eval(mx.grad(loss)(x, n))
            return mx.get_peak_memory() - base

        # The CUDA backend keeps every buffer of a batched graph alive until the
        # graph finishes, so peak memory only grows linearly with the number of
        # blocks once that window is full. Compare two sizes past it.
        input_bytes = H * L * D * 4
        mask_bytes = H * L * L
        growth = peak_memory(128) - peak_memory(64)
        self.assertLess(growth, 64 * (input_bytes + mask_bytes // 2))

    def test_checkpoint_random_state_advances_as_without(self):
        x = mx.ones((8,))

        def f(x):
            return (x * mx.random.bernoulli(0.5, x.shape)).sum()

        mx.random.seed(5)
        mx.eval(mx.grad(f)(x))
        expected = mx.random.state[0]
        mx.random.seed(5)
        mx.eval(mx.grad(mx.checkpoint(f))(x))
        self.assertTrue(mx.array_equal(mx.random.state[0], expected))

    def test_checkpoint_hessian_vector_product(self):
        mx.random.seed(0)
        x = mx.random.normal((4, 16))
        v = mx.random.normal((4, 16))
        w = mx.random.normal((16, 16)) / 4

        def hvp(f):
            return mx.jvp(mx.grad(lambda x: f(x).sum()), [x], [v])[1][0]

        cases = [
            (
                lambda x: mx.sin(x) ** 2,
                lambda x: mx.checkpoint(lambda t: mx.sin(t) ** 2)(x),
            ),
            (
                lambda x: mx.sin(x @ w),
                lambda x: mx.checkpoint(lambda t, w: mx.sin(t @ w))(x, w),
            ),
        ]
        for f, fck in cases:
            expected = hvp(f)
            self.assertGreater(mx.abs(expected).max().item(), 0.0)
            self.assertTrue(mx.allclose(expected, hvp(fck), rtol=1e-5, atol=1e-5))

    def test_derived_jvp_ignores_other_arguments(self):
        # Differentiating x ** p with respect to p as well would give
        # log(x) * 0 = nan for negative x
        mx.random.seed(0)
        x = mx.random.normal((4, 16))
        t = mx.random.normal((4, 16))
        p = mx.array(2.0)

        f = mx.custom_function(lambda a, q: a**q)

        @f.vjp
        def f_vjp(primals, cotangent, output):
            a, q = primals
            return cotangent * q * a ** (q - 1), mx.zeros_like(q)

        expected = mx.jvp(lambda x: [x**p], [x], [t])[1][0]
        for fn in [mx.checkpoint(lambda a, q: a**q), f]:
            actual = mx.jvp(lambda x: [fn(x, p)], [x], [t])[1][0]
            self.assertTrue(mx.allclose(expected, actual))

    def test_checkpoint_deep_region(self):
        # The recorded region is walked with explicit stacks, so its depth is
        # not bounded by the C++ stack (the recursive walks overflowed an 8 MB
        # stack at about 40k ops). The checkpoint output is not differentiated,
        # so only checkpoint itself walks the deep region.
        x = mx.array([0.5, 1.0])
        w = mx.array([2.0, 3.0])

        def chain(t):
            for _ in range(100_000):
                t = mx.sin(t)
            return t

        def loss(w):
            return (w * mx.stop_gradient(mx.checkpoint(chain)(x))).sum()

        self.assertTrue(mx.allclose(mx.grad(loss)(w), chain(x)))

    def test_checkpoint_different_graph_on_recompute(self):
        calls = [0]
        w = mx.array(2.0)

        def fun(x):
            calls[0] += 1
            y = x * w
            return mx.sin(y) if calls[0] == 1 else mx.cos(y)

        with self.assertRaises(RuntimeError):
            mx.eval(mx.grad(lambda x: mx.checkpoint(fun)(x).sum())(mx.ones(3)))

    def test_checkpoint_releases_captures_after_grad(self):
        captured = mx.ones((8, 8))
        ref = weakref.ref(captured)

        def loss(x, captured):
            return mx.checkpoint(lambda t: mx.tanh(t @ captured))(x).sum()

        g = mx.grad(loss, argnums=[0, 1])(mx.ones((2, 8)), captured)
        mx.eval(g)
        del g, captured
        gc.collect()
        self.assertIsNone(ref())

    def test_grad_with_copies(self):
        a = mx.array(2.0)
        arrays = [a, a, a]

        def fun(arrays):
            return arrays[0] + arrays[2]

        grads = mx.grad(fun)(arrays)
        self.assertEqual(grads[0].item(), 1.0)
        self.assertEqual(grads[2].item(), 1.0)

    def test_grad_ids_pre_post(self):
        def fun(arrs):
            return arrs[0]

        arrs = [mx.array(1.0)]
        arr = arrs[0]
        mx.grad(fun)(arrs)
        self.assertEqual(id(arr), id(arrs[0]))

        def fun(arrs):
            arrs[1] = sum(arrs)
            return arrs[1]

        arrs = [mx.array(1.0), mx.array(1.0), mx.array(1.0)]
        a_0, a_1, a_2 = arrs

        mx.grad(fun)(arrs)
        self.assertEqual(id(a_0), id(arrs[0]))
        self.assertNotEqual(id(a_1), id(arrs[1]))
        self.assertEqual(id(a_2), id(arrs[2]))

    def test_pad_value_grad(self):
        x = mx.ones((2, 3))
        v = mx.array(5.0)

        def fun(x, v):
            return mx.pad(x, pad_width=1, constant_values=v).sum()

        # Padded elements: 4 * 5 - 2 * 3 = 14
        gx, gv = mx.grad(fun, argnums=(0, 1))(x, v)
        self.assertTrue(mx.array_equal(gx, mx.ones((2, 3))))
        self.assertEqual(gv.item(), 14.0)

        _, (tangent,) = mx.jvp(fun, [x, v], [mx.zeros((2, 3)), mx.array(1.0)])
        self.assertEqual(tangent.item(), 14.0)

    def test_conv_second_order_grad_with_padding(self):
        x = mx.random.normal((1, 4, 4, 1))
        w = mx.random.normal((1, 2, 2, 1))

        def wgrad_sum(x_):
            def fn(w_):
                return mx.conv2d(x_, w_, padding=(1, 2)).sum()

            return mx.grad(fn)(w).sum()

        dx = mx.grad(wgrad_sum)(x)
        self.assertEqual(dx.shape, x.shape)

    def test_grad_with_inplace_update(self):
        def loss_fn(model):
            model[1] = mx.array(2.0)
            return model[0]

        model = [
            mx.array(0.0),
            mx.array(1.0),
        ]

        grad_fn = mx.grad(loss_fn)
        grad_fn(model)
        self.assertEqual(model[1].item(), 2.0)

    def test_autograd_types(self):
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

        def loss_fn(x):
            out = transform(x)
            return out.a.sum() + out.b.sum()

        def loss_fn_tuple(x):
            out = transform_tuple(x)
            return out[0].sum() + out[1].sum()

        def loss_fn_vector(x):
            out = transform_vector(x)
            return out[0].sum() + out[1].sum()

        x_batch = State(mx.array([1, 2, 3]), mx.array([4, 5, 6]))
        grads = mx.grad(loss_fn)(x_batch)
        self.assertTrue(isinstance(grads, State))
        self.assertTrue(mx.array_equal(grads.a, mx.ones(3)))
        self.assertTrue(mx.array_equal(grads.b, mx.ones(3) * 10))

        x_batch_tuple = (mx.array([1, 2, 3]), mx.array([4, 5, 6]))
        grads = mx.grad(loss_fn_tuple)(x_batch_tuple)
        self.assertTrue(isinstance(grads, tuple))
        self.assertTrue(mx.array_equal(grads[0], mx.ones(3)))
        self.assertTrue(mx.array_equal(grads[1], mx.ones(3) * 10))

        x_batch_vector = Vector([mx.array([1, 2, 3]), mx.array([4, 5, 6])])
        grads = mx.grad(loss_fn_vector)(x_batch_vector)
        self.assertTrue(isinstance(grads, Vector))
        self.assertTrue(mx.array_equal(grads[0], mx.ones(3)))
        self.assertTrue(mx.array_equal(grads[1], mx.ones(3) * 10))

    def test_reduce_jvp(self):
        a = mx.arange(4)
        b = mx.array([3, 2, 1, 0])

        out, jout = mx.jvp(mx.sum, primals=(a,), tangents=(b,))
        self.assertEqual(jout[0].item(), 6)

        out, jout = mx.jvp(mx.prod, primals=(a,), tangents=(b,))
        self.assertEqual(jout[0].item(), 18)

        out, jout = mx.jvp(mx.min, primals=(a,), tangents=(b,))
        self.assertEqual(jout[0].item(), 3)

        out, jout = mx.jvp(mx.max, primals=(a,), tangents=(b,))
        self.assertEqual(jout[0].item(), 0)

    def test_complex_prod_vjp(self):
        def prod(x):
            return x.prod(axis=0)

        primal = mx.random.normal((2, 20), dtype=mx.complex64)
        cotangent = mx.random.normal((20,), dtype=mx.complex64)

        _, vjps = mx.vjp(prod, [primal], [cotangent])

        expected = mx.stack(
            [mx.conj(primal[1]) * cotangent, mx.conj(primal[0]) * cotangent]
        )

        # Check against hand-computed vjps
        self.assertTrue(mx.array_equal(vjps[0], expected))

        # Ensure that prod agrees with multiply for complex values
        _, vjps_multiply = mx.vjp(mx.multiply, [primal[0], primal[1]], [cotangent])

        self.assertTrue(mx.array_equal(mx.stack(vjps_multiply), vjps[0]))

    def test_complex_exp_vjp(self):
        primal = mx.random.normal((3, 4, 5), dtype=mx.complex64)
        cotangent = mx.random.normal(
            (
                3,
                4,
                5,
            ),
            dtype=mx.complex64,
        )

        _, vjps = mx.vjp(mx.exp, [primal], [cotangent])

        expected = cotangent * mx.conj(mx.exp(primal))

        # Check against hand-computed vjps
        self.assertTrue(mx.allclose(vjps[0], expected))

    def test_complex_log_vjp(self):
        primal = mx.random.normal((3, 4, 5), dtype=mx.complex64)
        cotangent = mx.random.normal(
            (
                3,
                4,
                5,
            ),
            dtype=mx.complex64,
        )

        # guard against values too close to the origin
        primal = mx.where(abs(primal) < 1e-3, 1e-3, primal)

        _, vjps = mx.vjp(mx.log, [primal], [cotangent])

        expected = cotangent * mx.conj(1 / primal)

        # Check against hand-computed vjps
        self.assertTrue(mx.allclose(vjps[0], expected))

    def test_complex_unary_vjps(self):
        # For a holomorphic f the vjp is cotangent * conj(f'(z)); these ops used
        # to delegate to their jvp and drop the conjugate for complex inputs.
        mx.random.seed(0)
        z = mx.random.normal((3, 4, 5), dtype=mx.complex64)
        cotangent = mx.random.normal((3, 4, 5), dtype=mx.complex64)
        z = mx.where(abs(z) < 1e-3, 1e-3 + 0j, z)

        ops = {
            mx.square: lambda x: 2 * x,
            mx.sin: mx.cos,
            mx.sinh: mx.cosh,
            mx.cosh: mx.sinh,
            mx.tan: lambda x: 1 / mx.cos(x) ** 2,
            mx.tanh: lambda x: 1 - mx.tanh(x) ** 2,
            mx.log1p: lambda x: 1 / (1 + x),
            mx.cos: lambda x: -mx.sin(x),
            mx.sqrt: lambda x: 0.5 / mx.sqrt(x),
            mx.rsqrt: lambda x: -0.5 * mx.rsqrt(x) / x,
            mx.arcsin: lambda x: 1 / mx.sqrt(1 - mx.square(x)),
            mx.arccos: lambda x: -1 / mx.sqrt(1 - mx.square(x)),
            mx.arctan: lambda x: 1 / (1 + mx.square(x)),
            mx.arcsinh: lambda x: 1 / mx.sqrt(mx.square(x) + 1),
            # 1 / sqrt(x**2 - 1) has the wrong sign when Re(x) < 0
            mx.arccosh: lambda x: 1 / (mx.sqrt(x - 1) * mx.sqrt(x + 1)),
            mx.arctanh: lambda x: 1 / (1 - mx.square(x)),
        }
        for fn, deriv in ops.items():
            _, (jvp,) = mx.jvp(fn, [z], [cotangent])
            expected = cotangent * deriv(z)
            self.assertTrue(mx.allclose(jvp, expected, atol=1e-5), msg=str(fn))

            _, (vjp,) = mx.vjp(fn, [z], [cotangent])
            expected = cotangent * mx.conj(deriv(z))
            self.assertTrue(mx.allclose(vjp, expected, atol=1e-5), msg=str(fn))

    def test_complex_power_vjps(self):
        mx.random.seed(0)
        z = mx.random.normal((3, 4, 5), dtype=mx.complex64) + 2.0
        w = 0.5 * mx.random.normal((3, 4, 5), dtype=mx.complex64)
        cotangent = mx.random.normal((3, 4, 5), dtype=mx.complex64)
        dz = w * mx.power(z, w - 1)
        dw = mx.log(z) * mx.power(z, w)

        _, (jvp,) = mx.jvp(mx.power, [z, w], [cotangent, cotangent])
        expected = cotangent * (dz + dw)
        self.assertTrue(mx.allclose(jvp, expected, atol=1e-4))

        _, (vjp_z, vjp_w) = mx.vjp(mx.power, [z, w], [cotangent])
        self.assertTrue(mx.allclose(vjp_z, cotangent * mx.conj(dz), atol=1e-4))
        self.assertTrue(mx.allclose(vjp_w, cotangent * mx.conj(dw), atol=1e-4))

    def test_complex_abs_grad(self):
        mx.random.seed(0)
        primal = mx.random.normal((3, 4, 5), dtype=mx.complex64)
        # guard against values too close to the origin where |z| is not smooth
        primal = mx.where(abs(primal) < 1e-3, 1e-3 + 0j, primal)

        # |z| is real-valued, so its jvp is real:
        #   d|z| = Re(conj(z) * t) / |z|
        tangent = mx.random.normal(primal.shape, dtype=mx.complex64)
        _, (jvp,) = mx.jvp(mx.abs, [primal], [tangent])
        expected = mx.real(mx.conj(primal) * tangent) / mx.abs(primal)
        self.assertEqual(jvp.dtype, mx.float32)
        self.assertTrue(mx.allclose(jvp, expected, atol=1e-5))

        # The vjp's real and imaginary parts are the gradients w.r.t. Re(z) and
        # Im(z); for a real cotangent this is cotangent * sign(z).
        cotangent = mx.random.normal(primal.shape)
        _, (vjp,) = mx.vjp(mx.abs, [primal], [cotangent])
        self.assertTrue(
            mx.allclose(vjp, cotangent * (primal / mx.abs(primal)), atol=1e-5)
        )

        # Real inputs are unaffected.
        x = mx.random.normal((10,))
        t = mx.random.normal((10,))
        _, (jvp,) = mx.jvp(mx.abs, [x], [t])
        self.assertTrue(mx.allclose(jvp, mx.sign(x) * t))

    def test_second_order_permutation_ops(self):
        # The permutation these ops apply is locally constant in the input, so
        # the indices must not carry a gradient. Otherwise differentiating the
        # vjp a second time fails with "Cannot calculate VJP with respect to
        # indices".
        def hvp(f, x, v):
            return mx.grad(lambda a: mx.sum(mx.grad(f)(a) * v))(x)

        def numerical_hvp(f, x, v, eps=1e-3):
            # The values below are well separated, so the permutation does not
            # change over this step and the difference is exact enough.
            return (mx.grad(f)(x + eps * v) - mx.grad(f)(x - eps * v)) / (2 * eps)

        x = mx.array([3.0, 1.0, 2.0, 5.0])
        v = mx.array([1.0, -2.0, 0.5, 1.5])

        for fn in (
            lambda a: mx.sort(a),
            lambda a: mx.partition(a, 2),
            lambda a: mx.topk(a, 2),
            lambda a: mx.cummax(a, axis=0),
            lambda a: mx.cummin(a, axis=0),
            lambda a: mx.cummax(a, axis=0, reverse=True),
            lambda a: mx.cummax(a, axis=0, inclusive=False),
            lambda a: mx.cummin(a, axis=0, reverse=True, inclusive=False),
        ):

            def f(a):
                return mx.sum(fn(a) ** 2)

            self.assertTrue(
                mx.allclose(hvp(f, x, v), numerical_hvp(f, x, v), atol=1e-3)
            )

        # A non-trailing axis
        y = mx.array([[3.0, 1.0], [2.0, 5.0]])
        w = mx.array([[1.0, -2.0], [0.5, 1.5]])
        for fn in (
            lambda a: mx.sort(a, axis=0),
            lambda a: mx.partition(a, 1, axis=0),
            lambda a: mx.cummax(a, axis=0),
        ):

            def f(a):
                return mx.sum(fn(a) ** 2)

            self.assertTrue(
                mx.allclose(hvp(f, y, w), numerical_hvp(f, y, w), atol=1e-3)
            )

    def test_transform_releases_captures(self):
        for transform in (
            mx.compile,
            mx.grad,
            mx.value_and_grad,
            mx.vmap,
            mx.checkpoint,
        ):
            for cycle in (False, True):
                with self.subTest(transform=transform, cycle=cycle):
                    captured = mx.array(2.0)
                    ref = weakref.ref(captured)

                    def fun(x, captured=captured):
                        return (x * captured).sum()

                    fn = transform(fun)
                    if cycle:
                        fun.wrapped = fn
                    result = fn(mx.ones((2, 3)))
                    mx.eval(result)
                    del result, fn, fun, captured
                    gc.collect()
                    self.assertIsNone(ref())

    def test_vjp_repeated_outputs(self):
        def square(x, mixed=False):
            y = x * x
            return (y, mx.stop_gradient(y), 2 * x, y) if mixed else (y, y)

        for dtype in (mx.float32, mx.float16, mx.bfloat16):
            x = mx.array(3.0, dtype)
            a, b = mx.array(2.0), mx.array(5.0, dtype)
            cases = (
                (square, [a, b], 42.0),
                (lambda x: (x, x), [a, b], 7.0),
                (lambda x: square(x, mixed=True), [a, mx.array(3.0), b], 48.0),
            )
            for f, seeds, expected in cases:
                with self.subTest(dtype=dtype, expected=expected):
                    _, (dx,) = mx.vjp(f, [x], seeds)
                    self.assertEqual(dx.dtype, dtype)
                    self.assertEqual(dx.item(), expected)


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
