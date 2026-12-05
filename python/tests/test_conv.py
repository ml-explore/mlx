# Copyright © 2023-2024 Apple Inc.

import math
import os
import unittest
from itertools import product

import mlx.core as mx
import mlx_tests
import numpy as np

try:
    import torch
    import torch.nn.functional as F

    has_torch = True
except ImportError:
    has_torch = False


class TestConv(mlx_tests.MLXTestCase):
    def test_numpy_conv(self):
        for dtype in (
            "float16",
            "float32",
        ):
            np_dtype = getattr(np, dtype)
            for M, N, mode in (
                (1, 1, "full"),
                (25, 5, "full"),
                (24, 5, "same"),
                (24, 4, "same"),
                (24, 4, "valid"),
                (4, 24, "full"),
                (5, 25, "same"),
                (4, 25, "valid"),
            ):
                with self.subTest(dtype=dtype, M=M, N=N, mode=mode):
                    atol = 1e-6 if dtype == "float32" else 1e-5
                    a_np = np.random.rand(M).astype(np_dtype)
                    v_np = np.random.rand(N).astype(np_dtype)
                    a_mx = mx.array(a_np)
                    v_mx = mx.array(v_np)

                    c_np = np.convolve(a_np, v_np, mode=mode)
                    c_mx = mx.convolve(a_mx, v_mx, mode=mode)

                    self.assertEqual(c_mx.shape, c_np.shape)
                    self.assertTrue(np.allclose(c_mx, c_np, atol=atol))

    def test_conv_1d_groups_flipped(self):
        x = mx.broadcast_to(mx.arange(5).astype(mx.float32), (2, 5)).T
        w = mx.broadcast_to(mx.arange(4).astype(mx.float32), (2, 4))
        out = mx.conv_general(x[None], w[..., None], flip=True, groups=2)
        expected = mx.array([4.0, 4.0, 10.0, 10.0]).reshape(1, 2, 2)
        self.assertTrue(mx.allclose(out, expected))

    @unittest.skipIf(not has_torch, "requires Torch")
    def test_torch_conv_1D(self):
        def run_conv1D(
            N,
            C,
            OC,
            iH,
            kH,
            stride,
            padding,
            dilation=1,
            groups=1,
            dtype="float32",
            atol=1e-5,
        ):
            with self.subTest(
                dtype=dtype,
                N=N,
                C=C,
                O=OC,
                iH=iH,
                kH=kH,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            ):
                np_dtype = getattr(np, dtype)
                np.random.seed(0)
                in_np = np.random.normal(0, 1.0 / C, (N, iH, C)).astype(np_dtype)
                wt_np = np.random.normal(0, 1.0 / C, (OC, kH, int(C / groups))).astype(
                    np_dtype
                )

                in_mx, wt_mx = map(mx.array, (in_np, wt_np))
                in_pt, wt_pt = map(
                    lambda x: torch.from_numpy(x.transpose(0, 2, 1)), (in_np, wt_np)
                )

                out_mx = mx.conv1d(
                    in_mx,
                    wt_mx,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                )
                out_pt = torch.conv1d(
                    in_pt,
                    wt_pt,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                )
                out_pt = torch.transpose(out_pt, 2, 1)

                self.assertEqual(out_pt.shape, out_mx.shape)
                self.assertTrue(np.allclose(out_pt.numpy(), out_mx, atol=atol))

        for dtype in ("float32",):
            for N, C, OC in (
                (1, 1, 1),
                (1, 6, 1),
                (1, 1, 6),
                (4, 32, 64),
            ):
                for iH, kH, stride, padding in (
                    (1, 1, 1, 0),
                    (3, 3, 1, 0),
                    (31, 5, 5, 2),
                ):
                    run_conv1D(N, C, OC, iH, kH, stride, padding, dtype=dtype)

        # Groups tests
        N, C, OC = (4, 32, 64)
        for iH, kH, stride, padding in (
            (1, 1, 1, 0),
            (3, 3, 1, 0),
            (31, 5, 5, 2),
        ):
            for group in (1, 2, 4, 8, 16, 32):
                run_conv1D(N, C, OC, iH, kH, stride, padding, groups=group, dtype=dtype)

        # Strided inputs tests
        for tpose_in, tpose_wt in (
            ((0, 2, 1), (0, 1, 2)),
            ((0, 2, 1), (0, 2, 1)),
        ):
            with self.subTest(name="strided", tpose_in=tpose_in, tpose_wt=tpose_wt):
                in_np = np.random.normal(0, 1.0 / 16, (16, 16, 16)).astype(np.float32)
                wt_np = np.random.normal(0, 1.0 / 16, (16, 16, 16)).astype(np.float32)

                in_mx, wt_mx = map(mx.array, (in_np, wt_np))
                in_mx_t = mx.transpose(in_mx, tpose_in)
                wt_mx_t = mx.transpose(wt_mx, tpose_wt)
                out_mx = mx.conv1d(in_mx_t, wt_mx_t)

                in_pt, wt_pt = map(
                    lambda x: torch.from_numpy(x.transpose(0, 2, 1)),
                    (in_np.transpose(tpose_in), wt_np.transpose(tpose_wt)),
                )

                out_pt = torch.conv1d(in_pt, wt_pt)
                out_pt = torch.transpose(out_pt, 2, 1)

                self.assertEqual(out_pt.shape, out_mx.shape)
                self.assertTrue(np.allclose(out_pt.numpy(), out_mx, atol=1e-5))

    @unittest.skipIf(not has_torch, "requires Torch")
    def test_torch_conv_1D_grad(self):
        def run_conv1D_grad(
            N,
            C,
            OC,
            iH,
            kH,
            stride,
            padding,
            dilation=1,
            groups=1,
            dtype="float32",
            atol=1e-5,
        ):
            with self.subTest(
                dtype=dtype,
                N=N,
                C=C,
                O=OC,
                iH=iH,
                kH=kH,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            ):
                np_dtype = getattr(np, dtype)
                np.random.seed(0)
                oH = 1 + ((iH + 2 * padding - dilation * (kH - 1) - 1) // stride)

                in_np = np.random.normal(0, 1.0 / C, (N, iH, C)).astype(np_dtype)
                wt_np = np.random.normal(0, 1.0 / C, (OC, kH, C)).astype(np_dtype)
                ct_np = np.random.normal(0, 1.0 / C, (N, oH, OC)).astype(np_dtype)

                in_mx, wt_mx, ct_mx = map(mx.array, (in_np, wt_np, ct_np))
                in_pt, wt_pt, ct_pt = map(
                    lambda x: torch.from_numpy(x.transpose(0, 2, 1)),
                    (in_np, wt_np, ct_np),
                )

                def f(a, b):
                    return mx.conv1d(
                        a,
                        b,
                        stride=stride,
                        padding=padding,
                        dilation=dilation,
                        groups=groups,
                    )

                _, outs_mx = mx.vjp(
                    f,
                    [
                        in_mx,
                        wt_mx,
                    ],
                    [
                        ct_mx,
                    ],
                )
                pt_grad_in = F.grad.conv1d_input(
                    in_pt.shape,
                    wt_pt,
                    ct_pt,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                )
                pt_grad_wt = F.grad.conv1d_weight(
                    in_pt,
                    wt_pt.shape,
                    ct_pt,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                )
                pt_grad_in = torch.transpose(pt_grad_in, 2, 1).numpy()
                pt_grad_wt = torch.transpose(pt_grad_wt, 2, 1).numpy()

                mx_grad_in, mx_grad_wt = outs_mx

                self.assertEqual(pt_grad_in.shape, mx_grad_in.shape)
                self.assertEqual(in_mx.shape, mx_grad_in.shape)
                self.assertTrue(np.allclose(pt_grad_in, mx_grad_in, atol=atol))

                self.assertEqual(pt_grad_wt.shape, mx_grad_wt.shape)
                self.assertEqual(wt_mx.shape, mx_grad_wt.shape)
                self.assertTrue(np.allclose(pt_grad_wt, mx_grad_wt, atol=atol))

        for dtype in ("float32",):
            for N, C, OC in (
                (1, 1, 1),
                (1, 6, 1),
                (1, 1, 6),
                (4, 32, 64),
            ):
                for iH, kH, stride, padding in (
                    (1, 1, 1, 0),
                    (3, 3, 1, 0),
                    (31, 5, 5, 2),
                ):
                    run_conv1D_grad(N, C, OC, iH, kH, stride, padding, dtype=dtype)

    @unittest.skipIf(not has_torch, "requires Torch")
    def test_torch_conv_2D(self):
        def run_conv2D(
            N,
            C,
            OC,
            idim,
            kdim,
            stride,
            padding,
            dilation=(1, 1),
            groups=1,
            dtype="float32",
        ):
            with self.subTest(
                dtype=dtype,
                N=N,
                C=C,
                O=OC,
                idim=idim,
                kdim=kdim,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            ):
                np.random.seed(0)
                iH, iW = idim
                kH, kW = kdim
                scale = 1.0 / math.sqrt(kH * kW * C)
                in_np = np.random.normal(0.0, scale, (N, iH, iW, C))
                wt_np = np.random.normal(0.0, 1.0, (OC, kH, kW, int(C / groups)))

                mx_dtype = getattr(mx, dtype)
                torch_dtype = getattr(torch, dtype)
                in_mx, wt_mx = map(
                    lambda x: mx.array(x).astype(mx_dtype), (in_np, wt_np)
                )
                in_pt, wt_pt = map(
                    lambda x: (
                        torch.from_numpy(x.transpose(0, 3, 1, 2))
                        .to("cpu")
                        .to(torch_dtype)
                    ),
                    (in_np, wt_np),
                )

                out_mx = mx.conv2d(
                    in_mx,
                    wt_mx,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                ).astype(mx.float32)
                out_pt = torch.conv2d(
                    in_pt,
                    wt_pt,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                )
                out_pt = (
                    torch.permute(out_pt, (0, 2, 3, 1))
                    .to(torch.float32)
                    .numpy(force=True)
                )

                self.assertEqual(out_pt.shape, out_mx.shape)
                if dtype == "bfloat16":
                    atol = 1e-1
                else:
                    atol = 1e-5
                self.assertTrue(np.allclose(out_pt, out_mx, atol=atol))

        for dtype in ("float32", "bfloat16"):
            for N, C, OC in (
                (1, 1, 1),
                (1, 6, 1),
                (1, 1, 6),
                (4, 32, 64),
                (1, 128, 48),
                (1, 128, 96),
            ):
                for idim, kdim, stride, padding in (
                    ((1, 1), (1, 1), (1, 1), (0, 0)),
                    ((3, 3), (3, 1), (1, 1), (0, 0)),
                    ((31, 31), (5, 5), (5, 5), (2, 2)),
                ):
                    run_conv2D(N, C, OC, idim, kdim, stride, padding, dtype=dtype)

            run_conv2D(1, 128, 32, (1, 9601), (1, 7), (1, 1), (0, 3), dtype=dtype)

            # Groups tests
            N, C, OC = (4, 32, 64)
            for idim, kdim, stride, padding in (
                ((1, 1), (1, 1), (1, 1), (0, 0)),
                ((3, 3), (3, 1), (1, 1), (0, 0)),
                ((31, 31), (5, 5), (5, 5), (2, 2)),
            ):
                for group in (1, 2, 4, 8, 16, 32):
                    run_conv2D(
                        N, C, OC, idim, kdim, stride, padding, groups=group, dtype=dtype
                    )

    @unittest.skipIf(not has_torch, "requires Torch")
    def test_torch_conv_2D_grad(self):
        def run_conv2D_grad(
            N,
            C,
            OC,
            idim,
            kdim,
            stride,
            padding,
            dilation=(1, 1),
            groups=1,
            dtype="float32",
            atol=1e-5,
        ):
            with self.subTest(
                dtype=dtype,
                N=N,
                C=C,
                O=OC,
                idim=idim,
                kdim=kdim,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            ):
                np_dtype = getattr(np, dtype)
                np.random.seed(0)
                iH, iW = idim
                kH, kW = kdim
                scale = 1.0 / math.sqrt(kH * kW * C)

                oH = 1 + (
                    (iH + 2 * padding[0] - dilation[0] * (kH - 1) - 1) // stride[0]
                )
                oW = 1 + (
                    (iW + 2 * padding[1] - dilation[1] * (kW - 1) - 1) // stride[1]
                )

                in_np = np.random.normal(0.0, scale, (N, iH, iW, C)).astype(np_dtype)
                wt_np = np.random.normal(0.0, scale, (OC, kH, kW, C // groups)).astype(
                    np_dtype
                )
                ct_np = np.random.normal(0.0, scale, (N, oH, oW, OC)).astype(np_dtype)

                in_mx, wt_mx, ct_mx = map(mx.array, (in_np, wt_np, ct_np))
                in_pt, wt_pt, ct_pt = map(
                    lambda x: torch.from_numpy(x.transpose(0, 3, 1, 2)).to("cpu"),
                    (in_np, wt_np, ct_np),
                )

                def f(a, b):
                    return mx.conv2d(
                        a,
                        b,
                        stride=stride,
                        padding=padding,
                        dilation=dilation,
                        groups=groups,
                    )

                _, outs_mx = mx.vjp(
                    f,
                    [in_mx, wt_mx],
                    [ct_mx],
                )
                pt_grad_in = F.grad.conv2d_input(
                    in_pt.shape,
                    wt_pt,
                    ct_pt,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                )
                pt_grad_wt = F.grad.conv2d_weight(
                    in_pt,
                    wt_pt.shape,
                    ct_pt,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                )
                pt_grad_in = torch.permute(pt_grad_in, (0, 2, 3, 1)).numpy()
                pt_grad_wt = torch.permute(pt_grad_wt, (0, 2, 3, 1)).numpy()

                mx_grad_in, mx_grad_wt = outs_mx

                self.assertEqual(pt_grad_in.shape, mx_grad_in.shape)
                self.assertEqual(in_mx.shape, mx_grad_in.shape)
                self.assertTrue(np.allclose(pt_grad_in, mx_grad_in, atol=atol))

                self.assertEqual(pt_grad_wt.shape, mx_grad_wt.shape)
                self.assertEqual(wt_mx.shape, mx_grad_wt.shape)
                self.assertTrue(np.allclose(pt_grad_wt, mx_grad_wt, atol=atol))

        for dtype in ("float32",):
            for N, C, OC in ((1, 1, 1), (1, 6, 1), (1, 1, 6), (4, 32, 64), (4, 16, 32)):
                for idim, kdim, stride, padding, dilation in (
                    ((1, 1), (1, 1), (1, 1), (0, 0), (1, 1)),
                    ((3, 3), (3, 1), (1, 1), (0, 0), (1, 1)),
                    ((31, 31), (5, 5), (5, 5), (2, 2), (1, 1)),
                    ((32, 32), (3, 3), (2, 2), (1, 1), (1, 1)),
                    ((31, 31), (5, 5), (5, 5), (2, 2), (3, 2)),
                    ((32, 32), (3, 3), (2, 2), (1, 1), (3, 2)),
                ):
                    run_conv2D_grad(
                        N, C, OC, idim, kdim, stride, padding, dilation, dtype=dtype
                    )

            for groups in (2, 4, 32):
                run_conv2D_grad(
                    4,
                    32,
                    32,
                    (32, 32),
                    (3, 3),
                    (2, 2),
                    (1, 1),
                    groups=groups,
                    dtype=dtype,
                )

            # Depthwise with C % 16 != 0 and grouped with C_per_group = 8
            for N, C, OC, groups in ((2, 24, 24, 24), (2, 40, 40, 40), (2, 64, 128, 8)):
                for stride in ((1, 1), (2, 2)):
                    run_conv2D_grad(
                        N,
                        C,
                        OC,
                        (16, 16),
                        (3, 3),
                        stride,
                        (1, 1),
                        groups=groups,
                        dtype=dtype,
                    )

    @unittest.skipIf(not has_torch, "requires Torch")
    def test_torch_conv_3D(self):
        def run_conv3D(
            N,
            C,
            OC,
            idim,
            kdim,
            stride,
            padding,
            dilation=(1, 1, 1),
            groups=1,
            dtype="float32",
            atol=1e-5,
        ):
            with self.subTest(
                dtype=dtype,
                N=N,
                C=C,
                O=OC,
                idim=idim,
                kdim=kdim,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            ):
                np_dtype = getattr(np, dtype)
                np.random.seed(0)
                iD, iH, iW = idim
                kD, kH, kW = kdim
                scale = 1.0 / math.sqrt(kD * kH * kW * C)
                in_np = np.random.normal(0.0, scale, (N, iD, iH, iW, C)).astype(
                    np_dtype
                )
                wt_np = np.random.normal(0.0, 1.0, (OC, kD, kH, kW, C)).astype(np_dtype)

                in_mx, wt_mx = map(mx.array, (in_np, wt_np))
                in_pt, wt_pt = map(
                    lambda x: torch.from_numpy(x.transpose(0, 4, 1, 2, 3)).to("cpu"),
                    (in_np, wt_np),
                )

                out_mx = mx.conv3d(
                    in_mx,
                    wt_mx,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                )
                out_pt = torch.conv3d(
                    in_pt,
                    wt_pt,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                )
                out_pt = torch.permute(out_pt, (0, 2, 3, 4, 1)).numpy(force=True)

                self.assertEqual(out_pt.shape, out_mx.shape)
                self.assertTrue(np.allclose(out_pt, out_mx, atol=atol))

        for dtype in ("float32",):
            for N, C, OC in (
                (1, 1, 1),
                (1, 6, 1),
                (1, 1, 6),
                (4, 16, 32),
            ):
                for idim, kdim, stride, padding in (
                    ((1, 1, 1), (1, 1, 1), (1, 1, 1), (0, 0, 0)),
                    ((3, 3, 3), (3, 1, 1), (1, 1, 1), (0, 0, 0)),
                    ((31, 31, 31), (5, 5, 5), (5, 5, 5), (2, 2, 2)),
                ):
                    run_conv3D(N, C, OC, idim, kdim, stride, padding, dtype=dtype)

            N, C, OC = (2, 4, 4)
            idim, kdim, stride, padding = (6, 6, 6), (3, 1, 1), (1, 1, 1), (0, 0, 0)
            run_conv3D(
                N, C, OC, idim, kdim, stride, padding, dilation=(2, 2, 2), dtype=dtype
            )

    def test_conv_3D_output_reshape_transpose(self):
        # A dense output with no contiguity flags must stay correct after a
        # reshape and transpose.
        x = mx.random.normal((2, 12, 15, 18, 2))
        w = mx.random.normal((240, 4, 5, 6, 2))
        y = mx.conv_general(x, w, stride=(4, 5, 6))
        out = y.reshape(-1, 240).T.reshape(-1)
        expected = np.array(y).reshape(-1, 240).T.reshape(-1)
        self.assertTrue(np.array_equal(out, expected))

    @unittest.skipIf(not has_torch, "requires Torch")
    def test_torch_conv_3D_grad(self):
        def run_conv3D_grad(
            N,
            C,
            OC,
            idim,
            kdim,
            stride,
            padding,
            dilation=(1, 1, 1),
            groups=1,
            dtype="float32",
            atol=1e-5,
        ):
            with self.subTest(
                dtype=dtype,
                N=N,
                C=C,
                O=OC,
                idim=idim,
                kdim=kdim,
                stride=stride,
                padding=padding,
                dilation=dilation,
                groups=groups,
            ):
                np_dtype = getattr(np, dtype)
                np.random.seed(0)
                iD, iH, iW = idim
                kD, kH, kW = kdim
                scale = 1.0 / math.sqrt(kD * kH * kW * C)

                oD = 1 + (
                    (iD + 2 * padding[0] - dilation[0] * (kD - 1) - 1) // stride[0]
                )
                oH = 1 + (
                    (iH + 2 * padding[1] - dilation[1] * (kH - 1) - 1) // stride[1]
                )
                oW = 1 + (
                    (iW + 2 * padding[2] - dilation[2] * (kW - 1) - 1) // stride[2]
                )

                in_np = np.random.normal(0.0, scale, (N, iD, iH, iW, C)).astype(
                    np_dtype
                )
                wt_np = np.random.normal(0.0, scale, (OC, kD, kH, kW, C)).astype(
                    np_dtype
                )
                ct_np = np.random.normal(0.0, scale, (N, oD, oH, oW, OC)).astype(
                    np_dtype
                )

                in_mx, wt_mx, ct_mx = map(mx.array, (in_np, wt_np, ct_np))
                in_pt, wt_pt, ct_pt = map(
                    lambda x: torch.from_numpy(x.transpose(0, 4, 1, 2, 3)).to("cpu"),
                    (in_np, wt_np, ct_np),
                )

                def f(a, b):
                    return mx.conv3d(
                        a,
                        b,
                        stride=stride,
                        padding=padding,
                        dilation=dilation,
                        groups=groups,
                    )

                _, outs_mx = mx.vjp(
                    f,
                    [in_mx, wt_mx],
                    [ct_mx],
                )
                pt_grad_in = F.grad.conv3d_input(
                    in_pt.shape,
                    wt_pt,
                    ct_pt,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                )
                pt_grad_wt = F.grad.conv3d_weight(
                    in_pt,
                    wt_pt.shape,
                    ct_pt,
                    stride=stride,
                    padding=padding,
                    dilation=dilation,
                    groups=groups,
                )
                pt_grad_in = torch.permute(pt_grad_in, (0, 2, 3, 4, 1)).numpy()
                pt_grad_wt = torch.permute(pt_grad_wt, (0, 2, 3, 4, 1)).numpy()

                mx_grad_in, mx_grad_wt = outs_mx

                self.assertEqual(pt_grad_in.shape, mx_grad_in.shape)
                self.assertEqual(in_mx.shape, mx_grad_in.shape)
                self.assertTrue(np.allclose(pt_grad_in, mx_grad_in, atol=atol))

                self.assertEqual(pt_grad_wt.shape, mx_grad_wt.shape)
                self.assertEqual(wt_mx.shape, mx_grad_wt.shape)
                self.assertTrue(np.allclose(pt_grad_wt, mx_grad_wt, atol=atol))

        for dtype in ("float32",):
            for N, C, OC in ((1, 1, 1), (1, 6, 1), (1, 1, 6), (4, 16, 32), (4, 8, 16)):
                for idim, kdim, stride, padding, dilation in (
                    ((1, 1, 1), (1, 1, 1), (1, 1, 1), (0, 0, 0), (1, 1, 1)),
                    ((3, 3, 3), (3, 1, 1), (1, 1, 1), (0, 0, 0), (1, 1, 1)),
                    ((15, 15, 15), (5, 5, 5), (5, 5, 5), (2, 2, 2), (1, 1, 1)),
                    ((16, 16, 16), (3, 3, 3), (2, 2, 2), (1, 1, 1), (1, 1, 1)),
                    ((15, 15, 15), (5, 5, 5), (5, 5, 5), (2, 2, 2), (3, 2, 2)),
                    ((16, 16, 16), (3, 3, 3), (2, 2, 2), (1, 1, 1), (3, 2, 2)),
                ):
                    run_conv3D_grad(
                        N, C, OC, idim, kdim, stride, padding, dilation, dtype=dtype
                    )

    def __conv_general_test(
        self,
        in_shape,
        wt_shape,
        stride=1,
        padding=0,
        kernel_dilation=1,
        input_dilation=1,
        groups=1,
        flip=False,
        np_dtype=np.float32,
        atol=1e-5,
    ):
        with self.subTest(
            in_shape=in_shape,
            wt_shape=wt_shape,
            stride=stride,
            padding=padding,
            kernel_dilation=kernel_dilation,
            input_dilation=input_dilation,
            groups=groups,
            flip=flip,
            np_dtype=np_dtype,
        ):
            np.random.seed(0)
            scale = 1.0 / math.sqrt(np.prod(wt_shape[1:]))
            scale = min(0.3, scale)
            in_np = np.random.normal(0, scale, in_shape).astype(np_dtype)
            wt_np = np.random.normal(0, scale, wt_shape).astype(np_dtype)

            in_mx, wt_mx = map(mx.array, (in_np, wt_np))

            in_pt, wt_pt = map(
                lambda x: torch.from_numpy(np.moveaxis(x, -1, 1)).to("cpu"),
                (in_np, wt_np),
            )

            out_mx = mx.conv_general(
                in_mx,
                wt_mx,
                stride=stride,
                padding=padding,
                kernel_dilation=kernel_dilation,
                input_dilation=input_dilation,
                groups=groups,
                flip=flip,
            )

            def conv_general_pt(
                inp, wt, stride, padding, kernel_dilation, input_dilation, groups, flip
            ):
                C = inp.size()[1]
                ndim = inp.ndim - 2

                def map_ints(x):
                    return [x] * ndim if isinstance(x, int) else x

                stride, padding, kernel_dilation, input_dilation = map(
                    map_ints, (stride, padding, kernel_dilation, input_dilation)
                )

                torch_convt_list = (
                    F.conv_transpose1d,
                    F.conv_transpose2d,
                    F.conv_transpose3d,
                )
                torch_conv_list = (F.conv1d, F.conv2d, F.conv3d)

                conv_f = torch_conv_list[ndim - 1]
                convt_f = torch_convt_list[ndim - 1]

                if flip:
                    wt = torch.flip(wt, tuple(np.arange(2, wt.ndim)))

                if not np.all(input_dilation == 1):
                    ones = torch.ones(
                        [C]
                        + [
                            1,
                        ]
                        * (ndim + 1)
                    ).to(inp.dtype)
                    inp = convt_f(inp, ones, stride=input_dilation, groups=C)

                return conv_f(
                    inp,
                    wt,
                    stride=stride,
                    padding=padding,
                    dilation=kernel_dilation,
                    groups=groups,
                )

            out_pt = conv_general_pt(
                in_pt,
                wt_pt,
                stride=stride,
                padding=padding,
                kernel_dilation=kernel_dilation,
                input_dilation=input_dilation,
                groups=groups,
                flip=flip,
            )

            out_pt = np.moveaxis(out_pt.numpy(), 1, -1)

            self.assertEqual(out_mx.shape, out_pt.shape)
            self.assertTrue(np.allclose(out_mx, out_pt, atol=atol))

    @unittest.skipIf(not has_torch, "requires Torch")
    def test_torch_conv_general(self):
        in_shape = (2, 32, 32, 16)
        wt_shape = (32, 5, 5, 16)
        stride = (1, 1)
        padding = (2, 2)
        kernel_dilation = (2, 3)
        input_dilation = (1, 1)
        flip = False

        self.__conv_general_test(
            in_shape,
            wt_shape,
            stride,
            padding,
            kernel_dilation,
            input_dilation,
            flip=flip,
        )

        in_shape = (2, 32, 32, 16)
        wt_shape = (32, 5, 10, 16)
        stride = (2, 3)
        padding = (0, 0)
        kernel_dilation = (3, 2)
        input_dilation = (2, 4)
        flip = False

        self.__conv_general_test(
            in_shape,
            wt_shape,
            stride,
            padding,
            kernel_dilation,
            input_dilation,
            flip=flip,
        )

        in_shape = (2, 32, 32, 16)
        wt_shape = (32, 5, 10, 16)
        stride = (2, 2)
        padding = (3, 2)
        kernel_dilation = (3, 2)
        input_dilation = (2, 4)
        flip = False

        self.__conv_general_test(
            in_shape,
            wt_shape,
            stride,
            padding,
            kernel_dilation,
            input_dilation,
            flip=flip,
        )

        in_shape = (2, 32, 32, 16)
        wt_shape = (32, 5, 10, 16)
        stride = (2, 3)
        padding = (3, 2)
        kernel_dilation = (3, 2)
        input_dilation = (2, 5)
        flip = False

        self.__conv_general_test(
            in_shape,
            wt_shape,
            stride,
            padding,
            kernel_dilation,
            input_dilation,
            flip=flip,
        )

        in_shape = (2, 32, 32, 16)
        wt_shape = (32, 5, 5, 16)
        stride = (2, 3)
        padding = (0, 0)
        kernel_dilation = (3, 1)
        input_dilation = (2, 5)
        flip = True

        self.__conv_general_test(
            in_shape,
            wt_shape,
            stride,
            padding,
            kernel_dilation,
            input_dilation,
            flip=flip,
        )

    def test_conv_general_flip_grad(self):
        for s in (1, 2):
            w = mx.random.normal(shape=(1, 2, 2, 1))
            x = mx.random.normal(shape=(1, 2, 2, 1))

            def conv_t(w):
                return mx.conv_general(
                    x,
                    w,
                    stride=1,
                    padding=(1, 1),
                    kernel_dilation=1,
                    input_dilation=s,
                    flip=True,
                )

            cotan = mx.random.normal(shape=(1, 2 + s, 2 + s, 1))

            dw = mx.vjp(conv_t, (w,), (cotan,))[1][0]

            x = x.squeeze()
            cotan = cotan.squeeze()
            dw = dw.squeeze()

            dw00 = (cotan[:-1:s, :-1:s] * x).sum()
            dw01 = (cotan[:-1:s, 1::s] * x).sum()
            dw10 = (cotan[1::s, :-1:s] * x).sum()
            dw11 = (cotan[1::s, 1::s] * x).sum()
            expected = mx.array([[dw00, dw01], [dw10, dw11]])
            self.assertTrue(mx.allclose(dw, expected, rtol=1e-5, atol=1e-5))

        # Test with input dilation
        inputs = mx.random.normal((1, 14, 14, 2))
        kernel = mx.random.normal((2, 7, 7, 2))

        def conv_flip(kernel):
            return mx.conv_general(
                inputs,
                kernel,
                stride=1,
                padding=([6, 6], [15, 15]),
                kernel_dilation=(1, 1),
                input_dilation=(16, 16),
                groups=1,
                flip=True,
            ).sum()

        def reverse_sequence(xs, axis=0):
            indices = mx.arange(xs.shape[axis] - 1, -1, -1)
            return mx.take(xs, indices, axis=axis)

        def conv_manual_flip(kernel):
            for ax in range(1, kernel.ndim - 1):
                kernel = reverse_sequence(kernel, axis=ax)
            return mx.conv_general(
                inputs,
                kernel,
                stride=1,
                padding=([6, 6], [15, 15]),
                kernel_dilation=(1, 1),
                input_dilation=(16, 16),
                groups=1,
                flip=False,
            ).sum()

        grad = mx.grad(conv_flip)(kernel)
        expected_grad = mx.grad(conv_manual_flip)(kernel)
        self.assertTrue(mx.allclose(grad, expected_grad))

    def test_conv_groups_grad(self):
        def fn(x, w):
            num_groups = x.shape[-1] // w.shape[-1]
            return mx.conv1d(x, w, groups=num_groups)

        def fn_gt(x, w):
            num_groups = x.shape[-1] // w.shape[-1]
            ws = w.reshape(num_groups, -1, *w.shape[1:]).split(num_groups)
            xs = x.reshape(*x.shape[:-1], num_groups, -1).split(num_groups, axis=-2)
            return mx.concatenate(
                [mx.conv_general(x.squeeze(-2), w.squeeze(0)) for x, w in zip(xs, ws)],
                axis=-1,
            )

        mx.random.seed(3)

        w = mx.random.normal(shape=(2, 3, 1))
        x = mx.random.normal(shape=(1, 5, 2))
        cotans = (mx.ones(shape=(1, 3, 2)),)
        grads = mx.vjp(fn, (x, w), cotans)[1]
        expected = mx.vjp(fn_gt, (x, w), cotans)[1]
        self.assertTrue(mx.allclose(expected[0], grads[0]))
        self.assertTrue(mx.allclose(expected[1], grads[1]))

        w = mx.random.normal(shape=(2, 3, 2))
        x = mx.random.normal(shape=(1, 5, 4))
        cotans = (mx.ones(shape=(1, 3, 2)),)
        grads = mx.vjp(fn, (x, w), cotans)[1]
        expected = mx.vjp(fn_gt, (x, w), cotans)[1]
        self.assertTrue(mx.allclose(expected[0], grads[0]))
        self.assertTrue(mx.allclose(expected[1], grads[1]))

        w = mx.random.normal(shape=(6, 3, 2))
        x = mx.random.normal(shape=(1, 5, 4))
        cotans = (mx.ones(shape=(1, 3, 6)),)
        grads = mx.vjp(fn, (x, w), cotans)[1]
        expected = mx.vjp(fn_gt, (x, w), cotans)[1]
        self.assertTrue(mx.allclose(expected[0], grads[0]))
        self.assertTrue(mx.allclose(expected[1], grads[1]))

        # Test 2D
        w = mx.random.normal(shape=(2, 3, 3, 1))
        x = mx.random.normal(shape=(1, 5, 5, 2))
        cotans = (mx.ones(shape=(1, 3, 3, 2)),)
        grads = mx.vjp(fn, (x, w), cotans)[1]
        expected = mx.vjp(fn_gt, (x, w), cotans)[1]
        self.assertTrue(mx.allclose(expected[0], grads[0]))
        self.assertTrue(mx.allclose(expected[1], grads[1]))

        # Test with flip
        def fn(x, w):
            num_groups = x.shape[-1] // w.shape[-1]
            return mx.conv_general(x, w, groups=num_groups, flip=True)

        def fn_gt(x, w):
            num_groups = x.shape[-1] // w.shape[-1]
            ws = w.reshape(num_groups, -1, *w.shape[1:]).split(num_groups)
            xs = x.reshape(*x.shape[:-1], num_groups, -1).split(num_groups, axis=-2)
            return mx.concatenate(
                [
                    mx.conv_general(x.squeeze(-2), w.squeeze(0), flip=True)
                    for x, w in zip(xs, ws)
                ],
                axis=-1,
            )

        w = mx.random.normal(shape=(2, 3, 1))
        x = mx.random.normal(shape=(1, 5, 2))
        cotans = (mx.ones(shape=(1, 3, 2)),)
        grads = mx.vjp(fn, (x, w), cotans)[1]
        expected = mx.vjp(fn_gt, (x, w), cotans)[1]
        self.assertTrue(mx.allclose(expected[0], grads[0]))
        self.assertTrue(mx.allclose(expected[1], grads[1]))

        w = mx.random.normal(shape=(2, 3, 2))
        x = mx.random.normal(shape=(1, 5, 4))
        cotans = (mx.ones(shape=(1, 3, 2)),)
        grads = mx.vjp(fn, (x, w), cotans)[1]
        expected = mx.vjp(fn_gt, (x, w), cotans)[1]
        self.assertTrue(mx.allclose(expected[0], grads[0]))
        self.assertTrue(mx.allclose(expected[1], grads[1]))

        # Test 2D
        w = mx.random.normal(shape=(2, 3, 3, 1))
        x = mx.random.normal(shape=(1, 5, 5, 2))
        cotans = (mx.ones(shape=(1, 3, 3, 2)),)
        grads = mx.vjp(fn, (x, w), cotans)[1]
        expected = mx.vjp(fn_gt, (x, w), cotans)[1]
        self.assertTrue(mx.allclose(expected[0], grads[0]))
        self.assertTrue(mx.allclose(expected[1], grads[1]))

    def test_repeated_conv(self):
        x = mx.random.normal((1, 3, 3, 320))
        w = mx.random.normal((320, 3, 3, 320))
        for i in range(8):
            y1 = mx.conv2d(x, w, (1, 1), (1, 1), (1, 1), 1)
            y2 = mx.conv2d(x, w, (1, 1), (1, 1), (1, 1), 1)
            self.assertTrue(mx.allclose(y1, y2))

    @unittest.skipIf(not has_torch, "requires Torch")
    def test_torch_conv_depthwise(self):
        # fmt: off
        shapes = (
            # N,   H,   W,    C   kH,  kW,   O, strides, padding,  groups
            ( 2,  16,  16,   32,   1,   1,  32,  (2, 2),  (1, 1),    32),
            ( 1,  16,  16,   32,   3,   3,  32,  (2, 2),  (1, 1),    32),
            ( 1,  32,  32,   32,   7,   7,  32,  (1, 1),  (3, 3),    32),
            ( 3,  32,  32,   32,   5,   5,  32,  (1, 2),  (0, 0),    32),
            ( 1,  32,  32,   32,   7,   7,  32,  (2, 1),  (1, 3),    32),
            ( 2,  16,  16,   24,   3,   3,  24,  (1, 1),  (1, 1),    24),
            ( 1,  14,  14,   40,   5,   5,  40,  (2, 2),  (2, 2),    40),
            ( 2,   9,   9,    8,   3,   3,   8,  (1, 1),  (1, 1),     8),
        )
        # fmt: on

        dtypes = [np.float32]
        if mx.default_device() == mx.gpu:
            dtypes += [np.float16]

        for N, H, W, C, kH, kW, OC, strides, padding, groups in shapes:
            for dtype in dtypes:
                for flip in [False, True]:
                    Cw = C // groups

                    self.__conv_general_test(
                        (N, H, W, C),
                        (OC, kH, kW, Cw),
                        strides,
                        padding,
                        kernel_dilation=1,
                        input_dilation=1,
                        groups=groups,
                        flip=flip,
                        np_dtype=dtype,
                        atol=2e-5 if dtype == np.float32 else 5e-3,
                    )

    @unittest.skipIf(not has_torch, "requires Torch")
    def test_asymmetric_padding(self):
        inputs = np.random.normal(size=(2, 8, 8, 8, 3)).astype(np.float32)
        kernel = np.random.normal(size=(2, 3, 3, 3, 3)).astype(np.float32)
        strides = (2, 2, 2)

        pt_out = torch.conv3d(
            torch.permute(torch.tensor(inputs), (0, 4, 1, 2, 3)),
            torch.permute(torch.tensor(kernel), (0, 4, 1, 2, 3)),
            stride=strides,
            padding=2,
        )
        pt_out = torch.permute(pt_out, (0, 2, 3, 4, 1))[:, 1:, 1:, 1:, :].numpy()

        mx_out = mx.conv_general(
            mx.array(inputs),
            mx.array(kernel),
            stride=strides,
            padding=([0, 0, 0], [1, 1, 1]),
        )

        self.assertTrue(mx.allclose(mx_out, mx.array(pt_out), atol=1e-3, rtol=1e-3))

        inputs = np.random.normal(size=(2, 10, 10, 3)).astype(np.float32)
        kernel = np.random.normal(size=(2, 2, 2, 3)).astype(np.float32)

        pt_out = torch.conv2d(
            torch.permute(torch.tensor(inputs), (0, 3, 1, 2)),
            torch.permute(torch.tensor(kernel), (0, 3, 1, 2)),
            stride=1,
            padding=(1, 0),
        )
        pt_out = torch.permute(pt_out, (0, 2, 3, 1))[:, 1:].numpy()

        mx_out = mx.conv_general(
            mx.array(inputs),
            mx.array(kernel),
            stride=1,
            padding=([0, 0], [1, 0]),
        )
        self.assertTrue(mx.allclose(mx_out, mx.array(pt_out), atol=1e-3, rtol=1e-3))

    def test_basic_grad_shapes(self):
        def loss_fn(kernel, inputs, strides, groups):
            return mx.sum(
                mx.conv_general(
                    inputs,
                    kernel,
                    stride=strides,
                    groups=groups,
                )
            )

        for in_shape, k_shape, strides, groups in [
            ((3, 5, 4), (6, 2, 2), (2,), 2),
            ((3, 5, 4), (24, 2, 1), (2,), 4),
            ((3, 5, 5, 4), (6, 2, 2, 2), (2, 1), 2),
            ((3, 5, 5, 4), (24, 2, 2, 1), (2, 2), 4),
        ]:
            grads = mx.grad(loss_fn)(
                mx.zeros(k_shape), mx.zeros(in_shape), strides, groups
            )
            self.assertEqual(grads.shape, k_shape)

    def test_padding_input_grad(self):
        def conv_loss(x, w, stride, padding):
            out = mx.conv_general(x, w, stride=stride, padding=padding)
            return mx.sum(out * out)

        def padded_loss(x, w, stride, padding):
            lo, hi = padding
            pad_width = [(0, 0)] + list(zip(lo, hi)) + [(0, 0)]
            out = mx.conv_general(mx.pad(x, pad_width), w, stride=stride)
            return mx.sum(out * out)

        for in_shape, w_shape, stride, padding in [
            ((1, 4, 1), (1, 3, 1), (1,), ([0], [1])),
            ((1, 4, 1), (1, 3, 1), (2,), ([0], [1])),
            ((1, 4, 1), (1, 3, 1), (1,), ([1], [0])),
            ((2, 6, 6, 3), (4, 3, 3, 3), (2, 2), ([0, 1], [1, 2])),
            ((2, 5, 5, 5, 2), (3, 2, 2, 2, 2), (2, 1, 2), ([0, 0, 1], [1, 1, 0])),
            ((1, 4, 1), (1, 2, 1), (1,), ([3], [3])),
            ((1, 4, 1), (1, 2, 1), (1,), ([0], [3])),
            ((1, 4, 1), (1, 2, 1), (2,), ([3], [0])),
            ((2, 5, 6, 3), (4, 2, 3, 3), (1, 2), ([4, 0], [1, 5])),
        ]:
            x = mx.random.normal(in_shape)
            w = mx.random.normal(w_shape)
            expected = mx.grad(padded_loss)(x, w, stride, padding)
            grad = mx.grad(conv_loss)(x, w, stride, padding)
            self.assertEqual(grad.shape, x.shape)
            self.assertTrue(mx.allclose(grad, expected, atol=1e-4, rtol=1e-4))

    @unittest.skipIf(mx.metal.is_available(), "FIXME Flaky in Metal")
    def test_input_dilation_grad(self):
        def dilate(x, dilation):
            shape = [(n - 1) * d + 1 for n, d in zip(x.shape[1:-1], dilation)]
            idx = (slice(None),) + tuple(slice(None, None, d) for d in dilation)
            return mx.zeros([x.shape[0], *shape, x.shape[-1]]).at[idx].add(x)

        def conv_loss(x, w, stride, padding, dilation):
            out = mx.conv_general(
                x, w, stride=stride, padding=padding, input_dilation=dilation
            )
            return mx.sum(out * out)

        def dilated_loss(x, w, stride, padding, dilation):
            out = mx.conv_general(
                dilate(x, dilation), w, stride=stride, padding=padding
            )
            return mx.sum(out * out)

        for in_shape, w_shape, stride, padding, dilation in [
            ((1, 5, 1), (1, 1, 1), (1,), ([0], [1]), (2,)),
            ((1, 5, 1), (1, 1, 1), (1,), ([1], [0]), (2,)),
            ((1, 5, 1), (1, 2, 1), (2,), ([0], [0]), (2,)),
            ((1, 5, 1), (1, 3, 1), (2,), ([1], [0]), (3,)),
            ((1, 6, 2), (3, 2, 2), (1,), ([4], [3]), (3,)),
            ((1, 3, 1), (1, 1, 1), (2,), ([2], [1]), (2,)),
            ((1, 3, 1), (1, 3, 1), (3,), ([0], [0]), (2,)),
            ((2, 5, 4, 3), (4, 2, 3, 3), (2, 1), ([1, 0], [0, 2]), (2, 3)),
            (
                (1, 3, 4, 3, 2),
                (2, 2, 2, 2, 2),
                (1, 2, 1),
                ([0, 1, 0], [1, 0, 2]),
                (2, 2, 3),
            ),
        ]:
            x = mx.random.normal(in_shape)
            w = mx.random.normal(w_shape)
            args = (stride, padding, dilation)
            out = mx.conv_general(
                x, w, stride=stride, padding=padding, input_dilation=dilation
            )
            expected = mx.conv_general(
                dilate(x, dilation), w, stride=stride, padding=padding
            )
            self.assertEqual(out.shape, expected.shape)
            self.assertTrue(mx.allclose(out, expected, atol=1e-4, rtol=1e-4))
            expected = mx.grad(dilated_loss, argnums=(0, 1))(x, w, *args)
            grads = mx.grad(conv_loss, argnums=(0, 1))(x, w, *args)
            for grad, exp in zip(grads, expected):
                self.assertEqual(grad.shape, exp.shape)
                self.assertTrue(mx.allclose(grad, exp, atol=1e-4, rtol=1e-4))

    @unittest.skipIf(mx.cuda.is_available() and "CI" in os.environ, "flaky in CI")
    def test_conv_1d_with_2d(self):
        x = mx.random.uniform(shape=(2, 10, 16))
        y = mx.random.normal(shape=(16, 3, 16))

        out = mx.conv1d(x, y, padding=1)
        out_2d = mx.conv2d(
            mx.expand_dims(x, axis=2), mx.expand_dims(y, axis=2), padding=(1, 0)
        )

        self.assertTrue(mx.allclose(out, out_2d.squeeze(2)))

        x = mx.random.uniform(shape=(2, 10, 4))
        y = mx.random.normal(shape=(4, 3, 4))

        out = mx.conv1d(x, y, padding=1)
        out_2d = mx.conv2d(
            mx.expand_dims(x, axis=2), mx.expand_dims(y, axis=2), padding=(1, 0)
        )

        self.assertTrue(mx.allclose(out, out_2d.squeeze(2)))

    def test_conv2d_unaligned_channels(self):
        x = mx.random.uniform(shape=(2, 16, 16, 21))
        w = mx.random.uniform(shape=(32, 3, 3, 21))
        y = mx.conv2d(x, w, stream=mx.cpu)
        y_hat = mx.conv2d(x, w)
        self.assertTrue(mx.allclose(y, y_hat))

        x = mx.random.uniform(shape=(2, 16, 16, 21))
        w = mx.random.uniform(shape=(21, 3, 3, 21))
        y = mx.conv2d(x, w, stream=mx.cpu)
        y_hat = mx.conv2d(x, w)
        self.assertTrue(mx.allclose(y, y_hat))

        x = mx.random.uniform(shape=(2, 16, 16, 24))
        w = mx.random.uniform(shape=(32, 5, 5, 24))
        y = mx.conv2d(x, w, padding=2, stream=mx.cpu)
        y_hat = mx.conv2d(x, w, padding=2)
        self.assertTrue(mx.allclose(y, y_hat))

        x = mx.random.uniform(shape=(2, 16, 16, 24))
        w = mx.random.uniform(shape=(32, 3, 3, 24))
        y = mx.conv_transpose2d(x, w, stream=mx.cpu)
        y_hat = mx.conv_transpose2d(x, w)
        self.assertTrue(mx.allclose(y, y_hat))

    def __assert_gpu_matches_cpu(self, f, *args, **kwargs):
        out_gpu = f(*args, **kwargs, stream=mx.gpu)
        out_cpu = f(*args, **kwargs, stream=mx.cpu)
        self.assertEqual(out_gpu.shape, out_cpu.shape)
        atol = 1e-4 if args[0].dtype == mx.float32 else 5e-3
        self.assertTrue(
            mx.allclose(
                out_gpu.astype(mx.float32), out_cpu.astype(mx.float32), atol=atol
            )
        )

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_conv_grouped_c_per_group_8(self):
        # fmt: off
        shapes_2d = (
            # N,   H,   W, groups, O_per_group, k, stride, padding, dilation
            ( 2,  14,  14,      2,           8, 3,      1,       1,        1),
            ( 2,  13,   9,     16,          16, 3,      2,       1,        1),
            ( 1,   7,   7,     32,           8, 3,      1,       1,        1),
            ( 2,  14,  14,     32,          16, 3,      2,       1,        1),
            ( 2,  14,  14,     16,           8, 5,      1,       2,        1),
            ( 2,  14,  14,     16,           8, 3,      1,       2,        2),
            ( 2,  14,  14,      8,          32, 3,      1,       1,        1),
            ( 2,  14,  14,      8,          64, 3,      1,       1,        1),
            ( 1,  33,  31,      4,           8, 3,      2,       0,        1),
            ( 1,   9,   9,      1,           8, 3,      1,       1,        1),
        )
        shapes_1d = (
            # N,   L, groups, O_per_group, k, stride, padding
            ( 2,  64,      2,           8, 3,      1,       1),
            ( 2,  63,     16,          16, 3,      2,       1),
            ( 1, 100,     32,           8, 5,      1,       2),
            ( 2,  64,     32,          16, 3,      2,       0),
        )
        # fmt: on

        for dtype in (mx.float32, mx.float16):
            for N, H, W, groups, opg, k, stride, padding, dilation in shapes_2d:
                C, OC = 8 * groups, opg * groups
                for flip in (False, True):
                    x = mx.random.normal((N, H, W, C)).astype(dtype)
                    w = (0.2 * mx.random.normal((OC, k, k, 8))).astype(dtype)
                    with self.subTest(
                        dtype=dtype,
                        in_shape=x.shape,
                        wt_shape=w.shape,
                        groups=groups,
                        stride=stride,
                        padding=padding,
                        dilation=dilation,
                        flip=flip,
                    ):
                        self.__assert_gpu_matches_cpu(
                            mx.conv_general,
                            x,
                            w,
                            stride=stride,
                            padding=padding,
                            kernel_dilation=dilation,
                            groups=groups,
                            flip=flip,
                        )

            for N, L, groups, opg, k, stride, padding in shapes_1d:
                C, OC = 8 * groups, opg * groups
                x = mx.random.normal((N, L, C)).astype(dtype)
                w = (0.2 * mx.random.normal((OC, k, 8))).astype(dtype)
                with self.subTest(dtype=dtype, in_shape=x.shape, wt_shape=w.shape):
                    self.__assert_gpu_matches_cpu(
                        mx.conv1d,
                        x,
                        w,
                        stride=stride,
                        padding=padding,
                        groups=groups,
                    )

        # Non-contiguous input and weight go through a contiguous copy
        x = mx.random.normal((2, 128, 14, 14)).transpose(0, 2, 3, 1)
        w = 0.2 * mx.random.normal((3, 3, 8, 256)).transpose(3, 0, 1, 2)
        self.__assert_gpu_matches_cpu(mx.conv2d, x, w, padding=1, groups=16)

        # Gradients with respect to the input and the weight
        def vjp(f, x, w, stream):
            out, grads = mx.vjp(
                lambda a, b: f(a, b, stream=stream),
                [x, w],
                [mx.ones(f(x, w, stream=mx.cpu).shape)],
            )
            return grads

        x = mx.random.normal((2, 14, 14, 128))
        w = 0.2 * mx.random.normal((256, 3, 3, 8))

        def f(a, b, stream):
            return mx.conv2d(a, b, stride=2, padding=1, groups=16, stream=stream)

        for g_gpu, g_cpu in zip(vjp(f, x, w, mx.gpu), vjp(f, x, w, mx.cpu)):
            self.assertTrue(mx.allclose(g_gpu, g_cpu, atol=1e-4))

        x = mx.random.normal((2, 64, 128))
        w = 0.2 * mx.random.normal((128, 3, 8))

        def f(a, b, stream):
            return mx.conv1d(a, b, padding=1, groups=16, stream=stream)

        for g_gpu, g_cpu in zip(vjp(f, x, w, mx.gpu), vjp(f, x, w, mx.cpu)):
            self.assertTrue(mx.allclose(g_gpu, g_cpu, atol=1e-4))

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_conv_depthwise_c_multiple_of_8(self):
        # fmt: off
        shapes = (
            # N,   H,   W,   C,  k, stride, padding
            ( 2,  16,  16,  24,  3,      1,       1),
            ( 2,  17,  15,  24,  3,      2,       1),
            ( 1,  14,  14,  40,  5,      1,       2),
            ( 1,  14,  14,  40,  5,      2,       2),
            ( 2,   9,   9,   8,  3,      1,       1),
            ( 1,  12,  12,  56,  7,      1,       3),
        )
        # fmt: on

        for dtype in (mx.float32, mx.float16):
            for N, H, W, C, k, stride, padding in shapes:
                for flip in (False, True):
                    x = mx.random.normal((N, H, W, C)).astype(dtype)
                    w = (0.2 * mx.random.normal((C, k, k, 1))).astype(dtype)
                    with self.subTest(
                        dtype=dtype,
                        in_shape=x.shape,
                        wt_shape=w.shape,
                        stride=stride,
                        padding=padding,
                        flip=flip,
                    ):
                        self.__assert_gpu_matches_cpu(
                            mx.conv_general,
                            x,
                            w,
                            stride=stride,
                            padding=padding,
                            groups=C,
                            flip=flip,
                        )

            # conv1d depthwise with padding and flip, stride and dilation
            # fmt: off
            shapes_1d = (
                # L,   C,  k, stride, dilation, padding, flip
                ( 64,  24,  3,      1,        1,  (1, 1), False),
                ( 64,  40,  5,      2,        1,  (2, 2), False),
                ( 64, 100,  4,      1,        1,  (3, 0),  True),
                ( 64, 100,  4,      1,        1,  (0, 3), False),
                ( 33,  16,  8,      1,        1,  (7, 2),  True),
                (129,  64, 31,      1,        1, (15, 15), False),
                (  5,   8,  9,      1,        1,  (8, 8),  True),
                ( 10,   8,  3,      1,        1, (12, 12), False),
                ( 40,  64,  5,      1,        2,  (2, 2), False),
            )
            # fmt: on
            for L, C, k, stride, dilation, padding, flip in shapes_1d:
                x = mx.random.normal((2, L, C)).astype(dtype)
                w = (0.2 * mx.random.normal((C, k, 1))).astype(dtype)
                with self.subTest(
                    dtype=dtype, in_shape=x.shape, k=k, padding=padding, flip=flip
                ):
                    self.__assert_gpu_matches_cpu(
                        mx.conv_general,
                        x,
                        w,
                        stride=stride,
                        padding=([padding[0]], [padding[1]]),
                        kernel_dilation=dilation,
                        groups=C,
                        flip=flip,
                    )

        # Gradients with respect to the input and the weight
        for C, k, stride in ((24, 3, 1), (40, 5, 2)):
            x = mx.random.normal((2, 16, 16, C))
            w = 0.2 * mx.random.normal((C, k, k, 1))

            def f(a, b, stream):
                return mx.conv2d(
                    a, b, stride=stride, padding=k // 2, groups=C, stream=stream
                )

            cotan = mx.ones(f(x, w, mx.cpu).shape)
            _, grads_gpu = mx.vjp(lambda a, b: f(a, b, mx.gpu), [x, w], [cotan])
            _, grads_cpu = mx.vjp(lambda a, b: f(a, b, mx.cpu), [x, w], [cotan])
            for g_gpu, g_cpu in zip(grads_gpu, grads_cpu):
                self.assertTrue(mx.allclose(g_gpu, g_cpu, atol=1e-4))

        # conv1d gradients, N = 1 uses the depthwise kernel for the weight
        for N, k, padding, flip in (
            (2, 4, (0, 0), False),
            (2, 4, (2, 2), False),
            (2, 9, (4, 4), False),
            (2, 3, (5, 5), False),
            (1, 4, (0, 3), False),
            (1, 9, (4, 4), True),
            (2, 3, (4, 0), True),
        ):
            x = mx.random.normal((N, 50, 32))
            w = mx.random.normal((32, k, 1))

            def f(a, b, stream):
                pad = ([padding[0]], [padding[1]])
                return mx.conv_general(
                    a, b, padding=pad, groups=32, flip=flip, stream=stream
                )

            cotan = mx.random.normal(f(x, w, mx.cpu).shape)
            _, grads_gpu = mx.vjp(lambda a, b: f(a, b, mx.gpu), [x, w], [cotan])
            _, grads_cpu = mx.vjp(lambda a, b: f(a, b, mx.cpu), [x, w], [cotan])
            for g_gpu, g_cpu in zip(grads_gpu, grads_cpu):
                self.assertTrue(mx.allclose(g_gpu, g_cpu, atol=1e-4))

        # Right padding must not read past the end of the input
        L, C, k = 16, 8, 4
        storage = mx.concatenate([mx.ones(2 * L * C), mx.full((k * C,), float("nan"))])
        x = storage[: 2 * L * C].reshape(2, L, C)
        y = mx.conv_general(x, mx.ones((C, k, 1)), padding=([0], [k - 1]), groups=C)
        expected = mx.array([min(k, L - t) for t in range(L)], dtype=mx.float32)
        self.assertEqualArray(y, mx.broadcast_to(expected[:, None], y.shape))

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_conv2d_winograd_batch_tiling(self):
        # Use envs to test tiling without allocating large buffers.
        tile_key = "MLX_CONV_WINOGRAD_TILE_BATCH"
        ws_key = "MLX_CONV_WINOGRAD_WORKING_SET"

        # Winograd needs 3x3 stride-1, channels in multiples of 32,
        # C + O >= 256 and N * iH * iW >= 4096.
        cases = (
            ((8, 48, 48, 64), (192, 3, 3, 64)),
            ((5, 52, 44, 128), (128, 3, 3, 128)),
            ((4, 48, 48, 192), (96, 3, 3, 192)),
        )

        def run(x, w, env={}):
            with mx.config.scoped_update(**env):
                y = mx.conv2d(x, w, padding=1)
                mx.eval(y)
                return np.array(y)

        for in_shape, wt_shape in cases:
            np.random.seed(0)
            x = mx.array(np.random.normal(size=in_shape).astype(np.float32))
            # Small weights keep the output near unit scale.
            w = mx.array((np.random.normal(size=wt_shape) * 0.05).astype(np.float32))
            b = mx.zeros((wt_shape[0],))
            mx.eval(x, w, b)
            cpu_ref = np.array(mx.conv2d(x, w, padding=1, stream=mx.cpu))

            untiled = run(x, w)
            self.assertGreater(np.abs(untiled).max(), 0)
            self.assertTrue(np.allclose(untiled, cpu_ref, atol=1e-3))

            # Tiled winograd keeps the same per-element reduction order,
            # so it is bit-identical to untiled; the implicit gemm
            # fallback never is. Exact equality pins each run to its path.
            # 3 divides none of the batches, so it also covers a short
            # final tile.
            for tile in (1, 3):
                with self.subTest(in_shape=in_shape, tile=tile):
                    tiled = run(x, w, {tile_key: tile})
                    self.assertTrue(np.array_equal(untiled, tiled))

                    # A consumer op checks the output is fenced across
                    # command encoders.
                    with mx.config.scoped_update(MLX_CONV_WINOGRAD_TILE_BATCH=tile):
                        fused = mx.conv2d(x, w, padding=1) + b
                        mx.eval(fused)
                    self.assertTrue(np.allclose(untiled, fused, atol=1e-4))

            # Budget for ~2 batch elements so the selector itself must
            # tile; mirrors the winograd_batch_step arithmetic.
            n, iH, iW, C = in_shape
            OC = wt_shape[0]
            pH = 6 * ((iH + 2 - 2 + 5) // 6) + 2
            pW = 6 * ((iW + 2 - 2 + 5) // 6) + 2
            per_n = (
                pH * pW * C * 4 + 64 * ((iH + 5) // 6) * ((iW + 5) // 6) * (C + OC) * 4
            )
            used = (n * iH * iW * (C + OC) + 64 * C * OC) * 4
            with self.subTest(in_shape=in_shape, budget="tiled"):
                budget = int((used + 5 * per_n // 2) / 0.75)
                tiled = run(x, w, {ws_key: budget})
                self.assertTrue(np.array_equal(untiled, tiled))

            # Too small for even one batch element: must fall back.
            with self.subTest(in_shape=in_shape, budget="infeasible"):
                fallback = run(x, w, {ws_key: 1})
                self.assertFalse(np.array_equal(untiled, fallback))
                self.assertTrue(np.allclose(fallback, cpu_ref, atol=1e-3))

            # A forced tile is capped by the budget, so this must still
            # fall back.
            with self.subTest(in_shape=in_shape, budget="forced+infeasible"):
                capped = run(x, w, {ws_key: 1, tile_key: 1})
                self.assertFalse(np.array_equal(untiled, capped))
                self.assertTrue(np.allclose(capped, cpu_ref, atol=1e-3))

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_conv2d_winograd_disable(self):
        # N * iH * iW >= 4096 selects Winograd only from a batch of 3.
        np.random.seed(0)
        x = mx.array(np.random.normal(size=(1, 40, 40, 128)).astype(np.float32))
        w = mx.array(
            (np.random.normal(size=(128, 3, 3, 128)) * 0.05).astype(np.float32)
        )
        xb = mx.repeat(x, 3, axis=0)

        single = np.array(mx.conv2d(x, w, padding=1))
        winograd = np.array(mx.conv2d(xb, w, padding=1))
        self.assertFalse(np.array_equal(winograd[0], single[0]))

        with mx.config.scoped_update(MLX_CONV_WINOGRAD=0):
            gemm = np.array(mx.conv2d(xb, w, padding=1))
        for i in range(3):
            self.assertTrue(np.array_equal(gemm[i], single[0]))

    def test_conv2d_large_filter_small_channels(self):
        x = mx.random.normal(shape=(1, 181, 181, 1))
        w = mx.random.normal(shape=(1, 182, 182, 1))
        y = mx.conv2d(x, w, (1, 1), (1, 1), stream=mx.cpu)
        y_hat = mx.conv2d(x, w, (1, 1), (1, 1))
        self.assertTrue(mx.allclose(y, y_hat, rtol=1e-3, atol=1e-3))

    def test_conv_3D_small_kd_decomposition(self):
        # Exercises the small kernel-depth 3D -> KD x 2D decomposition (#3625):
        # N=1, small KD, depth stride/dilation 1, no depth padding, mod16 channels.
        # Validated against the CPU reference, which uses a different code path.
        for T, H, W, Cin, Cout, kd, kh, kw in [
            (5, 16, 16, 32, 32, 3, 3, 3),  # canonical 3x3x3 (2D hits Winograd)
            (4, 12, 10, 16, 48, 3, 3, 3),  # Cout != Cin
            (6, 14, 14, 32, 32, 1, 3, 3),  # KD = 1
            (5, 12, 12, 16, 16, 5, 1, 1),  # larger KD, 1x1 spatial
            (4, 10, 10, 32, 16, 2, 3, 3),  # KD = 2
        ]:
            x = mx.random.normal((1, T, H, W, Cin))
            w = mx.random.normal((Cout, kd, kh, kw, Cin))
            # flip mirrors every kernel axis, including the decomposed depth
            for flip in (False, True):
                y_gpu = mx.conv_general(x, w, stride=(1, 1, 1), flip=flip)
                y_cpu = mx.conv_general(
                    x, w, stride=(1, 1, 1), flip=flip, stream=mx.cpu
                )
                mx.eval(y_gpu, y_cpu)
                self.assertTrue(
                    mx.allclose(y_gpu, y_cpu, rtol=1e-4, atol=1e-4),
                    f"3D small-kd mismatch T{T} H{H} W{W} "
                    f"C{Cin}->{Cout} k{kd}{kh}{kw} flip={flip}",
                )

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_conv_3D_small_kd_stride_and_padding(self):
        mx.random.seed(0)

        cases = [
            # (T, H, W, Cin, Cout, kdim, stride, padding)
            # Temporal stride > 1 without padding
            (7, 12, 12, 16, 32, (3, 3, 3), (2, 1, 1), (0, 0, 0)),
            (8, 14, 14, 32, 32, (3, 3, 3), (2, 2, 2), (0, 0, 0)),
            (9, 10, 10, 16, 16, (3, 3, 3), (3, 1, 1), (0, 0, 0)),
            # Temporal padding > 0 with stride 1
            (5, 16, 16, 32, 32, (3, 3, 3), (1, 1, 1), (1, 1, 1)),
            (5, 12, 12, 16, 32, (3, 3, 3), (1, 1, 1), (2, 1, 1)),
            (4, 10, 10, 16, 16, (3, 1, 1), (1, 1, 1), (3, 0, 0)),
            # Asymmetric causal temporal padding (pad_lo=2, pad_hi=0)
            (5, 16, 16, 32, 32, (3, 3, 3), (1, 1, 1), ([2, 1, 1], [0, 1, 1])),
            # Combined temporal stride > 1 and padding > 0
            (7, 16, 16, 32, 32, (3, 3, 3), (2, 1, 1), (1, 1, 1)),
            (9, 16, 16, 32, 48, (3, 3, 3), (2, 2, 2), (1, 1, 1)),
            (8, 12, 12, 16, 32, (3, 3, 3), (3, 1, 1), (2, 1, 1)),
            (7, 14, 14, 32, 32, (3, 3, 3), (2, 1, 1), ([2, 1, 1], [0, 1, 1])),
            # T=1 keyframes
            (1, 64, 64, 32, 32, (3, 3, 3), (1, 1, 1), (1, 1, 1)),
            (1, 64, 64, 32, 32, (3, 3, 3), (1, 1, 1), (2, 1, 1)),
            (1, 64, 64, 32, 32, (3, 3, 3), (1, 1, 1), ([2, 1, 1], [0, 1, 1])),
            # Edge cases: KD=1, KD=5, KD=7, OD=1, partially OOB taps
            (6, 12, 12, 32, 16, (1, 3, 3), (2, 1, 1), (1, 1, 1)),
            (6, 10, 10, 16, 32, (5, 3, 3), (2, 1, 1), (2, 1, 1)),
            (8, 8, 8, 16, 16, (7, 1, 1), (2, 1, 1), (3, 0, 0)),
            (2, 10, 10, 16, 16, (3, 3, 3), (3, 1, 1), (1, 1, 1)),
            (2, 8, 8, 16, 16, (5, 1, 1), (3, 1, 1), (3, 0, 0)),
        ]

        for dtype, atol, rtol in (
            (mx.float32, 1e-4, 1e-4),
            (mx.float16, 2e-2, 2e-2),
            (mx.bfloat16, 8e-2, 8e-2),
        ):
            for T, H, W, Cin, Cout, kdim, stride, padding in cases:
                kd, kh, kw = kdim
                scale = 1.0 / math.sqrt(kd * kh * kw * Cin)
                x = mx.random.normal((1, T, H, W, Cin)).astype(dtype)
                w = (mx.random.normal((Cout, kd, kh, kw, Cin)) * scale).astype(dtype)
                flips = (False, True) if dtype == mx.float32 else (False,)
                for flip in flips:
                    with self.subTest(
                        dtype=dtype,
                        shape=(T, H, W, Cin, Cout),
                        kdim=kdim,
                        stride=stride,
                        padding=padding,
                        flip=flip,
                    ):
                        y_gpu = mx.conv_general(
                            x, w, stride=stride, padding=padding, flip=flip
                        )
                        y_cpu = mx.conv_general(
                            x,
                            w,
                            stride=stride,
                            padding=padding,
                            flip=flip,
                            stream=mx.cpu,
                        )
                        mx.eval(y_gpu, y_cpu)
                        self.assertEqual(y_gpu.shape, y_cpu.shape)
                        self.assertTrue(
                            mx.allclose(
                                y_gpu.astype(mx.float32),
                                y_cpu.astype(mx.float32),
                                rtol=rtol,
                                atol=atol,
                            )
                        )

        # Winograd-sized 3D shapes (C=O=128, 3x3 spatial): verify T=1 keyframes
        # match single-tap 2D Winograd bit-for-bit across all dtypes, strided
        # Winograd matches CPU in float32, and implicit GEMM fallback matches
        # CPU across float32/float16/bfloat16.
        wg_cases = (
            (1, 64, 64, 128, 128, (1, 1, 1), (1, 1, 1), 1),
            (1, 64, 64, 128, 128, (1, 1, 1), ([2, 1, 1], [0, 1, 1]), 2),
            (5, 48, 48, 128, 128, (2, 1, 1), (1, 1, 1), None),
        )
        for dtype, atol, rtol in (
            (mx.float32, 1e-3, 1e-3),
            (mx.float16, 2e-2, 2e-2),
            (mx.bfloat16, 8e-2, 8e-2),
        ):
            for T, H, W, Cin, Cout, stride, padding, single_kd in wg_cases:
                scale = 1.0 / math.sqrt(27 * Cin)
                x = mx.random.normal((1, T, H, W, Cin)).astype(dtype)
                w = (mx.random.normal((Cout, 3, 3, 3, Cin)) * scale).astype(dtype)
                with self.subTest(
                    path="winograd",
                    dtype=dtype,
                    shape=(T, H, W, Cin, Cout),
                    stride=stride,
                    padding=padding,
                ):
                    y_gpu = mx.conv_general(x, w, stride=stride, padding=padding)
                    mx.eval(y_gpu)
                    if single_kd is not None:
                        y_2d = mx.conv2d(x[:, 0], w[:, single_kd], padding=(1, 1))[
                            :, None
                        ]
                        mx.eval(y_2d)
                        self.assertTrue(mx.array_equal(y_gpu, y_2d))
                    if dtype == mx.float32:
                        y_cpu = mx.conv_general(
                            x, w, stride=stride, padding=padding, stream=mx.cpu
                        )
                        mx.eval(y_cpu)
                        self.assertTrue(mx.allclose(y_gpu, y_cpu, rtol=rtol, atol=atol))
                    else:
                        with mx.config.scoped_update(MLX_CONV_WINOGRAD=0):
                            y_ig = mx.conv_general(x, w, stride=stride, padding=padding)
                            mx.eval(y_ig)
                        y_cpu = mx.conv_general(
                            x, w, stride=stride, padding=padding, stream=mx.cpu
                        )
                        mx.eval(y_cpu)
                        self.assertTrue(
                            mx.allclose(
                                y_ig.astype(mx.float32),
                                y_cpu.astype(mx.float32),
                                rtol=rtol,
                                atol=atol,
                            )
                        )

        # Edge case where ALL temporal taps are out-of-bounds -> exact zeros.
        for dtype in (mx.float32, mx.float16, mx.bfloat16):
            x = mx.ones((1, 1, 8, 8, 16), dtype=dtype)
            w = mx.ones((16, 2, 3, 3, 16), dtype=dtype)
            y_gpu = mx.conv3d(x, w, stride=(5, 1, 1), padding=(3, 1, 1))
            y_cpu = mx.conv3d(x, w, stride=(5, 1, 1), padding=(3, 1, 1), stream=mx.cpu)
            mx.eval(y_gpu, y_cpu)
            self.assertEqual(y_gpu.shape, y_cpu.shape)
            self.assertEqual(y_gpu.shape, (1, 2, 8, 8, 16))
            self.assertTrue(mx.array_equal(y_gpu, mx.zeros_like(y_gpu)))
            self.assertTrue(mx.array_equal(y_gpu, y_cpu))

        # Non-zero buffer offsets on contiguous sliced input and weight.
        x_big = mx.random.normal((2, 7, 12, 12, 16))
        w_big = mx.random.normal((32, 3, 3, 3, 16)) * 0.1
        x_slice = x_big[1:2, 1:6]
        w_slice = w_big[16:32]
        y_gpu = mx.conv3d(x_slice, w_slice, stride=(2, 1, 1), padding=(1, 1, 1))
        y_cpu = mx.conv3d(
            x_slice, w_slice, stride=(2, 1, 1), padding=(1, 1, 1), stream=mx.cpu
        )
        mx.eval(y_gpu, y_cpu)
        self.assertTrue(mx.allclose(y_gpu, y_cpu, rtol=1e-4, atol=1e-4))

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_conv_3D_small_kd_depth_tiling(self):
        tile_key = "MLX_CONV_3D_TILE_DEPTH"
        ws_key = "MLX_CONV_3D_WORKING_SET"

        # Cover both Winograd (48x48, C=O=128) and implicit GEMM (16x16, strided)
        cases = (
            # (in_shape, wt_shape, stride, padding, flip, bit_exact)
            (
                (1, 8, 48, 48, 128),
                (128, 3, 3, 3, 128),
                (1, 1, 1),
                (1, 1, 1),
                False,
                True,
            ),
            (
                (1, 9, 48, 48, 128),
                (128, 3, 3, 3, 128),
                (2, 1, 1),
                (1, 1, 1),
                False,
                True,
            ),
            (
                (1, 7, 48, 48, 128),
                (128, 3, 3, 3, 128),
                (1, 1, 1),
                ([2, 1, 1], [0, 1, 1]),
                False,
                True,
            ),
            ((1, 9, 16, 16, 32), (48, 3, 3, 3, 32), (2, 2, 2), (1, 1, 1), False, True),
            ((1, 7, 12, 12, 16), (32, 5, 3, 3, 16), (1, 1, 1), (2, 1, 1), True, True),
            ((1, 2, 10, 10, 16), (16, 3, 1, 1, 16), (1, 1, 1), (3, 0, 0), False, False),
        )

        def run(x, w, stride, padding, flip, env={}):
            with mx.config.scoped_update(**env):
                y = mx.conv_general(x, w, stride=stride, padding=padding, flip=flip)
                mx.eval(y)
                return np.array(y)

        for in_shape, wt_shape, stride, padding, flip, bit_exact in cases:
            np.random.seed(0)
            scale = 1.0 / math.sqrt(np.prod(wt_shape[1:]))
            x = mx.array(np.random.normal(size=in_shape).astype(np.float32))
            w = mx.array((np.random.normal(size=wt_shape) * scale).astype(np.float32))
            b = mx.zeros((wt_shape[0],))
            mx.eval(x, w, b)

            cpu_ref = np.array(
                mx.conv_general(
                    x, w, stride=stride, padding=padding, flip=flip, stream=mx.cpu
                )
            )
            untiled = run(x, w, stride, padding, flip)
            self.assertTrue(np.allclose(untiled, cpu_ref, atol=1e-3, rtol=1e-3))

            for tile in (1, 2, 3):
                with self.subTest(
                    in_shape=in_shape,
                    stride=stride,
                    padding=padding,
                    flip=flip,
                    tile=tile,
                ):
                    tiled = run(x, w, stride, padding, flip, {tile_key: tile})
                    if bit_exact:
                        self.assertTrue(np.array_equal(untiled, tiled))
                    else:
                        self.assertTrue(
                            np.allclose(tiled, cpu_ref, atol=1e-3, rtol=1e-3)
                        )

                    # Verify consumer op sees fenced tiled output.
                    with mx.config.scoped_update(**{tile_key: tile}):
                        fused = (
                            mx.conv_general(
                                x, w, stride=stride, padding=padding, flip=flip
                            )
                            + b
                        )
                        mx.eval(fused)
                    self.assertTrue(np.allclose(untiled, fused, atol=1e-4))

            # Mid-range working set forces the automatic selector itself to
            # tile to ~2 frames while staying on the same 2D path.
            if bit_exact and in_shape[1] >= 7:
                _, iD, iH, iW, C = in_shape
                OC, kD, kH, kW, _ = wt_shape
                oD, oH, oW = untiled.shape[1:4]
                out_frame = oH * oW * OC * 4
                pH = 6 * ((max(iH + 1, oH + 2) - 2 + 5) // 6) + 2
                pW = 6 * ((max(iW + 1, oW + 2) - 2 + 5) // 6) + 2
                tiles_per_n = ((oH + 5) // 6) * ((oW + 5) // 6)
                is_wg = (
                    (not flip)
                    and stride[1] == 1
                    and stride[2] == 1
                    and kH == 3
                    and kW == 3
                    and C % 32 == 0
                    and OC % 32 == 0
                    and (C + OC) >= 256
                )
                per_n = out_frame
                if is_wg:
                    per_n += pH * pW * C * 4 + 64 * tiles_per_n * (C + OC) * 4
                with self.subTest(in_shape=in_shape, budget="auto_tiled"):
                    auto_tiled = run(
                        x, w, stride, padding, flip, {ws_key: int(20 * per_n)}
                    )
                    self.assertTrue(np.array_equal(untiled, auto_tiled))

            # Very small working set forces minimum depth tile and implicit
            # GEMM fallback.
            with self.subTest(in_shape=in_shape, budget="tiny"):
                constrained = run(x, w, stride, padding, flip, {ws_key: 1})
                self.assertTrue(np.allclose(constrained, cpu_ref, atol=1e-3, rtol=1e-3))

            # Verify agreement with direct 3D implicit GEMM fallback.
            with self.subTest(in_shape=in_shape, path="vs_implicit_gemm_3d"):
                ig3d = run(x, w, stride, padding, flip, {"MLX_CONV_3D_SMALL_KD": 0})
                self.assertTrue(np.allclose(untiled, ig3d, atol=1e-3, rtol=1e-3))

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_conv_3D_small_kd_grad(self):
        mx.random.seed(0)
        grad_cases = (
            ((1, 5, 10, 10, 16), (32, 3, 3, 3, 16), (1, 1, 1), (1, 1, 1), False),
            ((1, 7, 10, 10, 16), (32, 3, 3, 3, 16), (2, 1, 1), (1, 1, 1), False),
            ((1, 7, 12, 12, 16), (32, 3, 3, 3, 16), (2, 2, 2), (1, 1, 1), False),
            ((1, 8, 10, 10, 16), (16, 3, 3, 3, 16), (3, 1, 1), (2, 1, 1), False),
            (
                (1, 5, 10, 10, 16),
                (32, 3, 3, 3, 16),
                (1, 1, 1),
                ([2, 1, 1], [0, 1, 1]),
                False,
            ),
            ((1, 7, 10, 10, 16), (16, 3, 3, 3, 16), (2, 1, 1), (1, 1, 1), True),
        )
        for in_shape, wt_shape, stride, padding, flip in grad_cases:
            with self.subTest(
                in_shape=in_shape,
                wt_shape=wt_shape,
                stride=stride,
                padding=padding,
                flip=flip,
            ):
                scale = 1.0 / math.sqrt(np.prod(wt_shape[1:]))
                x = mx.random.normal(in_shape)
                w = mx.random.normal(wt_shape) * scale

                def f(a, b, stream):
                    return mx.conv_general(
                        a,
                        b,
                        stride=stride,
                        padding=padding,
                        flip=flip,
                        stream=stream,
                    )

                out_cpu = f(x, w, mx.cpu)
                cotan = mx.random.normal(out_cpu.shape)
                _, grads_gpu = mx.vjp(lambda a, b: f(a, b, mx.gpu), [x, w], [cotan])
                _, grads_cpu = mx.vjp(lambda a, b: f(a, b, mx.cpu), [x, w], [cotan])
                mx.eval(grads_gpu, grads_cpu)
                for g_gpu, g_cpu in zip(grads_gpu, grads_cpu):
                    self.assertEqual(g_gpu.shape, g_cpu.shape)
                    self.assertTrue(mx.allclose(g_gpu, g_cpu, atol=1e-4, rtol=1e-4))

    def test_grouped_conv_padding_stays_in_output(self):
        # groups takes the direct CPU kernel. Padding taller than the output
        # used to run the border loop past the buffer.
        mx.random.seed(0)
        x = mx.random.normal((1, 1, 8, 2))
        w = mx.random.normal((2, 5, 1, 1))
        y = mx.conv2d(x, w, stride=(1, 1), padding=(2, 0), groups=2, stream=mx.cpu)
        parts = [
            mx.conv2d(
                x[..., g : g + 1],
                w[g : g + 1],
                stride=(1, 1),
                padding=(2, 0),
                stream=mx.cpu,
            )
            for g in range(2)
        ]
        expected = mx.concatenate(parts, axis=-1)
        self.assertEqual(tuple(y.shape), (1, 1, 8, 2))
        self.assertTrue(mx.allclose(y, expected, atol=1e-4))

        # A 1-wide kernel makes weight dilation a no-op, but any dilation
        # other than 1 sends 3D conv to the direct kernel. Depth padding is
        # the same overhang as the 2D case.
        x3 = mx.random.normal((1, 1, 4, 2, 1))
        w3 = mx.random.normal((1, 5, 1, 1, 1))
        y3 = mx.conv3d(
            x3,
            w3,
            padding=(2, 0, 0),
            dilation=(1, 2, 1),
            stream=mx.cpu,
        )
        expected3 = mx.conv3d(
            x3,
            w3,
            padding=(2, 0, 0),
            stream=mx.cpu,
        )
        self.assertEqual(tuple(y3.shape), tuple(expected3.shape))
        self.assertTrue(mx.allclose(y3, expected3, atol=1e-4))

        wide = mx.random.normal((1, 1, 500000, 2))
        wide_w = mx.random.normal((2, 5, 1, 1))
        wide_y = mx.conv2d(
            wide,
            wide_w,
            stride=(1, 1),
            padding=(2, 0),
            groups=2,
            stream=mx.cpu,
        )
        mx.eval(wide_y)
        self.assertEqual(tuple(wide_y.shape), (1, 1, 500000, 2))

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_grouped_depthwise_conv_padding_bounds(self):
        x = mx.random.normal((1, 16, 64))
        w = mx.random.normal((64, 3, 1))
        y = mx.conv1d(x, w, padding=1, groups=64)
        mx.eval(y)
        self.assertEqual(tuple(y.shape), (1, 16, 64))

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_conv2d_large_output_channels(self):
        x = mx.random.normal((1, 33, 33, 5))
        w = mx.random.normal((32800, 1, 1, 5))
        yg = mx.conv2d(x, w, stride=(2, 2), stream=mx.gpu)
        yc = mx.conv2d(x, w, stride=(2, 2), stream=mx.cpu)
        mx.eval(yg, yc)
        self.assertTrue(mx.allclose(yg, yc, atol=1e-3))

    @unittest.skipIf(not mx.metal.is_available(), "requires Metal")
    def test_large_filter_input_grad_bounds(self):
        length, channels = 65, 16
        for dtype, batch, size in product(
            (mx.float32, mx.float16, mx.bfloat16), (1, 2, 3), (16, 17, 32, 64)
        ):
            with self.subTest(dtype=dtype, batch=batch, size=size):
                padding = size // 2
                out_length = length + 2 * padding - size + 1
                x = mx.ones((batch, length, channels), dtype=dtype)
                w = mx.ones((channels, size, channels), dtype=dtype)
                count = batch * out_length * channels
                storage = mx.concatenate(
                    [
                        mx.ones(count, dtype=dtype),
                        mx.full((size * channels * 2,), float("nan"), dtype),
                    ]
                )
                mx.eval(storage)
                cotangent = storage[:count].reshape(batch, out_length, channels)
                _, (dx,) = mx.vjp(
                    lambda a: mx.conv1d(a, w, padding=padding),
                    (x,),
                    (cotangent,),
                )
                counts = [
                    min(out_length - 1, i + padding)
                    - max(0, i + padding - size + 1)
                    + 1
                    for i in range(length)
                ]
                expected = mx.array(counts, dtype=dtype)[None, :, None]
                expected = mx.broadcast_to(expected * channels, x.shape)
                self.assertEqualArray(dx, expected, atol=0, rtol=0)

    def test_float64_precision(self):
        value = 1 + 2**-30
        x = mx.array(np.full((1, 1, 1, 1), value), dtype=mx.float64)
        w = mx.array(np.ones((1, 1, 1, 1)), dtype=mx.float64)
        y = mx.conv2d(x, w, stream=mx.cpu)
        self.assertEqual(y.dtype, mx.float64)
        self.assertEqual(y.item(), value)


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
