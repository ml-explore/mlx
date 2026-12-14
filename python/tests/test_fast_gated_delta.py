import os
import unittest
from itertools import product

import mlx.core as mx
import mlx_tests
import numpy as np

try:
    import torch

    has_torch = True
except ImportError:
    has_torch = False


def gated_delta_oracle(
    q,
    k,
    v,
    beta,
    g,
    scale=None,
    initial_state=None,
    output_final_state=False,
):
    """
    Reference PyTorch implementation of recurrent gated delta rule.
    Taken from: https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/naive.py

    Args:
        q: [B, T, H, K]
        k: [B, T, H, K]
        v: [B, T, H, V]
        beta: [B, T, H]
        g: [B, T, H] or [B, T, H, K]    <--- Difference: with out kernel:
                                            this is expected as a log.
        scale: float, optional          <--- Difference: This is done by the
                                            qwen3_5 model.
        initial_state: [B, H, K, V], optional <- Difference: last two dimensions
                                                are transposed.
        output_final_state: bool

    Returns:
        o: [B, T, H, V]
        final_state: [B, H, K, V] if output_final_state else None
    """
    q, k, v, beta, g = map(
        lambda x: x.transpose(1, 2).contiguous().to(torch.float32), [q, k, v, beta, g]
    )
    B, H, T, K, V = *k.shape, v.shape[-1]
    o = torch.zeros(B, H, T, V).to(v)
    h = torch.zeros(B, H, K, V).to(v)
    if initial_state is not None:
        h = initial_state.to(torch.float32)
    if scale is None:
        scale = 1 / (q.shape[-1] ** 0.5)
    q = q * scale

    for i in range(T):
        b_q = q[:, :, i]
        b_k = k[:, :, i]
        b_v = v[:, :, i].clone()
        gate = g[:, :, i].exp()
        if gate.ndim == 3:
            gate = gate[..., None]
        else:
            gate = gate[..., None, None]
        h = h.clone() * gate
        b_beta = beta[:, :, i]
        b_v = b_v - (h.clone() * b_k[..., None]).sum(-2)
        b_v = b_v * b_beta[..., None]
        h = h.clone() + b_k.unsqueeze(-1) * b_v.unsqueeze(-2)
        o[:, :, i] = torch.einsum("bhd,bhdm->bhm", b_q, h)

    if not output_final_state:
        h = None
    o = o.transpose(1, 2).contiguous()
    return o, h


def runner(dims, stream=None, reference=True, vectorized_g=False):
    B, Hk, Hv, T, Dk, Dv = dims

    assert Hv % Hk == 0
    repeat_factor = Hv // Hk

    q = mx.random.normal(shape=(B, T, Hk, Dk))
    k = mx.random.normal(shape=(B, T, Hk, Dk))
    k = k / (mx.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
    v = mx.random.normal(shape=(B, T, Hv, Dv))
    g_shape = (B, T, Hv, Dk) if vectorized_g else (B, T, Hv)
    g = mx.random.uniform(shape=g_shape)
    b = mx.sigmoid(mx.random.normal(shape=(B, T, Hv)))
    h0 = mx.random.normal((B, Hv, Dv, Dk), dtype=mx.float32)

    if reference:
        # Prepare reference inputs
        qpt = torch.from_numpy(np.array(q))
        kpt = torch.from_numpy(np.array(k))
        vpt = torch.from_numpy(np.array(v))
        bpt = torch.from_numpy(np.array(b))
        gpt = torch.from_numpy(np.array(g))
        h0pt = torch.from_numpy(np.array(h0)).transpose(-1, -2).contiguous()

        if repeat_factor > 1:
            qpt = qpt.repeat_interleave(repeat_factor, dim=2)
            kpt = kpt.repeat_interleave(repeat_factor, dim=2)

        out_on_py, hf_on_py = gated_delta_oracle(
            qpt,
            kpt,
            vpt,
            bpt,
            torch.log(gpt),
            scale=1.0,
            initial_state=h0pt,
            output_final_state=True,
        )

        out_on = mx.array(out_on_py.detach().cpu().numpy())  # [B, T, Hv, Dv]
        hf_on = mx.swapaxes(
            mx.array(hf_on_py.detach().cpu().numpy()), -1, -2
        )  # -> [B, Hv, Dv, Dk]
        out_ref = mx.array(out_on)
        hf_ref = mx.array(hf_on)
    else:
        with mx.config.scoped_update(MLX_GATED_DELTA_FALLBACK=1):
            out_ref, hf_ref = mx.fast.gated_delta_update(
                q,
                k,
                v,
                g,
                b,
                initial_state=h0,
            )

    mx.eval(out_ref, hf_ref)

    out, hf = mx.fast.gated_delta_update(q, k, v, g, b, initial_state=h0, stream=stream)

    mx.eval(out, hf)
    return (out, hf), (out_ref, hf_ref)


class TestGatedDelta(mlx_tests.MLXTestCase):
    # B, Hk, Hv, T, Dk, Dv
    base_dims = (1, 32, 32, 1, 128, 128)
    unaligned_dims = (1, 32, 32, 33, 128, 128)
    big_batch_dims = (128, 32, 32, 16, 128, 128)
    large_t_dims = (2, 32, 32, 1111, 128, 128)
    diff_heads = (1, 16, 32, 33, 128, 128)
    diff_heads2 = (1, 16, 48, 33, 128, 128)

    fallback_dims = [
        (1, 8, 32, 33, 128, 128),
        (1, 24, 48, 33, 128, 128),
    ]
    gpu_dims = [
        base_dims,
        unaligned_dims,
        big_batch_dims,
        diff_heads,
        diff_heads2,
    ] + ([] if "CI" in os.environ else [big_batch_dims, large_t_dims])
    vjp_dims = [base_dims, unaligned_dims, diff_heads, diff_heads2]

    @unittest.skipIf(not has_torch, "requires Torch")
    def test_gated_delta_fallback(self):
        for dims in self.fallback_dims:
            (out, hf), (out_ref, hf_ref) = runner(dims, mx.cpu)
            self.assertEqualArray(out_ref, out, atol=1e-4, rtol=1e-4)
            self.assertEqualArray(hf_ref, hf, atol=1e-4, rtol=1e-4)

    def test_gated_delta_fallback_masked(self):
        for B, Hk, Hv, T, Dk, Dv in self.fallback_dims:
            with self.subTest(B=B, Hk=Hk, Hv=Hv, T=T, Dk=Dk, Dv=Dv):
                q = mx.random.normal(shape=(B, T, Hk, Dk))
                k = mx.random.normal(shape=(B, T, Hk, Dk))
                k = k / (mx.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
                v = mx.random.normal(shape=(B, T, Hv, Dv))
                g = mx.random.uniform(shape=(B, T, Hv))
                b = mx.sigmoid(mx.random.normal(shape=(B, T, Hv)))
                h0 = mx.random.normal((B, Hv, Dv, Dk), dtype=mx.float32)

                # make a mask
                lengths = mx.random.randint(1, T + 1, shape=(B,))
                mask = mx.arange(T)[None, :] < lengths[:, None]
                # mask one input in python
                mask_float = mask.astype(q.dtype)
                km = k * mask_float[..., None, None]
                vm = v * mask_float[..., None, None]
                qm = q * mask_float[..., None, None]
                bm = b * mask_float[..., None]
                gm = mx.where(mask[..., None], g, 1.0)

                out_ref, hf_ref = mx.fast.gated_delta_update(
                    qm,
                    km,
                    vm,
                    gm,
                    bm,
                    initial_state=h0,
                    mask=mx.ones_like(mask),
                )
                out, hf = mx.fast.gated_delta_update(
                    q,
                    k,
                    v,
                    g,
                    b,
                    initial_state=h0,
                    mask=mask,
                )
                self.assertEqualArray(out_ref, out, atol=1e-4, rtol=1e-4)
                self.assertEqualArray(hf_ref, hf, atol=1e-4, rtol=1e-4)

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_gated_delta_masked(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        dims_list = [
            (2, 16, 32, 1, 128, 128),
            (4, 16, 32, 8, 128, 128),
            (2, 32, 32, 19, 128, 128),
        ]
        for (B, Hk, Hv, T, Dk, Dv), vectorized_g, dtype in product(
            dims_list, (False, True), (mx.float32, mx.bfloat16)
        ):
            with self.subTest(
                B=B, Hk=Hk, Hv=Hv, T=T, vectorized_g=vectorized_g, dtype=dtype
            ):
                q = mx.random.normal((B, T, Hk, Dk)).astype(dtype)
                k = mx.random.normal((B, T, Hk, Dk))
                k = (k / (mx.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)).astype(
                    dtype
                )
                v = mx.random.normal((B, T, Hv, Dv)).astype(dtype)
                g_shape = (B, T, Hv, Dk) if vectorized_g else (B, T, Hv)
                g = mx.sigmoid(mx.random.normal(g_shape))
                b = mx.sigmoid(mx.random.normal((B, T, Hv)))
                h0 = mx.random.normal((B, Hv, Dv, Dk), dtype=mx.float32)
                mask = mx.random.randint(0, 2, shape=(B, T)).astype(mx.bool_)

                with mx.config.scoped_update(MLX_GATED_DELTA_FALLBACK=1):
                    out_ref, hf_ref = mx.fast.gated_delta_update(
                        q, k, v, g, b, initial_state=h0, mask=mask
                    )
                out, hf = mx.fast.gated_delta_update(
                    q, k, v, g, b, initial_state=h0, mask=mask
                )
                tol = 1e-4 if dtype == mx.float32 else 1e-2
                self.assertEqualArray(out_ref, out, atol=tol, rtol=tol)
                self.assertEqualArray(hf_ref, hf, atol=tol, rtol=tol)

        # Verify non-contiguous mask
        B, Hk, Hv, T, Dk, Dv = 2, 16, 32, 6, 128, 128
        q = mx.random.normal((B, T, Hk, Dk))
        k = mx.random.normal((B, T, Hk, Dk))
        k = k / (mx.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
        v = mx.random.normal((B, T, Hv, Dv))
        g = mx.sigmoid(mx.random.normal((B, T, Hv)))
        b = mx.sigmoid(mx.random.normal((B, T, Hv)))
        h0 = mx.random.normal((B, Hv, Dv, Dk), dtype=mx.float32)
        mask = mx.random.randint(0, 2, shape=(T, B)).astype(mx.bool_).T
        with mx.config.scoped_update(MLX_GATED_DELTA_FALLBACK=1):
            out_ref, hf_ref = mx.fast.gated_delta_update(
                q, k, v, g, b, initial_state=h0, mask=mask
            )
        out, hf = mx.fast.gated_delta_update(q, k, v, g, b, initial_state=h0, mask=mask)
        self.assertEqualArray(out_ref, out, atol=1e-4, rtol=1e-4)
        self.assertEqualArray(hf_ref, hf, atol=1e-4, rtol=1e-4)

    def test_gated_delta_dtypes(self):
        for dtype, dims in product([mx.bfloat16, mx.float32], [self.base_dims]):
            B, Hk, Hv, T, Dk, Dv = dims
            with self.subTest(B=B, Hk=Hk, Hv=Hv, T=T, Dk=Dk, Dv=Dv):
                q = mx.random.normal(shape=(B, T, Hk, Dk), dtype=dtype)
                k = mx.random.normal(shape=(B, T, Hk, Dk), dtype=dtype)
                k = k / (mx.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
                v = mx.random.normal(shape=(B, T, Hv, Dv), dtype=dtype)
                g = mx.random.uniform(shape=(B, T, Hv), dtype=dtype)
                b = mx.sigmoid(mx.random.normal(shape=(B, T, Hv), dtype=dtype))
                h0 = mx.random.normal((B, Hv, Dv, Dk), dtype=mx.float32)

                out, hf = mx.fast.gated_delta_update(q, k, v, g, b, initial_state=h0)
                self.assertTrue(dtype == out.dtype)
                self.assertTrue(hf.dtype == mx.float32)

    def test_gated_delta_sequential(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        with mx.config.scoped_update(MLX_GATED_DELTA_CHUNK=0):
            for dims in self.gpu_dims:
                B, Hk, Hv, T, Dk, Dv = dims
                with self.subTest(B=B, Hk=Hk, Hv=Hv, T=T, Dk=Dk, Dv=Dv):
                    (out, hf), (out_ref, hf_ref) = runner(dims, reference=False)
                    self.assertEqualArray(out_ref, out, atol=1e-4, rtol=1e-4)
                    self.assertEqualArray(hf_ref, hf, atol=1e-4, rtol=1e-4)

    def test_gated_delta_vectorized_g(self):
        for dims in self.gpu_dims:
            B, Hk, Hv, T, Dk, Dv = dims
            with self.subTest(B=B, Hk=Hk, Hv=Hv, T=T, Dk=Dk, Dv=Dv):
                (out, hf), (out_ref, hf_ref) = runner(
                    dims, reference=has_torch, vectorized_g=True
                )
                mx.eval(out, hf, out_ref, hf_ref)
                tol = 1e-4 if not mx.cuda.is_available() else 3e-2
                self.assertEqualArray(out_ref, out, atol=tol, rtol=tol)
                self.assertEqualArray(hf_ref, hf, atol=tol, rtol=tol)

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_gated_delta_simdgroup(self):
        with mx.config.scoped_update(MLX_GATED_DELTA_CHUNK=8):
            for dims in self.gpu_dims:
                B, Hk, Hv, T, Dk, Dv = dims
                with self.subTest(B=B, Hk=Hk, Hv=Hv, T=T, Dk=Dk, Dv=Dv):
                    (out, hf), (out_ref, hf_ref) = runner(dims, reference=False)
                    tol = 1e-4 if not mx.cuda.is_available() else 3e-2
                    self.assertEqualArray(out_ref, out, atol=tol, rtol=tol)
                    self.assertEqualArray(hf_ref, hf, atol=tol, rtol=tol)

    def test_gated_delta_chunk(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        if mx.cuda.is_available() and mx.device_info()["compute_capability_major"] < 8:
            self.skipTest("chunk kernel requires sm>=8")
        with mx.config.scoped_update(
            MLX_ENABLE_TF32=1,  # make sure nax kernels are tested
            MLX_GATED_DELTA_CHUNK=16,
        ):
            for dims in self.gpu_dims:
                B, Hk, Hv, T, Dk, Dv = dims
                with self.subTest(B=B, Hk=Hk, Hv=Hv, T=T, Dk=Dk, Dv=Dv):
                    (out, hf), (out_ref, hf_ref) = runner(dims, reference=False)
                    tol = 1e-4 if not mx.cuda.is_available() else 3e-2
                    self.assertEqualArray(out_ref, out, atol=tol, rtol=tol)
                    self.assertEqualArray(hf_ref, hf, atol=tol, rtol=tol)

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_gated_delta_vjp(self):
        for dims, vectorized_g in product(self.vjp_dims, (True, False)):
            B, Hk, Hv, T, Dk, Dv = dims

            mx.random.seed(0)
            q = mx.random.normal(shape=(B, T, Hk, Dk))
            k = mx.random.normal(shape=(B, T, Hk, Dk))
            k = k / (mx.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
            v = mx.random.normal(shape=(B, T, Hv, Dv))
            g_shape = (B, T, Hv, Dk) if vectorized_g else (B, T, Hv)
            g = mx.sigmoid(mx.random.normal(shape=g_shape))
            b = mx.sigmoid(mx.random.normal(shape=(B, T, Hv)))
            h0 = mx.random.normal((B, Hv, Dv, Dk), dtype=mx.float32)
            primals = [q, k, v, g, b, h0]

            cotans = [
                mx.random.normal(shape=(B, T, Hv, Dv)) * 1e-2,
                mx.random.normal(shape=(B, Hv, Dv, Dk)) * 1e-2,
            ]

            def f(q, k, v, g, b, h0):
                out, state = mx.fast.gated_delta_update(q, k, v, g, b, initial_state=h0)
                return out, state

            def run(fallback, chunk):
                with mx.config.scoped_update(
                    MLX_ENABLE_TF32=1,  # make sure nax kernels are tested
                    MLX_GATED_DELTA_VJP_FALLBACK=1 if fallback else 0,
                    MLX_GATED_DELTA_CHUNK_VJP=chunk,
                ):
                    outs, vjps = mx.vjp(f, primals, cotans)
                    mx.eval(outs, vjps)
                return outs, vjps

            o_ref, vjp_ref = run(True, 0)

            for chunk in (0, 16):
                rtol = 1e-5 if chunk == 0 else 1e-2
                atol = 1e-5 if chunk == 0 else 1e-2
                with self.subTest(dims=dims, vectorized_g=vectorized_g, chunk=chunk):
                    o_out, vjp_out = run(False, chunk)
                    for i in range(len(o_ref)):
                        self.assertTrue(
                            mx.allclose(o_ref[i], o_out[i], rtol=rtol, atol=atol),
                            msg=f"Output {i}, dims={dims}, "
                            f"vectorized_g={vectorized_g}, chunk={chunk}",
                        )
                    for i in range(len(vjp_ref)):
                        self.assertTrue(
                            mx.allclose(vjp_ref[i], vjp_out[i], rtol=rtol, atol=atol),
                            msg=f"Grad {i}, dims={dims}, "
                            f"vectorized_g={vectorized_g}, chunk={chunk}",
                        )
            mx.clear_cache()

    @unittest.skipIf(mx.cuda.is_available(), "not implemented on CUDA")
    def test_gated_delta_intermediate_states(self):
        # Reference: one call per time step on the sequential kernel, which is
        # the kernel that stores intermediate states.
        def per_step(q, k, v, g, b, h0):
            ys, hs = [], []
            h = h0
            for t in range(q.shape[1]):
                y, h = mx.fast.gated_delta_update(
                    q[:, t : t + 1],
                    k[:, t : t + 1],
                    v[:, t : t + 1],
                    g[:, t : t + 1],
                    b[:, t : t + 1],
                    initial_state=h,
                )
                ys.append(y)
                hs.append(h)
            return mx.concatenate(ys, axis=1), mx.stack(hs)

        B, Hk, Hv, Dk, Dv = 2, 32, 32, 128, 128
        dtypes = [mx.float32]
        if mx.default_device() != mx.cpu:
            dtypes += [mx.bfloat16, mx.float16]
        for dtype, T in product(dtypes, (1, 3, 8)):
            mx.random.seed(T)
            q = mx.random.normal(shape=(B, T, Hk, Dk)).astype(dtype)
            k = mx.random.normal(shape=(B, T, Hk, Dk))
            k = (k / (mx.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)).astype(dtype)
            v = mx.random.normal(shape=(B, T, Hv, Dv)).astype(dtype)
            g = mx.sigmoid(mx.random.normal(shape=(B, T, Hv)))
            b = mx.sigmoid(mx.random.normal(shape=(B, T, Hv)))
            h0 = mx.random.normal((B, Hv, Dv, Dk))
            y_ref, h_ref = per_step(q, k, v, g, b, h0)
            with self.subTest(intermediate_states=True, dtype=dtype, T=T):
                y, h = mx.fast.gated_delta_update(
                    q,
                    k,
                    v,
                    g,
                    b,
                    initial_state=h0,
                    intermediate_states=True,
                )
                self.assertEqual(h.shape, (T, B, Hv, Dv, Dk))
                self.assertEqual(y.dtype, y_ref.dtype)
                self.assertTrue(mx.array_equal(y, y_ref))
                self.assertTrue(mx.array_equal(h, h_ref))
            for c in sorted({c for c in (1, T // 2, T - 1) if 0 < c < T}):
                with self.subTest(state_at=c, dtype=dtype, T=T):
                    y, h = mx.fast.gated_delta_update(
                        q, k, v, g, b, initial_state=h0, state_at=c
                    )
                    self.assertEqual(h.shape, (2, B, Hv, Dv, Dk))
                    self.assertTrue(mx.array_equal(y, y_ref))
                    self.assertTrue(mx.array_equal(h, h_ref[mx.array([c - 1, T - 1])]))


if __name__ == "__main__":
    mlx_tests.MLXTestRunner(failfast=True)
