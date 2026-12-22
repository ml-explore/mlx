import ctypes
import math
import os
import random
import subprocess
import sys
import textwrap
import unittest
from itertools import product

import mlx.core as mx
import mlx_tests


def make_causal_mask(qL, kL):
    offset = kL - qL
    q_indices = mx.arange(qL) + offset
    k_indices = mx.arange(kL)
    mask = q_indices[:, None] >= k_indices[None]

    return mask


def make_window_mask(qL, kL, window_size):
    offset = kL - qL
    q_indices = mx.arange(qL) + offset
    k_indices = mx.arange(kL)
    mask = mx.abs(q_indices[:, None] - k_indices[None]) < window_size

    return mask


def mlx_ref_attn(q, k, v, scale=1.0, mask=None, sinks=None):
    q_dtype = q.dtype
    q = q * mx.array(scale, q_dtype)
    n_q_heads = q.shape[-3]
    n_kv_heads = k.shape[-3]
    n_repeats = n_q_heads // n_kv_heads

    B = q.shape[0]
    L = q.shape[2]
    kL = k.shape[2]

    if n_repeats > 1:
        q = mx.reshape(q, [B, n_kv_heads, n_repeats, L, -1])
        k = mx.expand_dims(k, 2)
        v = mx.expand_dims(v, 2)

    scores = q @ mx.swapaxes(k, -1, -2)
    is_causal = mask == "causal"
    if mask is not None:
        if is_causal:
            offset = kL - L
            q_indices = mx.arange(L) + offset
            k_indices = mx.arange(kL)
            mask = q_indices[:, None] >= k_indices[None]

        if n_repeats > 1 and mask.ndim >= 3:
            if mask.shape[-3] == 1:
                mask = mx.expand_dims(mask, -3)
            else:
                mask = mx.unflatten(mask, -3, (n_kv_heads, n_repeats))

        if mask.dtype == mx.bool_:
            scores = mx.where(mask, scores, mx.finfo(scores.dtype).min)
        else:
            scores += mask

    if sinks is not None:
        sinks = mx.expand_dims(sinks, (0, 2, 3))
        if n_repeats > 1:
            sinks = mx.unflatten(sinks, 1, (n_kv_heads, n_repeats))
        score_shape = list(scores.shape)
        score_shape[-1] = 1
        sinks = mx.broadcast_to(sinks, score_shape)
        scores = mx.concatenate([sinks, scores], axis=-1)

    scores = mx.softmax(scores, axis=-1, precise=True)
    scores = mx.nan_to_num(scores)
    if sinks is not None:
        scores = scores[..., 1:]

    out = scores @ v
    if n_repeats > 1:
        out = mx.reshape(out, [B, n_q_heads, L, -1])
    return out


def mlx_ref_lse(q, k, scale=1.0, mask=None, sinks=None):
    """Reference log-sum-exp of the scaled and masked scores, in float32."""
    n_repeats = q.shape[1] // k.shape[1]
    L, kL = q.shape[2], k.shape[2]
    scores = (q.astype(mx.float32) * scale) @ mx.swapaxes(
        mx.repeat(k.astype(mx.float32), n_repeats, axis=1), -1, -2
    )
    if isinstance(mask, str):
        mask = (mx.arange(L) + (kL - L))[:, None] >= mx.arange(kL)[None]
    if mask is not None:
        if mask.dtype == mx.bool_:
            scores = mx.where(mask, scores, -float("inf"))
        else:
            scores = scores + mask.astype(mx.float32)
    if sinks is not None:
        sinks = mx.broadcast_to(
            sinks.astype(mx.float32)[None, :, None, None], scores.shape[:3] + (1,)
        )
        scores = mx.concatenate([sinks, scores], axis=-1)
    return mx.logsumexp(scores, axis=-1, keepdims=True)


def _f32_out_atol(qL, D):
    # NAX full attention multiplies probabilities into V at reduced precision.
    if qL > 8 and D in (64, 96, 128, 256, 512):
        return 3e-3
    return 2e-5


def merge_attention(o_1, lse_1, o_2, lse_2):
    """Exact combination of attention over two disjoint key sets."""
    lse = mx.logaddexp(lse_1, lse_2)
    o = mx.exp(lse_1 - lse) * o_1.astype(mx.float32)
    o = o + mx.exp(lse_2 - lse) * o_2.astype(mx.float32)
    return o, lse


def sdpa_lse(q, k, v, **kwargs):
    return mx.fast.scaled_dot_product_attention(q, k, v, return_lse=True, **kwargs)


def do_attention(f, q, k, v, scale, mask=None, transpose=False):
    if transpose:
        q_t = mx.transpose(q, (0, 2, 1, 3))
        k_t = mx.transpose(k, (0, 2, 1, 3))
        v_t = mx.transpose(v, (0, 2, 1, 3))
        o_t = f(q_t, k_t, v_t, scale=scale, mask=mask)
        return mx.transpose(o_t, (0, 2, 1, 3))
    else:
        return f(q, k, v, scale=scale, mask=mask)


def prepare_inputs(B, qL, kL, D, qH, kH, mask, transpose, dtype):
    mx.random.seed(0)

    scale = 1.0 / math.sqrt(D)
    shape_q = (B, qL, qH, D) if transpose else (B, qH, qL, D)
    shape_kv = (B, kL, kH, D) if transpose else (B, kH, kL, D)

    q = mx.random.uniform(0.0, 0.5, shape_q, dtype)
    k = mx.random.uniform(0.0, 0.5, shape_kv, dtype)
    v = mx.random.uniform(0.0, scale, shape_kv, dtype)

    if mask is not None:
        if mask == "additive":
            mask = mx.random.uniform(0.0, 0.5, (B, qH, qL, kL), dtype)
        elif mask == "bool":
            mask = mx.random.uniform(0.0, 1.0, (B, qH, qL, kL)) < 0.5

    return q, k, v, scale, mask


# SDPA for MHA (n_heads == n_kv_heads)
def mlx_primitives_sdpa(q, k, v, scale, mask=None):
    p = (q * scale) @ k.transpose(0, 1, 3, 2)
    qL = q.shape[2]
    kL = k.shape[2]
    is_causal = mask == "causal"
    if mask is not None:
        if is_causal:
            offset = kL - qL
            q_indices = mx.arange(qL) + offset
            k_indices = mx.arange(kL)
            mask = q_indices[:, None] >= k_indices[None]
            p = mx.where(mask, p, mx.finfo(mx.float32).min)
        elif mask.dtype == mx.bool_:
            p = mx.where(mask, p, mx.finfo(mx.float32).min)
        else:
            p += mask
    scores = mx.softmax(p.astype(mx.float32), axis=-1).astype(p.dtype)
    scores = mx.nan_to_num(scores)
    return scores @ v


class KVCache:
    # Grows and trims like mlx_lm.models.cache.KVCache.
    step = 256

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        prev = self.offset
        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            B, H, _, D_k = keys.shape
            D_v = values.shape[3]
            n_steps = (self.step + keys.shape[2] - 1) // self.step
            new_k = mx.zeros((B, H, n_steps * self.step, D_k), keys.dtype)
            new_v = mx.zeros((B, H, n_steps * self.step, D_v), values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v
        self.offset += keys.shape[2]
        self.keys[..., prev : self.offset, :] = keys
        self.values[..., prev : self.offset, :] = values
        if self.offset < self.keys.shape[2]:
            return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]
        return self.keys, self.values

    def trim(self, n):
        self.offset -= min(self.offset, n)


def replay_speculative_decoding(L, prompt, steps, attend, D=64, dtype=mx.float16):
    # Prefill |prompt| tokens, then |steps| verify steps of L tokens each that
    # accept between 1 and L of them. Returns the cache capacity of each step.
    rng = random.Random(0)
    cache = KVCache()
    k, v = cache.update_and_fetch(
        mx.random.normal((1, 2, prompt, D)).astype(dtype),
        mx.random.normal((1, 2, prompt, D)).astype(dtype),
    )
    attend(mx.random.normal((1, 4, prompt, D)).astype(dtype), k, v)
    capacities = []
    for _ in range(steps):
        k, v = cache.update_and_fetch(
            mx.random.normal((1, 2, L, D)).astype(dtype),
            mx.random.normal((1, 2, L, D)).astype(dtype),
        )
        attend(mx.random.normal((1, 4, L, D)).astype(dtype), k, v)
        capacities.append(cache.keys.shape[2])
        cache.trim(L - rng.randint(1, L))
    return capacities


class TestFastSDPA(mlx_tests.MLXTestCase):
    @unittest.skipIf(not mx.is_available(mx.gpu), "GPU kernel path only")
    def test_sdpa_head_dim_72(self):
        B, D, qH, kH = (1, 72, 8, 2)
        for qL, kL, dtype, mask_str in product(
            (64, 65),
            (128, 127),
            (mx.float16, mx.bfloat16, mx.float32),
            (None, "additive", "bool", "causal"),
        ):
            with self.subTest(qL=qL, kL=kL, dtype=dtype, mask=mask_str):
                q, k, v, scale, mask = prepare_inputs(
                    B, qL, kL, D, qH, kH, mask_str, False, dtype
                )
                ref = mlx_ref_attn(q, k, v, scale, mask)
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask=mask
                )

                if dtype == mx.float32:
                    atol = 1e-5
                elif dtype == mx.bfloat16:
                    atol = 5e-3
                else:
                    atol = 3e-4
                diff = mx.abs(out - ref) - atol * mx.abs(ref)
                self.assertLessEqual(mx.max(diff).item(), atol)

    @unittest.skipIf(not mx.metal.is_available(), "Metal kernel path only")
    def test_sdpa_pad_head_dim_opt_in(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        with mx.config.scoped_update(MLX_SDPA_PAD_HEAD_DIM=1):
            self.test_sdpa_head_dim_72()
            self.test_sdpa_head_dim_80()
            self.test_sdpa_head_dim_72_80_sinks()

    @unittest.skipIf(not mx.is_available(mx.gpu), "GPU kernel path only")
    def test_sdpa_head_dim_80(self):
        B, D, qH, kH = (1, 80, 8, 2)
        for qL, kL, dtype, mask_str in product(
            (64, 65),
            (128, 127),
            (mx.float16, mx.bfloat16, mx.float32),
            (None, "additive", "bool", "causal"),
        ):
            with self.subTest(qL=qL, kL=kL, dtype=dtype, mask=mask_str):
                q, k, v, scale, mask = prepare_inputs(
                    B, qL, kL, D, qH, kH, mask_str, False, dtype
                )
                ref = mlx_ref_attn(q, k, v, scale, mask)
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask=mask
                )

                if dtype == mx.float32:
                    atol = 1e-5
                elif dtype == mx.bfloat16:
                    atol = 5e-3
                else:
                    atol = 3e-4
                diff = mx.abs(out - ref) - atol * mx.abs(ref)
                self.assertLessEqual(mx.max(diff).item(), atol)

    @unittest.skipIf(not mx.is_available(mx.gpu), "GPU kernel path only")
    def test_sdpa_head_dim_72_80_sinks(self):
        B, qH, kH, qL, kL = (1, 8, 2, 64, 128)
        for D, dtype in product((72, 80), (mx.float16, mx.bfloat16)):
            with self.subTest(D=D, dtype=dtype):
                q, k, v, scale, _ = prepare_inputs(
                    B, qL, kL, D, qH, kH, None, False, dtype
                )
                sinks = 10 * mx.random.normal(shape=(qH,), dtype=dtype)
                ref = mlx_ref_attn(q, k, v, scale, sinks=sinks)
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, sinks=sinks
                )

                atol = 5e-3 if dtype == mx.bfloat16 else 3e-4
                diff = mx.abs(out - ref) - atol * mx.abs(ref)
                self.assertLessEqual(mx.max(diff).item(), atol)

    @unittest.skipIf(not mx.is_available(mx.gpu), "GPU kernel path only")
    def test_sdpa_head_dim_96(self):
        B, D, qH, kH = (1, 96, 8, 2)
        for qL, kL, dtype, mask_str in product(
            (64, 65),
            (128, 127),
            (mx.float16, mx.bfloat16, mx.float32),
            (None, "additive", "bool", "causal"),
        ):
            with self.subTest(qL=qL, kL=kL, dtype=dtype, mask=mask_str):
                q, k, v, scale, mask = prepare_inputs(
                    B, qL, kL, D, qH, kH, mask_str, False, dtype
                )
                ref = mlx_ref_attn(q, k, v, scale, mask)
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask=mask
                )

                if dtype == mx.float32:
                    atol = 1e-5
                elif dtype == mx.bfloat16:
                    atol = 5e-3
                else:
                    atol = 3e-4
                diff = mx.abs(out - ref) - atol * mx.abs(ref)
                self.assertLessEqual(mx.max(diff).item(), atol)

    @unittest.skipIf(not mx.metal.is_available(), "Metal kernel path only")
    def test_sdpa_full_d96_v64(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        mx.random.seed(0)
        scale = 96**-0.5
        cells = [
            (1, 40, 40, 9, 33),
            (1, 4, 4, 64, 64),
            (2, 4, 2, 65, 97),
            (1, 4, 4, 16, 9),
            (1, 4, 2, 32, 31),
            (1, 4, 2, 33, 32),
        ]
        for dtype, (B, qH, kH, qL, kL) in product(
            (mx.float16, mx.bfloat16, mx.float32), cells
        ):
            q = (
                (0.5 * mx.random.normal((B, qL, qH, 96)))
                .astype(dtype)
                .transpose(0, 2, 1, 3)
            )
            k = (0.5 * mx.random.normal((B, kH, kL + 32, 96))).astype(dtype)[:, :, :kL]
            masks = [
                None,
                mx.arange(kL) < kL - 3,
                mx.random.normal((qL, kL)).astype(dtype),
            ]
            if qL <= kL:
                masks.append("causal")
            for dv, mask, with_sinks in product((64, 96), masks, (False, True)):
                with self.subTest(
                    dtype=dtype,
                    cell=(B, qH, kH, qL, kL),
                    dv=dv,
                    mask=type(mask).__name__,
                    sinks=with_sinks,
                ):
                    v = (0.5 * mx.random.normal((B, kH, kL + 32, dv))).astype(dtype)[
                        :, :, :kL
                    ]
                    if qL == 9:
                        # V sliced from the interleaved K/V projection.
                        v = (0.5 * mx.random.normal((B, kL, kH, 2 * dv))).astype(dtype)
                        v = v.transpose(0, 2, 1, 3)[..., dv:]
                    sinks = (
                        mx.random.normal((qH,)).astype(dtype) if with_sinks else None
                    )
                    ref = mlx_ref_attn(
                        q.astype(mx.float32),
                        k.astype(mx.float32),
                        v.astype(mx.float32),
                        scale,
                        mask,
                        sinks,
                    )
                    out = mx.fast.scaled_dot_product_attention(
                        q,
                        k,
                        v,
                        scale=scale,
                        mask=mask,
                        sinks=sinks,
                        force_fused=True,
                    )
                    self.assertEqual(out.shape, (B, qH, qL, dv))
                    tol = 5e-3 if dtype == mx.bfloat16 else 1e-3
                    self.assertTrue(mx.allclose(ref, out, atol=tol, rtol=tol))

    @unittest.skipIf(not mx.is_available(mx.gpu), "GPU kernel path only")
    def test_sdpa_full_head_dim_256(self):
        # On NAX devices, large nearly-square causal blocks take the fused
        # path; everything else takes the unfused fallback. Ragged lengths
        # exercise the kernel's unaligned pipelines, and K/V sliced out of a
        # longer preallocated cache (the way mlx-lm hands them over) exercise
        # the dispatch reading the slice past its end. All of it must be
        # correct.
        D = 256
        Nq, Nkv = 8, 2
        scale = D**-0.5
        mx.random.seed(0)
        cases = [
            # fused on NAX: aligned square, ragged square (unaligned Q and
            # K/V), aligned rectangle at the routing boundary, ragged
            # rectangle
            (2048, 2048, "causal", None),
            (2049, 2049, "causal", None),
            (2048, 2560, "causal", None),
            (2049, 2560, "causal", None),
            # fused on NAX with ragged K/V sliced out of a longer cache: the
            # rows behind the slice must not leak into the output
            (2049, 2049, "causal", 2304),
            (2048, 2500, "causal", 2560),
            (1031, 2049, "causal", 2304),
        ]
        for dtype in (mx.float32, mx.bfloat16):
            for qL, kL, mask, cache_len in cases:
                with self.subTest(
                    dtype=dtype, qL=qL, kL=kL, mask=mask, cache_len=cache_len
                ):
                    q = (5e-1 * mx.random.normal(shape=(1, Nq, qL, D))).astype(dtype)
                    if cache_len is None:
                        k = (5e-1 * mx.random.normal(shape=(1, Nkv, kL, D))).astype(
                            dtype
                        )
                        v = (5e-1 * mx.random.normal(shape=(1, Nkv, kL, D))).astype(
                            dtype
                        )
                    else:
                        # Large, finite stale rows behind the slice: any of
                        # them reaching the output is loud.
                        k_cache = 1e2 * mx.random.normal(shape=(1, Nkv, cache_len, D))
                        v_cache = 1e3 * mx.random.normal(shape=(1, Nkv, cache_len, D))
                        k_cache[..., :kL, :] = 5e-1 * mx.random.normal(
                            shape=(1, Nkv, kL, D)
                        )
                        v_cache[..., :kL, :] = 5e-1 * mx.random.normal(
                            shape=(1, Nkv, kL, D)
                        )
                        k = k_cache.astype(dtype)[..., :kL, :]
                        v = v_cache.astype(dtype)[..., :kL, :]
                    k_rep = mx.repeat(k, Nq // Nkv, axis=1)
                    v_rep = mx.repeat(v, Nq // Nkv, axis=1)
                    ref = mlx_primitives_sdpa(q, k_rep, v_rep, scale, mask=mask)
                    out = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale, mask=mask
                    )
                    self.assertEqual(out.shape, ref.shape)
                    if dtype == mx.float32:
                        # The fused shapes run through tf32 tensor ops when
                        # MLX_ENABLE_TF32 is on (the default).
                        tol = 1e-3 if qL >= 2048 else 1e-4
                    else:
                        tol = 5e-3
                    self.assertTrue(mx.allclose(ref, out, atol=tol, rtol=tol))

        if not mx.metal.is_available() or mx.default_device() != mx.gpu:
            return

        mx.random.seed(0)
        cases = (
            (1, 4, 2, 1024, 1057, 1152),
            (2, 2, 1, 1025, 1025, None),
            (1, 2, 1, 1024, 4103, 4128),
        )
        for dtype, (B, qH, kH, qL, kL, cache_len) in product(
            (mx.float16, mx.bfloat16), cases
        ):
            with self.subTest(dtype=dtype, qL=qL, kL=kL):
                q = (0.5 * mx.random.normal((B, qH, qL, 512))).astype(dtype)
                kv_len = cache_len or kL
                k_cache = (0.5 * mx.random.normal((B, kH, kv_len, 512))).astype(dtype)
                v_cache = (0.5 * mx.random.normal((B, kH, kv_len, 512))).astype(dtype)
                k = k_cache[..., :kL, :]
                v = v_cache[..., :kL, :]
                scale = 512**-0.5
                ref = mlx_ref_attn(q, k, v, scale=scale, mask="causal")
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask="causal"
                )
                tol = 1e-2 if dtype == mx.bfloat16 else 1e-3
                self.assertTrue(mx.allclose(ref, out, atol=tol, rtol=tol))

        q = mx.random.normal((1, 2, 1024, 512), mx.float16)
        k = mx.random.normal((1, 1, 1057, 512), mx.float16)
        v = mx.random.normal((1, 1, 1057, 512), mx.float16)
        scale = 512**-0.5
        mask = mx.random.uniform(shape=(1, 1, 1024, 1057)) > 0.2
        sinks = mx.random.normal((2,), mx.float16)
        fallback_cases = (
            (v, mask, None),
            (v, "causal", sinks),
            (v[..., :128], "causal", None),
        )
        for v_arg, mask_arg, sinks_arg in fallback_cases:
            ref = mlx_ref_attn(q, k, v_arg, scale=scale, mask=mask_arg, sinks=sinks_arg)
            out = mx.fast.scaled_dot_product_attention(
                q, k, v_arg, scale=scale, mask=mask_arg, sinks=sinks_arg
            )
            self.assertTrue(mx.allclose(ref, out, atol=1e-3, rtol=1e-3))

    @unittest.skipIf(not mx.metal.is_available(), "Metal kernel path only")
    def test_sdpa_full_head_dim_512_nax(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        if not mx.metal.is_nax_available():
            self.skipTest("D512 full attention requires NAX")

        D = 512
        scale = D**-0.5
        mx.random.seed(0)

        cases = [
            # Multiple query tiles with GQA.
            (1, 8, 2, 257, 513, None, True),
            # Multiple batches and a ragged final tile.
            (2, 4, 1, 513, 777, None, True),
            # Gemma 4 31B default route at the work threshold with sliced K/V.
            (1, 32, 16, 1024, 1025, 1056, False),
        ]
        for dtype in (mx.float16, mx.bfloat16):
            for B, Nq, Nkv, qL, kL, cache_len, force_fused in cases:
                with self.subTest(
                    dtype=dtype,
                    B=B,
                    Nq=Nq,
                    Nkv=Nkv,
                    qL=qL,
                    kL=kL,
                    cache_len=cache_len,
                ):
                    q = mx.random.normal(shape=(B, Nq, qL, D)).astype(dtype)
                    if cache_len is None:
                        k = mx.random.normal(shape=(B, Nkv, kL, D)).astype(dtype)
                        v = mx.random.normal(shape=(B, Nkv, kL, D)).astype(dtype)
                    else:
                        k = mx.random.normal(shape=(B, Nkv, cache_len, D)).astype(
                            dtype
                        )[..., :kL, :]
                        v = mx.random.normal(shape=(B, Nkv, cache_len, D)).astype(
                            dtype
                        )[..., :kL, :]

                    ref = mlx_ref_attn(q, k, v, scale, "causal")
                    out = mx.fast.scaled_dot_product_attention(
                        q,
                        k,
                        v,
                        scale=scale,
                        mask="causal",
                        force_fused=force_fused,
                    )
                    tol = 2e-3 if dtype != mx.bfloat16 else 5e-2
                    self.assertTrue(mx.allclose(ref, out, atol=tol, rtol=tol))

        q = mx.random.normal(shape=(1, 8, 33, D)).astype(mx.bfloat16)
        k = mx.random.normal(shape=(1, 2, 67, D)).astype(mx.bfloat16)
        v = mx.random.normal(shape=(1, 2, 67, D)).astype(mx.bfloat16)
        ref = mlx_ref_attn(q, k, v, scale)
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=scale, force_fused=True
        )
        self.assertTrue(mx.allclose(ref, out, atol=1e-2, rtol=1e-2))

        bool_mask = mx.random.uniform(shape=(1, 1, 33, 67)) > 0.2
        additive_mask = mx.where(bool_mask, 0.0, -1e4).astype(mx.bfloat16)
        for mask in (bool_mask, additive_mask):
            ref = mlx_ref_attn(q, k, v, scale, mask)
            out = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=scale, mask=mask, force_fused=True
            )
            self.assertTrue(mx.allclose(ref, out, atol=1e-2, rtol=1e-2))

        q_same = mx.random.normal(shape=(1, 8, 33, D)).astype(mx.bfloat16)
        k_same = mx.random.normal(shape=(1, 2, 67, D)).astype(mx.bfloat16)
        v_slice = mx.random.normal(shape=(1, 2, 67, D // 4)).astype(mx.bfloat16)
        v_same = mx.tile(v_slice, (1, 1, 1, 4))
        out_same = mx.fast.scaled_dot_product_attention(
            q_same, k_same, v_same, scale=scale, force_fused=True
        )
        for d_group in range(1, 4):
            self.assertTrue(
                mx.array_equal(
                    out_same[..., : D // 4],
                    out_same[..., d_group * D // 4 : (d_group + 1) * D // 4],
                )
            )

        sinks = mx.random.normal(shape=(8,)).astype(mx.bfloat16)
        ref = mlx_ref_attn(q, k, v, scale, sinks=sinks)
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=scale, sinks=sinks, force_fused=True
        )
        self.assertTrue(mx.allclose(ref, out, atol=1e-2, rtol=1e-2))

    def test_sdpa_vector_kv_transposed_head_seq(self):
        D = 64
        Nq = 4
        Nkv = 1
        scale = 1.0
        mx.random.seed(0)
        q = 5e-1 * mx.random.normal(shape=(1, Nq, 1, D))

        lengths = [43, 4096]
        for L in lengths:
            k = 5e-1 * mx.random.normal(shape=(1, L, Nkv, D))
            v = 5e-1 * mx.random.normal(shape=(1, L, Nkv, D))
            k = k.swapaxes(1, 2)
            v = v.swapaxes(1, 2)
            masks = [
                mx.array(True),
                mx.array([True] * (L - 10) + [False] * 10),
                mx.random.uniform(shape=(Nq, 1, L)) > 0.2,
                mx.random.uniform(shape=(L, 1, Nq)).T > 0.2,
            ]

            for m in masks:
                ref = mlx_primitives_sdpa(q, k, v, scale, mask=m)
                out = mx.fast.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    scale=scale,
                    mask=m,
                )
                self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

    def test_sdpa_vector(self):
        D = 64
        L = 43
        Nq = 4
        Nkv = 1
        scale = 1.0
        tol = 1e-3 if mx.cuda.is_available() else 1e-4
        mx.random.seed(0)
        q = 5e-1 * mx.random.normal(shape=(1, Nq, 1, D))
        k = 5e-1 * mx.random.normal(shape=(1, Nkv, L, D))
        v = 5e-1 * mx.random.normal(shape=(1, Nkv, L, D))

        with self.assertRaises(ValueError):
            mx.fast.scaled_dot_product_attention(
                q,
                k,
                v,
                scale=scale,
                mask=mx.full((Nq, 2, L), False),
            )

        masks = [
            None,
            mx.array(True),
            mx.array([True] * (L - 10) + [False] * 10),
            mx.random.uniform(shape=(Nq, 1, L)) > 0.2,
            mx.random.uniform(shape=(L, 1, Nq)).T > 0.2,
            mx.random.uniform(shape=(Nq, 1, L)),
            mx.random.uniform(shape=(L, 1, Nq)).T,
            mx.log(mx.random.uniform(shape=(Nq, 1, L)) > 0.2),
            mx.log(mx.random.uniform(shape=(L, 1, Nq)).T > 0.2),
            "causal",
        ]
        for m in masks:
            ref = mlx_primitives_sdpa(q, k, v, scale, mask=m)
            out = mx.fast.scaled_dot_product_attention(
                q,
                k,
                v,
                scale=scale,
                mask=m,
            )
            self.assertTrue(mx.allclose(ref, out, atol=tol, rtol=tol))

        L = 4096
        scale = 1.0
        mx.random.seed(0)
        q = 5e-1 * mx.random.normal(shape=(1, Nq, 1, D))
        k = 5e-1 * mx.random.normal(shape=(1, Nkv, L, D))
        v = 5e-1 * mx.random.normal(shape=(1, Nkv, L, D))

        masks = [
            mx.array(True),
            mx.array([True] * (L - 10) + [False] * 10),
            mx.random.uniform(shape=(Nq, 1, L)) > 0.2,
            mx.random.uniform(shape=(L, 1, Nq)).T > 0.2,
            mx.random.uniform(shape=(Nq, 1, L)),
            mx.random.uniform(shape=(L, 1, Nq)).T,
            mx.log(mx.random.uniform(shape=(Nq, 1, L)) > 0.2),
            mx.log(mx.random.uniform(shape=(L, 1, Nq)).T > 0.2),
            "causal",
        ]
        for m in masks:
            ref = mlx_primitives_sdpa(q, k, v, scale, mask=m)
            out = mx.fast.scaled_dot_product_attention(
                q,
                k,
                v,
                scale=scale,
                mask=m,
            )
            self.assertTrue(mx.allclose(ref, out, atol=tol, rtol=tol))

    @unittest.skipIf(not mx.is_available(mx.gpu), "too slow on CPU")
    @unittest.skipIf(mx.cuda.is_available() and "CI" in os.environ, "not enough memory")
    def test_sdpa_vector_gqa_long(self):
        scale = 1.0
        mx.random.seed(0)
        for Nq, Nkv, D in [
            (32, 4, 128),
            (64, 8, 64),
            (48, 4, 128),
            (64, 4, 128),
            (16, 2, 256),
        ]:
            for B, L in [(1, 8192), (1, 8201), (2, 8192)]:
                q = 5e-1 * mx.random.normal(shape=(B, Nq, 1, D))
                k = 5e-1 * mx.random.normal(shape=(B, Nkv, L + 32, D))[:, :, :L]
                v = 5e-1 * mx.random.normal(shape=(B, Nkv, L + 32, D))[:, :, :L]
                kr = mx.repeat(k, Nq // Nkv, axis=1)
                vr = mx.repeat(v, Nq // Nkv, axis=1)
                ref = mlx_primitives_sdpa(q, kr, vr, scale)
                out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
                self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

    @unittest.skipIf(not mx.metal.is_available(), "Metal kernel path only")
    def test_sdpa_vector_d96_v64(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        mx.random.seed(0)
        scale = 96**-0.5
        # Include MiniCPM3 heads and GQA to reach two-pass on smaller GPUs.
        cells = [(1, 40, 40, 1, 127), (1, 40, 40, 8, 1025), (2, 4, 2, 4, 4097)]
        for dtype, (B, qH, kH, qL, kL) in product(
            (mx.float32, mx.float16, mx.bfloat16), cells
        ):
            q = mx.random.normal((B, qL, qH, 96)).astype(dtype)
            q = q.transpose(0, 2, 1, 3)
            k = mx.random.normal((B, kH, kL + 32, 96)).astype(dtype)[:, :, :kL]
            v = mx.random.normal((B, kH, kL + 32, 64)).astype(dtype)[:, :, :kL]
            masks = (
                None,
                "causal",
                mx.arange(kL) < kL - 3,
                mx.random.normal((qL, kL)).astype(dtype),
            )
            for mask in masks:
                with self.subTest(
                    dtype=dtype, cell=(B, qH, kH, qL, kL), mask=type(mask).__name__
                ):
                    # GPU float32 GEMM may use TF32; keep the reference exact.
                    with mx.stream(mx.cpu):
                        ref = mlx_ref_attn(
                            q.astype(mx.float32),
                            k.astype(mx.float32),
                            v.astype(mx.float32),
                            scale,
                            mask,
                        )
                    out = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale, mask=mask, force_fused=True
                    )
                    self.assertEqual(out.shape, (B, qH, qL, 64))
                    tol = (
                        1e-5
                        if dtype == mx.float32
                        else (3e-3 if dtype == mx.float16 else 2e-2)
                    )
                    self.assertTrue(mx.allclose(ref, out, atol=tol, rtol=tol))

    @unittest.skipIf(not mx.metal.is_available(), "Metal kernel path only")
    def test_sdpa_vector_head_dim_512(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        # gemma-4 global attention: 32 query heads over 4 key/value heads.
        D = 512
        Nq, Nkv = 32, 4
        scale = D**-0.5
        mx.random.seed(0)

        sdpa = mx.fast.scaled_dot_product_attention
        with mx.config.scoped_update(MLX_SDPA_D512_MIN_KL=0):
            # GQA 1 tries one pass, GQA 8 uses two. The last two need 1024 threads.
            shapes = ((Nkv, Nkv, 1), (Nq, Nkv, 1), (32, 1, 1), (16, 1, 2))
            dtypes = (mx.float32, mx.float16, mx.bfloat16)
            for (H, Hkv, L), dtype in product(shapes, dtypes):
                with self.subTest(heads=H, kv_heads=Hkv, length=L, dtype=dtype):
                    q = mx.random.normal((1, L, H, D), dtype).swapaxes(1, 2)
                    k = mx.random.normal((1, Hkv, 128, D), dtype)
                    v = mx.random.normal(k.shape, dtype)
                    mask = "causal" if L == 2 else None
                    with mx.stream(mx.cpu):
                        ref = mlx_ref_attn(q, k, v, scale, mask)
                    out = sdpa(q, k, v, scale=scale, mask=mask, force_fused=True)
                    atol = 1e-5 if dtype == mx.float32 else 2e-2
                    self.assertEqualArray(out, ref, atol=atol, rtol=1e-5)

            # Scale Q before the dot product to avoid overflowing float32.
            for dtype in (mx.bfloat16, mx.float32):
                q = mx.zeros((1, 32, 1, D), dtype)
                k = mx.zeros((1, 1, 512, D), dtype)
                v = mx.zeros_like(k)
                q[..., 0], k[..., -1, 0], v[..., -1, :] = 2.0**100, 2.0**40, 1
                out = sdpa(q, k, v, scale=2.0**-40, force_fused=True)
                self.assertTrue(mx.all(out == 1))

            # Test 2-pass kernel.
            for L, dtype in product((8192, 8201), dtypes):
                with self.subTest(L=L, dtype=dtype):
                    q = mx.random.normal(shape=(1, Nq, 1, D), dtype=dtype)
                    k = mx.random.normal(shape=(1, Nkv, L, D), dtype=dtype)
                    v = mx.random.normal(shape=(1, Nkv, L, D), dtype=dtype)
                    with mx.stream(mx.cpu):
                        ref = mlx_ref_attn(q, k, v, scale)
                    out = sdpa(q, k, v, scale=scale, force_fused=True)
                    atol = 1e-5 if dtype == mx.float32 else 2e-2
                    self.assertEqualArray(out, ref, atol=atol, rtol=1e-5)

            # Test other heads.
            for q_heads, kv_heads in ((8, 8), (32, 8)):
                with self.subTest(q_heads=q_heads, kv_heads=kv_heads):
                    q = mx.random.normal(shape=(1, q_heads, 1, D))
                    k = mx.random.normal(shape=(1, kv_heads, L, D))
                    v = mx.random.normal(shape=(1, kv_heads, L, D))
                    with mx.stream(mx.cpu):
                        ref = mlx_ref_attn(q, k, v, scale)
                    out = sdpa(q, k, v, scale=scale, force_fused=True)
                    self.assertEqualArray(out, ref, atol=1e-4, rtol=1e-4)

            # Test batched.
            B = 2
            sinks = 10 * mx.random.normal(shape=(Nq,))
            q = mx.random.normal(shape=(B, Nq, 1, D))
            for L in (256, 8192):
                k = mx.random.normal(shape=(B, Nkv, L, D))
                v = mx.random.normal(shape=(B, Nkv, L, D))
                for s_in in (None, sinks):
                    with self.subTest(L=L, sinks=s_in is not None):
                        with mx.stream(mx.cpu):
                            ref = mlx_ref_attn(q, k, v, scale, sinks=s_in)
                        out = sdpa(q, k, v, scale=scale, sinks=s_in, force_fused=True)
                        self.assertEqualArray(out, ref, atol=1e-4, rtol=1e-4)

            # Each transposed query should select the keys with the same sign.
            q = mx.ones((2, 1, 2, D), mx.float16)
            q[0] = -1
            q = q.swapaxes(0, 2)
            k = mx.repeat(q, 512, axis=2)
            self.assertEqualArray(sdpa(q, k, k, scale=1, force_fused=True), q)

    def test_sdpa_fully_masked(self):
        Lkv = 8
        mask = mx.array(False)
        for D in [128]:
            for Lq in [1, 8, 32]:
                q = mx.random.normal(shape=(1, 4, Lq, D))
                k = mx.random.normal(shape=(1, 4, Lkv, D))
                v = mx.random.normal(shape=(1, 4, Lkv, D))

                out = mx.fast.scaled_dot_product_attention(q, k, v, mask=mask, scale=1)
                self.assertFalse(mx.any(mx.isnan(out)))

    def test_sdpa_fully_masked_row(self):
        # A query row with no visible key gives zero output and zero gradient
        # on fused and unfused paths, and the other rows are unaffected.
        mx.random.seed(0)
        L = 4
        mask = mx.ones((1, 1, L, L), dtype=mx.bool_)
        mask[..., 1, :] = False
        # D=4 uses the unfused fallback; D=64 supports the fused kernel.
        for D, fused in ((4, False), (64, True)):
            with self.subTest(fused=fused):
                q = mx.random.normal(shape=(1, 2, L, D))
                k = mx.random.normal(shape=(1, 2, L, D))
                v = mx.random.normal(shape=(1, 2, L, D))
                scale = 1.0 / D**0.5

                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask=mask
                )
                ref = mlx_primitives_sdpa(q, k, v, scale=scale, mask=None)
                self.assertTrue(
                    mx.array_equal(out[..., 1, :], mx.zeros_like(out[..., 1, :]))
                )
                for i in (0, 2, 3):
                    self.assertTrue(
                        mx.allclose(
                            out[..., i, :], ref[..., i, :], atol=1e-4, rtol=1e-4
                        )
                    )

                def loss(q, k, v):
                    return mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale, mask=mask
                    )[..., 1, :].sum()

                dq, dk, dv = mx.grad(loss, argnums=(0, 1, 2))(q, k, v)
                for g in (dq, dk, dv):
                    self.assertFalse(mx.any(mx.isnan(g)))
                    self.assertEqual(mx.abs(g).max().item(), 0.0)

    def test_sdpa_inf_score(self):
        Lkv = 8
        for D in [4, 128]:
            for Lq in [1, 8]:
                q = mx.ones(shape=(1, 4, Lq, D))
                k = mx.ones(shape=(1, 4, Lkv, D))
                v = mx.random.normal(shape=(1, 4, Lkv, D))
                k[..., 0, :] = -float("inf")
                ref = mlx_primitives_sdpa(q, k, v, scale=1, mask=None)
                out = mx.fast.scaled_dot_product_attention(q, k, v, mask=None, scale=1)
                self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

    def test_sdpa_few_query(self):
        D = 64
        L = 43
        Lq = 8
        Nq = 8
        Nkv = 1
        scale = 1.0
        mx.random.seed(0)
        q = 5e-1 * mx.random.normal(shape=(1, Lq, Nq, D))
        q = q.swapaxes(1, 2)
        k = 5e-1 * mx.random.normal(shape=(1, Nkv, L, D))
        v = 5e-1 * mx.random.normal(shape=(1, Nkv, L, D))

        masks = [
            None,
            mx.array(True),
            mx.array([True] * (L - 10) + [False] * 10),
            mx.random.uniform(shape=(Nq, 1, L)) > 0.2,
            mx.random.uniform(shape=(L, 1, Nq)).T > 0.2,
            "causal",
        ]
        for m in masks:
            ref = mlx_primitives_sdpa(q, k, v, scale, mask=m)
            out = mx.fast.scaled_dot_product_attention(
                q,
                k,
                v,
                scale=scale,
                mask=m,
            )
            self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

        L = 4096
        scale = 1.0
        mx.random.seed(0)
        q = 5e-1 * mx.random.normal(shape=(1, Nq, Lq, D))
        k = 5e-1 * mx.random.normal(shape=(1, Nkv, L, D))
        v = 5e-1 * mx.random.normal(shape=(1, Nkv, L, D))

        masks = [
            None,
            mx.array(True),
            mx.array([True] * (L - 10) + [False] * 10),
            mx.random.uniform(shape=(Nq, 1, L)) > 0.2,
            mx.random.uniform(shape=(L, 1, Nq)).T > 0.2,
            "causal",
        ]
        for m in masks:
            ref = mlx_primitives_sdpa(q, k, v, scale, mask=m)
            out = mx.fast.scaled_dot_product_attention(
                q,
                k,
                v,
                scale=scale,
                mask=m,
            )
            self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

    @unittest.skipIf(not mx.metal.is_available(), "Metal kernel path only")
    def test_sdpa_short_query_many_heads(self):
        key = mx.random.key(0)
        for D, (qH, kH), qL, kL, mask, dtype in product(
            (64, 128, 256),
            ((24, 4), (28, 4)),
            (6, 8),
            (128, 1985),
            (None, "causal"),
            (mx.bfloat16, mx.float16, mx.float32),
        ):
            with self.subTest(D=D, qH=qH, kH=kH, qL=qL, kL=kL, mask=mask, dtype=dtype):
                key, k1, k2 = mx.random.split(key, 3)
                q = mx.random.normal((1, qL, qH, D), dtype, key=k1).swapaxes(1, 2)
                cache = mx.random.normal((2, 1, kH, kL + 64, D), dtype, key=k2)
                k = cache[0, :, :, :kL]
                v = cache[1, :, :, :kL]
                scale = D**-0.5
                ref = mlx_ref_attn(
                    q.astype(mx.float32),
                    k.astype(mx.float32),
                    v.astype(mx.float32),
                    scale=scale,
                    mask=mask,
                )
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask=mask, force_fused=True
                )
                tol = {mx.bfloat16: 2e-2, mx.float16: 5e-3, mx.float32: 1e-4}[dtype]
                self.assertTrue(
                    mx.allclose(ref, out.astype(mx.float32), atol=tol, rtol=tol)
                )

    @unittest.skipIf(not mx.metal.is_available(), "Metal kernel path only")
    def test_sdpa_split_large_values(self):
        q = mx.zeros((1, 24, 6, 128), dtype=mx.float16)
        k = mx.zeros((1, 4, 128, 128), dtype=mx.float16)
        v = mx.full((1, 4, 128, 128), 10000, dtype=mx.float16)
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=128**-0.5, force_fused=True
        )
        self.assertTrue(mx.all(mx.isfinite(out)))
        self.assertTrue(mx.allclose(out, mx.full_like(out, 10000)))

    @unittest.skip("Different head and value dims is not enabled")
    def test_sdpa_vector_value_dims(self):
        D = 192
        V = 128
        Nq = 4
        Nkv = 1
        scale = 1.0
        mx.random.seed(0)

        for L in [43, 128, 237, 8192]:
            q = 5e-1 * mx.random.normal(shape=(1, Nq, 1, D))
            k = 5e-1 * mx.random.normal(shape=(1, Nkv, L, D))
            v = 5e-1 * mx.random.normal(shape=(1, Nkv, L, V))
            ref = mlx_primitives_sdpa(q, k, v, scale)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
            self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

    def test_sdpa_vector_batched(self):
        D = 64
        q = mx.random.normal(shape=(2, 1, 3, D))
        k = mx.random.normal(shape=(2, 1, 3, D))
        v = mx.random.normal(shape=(2, 1, 3, D))

        out = mx.fast.scaled_dot_product_attention(q, k, v, mask=None, scale=1.0)
        ref = mlx_ref_attn(q, k, v)
        self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

        q = mx.random.normal(shape=(2, 4, 3, D))
        out = mx.fast.scaled_dot_product_attention(q, k, v, mask=None, scale=1.0)
        ref = mlx_ref_attn(q, k, v)
        self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

        q = mx.random.normal(shape=(2, 3, 4, D)).swapaxes(1, 2)
        out = mx.fast.scaled_dot_product_attention(q, k, v, mask=None, scale=1.0)
        ref = mlx_ref_attn(q, k, v)
        self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

        k = mx.random.normal(shape=(2, 3, 1, D)).swapaxes(1, 2)
        out = mx.fast.scaled_dot_product_attention(q, k, v, mask=None, scale=1.0)
        ref = mlx_ref_attn(q, k, v)
        self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

        q = mx.random.normal(shape=(2, 4, 3, D))
        k = mx.random.normal(shape=(2, 3, 2, D)).swapaxes(1, 2)
        v = mx.random.normal(shape=(2, 2, 3, D))
        out = mx.fast.scaled_dot_product_attention(q, k, v, mask=None, scale=1.0)
        ref = mlx_ref_attn(q, k, v)
        self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

        q = mx.random.normal(shape=(2, 4, 3, D))
        k = mx.random.normal(shape=(2, 1, 3, D))
        v = mx.random.normal(shape=(2, 1, 3, D))
        mask = 10 * mx.random.normal(shape=(1, 2, 3, 3)).swapaxes(0, 1)
        out = mx.fast.scaled_dot_product_attention(q, k, v, mask=mask, scale=1.0)
        ref = mlx_ref_attn(q, k, v, mask=mask)
        self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

    @unittest.skipIf(not mx.metal.is_available(), "Metal kernel path only")
    def test_sdpa_vector_2pass_threadgroup_limit(self):
        for dtype, D, q_heads, kv_heads, q_len in (
            (mx.float16, 192, 32, 8, 8),
            (mx.float16, 256, 24, 4, 5),
            (mx.float16, 256, 32, 4, 4),
            (mx.bfloat16, 256, 24, 4, 5),
            (mx.bfloat16, 256, 32, 4, 4),
            (mx.float32, 192, 32, 8, 8),
            (mx.float32, 256, 24, 4, 5),
            (mx.float32, 256, 32, 4, 4),
        ):
            # float16 only exceeded the limit without a causal mask, so cover
            # all three mask kinds.
            bool_mask = mx.random.uniform(shape=(1, 1, q_len, 1029)) < 0.5
            for mask in ("causal", None, bool_mask):
                mask_name = mask if not isinstance(mask, mx.array) else "bool"
                with self.subTest(dtype=dtype, D=D, q_len=q_len, mask=mask_name):
                    self.assertGreater(32 * q_heads // kv_heads * q_len, 896)
                    q = mx.random.normal(shape=(1, q_heads, q_len, D), dtype=dtype)
                    k = mx.random.normal(shape=(1, kv_heads, 1029, D), dtype=dtype)
                    v = mx.random.normal(shape=(1, kv_heads, 1029, D), dtype=dtype)
                    scale = D**-0.5

                    out = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale, mask=mask, force_fused=True
                    )
                    ref = mlx_ref_attn(
                        q.astype(mx.float32),
                        k.astype(mx.float32),
                        v.astype(mx.float32),
                        scale=scale,
                        mask=mask,
                    )
                    atol = 1e-4 if dtype == mx.float32 else 2e-3
                    if dtype == mx.bfloat16:
                        atol = 2e-2
                    self.assertTrue(mx.allclose(out.astype(mx.float32), ref, atol=atol))

    @unittest.skipIf(not mx.is_available(mx.gpu), "GPU kernel path only")
    def test_sdpa_blocks_env_override(self):
        # MLX_SDPA_BLOCKS used to be applied as-is, and values that are not
        # a multiple of 32 silently corrupted the 2-pass vector output. The
        # override is now rounded up to a multiple of 32.
        D = 128
        q = mx.random.normal(shape=(1, 32, 1, D), dtype=mx.float16)
        k = mx.random.normal(shape=(1, 8, 8192, D), dtype=mx.float16)
        v = mx.random.normal(shape=(1, 8, 8192, D), dtype=mx.float16)
        ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5)
        for blocks in (16, 33, 48, 100):
            with mx.config.scoped_update(MLX_SDPA_BLOCKS=blocks):
                out = mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5)
                self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

    @unittest.skipIf(not mx.is_available(mx.gpu), "too slow on CPU")
    def test_sdpa(self):
        # fmt: off
        shapes_64 = [
            # (  B,   qsl,   ksl, head_dim, n_qh, n_kvh)
            (  1,    20,    20,       64,    3,     3),
            (  1,    63,    63,       64,   24,    24),
            (  1,   129,   129,       64,   24,    24),
            (  1,   400,   400,       64,   24,    24),
            (  1,   128,   128,       64,   32,    32),
            (  1,    64,   128,       64,   32,    32),
            (  1,    65,   128,       64,   32,     8),
            (  1,    64,   127,       64,   32,     8),
            (  1,    65,   127,       64,   32,     8),
            (  1,   127,    65,       64,   32,     8),
        ]
        shapes_128 = [
            # (  B,   qsl,   ksl, head_dim, n_qh, n_kvh)
            (  1,   128,   128,      128,   32,     8),
            (  1,    64,   128,      128,   32,     8),
            (  1,    65,   127,      128,   32,     8),
            (  1,   127,    65,      128,   32,     8),
        ]
        for ksl in [7, 9, 32, 63, 67, 129, 400, 2000]:
            shapes_128.append((1, 1, ksl, 128, 32, 32))
            shapes_128.append((1, 1, ksl, 128, 32, 8))
        # fmt: on

        shapes = shapes_64 + shapes_128
        dtypes = [mx.float16]
        if mx.metal.is_available():
            dtypes.append(mx.float32)
        masks = [None, "additive", "bool", "causal"]
        transposes = (False, True)

        for dtype, t, mask_str, (B, qL, kL, D, qH, kH) in product(
            dtypes, transposes, masks, shapes
        ):
            with self.subTest(
                B=B,
                qsl=qL,
                ksl=kL,
                head_dim=D,
                n_q_heads=qH,
                n_kv_heads=kH,
                mask=mask_str,
                transpose=t,
                dtype=dtype,
            ):
                q, k, v, scale, mask = prepare_inputs(
                    B, qL, kL, D, qH, kH, mask_str, t, dtype
                )

                out_ref = do_attention(mlx_ref_attn, q, k, v, scale, mask, t)

                with mx.config.scoped_update(MLX_ENABLE_TF32=0):
                    out_fst = do_attention(
                        mx.fast.scaled_dot_product_attention,
                        q,
                        k,
                        v,
                        scale,
                        mask,
                        t,
                    )

                # For causal mask when qL > kL, first qL-kL rows are undefined
                # Compare only the valid portion
                if mask_str == "causal" and qL > kL:
                    offset = qL - kL
                    if t:  # transpose=True: shape is (B, qL, qH, D)
                        out_ref = out_ref[:, offset:, :, :]
                        out_fst = out_fst[:, offset:, :, :]
                    else:  # transpose=False: shape is (B, qH, qL, D)
                        out_ref = out_ref[:, :, offset:, :]
                        out_fst = out_fst[:, :, offset:, :]

                atol = 2e-5 if dtype == mx.float32 else 3e-4

                self.assertListEqual(list(out_ref.shape), list(out_fst.shape))

                diff = mx.abs(out_fst - out_ref) - atol * mx.abs(out_ref)
                self.assertLessEqual(mx.max(diff).item(), atol)

    @unittest.skipIf(not mx.is_available(mx.gpu), "too slow on CPU")
    @unittest.skipIf(mx.cuda.is_available() and "CI" in os.environ, "not enough memory")
    def test_sdpa_long_masked_sequence(self):
        # Test for int16 overflow in steel_attention_nax.h mask
        # indexing (col_pos declared as short, overflows when kL > 32767).
        D = 64
        dtype = mx.float16
        atol = 1e-3  # Slightly looser than test_sdpa due to long masked sequences

        for kL, active in [
            (8192, 1024),
            (36864, 1024),
            (49152, 1024),
            (66048, 1024),
        ]:
            with self.subTest(kL=kL, active=active):
                mx.random.seed(0)
                qH, kH, qL = 32, 16, 512
                scale = 1.0 / math.sqrt(D)

                q = mx.random.normal(shape=(1, qH, qL, D)).astype(dtype)
                k = mx.random.normal(shape=(1, kH, kL, D)).astype(dtype)
                v = mx.random.normal(shape=(1, kH, kL, D)).astype(dtype)

                # Additive mask: -1e4 for inactive, 0 for last `active` positions
                mask = mx.full((1, 1, 1, kL), -1e4, dtype=dtype)
                mask[..., kL - active :] = 0.0

                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask=mask
                )
                ref = mlx_ref_attn(q, k, v, scale=scale, mask=mask)

                self.assertFalse(mx.isnan(out).any().item())
                self.assertListEqual(list(out.shape), list(ref.shape))

                diff = mx.abs(out - ref) - atol * mx.abs(ref)
                self.assertLessEqual(mx.max(diff).item(), atol)

    def test_sdpa_broadcast_mask(self):
        mask = mx.array(True)
        D = 64
        Nq = 4
        Nkv = 1
        scale = 1.0
        L = 256

        mx.random.seed(0)
        q = 5e-1 * mx.random.normal(shape=(1, Nq, L, D))
        k = 5e-1 * mx.random.normal(shape=(1, Nkv, L, D))
        v = 5e-1 * mx.random.normal(shape=(1, Nkv, L, D))
        ref = mlx_primitives_sdpa(q, k, v, scale, mask=mask)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

    def test_sdpa_noncontiguous_inputs(self):
        mask = mx.ones(shape=(4, 1, 7, 7), dtype=mx.bool_)
        mx.random.seed(0)
        q = mx.random.normal(shape=(4, 7, 32, 64)).swapaxes(1, 2)

        k = mx.random.normal(shape=(4, 7, 8, 64)).swapaxes(1, 2)
        v = mx.random.normal(shape=(4, 7, 8, 64)).swapaxes(1, 2)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=mask)
        ref = mlx_ref_attn(q, k, v, scale=1.0, mask=mask)
        self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

    def test_sdpa_vector_reversed_mask(self):
        mx.random.seed(0)
        q = mx.random.normal(shape=(1, 2, 1, 64))
        k = mx.random.normal(shape=(1, 2, 16, 64))
        v = mx.random.normal(shape=(1, 2, 16, 64))
        masks = [
            mx.random.normal(shape=(1, 2, 1, 16))[..., ::-1],
            (mx.arange(16) % 3 != 0).reshape(1, 1, 1, 16)[..., ::-1],
        ]
        for mask in masks:
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)
            ref = mlx_ref_attn(q, k, v, scale=0.125, mask=mask)
            self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

    def test_sdpa_promote_mask(self):
        mask = mx.array(2.0, mx.bfloat16)
        D = 64
        Nq = 4
        Nkv = 1
        scale = 1.0
        L = 256

        mx.random.seed(0)
        q = 5e-1 * mx.random.normal(shape=(1, Nq, L, D))
        k = 5e-1 * mx.random.normal(shape=(1, Nkv, L, D))
        v = 5e-1 * mx.random.normal(shape=(1, Nkv, L, D))
        ref = mlx_primitives_sdpa(q, k, v, scale, mask=mask)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        self.assertTrue(mx.allclose(ref, out, atol=1e-4, rtol=1e-4))

    def test_sdpa_nan_bug(self):
        N = 128
        q_shape = (1, 1, N, 128)
        kv_shape = (1, 1, N, 128)
        q = mx.random.uniform(shape=q_shape)
        k = mx.random.uniform(shape=kv_shape)
        v = mx.random.uniform(shape=kv_shape)

        # Make boolean window causal mask
        linds = rinds = mx.arange(N)
        linds = linds[:, None]
        rinds = rinds[None]
        mask = linds >= rinds
        mask = mask & (linds <= rinds + 111)

        out = mx.fast.scaled_dot_product_attention(q, k, v, mask=mask, scale=1.0)
        expected = mlx_ref_attn(q, k, v, mask=mask, scale=1.0)
        self.assertFalse(mx.isnan(out).any().item())
        self.assertLessEqual(mx.abs(out - expected).max().item(), 1e-4)

        # And an additive one
        mask = mx.log(mask)

        out = mx.fast.scaled_dot_product_attention(q, k, v, mask=mask, scale=1.0)
        expected = mlx_ref_attn(q, k, v, mask=mask, scale=1.0)
        self.assertFalse(mx.isnan(out).any().item())
        self.assertLessEqual(mx.abs(out - expected).max().item(), 1e-4)

    def test_sdpa_attention_sinks(self):
        B = 2
        N_q = N_kv = 8
        T_q = T_kv = 128
        D = 64

        q = mx.random.normal(shape=(B, N_q, T_q, D))
        k = mx.random.normal(shape=(B, N_kv, T_kv, D))
        v = mx.random.normal(shape=(B, N_kv, T_kv, D))
        scale = D**-0.5

        # sinks should promote to correct type
        sinks = mx.random.normal(shape=(N_q,))
        with self.assertRaises(ValueError):
            mx.fast.scaled_dot_product_attention(
                q.astype(mx.float16),
                k.astype(mx.float16),
                v.astype(mx.float16),
                scale=scale,
                sinks=sinks,
            )

        # Wrong shapes
        sinks = mx.random.normal(shape=(N_q + 1,))
        with self.assertRaises(ValueError):
            mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks)

        sinks = mx.random.normal(shape=())
        with self.assertRaises(ValueError):
            mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, sinks=sinks)

        for T_q, T_kv, N_kv, dtype in product(
            (1, 128),
            (128, 4096),
            (2, 8),
            (mx.float16, mx.float32),
        ):
            with self.subTest(T_q=T_q, T_kv=T_kv, N_kv=N_kv, dtype=dtype):
                q = mx.random.normal(shape=(B, N_q, T_q, D), dtype=dtype)
                k = mx.random.normal(shape=(B, N_kv, T_kv, D), dtype=dtype)
                v = mx.random.normal(shape=(B, N_kv, T_kv, D), dtype=dtype)
                sinks = 10 * mx.random.normal(shape=(N_q,), dtype=dtype)

                expected = mlx_ref_attn(q, k, v, scale, sinks=sinks)
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, sinks=sinks
                )
                atol = 1e-5 if dtype == mx.float32 else 1e-2
                self.assertTrue(mx.allclose(out, expected, atol=atol))

    def test_sdpa_grad(self):
        # High tolerance due to cuDNN SDPA kernel requiring tf32.
        tolerance = {"rtol": 1e-2, "atol": 1e-2}

        def test_vjp(slow, fast, primals):
            cotan = mx.ones_like(primals[0])
            o1, vjp1 = mx.vjp(slow, primals, [cotan])
            o2, vjp2 = mx.vjp(fast, primals, [cotan])

            self.assertTrue(mx.allclose(o1[0], o2[0], **tolerance))
            for i in range(3):
                self.assertTrue(mx.allclose(vjp1[i], vjp2[i], **tolerance))

        def test_grad(slow, fast, args):
            g1 = mx.grad(slow)(*args)
            g2 = mx.grad(fast)(*args)

            self.assertTrue(mx.allclose(g1, g2, **tolerance))

        B, N_kv, T, D = (2, 8, 128, 64)
        scale = D**-0.5

        for N_q in (8, 32):
            q = mx.random.normal(shape=(B, N_q, T, D), dtype=mx.float16)
            k = mx.random.normal(shape=(B, N_kv, T, D), dtype=mx.float16)
            v = mx.random.normal(shape=(B, N_kv, T, D), dtype=mx.float16)

            mask_additive = mx.random.normal((B, N_q, T, T), dtype=mx.float16)
            mask_bool = mx.random.uniform(0, 1, (B, N_q, T, T), dtype=mx.float16) < 0.5

            for mask in (None, "causal", mask_additive, mask_bool):

                def sdpa_slow(q, k, v):
                    return mlx_ref_attn(q, k, v, scale=scale, mask=mask)

                def sdpa_fast(q, k, v):
                    return mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale, mask=mask
                    )

                test_vjp(sdpa_slow, sdpa_fast, [q, k, v])

                def loss_slow(q, k, v):
                    return mlx_ref_attn(q, k, v, scale=scale, mask=mask).sum()

                def loss_fast(q, k, v):
                    return mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale, mask=mask
                    ).sum()

                test_grad(loss_slow, loss_fast, [q, k, v])

    @unittest.skipIf(not mx.metal.is_available(), "Metal kernel path only")
    def test_sdpa_grad_short_query(self):
        # Under grad the forward is asked for the logsumexp, which the vector
        # kernels used for qL <= 8 do not produce, so these calls must take
        # the unfused path instead of raising.
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        mx.random.seed(0)
        B, kL, D = 2, 64, 64
        scale = D**-0.5

        for dtype, (H, Hk), qL, mask, has_sinks in product(
            (mx.float32, mx.float16),
            ((4, 4), (4, 2)),
            (1, 4, 8),
            (None, "causal"),
            (False, True),
        ):
            q = mx.random.normal((B, H, qL, D)).astype(dtype)
            k = mx.random.normal((B, Hk, kL, D)).astype(dtype)
            v = mx.random.normal((B, Hk, kL, D)).astype(dtype)
            sinks = mx.random.normal((H,)).astype(dtype) if has_sinks else None
            cotan = mx.random.normal((B, H, qL, D)).astype(dtype)

            def fast(q, k, v):
                return mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask=mask, sinks=sinks
                )

            def ref(q, k, v):
                return mlx_ref_attn(
                    q,
                    k,
                    v,
                    scale=scale,
                    mask=mask,
                    sinks=None if sinks is None else sinks.astype(mx.float32),
                )

            _, grads = mx.vjp(fast, [q, k, v], [cotan])
            mx.eval(grads)

            primals = [x.astype(mx.float32) for x in (q, k, v)]
            _, expected = mx.vjp(ref, primals, [cotan.astype(mx.float32)])

            tol = 1e-4 if dtype == mx.float32 else 5e-2
            for name, g, e in zip(("dq", "dk", "dv"), grads, expected):
                with self.subTest(
                    dtype=dtype,
                    heads=(H, Hk),
                    qL=qL,
                    mask=mask,
                    sinks=has_sinks,
                    grad=name,
                ):
                    self.assertTrue(
                        mx.allclose(g.astype(mx.float32), e, atol=tol, rtol=tol)
                    )

    @unittest.skipIf(not mx.metal.is_available(), "Metal kernel path only")
    def test_sdpa_grad_large_scores(self):
        # The fused backward rebuilds P = exp(scale * S - lse) from the scores
        # S = Q @ K.T and the float32 lse of the forward. If S is rounded to
        # half precision, large scores put the rounding error into the exponent
        # (and float16 S overflows), and the gradients blow up.
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        mx.random.seed(0)
        B, H, Hk, qL, kL, D = 2, 4, 2, 200, 232, 64
        scale = D**-0.5

        def rel_err(x, expected):
            x = x.astype(mx.float32)
            return (mx.linalg.norm(x - expected) / mx.linalg.norm(expected)).item()

        for dtype, mask in product((mx.bfloat16, mx.float16), (None, "causal")):
            q = 32 * mx.random.normal((B, H, qL, D))
            k = 32 * mx.random.normal((B, Hk, kL, D))
            # One key per kv head equal to a query, so the largest |q.k| is
            # about 6.5e4: past the float16 max, while scale * q.k still fits.
            k[:, :, 0] = q[:, :: H // Hk, -1]
            v = mx.random.normal((B, Hk, kL, D))
            cotan = mx.random.normal((B, H, qL, D))
            q, k, v, cotan = (x.astype(dtype) for x in (q, k, v, cotan))

            def fast(q, k, v):
                return mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask=mask, force_fused=True
                )

            def ref(q, k, v):
                return mlx_ref_attn(q, k, v, scale=scale, mask=mask)

            # The fused backward, with small tiles so it runs several ragged
            # tiles per axis.
            with mx.config.scoped_update(
                MLX_SDPA_VJP_FALLBACK=0, MLX_SDPA_VJP_BQ=64, MLX_SDPA_VJP_BK=48
            ):
                _, grads = mx.vjp(fast, [q, k, v], [cotan])
                mx.eval(grads)

            # The same values in float32
            primals = [x.astype(mx.float32) for x in (q, k, v)]
            _, expected = mx.vjp(ref, primals, [cotan.astype(mx.float32)])

            # dq and dk carry the half precision rounding of dS and dP; dv only
            # that of P.
            if dtype == mx.bfloat16:
                tols = (0.3, 0.3, 1e-2)
            else:
                tols = (5e-2, 5e-2, 2e-3)
            for name, g, e, tol in zip(("dq", "dk", "dv"), grads, expected, tols):
                with self.subTest(dtype=dtype, mask=mask, grad=name):
                    self.assertTrue(mx.all(mx.isfinite(g)).item())
                    self.assertLess(rel_err(g, e), tol)

    @unittest.skipIf(not mx.metal.is_available(), "Metal kernel path only")
    def test_sdpa_grad_small_cotangent(self):
        # Training cotangents are small. A float16 dS tile flushes them to zero.
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        mx.random.seed(0)
        B, H, Hk, qL, kL, D = 2, 4, 2, 200, 232, 64
        scale = D**-0.5

        def rel_err(x, expected):
            x = x.astype(mx.float32)
            return (mx.linalg.norm(x - expected) / mx.linalg.norm(expected)).item()

        for dtype, mask in product((mx.bfloat16, mx.float16), (None, "causal")):
            q = mx.random.normal((B, H, qL, D))
            k = mx.random.normal((B, Hk, kL, D))
            v = mx.random.normal((B, Hk, kL, D))
            cotan = 1e-5 * mx.random.normal((B, H, qL, D))
            q, k, v, cotan = (x.astype(dtype) for x in (q, k, v, cotan))

            def fast(q, k, v):
                return mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask=mask, force_fused=True
                )

            def ref(q, k, v):
                return mlx_ref_attn(q, k, v, scale=scale, mask=mask)

            with mx.config.scoped_update(
                MLX_SDPA_VJP_FALLBACK=0, MLX_SDPA_VJP_BQ=64, MLX_SDPA_VJP_BK=48
            ):
                _, grads = mx.vjp(fast, [q, k, v], [cotan])
                mx.eval(grads)

            primals = [x.astype(mx.float32) for x in (q, k, v)]
            _, expected = mx.vjp(ref, primals, [cotan.astype(mx.float32)])

            tol = 1e-2 if dtype == mx.bfloat16 else 5e-2
            for name, g, e in zip(("dq", "dk", "dv"), grads, expected):
                with self.subTest(dtype=dtype, mask=mask, grad=name):
                    self.assertLess(rel_err(g, e), tol)

    @unittest.skipIf(not mx.metal.is_available(), "Metal kernel path only")
    def test_sdpa_force_fused_metal(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        mx.random.seed(0)

        def make_qkv(qL, kL, D, qH=8, kH=8, dtype=mx.float16):
            q = mx.random.normal((1, qH, qL, D), dtype)
            k = mx.random.normal((1, kH, kL, D), dtype)
            v = mx.random.normal((1, kH, kL, D), dtype)
            return q, k, v

        # Full attention kernel.
        for D, qL, kL, mask, dtype in product(
            (192, 256),
            (9, 16),
            (31, 512),
            (None, "causal"),
            (mx.bfloat16, mx.float32),
        ):
            with self.subTest(head_dim=D, qL=qL, kL=kL, mask=mask):
                q, k, v = make_qkv(qL, kL, D, 8, 4)
                scale = D**-0.5
                ref = mlx_ref_attn(q, k, v, scale=scale, mask=mask)
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask=mask, force_fused=True
                )
                tol = 1e-2 if dtype == mx.bfloat16 else 1e-3
                self.assertTrue(mx.allclose(ref, out, atol=tol, rtol=tol))

        # Vector attention kernel.
        for D in (192, 256, 512):
            with self.subTest(head_dim=D):
                with mx.config.scoped_update(MLX_SDPA_D512_MIN_KL=0):
                    q, k, v = make_qkv(4, 16385, D, 4, 2)
                    scale = D**-0.5
                    ref = mlx_ref_attn(q, k, v, scale=scale)
                    out = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale, force_fused=True
                    )
                    self.assertTrue(mx.allclose(ref, out, atol=1e-3, rtol=1e-3))

        # No full attention fused kernels.
        with self.assertRaisesRegex(ValueError, "supports head dims"):
            q, k, v = make_qkv(16, 512, 1024)
            mx.fast.scaled_dot_product_attention(
                q, k, v, scale=1024**-0.5, force_fused=True
            )
        with self.assertRaisesRegex(
            ValueError, "query sequence to be no longer than the key sequence"
        ):
            q, k, v = make_qkv(32, 16, 64)
            mx.fast.scaled_dot_product_attention(
                q,
                k,
                v,
                scale=64**-0.5,
                mask="causal",
                force_fused=True,
            )

        # No vector attention fused kernels.
        with self.assertRaisesRegex(ValueError, "supports head dims"):
            q, k, v = make_qkv(1, 128, 72)
            mx.fast.scaled_dot_product_attention(
                q, k, v, scale=72**-0.5, force_fused=True
            )
        with self.assertRaisesRegex(ValueError, "GQA factor to be at most 32"):
            q, k, v = make_qkv(8, 128, 64, qH=32, kH=1)
            mx.fast.scaled_dot_product_attention(
                q, k, v, scale=64**-0.5, force_fused=True
            )

        # No CPU fused kernel.
        with mx.stream(mx.cpu):
            q, k, v = make_qkv(8, 128, 8)
            with self.assertRaisesRegex(ValueError, "require a GPU"):
                mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=64**-0.5, force_fused=True
                )

    @unittest.skipIf(not mx.cuda.is_available(), "CUDA kernel path only")
    def test_sdpa_force_fused_cuda(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")

        def make_qkv(qL, kL, D, qH=8, kH=8):
            q = mx.random.normal((1, qH, qL, D), mx.float16)
            k = mx.random.normal((1, kH, kL, D), mx.float16)
            v = mx.random.normal((1, kH, kL, D), mx.float16)
            return q, k, v

        # Vector attention kernel.
        for D in (64, 96, 128, 256):
            with self.subTest(head_dim=D):
                q, k, v = make_qkv(3, 128, D, 4, 2)
                scale = D**-0.5
                ref = mlx_ref_attn(q, k, v, scale=scale)
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, force_fused=True
                )
                self.assertTrue(mx.allclose(ref, out, atol=1e-3, rtol=1e-3))

    def test_sdpa_sliced(self):
        N = 8
        D = 64
        scale = D**-0.5

        for B, T_q, T_kv, offset, mask in product(
            (1, 2, 4),
            (1, 8),
            (256, 512),
            (8, 9, 64, 79),
            (None, "causal"),
        ):
            with self.subTest(B=B, T_q=T_q, T_kv=T_kv, offset=offset, mask=mask):
                q = mx.random.normal((B, N, T_q, D), mx.float16)
                k = mx.random.normal((B, N, T_kv, D), mx.float16)
                v = mx.random.normal((B, N, T_kv, D), mx.float16)

                k = k[..., :offset, :]
                v = v[..., :offset, :]

                ref = mlx_ref_attn(q, k, v, scale=scale, mask=mask)

                for i in range(2):
                    out = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale, mask=mask
                    )
                    self.assertTrue(mx.allclose(ref, out, rtol=1e-2, atol=1e-2))

    def test_sdpa_window_size(self):
        D = 64
        scale = D**-0.5

        qH = 4
        kH = 2

        for qL, kL, window, causal, sinks, mask_type in product(
            (1, 7, 16),
            (16, 33),
            (1, 3, 16, 100),
            (False, True),
            (False, True),
            (None, "bool", "additive"),
        ):
            if qL > kL or (causal and mask_type is not None):
                continue
            with self.subTest(
                qL=qL,
                kL=kL,
                window=window,
                causal=causal,
                sinks=sinks,
                mask_type=mask_type,
            ):
                q = mx.random.normal((2, qH, qL, D))
                k = mx.random.normal((2, kH, kL, D))
                v = mx.random.normal((2, kH, kL, D))
                s = mx.random.normal((qH,)) if sinks else None

                arr_mask = None
                if mask_type == "bool":
                    arr_mask = mx.random.uniform(shape=(2, qH, qL, kL)) < 0.7
                    arr_mask[..., 0] = True
                elif mask_type == "additive":
                    arr_mask = mx.random.uniform(shape=(2, qH, qL, kL))

                # Reference: the window as a boolean array mask.
                ref_mask = make_window_mask(qL, kL, window)
                if causal:
                    ref_mask = ref_mask & make_causal_mask(qL, kL)

                if mask_type == "bool":
                    ref_mask = ref_mask & arr_mask
                elif mask_type == "additive":
                    ref_mask = mx.where(ref_mask, arr_mask, -mx.inf)
                ref = mlx_ref_attn(q, k, v, scale=scale, mask=ref_mask, sinks=s)

                kwargs = {"scale": scale, "sinks": s, "window_size": window}
                if causal:
                    kwargs["mask"] = "causal"
                elif arr_mask is not None:
                    kwargs["mask"] = arr_mask
                out = mx.fast.scaled_dot_product_attention(q, k, v, **kwargs)

                # Fused kernels return 0 for rows with no visible key (and no
                # sink), the reference returns a uniform average. Skip them.
                if mask_type == "bool" and not sinks:
                    valid = ref_mask.any(axis=-1, keepdims=True)
                    ref = mx.where(valid, ref, 0)
                    out = mx.where(valid, out, 0)
                self.assertTrue(mx.allclose(ref, out, atol=1e-5, rtol=1e-5))

    @unittest.skipIf(not mx.is_available(mx.gpu), "GPU kernel path only")
    @unittest.skipIf(mx.cuda.is_available() and "CI" in os.environ, "not enough memory")
    def test_sdpa_window_large(self):
        D = 128
        scale = D**-0.5

        qH = 8
        kH = 4

        for qL, kL, window, causal, sinks, mask_type in product(
            (3, 2050),
            (2050, 4096),
            (1024, 2048),
            (False, True),
            (False, True),
            (None, "bool"),
        ):
            if qL > kL or (causal and mask_type is not None):
                continue
            with self.subTest(
                qL=qL,
                kL=kL,
                window=window,
                causal=causal,
                sinks=sinks,
                mask_type=mask_type,
            ):
                q = mx.random.normal((2, qH, qL, D))
                k = mx.random.normal((2, kH, kL, D))
                v = mx.random.normal((2, kH, kL, D))
                s = mx.random.normal((qH,)) if sinks else None

                arr_mask = None
                if mask_type == "bool":
                    arr_mask = mx.random.uniform(shape=(2, qH, qL, kL)) < 0.7
                    arr_mask[..., 0] = True
                elif mask_type == "additive":
                    arr_mask = mx.random.uniform(shape=(2, qH, qL, kL))

                # Reference: the window as a boolean array mask.
                ref_mask = make_window_mask(qL, kL, window)
                if causal:
                    ref_mask = ref_mask & make_causal_mask(qL, kL)

                if mask_type == "bool":
                    ref_mask = ref_mask & arr_mask
                elif mask_type == "additive":
                    ref_mask = mx.where(ref_mask, arr_mask, -mx.inf)
                ref = mlx_ref_attn(q, k, v, scale=scale, mask=ref_mask, sinks=s)

                kwargs = {"scale": scale, "sinks": s, "window_size": window}
                if causal:
                    kwargs["mask"] = "causal"
                elif arr_mask is not None:
                    kwargs["mask"] = arr_mask
                out = mx.fast.scaled_dot_product_attention(q, k, v, **kwargs)

                # Fused kernels return 0 for rows with no visible key (and no
                # sink), the reference returns a uniform average. Skip them.
                if mask_type == "bool" and not sinks:
                    valid = ref_mask.any(axis=-1, keepdims=True)
                    ref = mx.where(valid, ref, 0)
                    out = mx.where(valid, out, 0)
                self.assertTrue(mx.allclose(ref, out, atol=1e-5, rtol=1e-5))

    @unittest.skipIf(not mx.metal.is_available(), "Metal kernel path only")
    def test_sdpa_window_int_max(self):
        int_max = (1 << 31) - 1
        for dtype, tol in (
            (mx.float32, 1e-4),
            (mx.float16, 1e-2),
            (mx.bfloat16, 2e-2),
        ):
            for qL, kL in ((16, 16), (4, 16)):
                q = mx.random.normal((1, 2, qL, 64)).astype(dtype)
                k = mx.random.normal((1, 2, kL, 64)).astype(dtype)
                v = mx.random.normal((1, 2, kL, 64)).astype(dtype)
                scale = 64**-0.5
                for mask in (None, "causal"):
                    ref = mlx_ref_attn(q, k, v, scale=scale, mask=mask)
                    for window in (int_max, int_max - 16):
                        with self.subTest(
                            dtype=dtype, qL=qL, kL=kL, mask=mask, window=window
                        ):
                            out = mx.fast.scaled_dot_product_attention(
                                q,
                                k,
                                v,
                                scale=scale,
                                mask=mask,
                                window_size=window,
                            )
                            self.assertTrue(mx.all(mx.isfinite(out)).item())
                            self.assertTrue(
                                mx.allclose(ref, out, atol=tol, rtol=tol).item()
                            )

    @unittest.skipIf(not mx.cuda.is_available(), "CUDA kernel path only")
    def test_sdpa_window_cuda(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")

        # The cuDNN attention requires compute capability 8.0 or later.
        has_cudnn = mx.device_info()["compute_capability_major"] >= 8
        D = 128
        scale = D**-0.5

        def make_qkv(qL, kL, dtype=mx.float16):
            q = mx.random.normal((1, 8, qL, D), dtype)
            k = mx.random.normal((1, 2, kL, D), dtype)
            v = mx.random.normal((1, 2, kL, D), dtype)
            return q, k, v

        def ref_attn(q, k, v, mask, sinks=None):
            # GPU float32 GEMM may use TF32; keep the reference exact.
            with mx.stream(mx.cpu):
                return mlx_ref_attn(
                    q.astype(mx.float32),
                    k.astype(mx.float32),
                    v.astype(mx.float32),
                    scale=scale,
                    mask=mask,
                    sinks=None if sinks is None else sinks.astype(mx.float32),
                )

        for qL, kL, window, causal, dtype in product(
            (1, 3, 128, 256),
            (256, 2048),
            (1, 64, 1000),
            (False, True),
            (mx.float16, mx.bfloat16),
        ):
            # With a window, the vector kernel takes only one query.
            if qL > 1 and not has_cudnn:
                continue
            with self.subTest(qL=qL, kL=kL, window=window, causal=causal, dtype=dtype):
                q, k, v = make_qkv(qL, kL, dtype)
                mask = make_window_mask(qL, kL, window)
                if causal:
                    mask = mask & make_causal_mask(qL, kL)
                ref = ref_attn(q, k, v, mask)
                out = mx.fast.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    scale=scale,
                    window_size=window,
                    mask="causal" if causal else None,
                    force_fused=True,
                )
                tol = 1e-3 if dtype == mx.float16 else 1e-2
                self.assertTrue(mx.allclose(ref, out, atol=tol, rtol=tol))

        # Decoding from a fixed-size cache, with a window shorter and longer
        # than the keys.
        for window in (64, 1000):
            with self.subTest(cache_window=window):
                q, k, v = make_qkv(1, 512)
                k = k[..., :300, :]
                v = v[..., :300, :]
                ref = ref_attn(q, k, v, make_window_mask(1, 300, window))
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, window_size=window, force_fused=True
                )
                self.assertTrue(mx.allclose(ref, out, atol=1e-3, rtol=1e-3))

        # The backward needs the cuDNN attention.
        if not has_cudnn:
            return
        for kL, causal, sinks, dtype in product(
            (128, 256), (False, True), (False, True), (mx.float16, mx.bfloat16)
        ):
            with self.subTest(
                grad_kL=kL, grad_causal=causal, grad_sinks=sinks, grad_dtype=dtype
            ):
                q, k, v = make_qkv(128, kL, dtype)
                s = mx.random.normal((8,), dtype) if sinks else None
                cotan = mx.random.normal(q.shape, dtype)
                mask = make_window_mask(128, kL, 32)
                if causal:
                    mask = mask & make_causal_mask(128, kL)

                def sdpa_ref(q, k, v):
                    return ref_attn(q, k, v, mask, s)

                def sdpa_fused(q, k, v):
                    return mx.fast.scaled_dot_product_attention(
                        q,
                        k,
                        v,
                        scale=scale,
                        window_size=32,
                        mask="causal" if causal else None,
                        sinks=s,
                        force_fused=True,
                    )

                _, ref = mx.vjp(sdpa_ref, [q, k, v], [cotan])
                _, out = mx.vjp(sdpa_fused, [q, k, v], [cotan])
                tol = 1e-2 if dtype == mx.float16 else 5e-2
                for r, o in zip(ref, out):
                    self.assertTrue(mx.allclose(r, o, atol=tol, rtol=tol))

    @unittest.skipIf(not mx.cuda.is_available(), "CUDA kernel path only")
    def test_sdpa_kv_cache_slice_cuda(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        if mx.device_info()["compute_capability_major"] < 8:
            self.skipTest("requires the cuDNN attention")

        D = 128
        scale = D**-0.5
        k_cache_ = mx.random.normal((2, 2, 768, D))
        v_cache_ = mx.random.normal((2, 2, 768, D))

        def check(q, start, kL, mask, window, dtype, sinks=None, caches=None):
            k_cache, v_cache = caches or (k_cache_, v_cache_)
            ref_mask = None
            if window > 0:
                ref_mask = make_window_mask(q.shape[2], kL, window)
            if mask == "causal":
                causal = make_causal_mask(q.shape[2], kL)
                ref_mask = causal if ref_mask is None else ref_mask & causal
            k_ref = k_cache[..., start : start + kL, :].astype(dtype)
            v_ref = v_cache[..., start : start + kL, :].astype(dtype)
            with mx.stream(mx.cpu):
                ref = mlx_ref_attn(
                    q.astype(mx.float32),
                    k_ref.astype(mx.float32),
                    v_ref.astype(mx.float32),
                    scale=scale,
                    mask=ref_mask,
                    sinks=None if sinks is None else sinks.astype(mx.float32),
                )
            mx.eval(ref)
            # Slice inside the graph, like a kv cache does.
            k = k_cache.astype(dtype)[..., start : start + kL, :]
            v = v_cache.astype(dtype)[..., start : start + kL, :]
            out = mx.fast.scaled_dot_product_attention(
                q,
                k,
                v,
                scale=scale,
                mask=mask,
                sinks=sinks,
                window_size=window,
                force_fused=True,
            )
            tol = 1e-3 if dtype == mx.float16 else 1e-2
            self.assertTrue(mx.isfinite(out).all())
            self.assertTrue(mx.allclose(ref, out, atol=tol, rtol=tol))

        # Queries attending to the first kL keys of a preallocated kv cache, as
        # when decoding one or several (speculative) tokens per step.
        for qL, kL, mask, window, dtype in product(
            (1, 2, 4, 8),
            (8, 255, 256, 300, 512, 767, 768),
            (None, "causal"),
            (-1, 64),
            (mx.float16, mx.bfloat16),
        ):
            with self.subTest(qL=qL, kL=kL, mask=mask, window=window, dtype=dtype):
                q = mx.random.normal((2, 8, qL, D)).astype(dtype)
                check(q, 0, kL, mask, window, dtype)

        # Slices which do not start at the beginning of the cache.
        for qL, kL in product((1, 4), (256, 300, 512)):
            with self.subTest(offset_qL=qL, offset_kL=kL):
                q = mx.random.normal((2, 8, qL, D)).astype(mx.float16)
                check(q, 256, kL, "causal", -1, mx.float16)

        # Attention sinks with several queries and a partly filled cache.
        for qL, kL, window in product((2, 4), (300, 767), (-1, 64)):
            with self.subTest(sinks_qL=qL, sinks_kL=kL, sinks_window=window):
                q = mx.random.normal((2, 8, qL, D)).astype(mx.float16)
                s = mx.random.normal((8,)).astype(mx.float16)
                check(q, 0, kL, "causal", window, mx.float16, sinks=s)

        # The rows past the visible length hold whatever the buffer had, which
        # need not be finite. They must not reach the output.
        for qL, kL, mask, fill in product(
            (1, 4), (300, 767), (None, "causal"), (float("nan"), float("inf"))
        ):
            with self.subTest(fill_qL=qL, fill_kL=kL, fill_mask=mask, fill=fill):
                pad = mx.full((2, 2, 768 - kL, D), fill)
                caches = tuple(
                    mx.concatenate([c[..., :kL, :], pad], axis=2)
                    for c in (k_cache_, v_cache_)
                )
                q = mx.random.normal((2, 8, qL, D)).astype(mx.float16)
                check(q, 0, kL, mask, -1, mx.float16, caches=caches)

    @unittest.skipIf(not mx.cuda.is_available(), "CUDA kernel path only")
    def test_sdpa_kv_cache_growth_cuda(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        if mx.device_info()["compute_capability_major"] < 8:
            self.skipTest("requires the cuDNN attention")

        # Speculative decoding: verify L tokens per step, then drop the
        # rejected ones, while the cache grows like mlx-lm's.
        scale = 64**-0.5
        for L, prompt in product((2, 4, 8), (300, 500)):
            with self.subTest(L=L, prompt=prompt):

                def attend(q, k, v):
                    with mx.stream(mx.cpu):
                        ref = mlx_ref_attn(
                            q.astype(mx.float32),
                            k.astype(mx.float32),
                            v.astype(mx.float32),
                            scale=scale,
                            mask="causal",
                        )
                    mx.eval(ref)
                    out = mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale, mask="causal", force_fused=True
                    )
                    self.assertTrue(mx.allclose(ref, out, atol=1e-3, rtol=1e-3))

                capacities = replay_speculative_decoding(L, prompt, 400, attend)
                # The replay must grow the cache to capacities that are not
                # multiples of the cache step.
                self.assertGreaterEqual(len(set(capacities)), 3)
                self.assertTrue(any(c % KVCache.step for c in capacities))

    @unittest.skipIf(not mx.cuda.is_available(), "CUDA kernel path only")
    def test_sdpa_kv_cache_reuses_cudnn_graph(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        if mx.device_info()["compute_capability_major"] < 8:
            self.skipTest("requires the cuDNN attention")

        # Speculative decoding must not build a cuDNN graph for every length of
        # the kv cache, including after the cache grows. The graph cache
        # raises when it misses more than twice its capacity in a row, which
        # needs a fresh process.
        script = textwrap.dedent(
            """
            import mlx.core as mx
            from test_fast_sdpa import replay_speculative_decoding

            def attend(q, k, v):
                mx.eval(
                    mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=0.125, mask="causal", force_fused=True
                    )
                )

            for L in (2, 4, 8):
                for prompt in (300, 500):
                    replay_speculative_decoding(L, prompt, 200, attend)
            """
        )
        env = dict(
            os.environ,
            MLX_ENABLE_CACHE_THRASHING_CHECK="1",
            MLX_CUDA_SDPA_CACHE_SIZE="2",
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    @unittest.skipIf(not mx.cuda.is_available(), "CUDA kernel path only")
    def test_sdpa_head_dim_256_cuda(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        D = 256
        scale = D**-0.5

        cudnn = "cudnn64_9.dll" if sys.platform == "win32" else "libcudnn.so.9"
        has_fused = (
            mx.device_info()["compute_capability_major"] >= 8
            and ctypes.CDLL(cudnn).cudnnGetVersion() >= 91800
        )
        if not has_fused:
            self.skipTest("only tests fused op")

        def make_qkv(qL, kL, dtype=mx.float16):
            q = mx.random.normal((1, 16, qL, D), dtype)
            k = mx.random.normal((1, 8, kL, D), dtype)
            v = mx.random.normal((1, 8, kL, D), dtype)
            return q, k, v

        def ref_attn(q, k, v, mask, sinks=None):
            with mx.stream(mx.cpu):
                return mlx_ref_attn(
                    q.astype(mx.float32),
                    k.astype(mx.float32),
                    v.astype(mx.float32),
                    scale=scale,
                    mask=mask,
                    sinks=None if sinks is None else sinks.astype(mx.float32),
                )

        for qL, kL, window, causal, dtype in product(
            (127, 128, 300),
            (None, 700),
            (-1, 64),
            (False, True),
            (mx.float16, mx.bfloat16),
        ):
            kL = kL or qL
            # Short queries use the fallback, which rounds more.
            fused = has_fused and qL >= 128
            with self.subTest(qL=qL, kL=kL, window=window, causal=causal, dtype=dtype):
                q, k, v = make_qkv(qL, kL, dtype)
                mask = mx.ones((qL, kL), mx.bool_)
                if window > 0:
                    mask = make_window_mask(qL, kL, window)
                if causal:
                    mask = mask & make_causal_mask(qL, kL)
                ref = ref_attn(q, k, v, mask)
                out = mx.fast.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    scale=scale,
                    window_size=window,
                    mask="causal" if causal else None,
                    force_fused=fused,
                )
                tol = 1e-3 if dtype == mx.float16 else 1e-2
                if not fused:
                    tol *= 2
                self.assertTrue(mx.allclose(ref, out, atol=tol, rtol=tol))

        with self.subTest("strided sinks"):
            q, k, v = make_qkv(128, 300)
            s = mx.array([0, 14] * 16, mx.float16)[::2]
            mask = make_window_mask(128, 300, 64) & make_causal_mask(128, 300)
            ref = ref_attn(q, k, v, mask, s)
            out = mx.fast.scaled_dot_product_attention(
                q,
                k,
                v,
                scale=scale,
                window_size=64,
                mask="causal",
                sinks=s,
                force_fused=True,
            )
            self.assertTrue(mx.allclose(ref, out, atol=2e-3, rtol=2e-3))

        for axis in (1, 2):
            with self.subTest(broadcast_query_axis=axis):
                q, k, v = make_qkv(128, 128)
                q = mx.broadcast_to(mx.take(q, mx.array([0]), axis=axis), q.shape)
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, force_fused=True
                )
                self.assertTrue(
                    mx.allclose(ref_attn(q, k, v, None), out, atol=2e-3, rtol=2e-3)
                )

        for sinks in (None, mx.zeros((16,), mx.float16)):
            with self.subTest(empty_keys=True, sinks=sinks is not None):
                q, k, v = make_qkv(128, 0)
                with self.assertRaises(ValueError):
                    mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale, sinks=sinks, force_fused=True
                    )
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, sinks=sinks
                )
                self.assertEqual(out.shape, q.shape)
                self.assertTrue(mx.all(out == 0))

        with self.subTest("array mask"):
            q, k, v = make_qkv(128, 300)
            mask = mx.random.uniform(shape=(128, 300)) > 0.2
            with self.assertRaises(ValueError):
                mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, mask=mask, force_fused=True
                )
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
            self.assertTrue(
                mx.allclose(ref_attn(q, k, v, mask), out, atol=1e-3, rtol=1e-3)
            )

        for batch in (2, 3):
            with self.subTest(batch=batch):
                q = mx.zeros((batch, 8, 128, D), mx.float16)
                k = mx.zeros((batch, 2, 4097, D), mx.float16)
                values = mx.arange(batch, dtype=mx.float16).reshape(batch, 1, 1, 1)
                v = mx.contiguous(mx.broadcast_to(values, k.shape))
                if batch == 2 or not has_fused:
                    with self.assertRaises(ValueError):
                        mx.fast.scaled_dot_product_attention(
                            q, k, v, scale=scale, force_fused=True
                        )
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=scale, force_fused=batch == 3 and has_fused
                )
                self.assertTrue(mx.allclose(out, values, atol=1e-3))

    def test_sdpa_grad_sinks_and_nested(self):
        D = 64
        scale = D**-0.5
        q = mx.random.normal((1, 4, 128, D), mx.float16)
        k = mx.random.normal((1, 2, 128, D), mx.float16)
        v = mx.random.normal((1, 2, 128, D), mx.float16)
        sinks = mx.random.normal((4,), mx.float16)

        def ref_attn(q, k, v, sinks, window):
            mask = make_causal_mask(128, 128)
            if window > 0:
                mask = mask & make_window_mask(128, 128, window)
            if sinks is not None:
                sinks = sinks.astype(mx.float32)
            with mx.stream(mx.cpu):
                return mlx_ref_attn(
                    q.astype(mx.float32),
                    k.astype(mx.float32),
                    v.astype(mx.float32),
                    scale=scale,
                    mask=mask,
                    sinks=sinks,
                )

        def fast_attn(q, k, v, sinks, window):
            return mx.fast.scaled_dot_product_attention(
                q, k, v, scale=scale, window_size=window, mask="causal", sinks=sinks
            )

        for window in (-1, 32):
            # Gradients of the sinks
            with self.subTest(sinks_window=window):
                cotan = mx.random.normal(q.shape, mx.float16)
                _, ref = mx.vjp(
                    lambda *x: ref_attn(*x, window), [q, k, v, sinks], [cotan]
                )
                _, out = mx.vjp(
                    lambda *x: fast_attn(*x, window), [q, k, v, sinks], [cotan]
                )
                for r, o in zip(ref, out):
                    self.assertTrue(mx.allclose(r, o, atol=1e-2, rtol=1e-2))

            # Gradients of gradients
            with self.subTest(nested_window=window):

                def nested(attn):
                    def loss(q):
                        out = attn(q, k, v, None, window).astype(mx.float32)
                        return (out**2).sum()

                    grad = mx.grad(loss)
                    return mx.grad(lambda q: grad(q).astype(mx.float32).sum())(q)

                ref = nested(ref_attn)
                out = nested(fast_attn)
                self.assertTrue(mx.allclose(ref, out, atol=5e-2, rtol=5e-2))

        # Gradients of q, k and v with constant sinks use the fused backward
        for mask in (None, "causal"):
            with self.subTest(constant_sinks_mask=mask):
                ref_mask = make_causal_mask(128, 128) if mask else None

                def ref_qkv(q, k, v):
                    with mx.stream(mx.cpu):
                        return mlx_ref_attn(
                            q.astype(mx.float32),
                            k.astype(mx.float32),
                            v.astype(mx.float32),
                            scale=scale,
                            mask=ref_mask,
                            sinks=sinks.astype(mx.float32),
                        )

                def fast_qkv(q, k, v):
                    return mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale, mask=mask, sinks=sinks
                    )

                cotan = mx.random.normal(q.shape, mx.float16)
                _, ref = mx.vjp(ref_qkv, [q, k, v], [cotan])
                _, out = mx.vjp(fast_qkv, [q, k, v], [cotan])
                for r, o in zip(ref, out):
                    self.assertTrue(mx.allclose(r, o, atol=1e-2, rtol=1e-2))

    def test_sdpa_vector_broadcast_kv(self):
        D = 64
        q = mx.random.normal((1, 8, 1, D), mx.float16)
        k = mx.broadcast_to(mx.random.normal((1, 2, 1, D), mx.float16), (1, 2, 256, D))
        v = mx.broadcast_to(mx.random.normal((1, 2, 1, D), mx.float16), (1, 2, 256, D))
        mx.eval(q, k, v)
        for window in (-1, 32):
            with self.subTest(window=window):
                mask = make_window_mask(1, 256, window) if window > 0 else None
                ref = mlx_ref_attn(q, k, v, scale=D**-0.5, mask=mask)
                out = mx.fast.scaled_dot_product_attention(
                    q, k, v, scale=D**-0.5, window_size=window
                )
                self.assertTrue(mx.allclose(ref, out, atol=1e-3, rtol=1e-3))

    def test_sdpa_all_masked_row(self):
        for dt in (mx.float32, mx.float16, mx.bfloat16):
            q = mx.ones((1, 4, 1, 64), dtype=dt)
            k = mx.ones((1, 4, 8, 64), dtype=dt)
            v = mx.ones((1, 4, 8, 64), dtype=dt)

            # Additive -inf mask
            mask = mx.full((1, 1, 1, 8), float("-inf"), dtype=dt)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)
            expected = mx.zeros((1, 4, 1, 64), dtype=dt)
            self.assertTrue(mx.allclose(out, expected))

            # Boolean False mask
            bool_mask = mx.zeros((1, 1, 1, 8), dtype=mx.bool_)
            out_bool = mx.fast.scaled_dot_product_attention(
                q, k, v, scale=0.125, mask=bool_mask
            )
            self.assertTrue(mx.allclose(out_bool, expected))

    def test_sdpa_fallback_masked_rows(self):
        # D=4 exercises the unfused fallback on both CPU and GPU.
        ninf, sdpa = float("-inf"), mx.fast.scaled_dot_product_attention
        qv = [[[[1.0, -0.5, 0.25, 0.75], [-0.25, 0.5, 1.0, -0.5]]]]
        kv = [[[[1.0, 0.0, -1.0, 0.5], [-0.5, 1.0, 0.5, -1.0], [2.0] * 4, [-2.0] * 4]]]
        vv = [[[[1.0] * 4, [2.0] * 4, [100.0] * 4, [200.0] * 4]]]
        bm_vals = [[[[True, True, False, False], [False] * 4]]]
        dev, f32_tol = mx.default_device(), 1e-3 if mx.cuda.is_available() else 1e-5
        cases = [(mx.float32, dev, f32_tol), (mx.float16, dev, 2e-3)]
        cases += [(mx.bfloat16, dev, 2e-2), (mx.float64, mx.cpu, 1e-6)]
        for dt, stream, tol in cases:
            with mx.stream(stream):
                q, k, v = mx.array(qv, dt), mx.array(kv, dt), mx.array(vv, dt)
                ref0 = sdpa(q[..., :1, :], k[..., :2, :], v[..., :2, :], scale=0.5)
                add_m = mx.array([[[[0.0, 0.0, ninf, ninf], [ninf] * 4]]], dt)
                for mask in (add_m, mx.array(bm_vals)):
                    out = sdpa(q, k, v, scale=0.5, mask=mask)
                    self.assertTrue(mx.allclose(out[..., :1, :], ref0, tol, tol))
                    self.assertTrue(mx.all(out[..., 1, :] == 0))
        q, k, v, bool_m = mx.array(qv), mx.array(kv), mx.array(vv), mx.array(bm_vals)
        # Partially masked additive row (all-inf additive backward NaN is pre-existing).
        part_m = mx.array([[[[0.0, 0.0, ninf, ninf], [0.0, ninf, ninf, ninf]]]])
        for mask in (bool_m, part_m):
            grads = mx.grad(
                lambda q, k, v: sdpa(q, k, v, scale=0.5, mask=mask).sum(), (0, 1, 2)
            )(q, k, v)
            self.assertTrue(all(mx.all(mx.isfinite(g)).item() for g in grads))
            if mask is bool_m:
                self.assertTrue(mx.all(grads[0][..., 0, :] != 0))
                self.assertTrue(mx.all(grads[0][..., 1, :] == 0))

    @unittest.skipIf(not mx.metal.is_available(), "Metal kernel path only")
    def test_sdpa_two_pass_partial_range(self):
        if mx.default_device() != mx.gpu:
            self.skipTest("requires GPU")
        attend = mx.fast.scaled_dot_product_attention
        for hq, hkv, length, dim, val in (
            (2, 1, 4096, 128, 16384),
            (2, 1, 4096, 128, -16384),
            (32, 4, 4096, 512, 16384),
            (32, 4, 8192, 128, 16384),
        ):
            with self.subTest(hq=hq, hkv=hkv, length=length, dim=dim, val=val):
                q = mx.zeros((1, hq, 1, dim), mx.float16)
                k = mx.zeros((1, hkv, length, dim), mx.float16)
                v = mx.full_like(k, val)
                out = attend(q, k, v, scale=dim**-0.5, force_fused=True)
                self.assertTrue(mx.array_equal(out, mx.full_like(q, val)))
        fused = dict(scale=128**-0.5, force_fused=True)
        q = mx.zeros((1, 8, 1, 128), mx.float16)
        k = mx.zeros((1, 2, 4096, 128), mx.float16)
        v = mx.full_like(k, 16384)
        sink_ref = 16384 * 4096 / (4096 + math.exp(2.0))
        for mask, sink, expected, tol in (
            (mx.zeros((4096,), mx.bool_), None, 0.0, 0.0),
            (mx.arange(4096) == 1, mx.zeros((8,), mx.float16), 8192.0, 0.0),
            (None, mx.full((8,), 2.0, mx.float16), sink_ref, 1e-3),
        ):
            with self.subTest(expected=expected):
                out = attend(q, k, v, mask=mask, sinks=sink, **fused).astype(mx.float32)
                self.assertTrue(mx.allclose(out, mx.array(expected), tol, tol))
        mx.random.seed(42)
        sign = mx.where(mx.arange(128) % 2 == 0, 1, -1).astype(mx.float16)
        for path, hq, hkv, length in (("2pass", 8, 2, 4096), ("gqa", 32, 4, 8192)):
            q = mx.random.normal((1, hq, 1, 128), mx.float16)
            k, v = mx.random.normal((2, 1, hkv, length, 128), mx.float16)
            v_large = sign * (12288 + 1024 * mx.clip(v, -4, 4))
            for case, vals, tol in (("large", v_large, 2e-3), ("normal", v, 1e-3)):
                with self.subTest(path=path, case=case):
                    out = attend(q, k, vals, **fused).astype(mx.float32)
                    ref_in = (x.astype(mx.float32) for x in (q, k, vals))
                    ref = attend(*ref_in, scale=fused["scale"], stream=mx.cpu)
                    self.assertTrue(mx.allclose(out, ref, tol, tol))

    def test_sdpa_float32_head_dim_192(self):
        # float32 D=192 does not fit the full kernel and must use the fallback.
        mx.random.seed(0)
        q = mx.random.normal((1, 4, 64, 192))
        k = mx.random.normal((1, 4, 64, 192))
        v = mx.random.normal((1, 4, 64, 192))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=192**-0.5)
        ref = mlx_ref_attn(q, k, v, 192**-0.5)
        self.assertTrue(mx.allclose(out, ref, atol=1e-4, rtol=1e-4))


class TestFastSDPAReturnLSE(mlx_tests.MLXTestCase):
    def setUp(self):
        super().setUp()
        # The references are float32 matmuls; TF32 on CUDA is too coarse.
        tf32 = mx.config.scoped_update(MLX_ENABLE_TF32=0)
        tf32.__enter__()
        self.addCleanup(tf32.__exit__, None, None, None)

    def test_sdpa_return_lse(self):
        mx.random.seed(0)
        sdpa = mx.fast.scaled_dot_product_attention
        tolerances = {
            mx.float32: (1e-4, 1e-4),
            mx.float16: (5e-3, 5e-3),
            mx.bfloat16: (3e-2, 3e-2),
        }
        head_dims = [(64, 64), (96, 96), (96, 64), (128, 128), (192, 192)]
        for (D, Dv), (qL, kL), (qH, kH), mask_kind, use_sinks, dtype in product(
            head_dims,
            [(32, 100), (64, 64), (16, 16)],
            [(4, 4), (8, 2)],
            [None, "causal", "bool", "additive"],
            [False, True],
            [mx.float32, mx.float16, mx.bfloat16],
        ):
            if mask_kind == "causal" and qL > kL:
                continue
            with self.subTest(
                D=D,
                Dv=Dv,
                qL=qL,
                kL=kL,
                heads=(qH, kH),
                mask=mask_kind,
                sinks=use_sinks,
                dtype=dtype,
            ):
                q = mx.random.normal((2, qH, qL, D)).astype(dtype)
                k = mx.random.normal((2, kH, kL, D)).astype(dtype)
                v = mx.random.normal((2, kH, kL, Dv)).astype(dtype)
                scale = D**-0.5
                sinks = mx.random.normal((qH,)).astype(dtype) if use_sinks else None
                if mask_kind == "bool":
                    mask = mx.random.uniform(shape=(2, 1, qL, kL)) < 0.6
                    mask[..., 0] = True
                elif mask_kind == "additive":
                    mask = mx.random.normal((1, qH, qL, kL)).astype(dtype)
                else:
                    mask = mask_kind

                out, lse = sdpa_lse(q, k, v, scale=scale, mask=mask, sinks=sinks)
                atol, rtol = tolerances[dtype]
                self.assertEqual(lse.dtype, mx.float32)
                self.assertEqual(lse.shape, (2, qH, qL, 1))
                self.assertEqual(out.dtype, mx.float32)
                self.assertEqual(out.shape, (2, qH, qL, Dv))
                lse_ref = mlx_ref_lse(q, k, scale, mask, sinks)
                self.assertTrue(mx.allclose(lse, lse_ref, atol=atol, rtol=rtol))
                out_ref = sdpa(q, k, v, scale=scale, mask=mask, sinks=sinks)
                self.assertEqual(out_ref.dtype, dtype)
                self.assertTrue(mx.allclose(out, out_ref, atol=atol, rtol=rtol))

    def test_sdpa_return_lse_float32_output(self):
        mx.random.seed(0)
        sdpa = mx.fast.scaled_dot_product_attention
        streams = [mx.gpu, mx.cpu] if mx.metal.is_available() else [mx.cpu]
        for dtype, qL, D, stream in product(
            [mx.float16, mx.bfloat16, mx.float32], [4, 33, 64], [64, 128], streams
        ):
            with self.subTest(dtype=dtype, qL=qL, D=D, stream=stream):
                q = mx.random.normal((1, 8, qL, D)).astype(dtype)
                k = mx.random.normal((1, 2, 100, D)).astype(dtype)
                v = mx.random.normal((1, 2, 100, D)).astype(dtype)
                out, lse = sdpa_lse(q, k, v, scale=D**-0.5, stream=stream)
                self.assertEqual(out.dtype, mx.float32)
                self.assertEqual(lse.dtype, mx.float32)
                plain = sdpa(q, k, v, scale=D**-0.5, stream=stream)
                self.assertEqual(plain.dtype, dtype)
                self.assertTrue(
                    mx.allclose(out, plain.astype(mx.float32), atol=1e-2, rtol=1e-2)
                )

    def test_sdpa_plain_output_unchanged(self):
        mx.random.seed(0)
        sdpa = mx.fast.scaled_dot_product_attention
        for dtype, D, mask in product(
            [mx.float16, mx.bfloat16], [64, 128], [None, "causal"]
        ):
            with self.subTest(dtype=dtype, D=D, mask=mask):
                q = mx.random.normal((1, 8, 64, D)).astype(dtype)
                k = mx.random.normal((1, 2, 128, D)).astype(dtype)
                v = mx.random.normal((1, 2, 128, D)).astype(dtype)
                a = sdpa(q, k, v, scale=D**-0.5, mask=mask)
                sdpa_lse(q, k, v, scale=D**-0.5, mask=mask)
                b = sdpa(q, k, v, scale=D**-0.5, mask=mask)
                self.assertEqual(a.dtype, dtype)
                self.assertTrue(mx.array_equal(a, b))

    def test_sdpa_return_lse_causal_long_queries(self):
        mx.random.seed(0)
        for sinks in [None, mx.random.normal((4,))]:
            for qL, kL in [(40, 24), (9, 1)]:
                q = mx.random.normal((1, 4, qL, 64))
                k = mx.random.normal((1, 4, kL, 64))
                v = mx.random.normal((1, 4, kL, 64))
                _, lse = sdpa_lse(q, k, v, scale=0.125, mask="causal", sinks=sinks)
                lse_ref = mlx_ref_lse(q, k, 0.125, "causal", sinks)
                self.assertFalse(mx.any(mx.isnan(lse)).item())
                self.assertTrue(mx.allclose(lse, lse_ref, atol=1e-4, rtol=1e-4))
                if sinks is None:
                    n_empty = qL - kL
                    self.assertTrue(mx.all(lse[:, :, :n_empty] == -float("inf")))
                    self.assertTrue(mx.all(mx.isfinite(lse[:, :, n_empty:])))

    def test_sdpa_return_lse_fully_masked_rows(self):
        mx.random.seed(0)
        inf = float("inf")
        for qL in [1, 8, 9, 32]:
            for kind in ["bool", "additive"]:
                for use_sinks in [False, True]:
                    with self.subTest(qL=qL, mask=kind, sinks=use_sinks):
                        q = mx.random.normal((1, 4, qL, 128))
                        k = mx.random.normal((1, 4, 40, 128))
                        v = mx.random.normal((1, 4, 40, 128))
                        sinks = mx.random.normal((4,)) if use_sinks else None
                        keep = mx.ones((1, 4, qL, 40), dtype=mx.bool_)
                        keep[:, 0, -1, :] = False
                        if kind == "bool":
                            mask = keep
                        else:
                            mask = mx.where(keep, 0.0, -inf)
                        out, lse = sdpa_lse(q, k, v, scale=0.1, mask=mask, sinks=sinks)
                        lse_ref = mlx_ref_lse(q, k, 0.1, mask, sinks)
                        self.assertFalse(mx.any(mx.isnan(lse)).item())
                        self.assertTrue(mx.allclose(lse, lse_ref, atol=1e-4, rtol=1e-4))
                        if use_sinks:
                            self.assertAlmostEqual(
                                lse[0, 0, -1, 0].item(), sinks[0].item(), places=5
                            )
                            self.assertTrue(mx.all(mx.isfinite(out)).item())
                        else:
                            self.assertEqual(lse[0, 0, -1, 0].item(), -inf)
                            self.assertTrue(mx.all(mx.isfinite(lse[:, 1:])).item())
                            # Empty row: output is 0, not NaN.
                            self.assertTrue(mx.all(out[0, 0, -1] == 0).item())

    def test_sdpa_return_lse_window_empty_rows(self):
        # window_size with qL > kL forces the unfused path; early query rows
        # have no key inside the window and must report lse = -inf.
        mx.random.seed(0)
        inf = float("inf")
        window_size = 4
        for qL, kL in [(16, 8), (12, 4)]:
            with self.subTest(qL=qL, kL=kL):
                q = mx.random.normal((1, 4, qL, 64))
                k = mx.random.normal((1, 4, kL, 64))
                v = mx.random.normal((1, 4, kL, 64))
                _, lse = sdpa_lse(q, k, v, scale=0.125, window_size=window_size)
                mask = make_window_mask(qL, kL, window_size)
                lse_ref = mlx_ref_lse(q, k, 0.125, mask)
                self.assertTrue(mx.allclose(lse, lse_ref, atol=1e-4, rtol=1e-4))
                empty = ~mx.any(mask, axis=-1, keepdims=True)
                self.assertTrue(mx.all(mx.where(empty, lse == -inf, mx.isfinite(lse))))

    def test_sdpa_return_lse_vector(self):
        mx.random.seed(0)
        for qL, D in product([1, 4, 8], [64, 128]):
            with self.subTest(qL=qL, D=D):
                q = mx.random.normal((1, 8, qL, D))
                k = mx.random.normal((1, 2, 300, D))
                v = mx.random.normal((1, 2, 300, D))
                mask = mx.random.uniform(shape=(1, 1, qL, 300)) < 0.5
                mask[..., 0] = True
                for m in [None, "causal", mask]:
                    out, lse = sdpa_lse(q, k, v, scale=D**-0.5, mask=m)
                    ref = mlx_ref_lse(q, k, D**-0.5, m)
                    self.assertTrue(mx.allclose(lse, ref, atol=1e-4, rtol=1e-4))
                    out_ref = mlx_ref_attn(q, k, v, D**-0.5, m)
                    self.assertTrue(mx.allclose(out, out_ref, atol=1e-4, rtol=1e-4))
                if mx.metal.is_available():
                    with self.assertRaises(ValueError):
                        sdpa_lse(q, k, v, scale=D**-0.5, force_fused=True)

    def test_sdpa_return_lse_force_fused(self):
        if not mx.metal.is_available():
            self.skipTest("requires Metal GPU")
        mx.random.seed(0)
        q = mx.random.normal((1, 8, 64, 64))
        k = mx.random.normal((1, 2, 128, 64))
        v = mx.random.normal((1, 2, 128, 64))
        mask = mx.random.uniform(shape=(1, 1, 64, 128)) < 0.5
        mask[..., 0] = True
        for m in [None, "causal", mask]:
            out, lse = sdpa_lse(q, k, v, scale=0.125, mask=m, force_fused=True)
            self.assertTrue(
                mx.allclose(lse, mlx_ref_lse(q, k, 0.125, m), atol=1e-4, rtol=1e-4)
            )
        with self.assertRaises(ValueError):
            mx.grad(
                lambda q: sum(
                    x.sum() for x in sdpa_lse(q, k, v, scale=0.125, force_fused=True)
                )
            )(q)

    def test_sdpa_return_lse_grad(self):
        mx.random.seed(0)
        weights = mx.random.normal((1, 8, 40, 1))
        cot = mx.random.normal((1, 8, 40, 64))
        mask = mx.random.uniform(shape=(1, 1, 40, 70)) < 0.6
        mask[..., 0] = True

        for m, use_sinks, (qL, kL) in product(
            [None, "causal", mask], [False, True], [(40, 70), (7, 70)]
        ):
            with self.subTest(mask=type(m).__name__, sinks=use_sinks, qL=qL):
                q = mx.random.normal((1, 8, qL, 64))
                k = mx.random.normal((1, 2, kL, 64))
                v = mx.random.normal((1, 2, kL, 64))
                sinks = mx.random.normal((8,)) if use_sinks else None
                mm = m[..., :qL, :kL] if isinstance(m, mx.array) else m
                w, c = weights[:, :, :qL], cot[:, :, :qL]

                def fast(q, k, v):
                    o, lse = sdpa_lse(q, k, v, scale=0.125, mask=mm, sinks=sinks)
                    return (o * c).sum() + (lse * w).sum()

                def ref(q, k, v):
                    o = mlx_ref_attn(q, k, v, 0.125, mm, sinks)
                    lse = mlx_ref_lse(q, k, 0.125, mm, sinks)
                    return (o * c).sum() + (lse * w).sum()

                g_fast = mx.grad(fast, argnums=(0, 1, 2))(q, k, v)
                g_ref = mx.grad(ref, argnums=(0, 1, 2))(q, k, v)
                for gf, gr in zip(g_fast, g_ref):
                    self.assertTrue(mx.allclose(gf, gr, atol=1e-4, rtol=1e-4))

                def fast_lse(q, k, v):
                    return sdpa_lse(q, k, v, scale=0.125, mask=mm, sinks=sinks)[1].sum()

                gq = mx.grad(fast_lse)(q, k, v)
                self.assertGreater(mx.abs(gq).max().item(), 1e-3)
                gq_ref = mx.grad(lambda q: mlx_ref_lse(q, k, 0.125, mm, sinks).sum())(q)
                self.assertTrue(mx.allclose(gq, gq_ref, atol=1e-4, rtol=1e-4))

    def test_sdpa_return_lse_grad_empty_rows(self):
        mx.random.seed(0)
        q = mx.random.normal((1, 2, 16, 64))
        k = mx.random.normal((1, 2, 32, 64))
        v = mx.random.normal((1, 2, 32, 64))
        mask = mx.random.uniform(shape=(1, 1, 16, 32)) < 0.5
        mask[..., 3, :] = False
        w = mx.random.normal((1, 2, 16, 1))
        w[..., 3, :] = 0

        def loss(q, k, v):
            o, lse = sdpa_lse(q, k, v, scale=0.125, mask=mask)
            lse = mx.where(mx.isinf(lse), 0, lse)
            return o.sum() + (lse * w).sum()

        for g in mx.grad(loss, argnums=(0, 1, 2))(q, k, v):
            self.assertTrue(mx.all(mx.isfinite(g)).item())

    def test_sdpa_grad_vector_queries(self):
        # Under grad, plain SDPA with qL <= 8 asks for the lse, which the
        # vector kernels do not write, so it must take the unfused path.
        mx.random.seed(0)
        for dtype, (H, Hk), qL, mask, use_sinks in product(
            [mx.float32, mx.float16],
            [(4, 4), (4, 2)],
            [1, 4, 8],
            [None, "causal"],
            [False, True],
        ):
            with self.subTest(
                dtype=dtype, heads=(H, Hk), qL=qL, mask=mask, sinks=use_sinks
            ):
                q = mx.random.normal((2, H, qL, 64)).astype(dtype)
                k = mx.random.normal((2, Hk, 64, 64)).astype(dtype)
                v = mx.random.normal((2, Hk, 64, 64)).astype(dtype)
                sinks = mx.random.normal((H,)).astype(dtype) if use_sinks else None
                cot = mx.random.normal((2, H, qL, 64)).astype(dtype)

                def fast(q, k, v):
                    return mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=0.125, mask=mask, sinks=sinks
                    )

                def ref(q, k, v):
                    s32 = None if sinks is None else sinks.astype(mx.float32)
                    return mlx_ref_attn(q, k, v, 0.125, mask, s32)

                _, g_fast = mx.vjp(fast, [q, k, v], [cot])
                f32 = [x.astype(mx.float32) for x in (q, k, v)]
                _, g_ref = mx.vjp(ref, f32, [cot.astype(mx.float32)])
                tol = 1e-4 if dtype == mx.float32 else 5e-2
                for gf, gr in zip(g_fast, g_ref):
                    self.assertTrue(
                        mx.allclose(gf.astype(mx.float32), gr, atol=tol, rtol=tol)
                    )

    def test_sdpa_return_lse_merge_chunks(self):
        mx.random.seed(0)
        for dtype in [mx.float32, mx.float16, mx.bfloat16]:
            for D, qL, use_sinks, mask_kind in product(
                [64, 128], [1, 12, 64], [False, True], [None, "bool"]
            ):
                with self.subTest(
                    dtype=dtype, D=D, qL=qL, sinks=use_sinks, mask=mask_kind
                ):
                    kL = 200
                    q = mx.random.normal((2, 8, qL, D)).astype(dtype)
                    k = mx.random.normal((2, 2, kL, D)).astype(dtype)
                    v = mx.random.normal((2, 2, kL, D)).astype(dtype)
                    sinks = mx.random.normal((8,)).astype(dtype) if use_sinks else None
                    scale = D**-0.5
                    mask = None
                    if mask_kind:
                        mask = mx.random.uniform(shape=(2, 1, qL, kL)) < 0.5
                        mask[..., 0] = True
                        mask[:, :, 0, 100:] = False

                    ref = mlx_ref_attn(
                        q.astype(mx.float32),
                        k.astype(mx.float32),
                        v.astype(mx.float32),
                        scale,
                        mask,
                        None if sinks is None else sinks.astype(mx.float32),
                    )
                    atol = _f32_out_atol(qL, D)

                    for split in [1, 37, 100, 199]:
                        sl_1 = slice(0, split)
                        sl_2 = slice(split, kL)
                        m_1 = None if mask is None else mask[..., sl_1]
                        m_2 = None if mask is None else mask[..., sl_2]
                        o_1, lse_1 = sdpa_lse(
                            q,
                            k[:, :, sl_1],
                            v[:, :, sl_1],
                            scale=scale,
                            mask=m_1,
                            sinks=sinks,
                        )
                        o_2, lse_2 = sdpa_lse(
                            q, k[:, :, sl_2], v[:, :, sl_2], scale=scale, mask=m_2
                        )
                        self.assertEqual(o_1.dtype, mx.float32)
                        o, lse = merge_attention(o_1, lse_1, o_2, lse_2)
                        self.assertTrue(mx.allclose(o, ref, atol=atol, rtol=1e-4))
                        lse_ref = mlx_ref_lse(q, k, scale, mask, sinks)
                        self.assertTrue(mx.allclose(lse, lse_ref, atol=1e-3, rtol=1e-3))

    def test_sdpa_return_lse_merge_empty_rows(self):
        mx.random.seed(0)
        q = mx.random.normal((1, 2, 12, 64))
        k = mx.random.normal((1, 2, 40, 64))
        v = mx.random.normal((1, 2, 40, 64))
        mask = mx.ones((1, 2, 12, 40), dtype=mx.bool_)
        mask[:, 0, 3, :] = False
        kv_1 = (k[:, :, :20], v[:, :, :20])
        kv_2 = (k[:, :, 20:], v[:, :, 20:])
        o_1, lse_1 = sdpa_lse(q, *kv_1, scale=0.1, mask=mask[..., :20])
        o_2, lse_2 = sdpa_lse(q, *kv_2, scale=0.1, mask=mask[..., 20:])
        # The plain merge gives NaN for a row that is empty in both chunks.
        o, _ = merge_attention(o_1, lse_1, o_2, lse_2)
        self.assertTrue(mx.isnan(o[0, 0, 3]).any().item())
        # The guarded merge from the docstring gives 0.
        lse = mx.logaddexp(lse_1, lse_2)
        w_1 = mx.where(lse == -mx.inf, 0, mx.exp(lse_1 - lse))
        w_2 = mx.where(lse == -mx.inf, 0, mx.exp(lse_2 - lse))
        o = w_1 * o_1 + w_2 * o_2
        self.assertFalse(mx.isnan(o).any().item())
        self.assertTrue(mx.all(o[0, 0, 3] == 0).item())
        ref = mlx_ref_attn(q, k, v, 0.1, mask)
        self.assertTrue(mx.allclose(o[:, 1], ref[:, 1], atol=1e-4, rtol=1e-4))

    def test_sdpa_return_lse_merge_causal_chunks(self):
        mx.random.seed(0)
        prefix, new, D = 150, 50, 128
        q = mx.random.normal((1, 8, new, D))
        k = mx.random.normal((1, 8, prefix + new, D))
        v = mx.random.normal((1, 8, prefix + new, D))
        ref = mlx_ref_attn(q, k, v, D**-0.5, "causal")
        o_1, lse_1 = sdpa_lse(q, k[:, :, :prefix], v[:, :, :prefix], scale=D**-0.5)
        o_2, lse_2 = sdpa_lse(
            q, k[:, :, prefix:], v[:, :, prefix:], scale=D**-0.5, mask="causal"
        )
        o, _ = merge_attention(o_1, lse_1, o_2, lse_2)
        self.assertTrue(mx.allclose(o, ref, atol=1e-5, rtol=1e-4))

        o_f, lse_f = sdpa_lse(
            q,
            k[:, :, prefix:],
            v[:, :, prefix:],
            scale=D**-0.5,
            mask=mx.tril(mx.ones((new, new), dtype=mx.bool_), k=-1),
        )
        self.assertEqual(lse_f[0, 0, 0, 0].item(), -float("inf"))
        o, lse = merge_attention(o_1, lse_1, o_f, lse_f)
        self.assertFalse(mx.any(mx.isnan(o)).item())
        self.assertTrue(mx.allclose(o[:, :, 0], o_1[:, :, 0], atol=1e-5, rtol=1e-4))

        # Same merge with an additive -inf mask and with the fallback (CPU).
        tril = mx.tril(mx.ones((new, new), dtype=mx.bool_), k=-1)
        add_mask = mx.where(tril, 0.0, -float("inf"))
        for stream in [mx.default_stream(mx.default_device()), mx.cpu]:
            with self.subTest(stream=stream):
                o_f, lse_f = sdpa_lse(
                    q,
                    k[:, :, prefix:],
                    v[:, :, prefix:],
                    scale=D**-0.5,
                    mask=add_mask,
                    stream=stream,
                )
                self.assertEqual(lse_f[0, 0, 0, 0].item(), -float("inf"))
                self.assertTrue(mx.all(o_f[:, :, 0] == 0).item())
                o, _ = merge_attention(o_1, lse_1, o_f, lse_f)
                self.assertFalse(mx.any(mx.isnan(o)).item())
                self.assertTrue(
                    mx.allclose(o[:, :, 0], o_1[:, :, 0], atol=1e-5, rtol=1e-4)
                )

    def test_sdpa_return_lse_export(self):
        # float32 output for half inputs must survive export and import.
        import os
        import tempfile

        mx.random.seed(0)
        q = mx.random.normal((1, 4, 32, 128)).astype(mx.float16)
        k = mx.random.normal((1, 4, 64, 128)).astype(mx.float16)
        v = mx.random.normal((1, 4, 64, 128)).astype(mx.float16)

        def fn(q, k, v):
            return sdpa_lse(q, k, v, scale=0.1, mask="causal")

        out, lse = fn(q, k, v)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sdpa_lse.mlxfn")
            mx.export_function(path, fn, q, k, v)
            out_i, lse_i = mx.import_function(path)(q, k, v)
        self.assertEqual(out.dtype, mx.float32)
        self.assertEqual(out_i.dtype, mx.float32)
        self.assertEqual(lse_i.dtype, mx.float32)
        self.assertTrue(mx.allclose(out_i, out).item())
        self.assertTrue(mx.allclose(lse_i, lse).item())


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
