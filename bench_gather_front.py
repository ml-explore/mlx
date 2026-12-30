import argparse
import time

import mlx.core as mx


def timeit(fn, iters=50, warmup=10):
    for _ in range(warmup):
        mx.eval(fn())
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t0) / iters


def bench(rows, dim, T, dtype, label):
    x = mx.random.normal((rows, dim)).astype(dtype)
    idx = mx.random.randint(0, rows, (T,)).astype(mx.uint32)
    mx.eval(x, idx)

    t = timeit(lambda: x[idx])
    out_bytes = T * dim * x.dtype.size
    print(
        f"{label:<28} src=({rows},{dim}) T={T} {str(dtype):>14}  "
        f"{t * 1e3:8.4f} ms  {out_bytes / t / 1e9:9.1f} GB/s"
    )


def check(rows, dim, T, dtype, negative=False):
    x = mx.random.normal((rows, dim)).astype(dtype)
    if negative:
        idx = mx.random.randint(-rows, rows, (T,)).astype(mx.int32)
    else:
        idx = mx.random.randint(0, rows, (T,)).astype(mx.uint32)
    mx.eval(x, idx)

    got = x[idx]
    mx.eval(got)

    ref = mx.take(x, idx, axis=0, stream=mx.cpu)
    mx.eval(ref)
    ok = bool(mx.all(got == ref))
    print(
        f"  check src=({rows},{dim}) T={T} {str(dtype):>14} neg={negative!s:<5} -> "
        f"{'PASS' if ok else 'FAIL'}"
    )
    return ok


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--large", action="store_true")
    args = p.parse_args()

    if args.check:
        ok = True
        ok &= check(16384, 2048, 131072, mx.float32)
        ok &= check(16384, 2048, 131072, mx.bfloat16)
        ok &= check(16384, 2048, 131072, mx.float32, negative=True)
        # grid.y must loop: T > 65535 with n_vec <= block_dim
        ok &= check(1024, 8, 200000, mx.float32)
        ok &= check(1024, 128, 200000, mx.float32)
        # odd dim, not a multiple of the vector width
        ok &= check(1024, 2049, 70000, mx.float32)
        ok &= check(1024, 3, 70000, mx.float32)
        # single row / single index
        ok &= check(1, 2048, 1, mx.float32)
        ok &= check(7, 1, 70000, mx.float32)
        # 8-bit and 64-bit element types
        ok &= check(1024, 2048, 70000, mx.uint8)
        ok &= check(1024, 2048, 70000, mx.complex64)
        print("ALL PASS" if ok else "SOME FAILED")

    if args.large:
        # out.size() > INT32_MAX -> exercises the LocT=int64_t instantiation
        rows, dim, T = 16384, 16384, 140000
        print(f"large: out elements = {T * dim:_} (> {2**31 - 1:_})")
        x = mx.random.normal((rows, dim)).astype(mx.float16)
        idx = mx.random.randint(0, rows, (T,)).astype(mx.uint32)
        mx.eval(x, idx)
        out = x[idx]
        mx.eval(out)
        # spot-check a handful of rows against the source
        probe = mx.array([0, 1, T // 2, T - 2, T - 1])
        got = out[probe]
        ref = x[idx[probe]]
        mx.eval(got, ref)
        print("  large check ->", "PASS" if bool(mx.all(got == ref)) else "FAIL")
        del x, idx, out, got, ref
        mx.clear_cache()

    B, L, top_k, D = 2, 8192, 8, 2048
    T = B * L * top_k
    bench(B * L, D, T, mx.float32, "MoE gather (PR config)")
    bench(B * L, D, T, mx.bfloat16, "MoE gather (PR config)")
    bench(1024, 8, 200000, mx.float32, "narrow rows (grid.y loop)")
    bench(1024, 128, 200000, mx.float32, "narrow rows (grid.y loop)")
    bench(1024, 2049, 70000, mx.float32, "unaligned dim")
    bench(65536, 512, 65536, mx.float32, "square-ish")
