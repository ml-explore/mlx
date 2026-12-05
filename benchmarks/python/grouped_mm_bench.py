# Copyright © 2025 Apple Inc.

import argparse
import time

import mlx.core as mx


def group_sizes(E, T):
    sizes = [T // E] * E
    for i in range(T - sum(sizes)):
        sizes[i] += 1
    return sizes


def timeit(fn, sync, iters, warmup=5):
    for _ in range(warmup):
        fn()
    sync()
    tic = time.perf_counter()
    for _ in range(iters):
        fn()
    sync()
    return 1e3 * (time.perf_counter() - tic) / iters


def bench_mlx(sizes, K, N, iters):
    E, T = len(sizes), sum(sizes)
    starts = [sum(sizes[:g]) for g in range(E)]
    offsets = mx.array(starts, mx.int32).reshape(E, 1, 1)
    a = mx.random.normal((T, K), dtype=mx.bfloat16)
    b = mx.random.normal((E, K, N), dtype=mx.bfloat16)
    cotan = mx.random.normal((T, N), dtype=mx.bfloat16)
    mx.eval(a, b, cotan, offsets)

    def fwd():
        mx.eval(mx.grouped_mm(a, b, token_offsets=offsets))

    def fwd_bwd():
        out, grads = mx.vjp(
            lambda x, w: mx.grouped_mm(x, w, token_offsets=offsets), [a, b], [cotan]
        )
        mx.eval(out, grads)

    return (
        timeit(fwd, mx.synchronize, iters),
        timeit(fwd_bwd, mx.synchronize, iters),
    )


def bench_torch(sizes, K, N, iters, use_loop):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("no CUDA device for torch")

    E, T = len(sizes), sum(sizes)
    tdtype = torch.bfloat16
    dev = "cuda"
    ends = torch.tensor(
        [sum(sizes[: g + 1]) for g in range(E)], device=dev, dtype=torch.int32
    )
    a = torch.randn(T, K, device=dev, dtype=tdtype, requires_grad=True)
    b = torch.randn(E, K, N, device=dev, dtype=tdtype, requires_grad=True)
    cotan = torch.randn(T, N, device=dev, dtype=tdtype)
    bounds = [(sum(sizes[:g]), sum(sizes[: g + 1])) for g in range(E)]

    if use_loop:

        def run():
            return torch.cat([a[lo:hi] @ b[g] for g, (lo, hi) in enumerate(bounds)], 0)

    else:

        def run():
            return torch._grouped_mm(a, b, offs=ends)

    def fwd():
        with torch.no_grad():
            run()

    def fwd_bwd():
        torch.autograd.grad(run(), [a, b], cotan)

    return (
        timeit(fwd, torch.cuda.synchronize, iters),
        timeit(fwd_bwd, torch.cuda.synchronize, iters),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Compare mx.grouped_mm against PyTorch for an MoE-shaped "
        "grouped matmul, forward and forward+backward. Each iteration is "
        "synchronized, so timings are per-call latency."
    )
    parser.add_argument("-E", type=int, default=8, help="number of experts")
    parser.add_argument("-T", type=int, default=4096, help="number of tokens")
    parser.add_argument("-K", type=int, default=1024, help="input dim")
    parser.add_argument("-N", type=int, default=1024, help="output dim")
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument(
        "--loop",
        action="store_true",
        help="use a per-expert torch loop instead of torch._grouped_mm",
    )
    args = parser.parse_args()

    sizes = group_sizes(args.E, args.T)
    print(
        f"E={args.E} T={args.T} K={args.K} N={args.N} dtype=bfloat16 iters={args.iters}"
    )

    rows = []
    try:
        rows.append(("mlx", *bench_mlx(sizes, args.K, args.N, args.iters)))
    except Exception as e:
        print(f"mlx: unavailable ({str(e).splitlines()[0][:80]})")

    use_loop = args.loop
    try:
        import torch

        if not use_loop and not hasattr(torch, "_grouped_mm"):
            print("torch._grouped_mm missing, falling back to per-expert loop")
            use_loop = True
        name = "torch (loop)" if use_loop else "torch (_grouped_mm)"
        rows.append((name, *bench_torch(sizes, args.K, args.N, args.iters, use_loop)))
    except Exception as e:
        print(f"torch: unavailable ({str(e).splitlines()[0][:80]})")

    print(f"\n{'backend':20s} {'fwd (ms)':>10s} {'fwd+bwd (ms)':>14s}")
    for name, fwd, fwd_bwd in rows:
        print(f"{name:20s} {fwd:10.3f} {fwd_bwd:14.3f}")

    if len(rows) == 2:
        mlx_row, torch_row = rows
        print(
            f"\nspeedup (torch/mlx): fwd {torch_row[1] / mlx_row[1]:.2f}x  "
            f"fwd+bwd {torch_row[2] / mlx_row[2]:.2f}x"
        )


if __name__ == "__main__":
    main()
