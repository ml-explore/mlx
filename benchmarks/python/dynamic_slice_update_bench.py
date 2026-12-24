import time
from statistics import median

import mlx.core as mx


def benchmark(shape, update, keep_input, warmup=5, iterations=25):
    x = mx.random.normal(shape)
    start = mx.array([(shape[0] - update.shape[0]) // 2])
    mx.eval(x, update, start)

    samples = []
    for i in range(warmup + iterations):
        t0 = time.perf_counter_ns()
        out = mx.slice_update(x, update, start, (0,))
        if not keep_input:
            # Allow buffer donation by releasing the input.
            x = out
        mx.eval(out)
        elapsed = time.perf_counter_ns() - t0
        if i >= warmup:
            samples.append(elapsed / 1000)

    return median(samples)


def cases():
    for rows, count in [(256, 1), (1024, 1), (4096, 1), (4096, 64), (4096, 4096)]:
        yield (rows, 4096), mx.random.normal((count, 4096))

    # Exercise the general ND kernel with a non-contiguous update.
    update = mx.random.normal((2, 16, 8, 64))
    yield (64, 8, 16, 32), mx.swapaxes(update, 1, 2)[..., ::2]


if __name__ == "__main__":
    if not mx.cuda.is_available():
        raise SystemExit("This benchmark requires CUDA.")

    mx.set_default_device(mx.gpu)
    mx.random.seed(0)

    print(f"Device: {mx.device_info(mx.gpu).get('device_name')}")
    print(f"{'Input':>16} {'Update':>16} {'Mode':>16} {'Time (us)':>12}")

    for shape, update in cases():
        for keep_input in (False, True):
            mode = "keep_input" if keep_input else "allow_donation"
            latency = benchmark(shape, update, keep_input)
            print(
                f"{str(shape):>16} {str(update.shape):>16} "
                f"{mode:>16} {latency:12.2f}"
            )
