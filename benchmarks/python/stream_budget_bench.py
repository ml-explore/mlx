# Copyright © 2026 Apple Inc.

import argparse
import threading
import time

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim


def mlp(dim, layers):
    blocks = []
    for _ in range(layers):
        blocks += [nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)]
    return nn.Sequential(*blocks)


def make_serving(dim, layers):
    # One token through a stack of MLPs, like a decode step.
    model = mlp(dim, layers)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    return model, mx.random.normal((1, dim)).astype(mx.float16)


def make_training(dim, layers, tokens):
    model = mlp(dim, layers)
    opt = optim.SGD(learning_rate=1e-4)
    x = mx.random.normal((tokens, dim))
    y = mx.random.normal((tokens, dim))
    mx.eval(model.parameters(), x, y)

    def loss_fn(model, x, y):
        return nn.losses.mse_loss(model(x), y)

    loss_and_grad = nn.value_and_grad(model, loss_fn)

    def step():
        loss, grads = loss_and_grad(model, x, y)
        opt.update(model, grads)
        mx.eval(loss, model.parameters(), opt.state)

    return step


def train_worker(step, budget, ready, stop, times, streams):
    s = mx.new_stream(mx.gpu)
    streams.append(s)
    if budget is not None:
        mx.set_stream_budget(s, *budget)
    with mx.stream(s):
        # warm-up
        for _ in range(3):
            step()
        ready.set()
        while not stop.is_set():
            step()
            times.append(time.perf_counter())


def serve(model, x, n_tokens):
    s = mx.new_stream(mx.gpu)
    with mx.stream(s):
        # warm-up
        for _ in range(20):
            mx.eval(model(x))
        latencies = []
        for _ in range(n_tokens):
            tic = time.perf_counter()
            mx.eval(model(x))
            latencies.append((time.perf_counter() - tic) * 1e3)
    return latencies, s


def run(mode, serving, train_step, budget, n_tokens):
    times, streams, worker = [], [], None
    if train_step is not None:
        ready, stop = threading.Event(), threading.Event()
        worker = threading.Thread(
            target=train_worker,
            args=(train_step, budget, ready, stop, times, streams),
            daemon=True,
        )
        worker.start()
        ready.wait()
        usage0 = mx.get_stream_usage(streams[0])

    tic = time.perf_counter()
    latencies, serve_stream = serve(*serving, n_tokens)
    toc = time.perf_counter()

    # GPU time of each stream as a share of total time. The streams can
    # overlap on the GPU, so the shares can sum up to more than 1.
    total_ms = (toc - tic) * 1e3
    serve_share = mx.get_stream_usage(serve_stream) / total_ms
    steps_per_s = share = None
    if worker is not None:
        share = (mx.get_stream_usage(streams[0]) - usage0) / total_ms
        stop.set()
        worker.join()
        n = sum(tic <= t <= toc for t in times)  # note tic <= t <= toc is True or False
        steps_per_s = n / (toc - tic)

    latencies.sort()
    p50 = latencies[len(latencies) // 2]
    p99 = latencies[int(len(latencies) * 0.99)]
    train = "-" if steps_per_s is None else f"{steps_per_s:.2f}"
    gpu = "-" if share is None else f"{share:.2f}"
    print(
        f"{mode:<32} {p50:>14.3f} {p99:>14.3f} {serve_share:>16.2f} "
        f"{train:>14} {gpu:>16}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Serving latency next to training, with and without a "
        "GPU time budget on the training stream."
    )
    parser.add_argument("--budget", type=float, default=300.0, help="ms per period")
    parser.add_argument("--period", type=float, default=1000.0, help="ms")
    parser.add_argument("--tokens", type=int, default=5000)
    parser.add_argument("--serve-dim", type=int, default=2048)
    parser.add_argument("--serve-layers", type=int, default=8)
    parser.add_argument("--train-dim", type=int, default=2048)
    parser.add_argument("--train-layers", type=int, default=4)
    parser.add_argument("--train-tokens", type=int, default=1024)
    args = parser.parse_args()

    serving = make_serving(args.serve_dim, args.serve_layers)
    train_step = make_training(args.train_dim, args.train_layers, args.train_tokens)
    budget = (args.budget, args.period)

    print(
        f"{'mode':<32} {'serve p50 (ms)':>14} {'serve p99 (ms)':>14} "
        f"{'serve GPU share':>16} {'train steps/s':>14} {'train GPU share':>16}"
    )
    print("-" * 111)
    run("serving alone", serving, None, None, args.tokens)
    run("serving + training", serving, train_step, None, args.tokens)
    run(
        f"serving + training ({args.budget:g}/{args.period:g} ms)",
        serving,
        train_step,
        budget,
        args.tokens,
    )
