"""Benchmark one ``generativeaikit.neural`` training step against the D6 budget (PLAN.md, S01b).

A seeded :data:`generativeaikit.neural.SMALL_100K` TinyGPT trains on Shakespeare characters with
AdamW at batch 32 and context 64. D6 allows 2k steps in 30 s on an M4, so the median full
step (forward, backward, optimizer) must stay within 15 ms. Usage::

    python scripts/bench_engine.py [--steps 60] [--profile]
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import time

import numpy as np

import generativeaikit.neural as nn
from generativeaikit import datasets

BATCH = 32
BUDGET_MS = 30_000 / 2_000  # D6: 2k steps in 30 s
BASELINE_MS = 13.0  # the hand-written NumPy forward+backward of PLAN.md


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    text = datasets.shakespeare("train")
    chars = sorted(set(text + datasets.shakespeare("val")))
    cfg = nn.SMALL_100K
    assert len(chars) == cfg.vocab, len(chars)
    lookup = np.zeros(max(map(ord, chars)) + 1, dtype=np.int64)
    lookup[[ord(c) for c in chars]] = np.arange(len(chars))
    data = lookup[np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)]

    def batch(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        start = rng.integers(0, len(data) - cfg.context - 1, BATCH)
        rows = start[:, None] + np.arange(cfg.context + 1)
        return data[rows[:, :-1]], data[rows[:, 1:]]

    def loss(model: nn.Module, b: tuple[np.ndarray, np.ndarray]) -> nn.Tensor:
        assert isinstance(model, nn.TinyGPT)
        return model.loss(*b)

    model = nn.TinyGPT.from_config(cfg, seed=0)
    opt = nn.AdamW(model.parameters(), lr=3e-3)
    first = nn.train(model, batch, loss, opt, steps=1, seed=0).losses[0]
    assert abs(first - np.log(cfg.vocab)) < 0.1, first  # near-uniform at init

    if args.profile:
        cmd = "nn.train(model, batch, loss, opt, steps=20, seed=1)"
        cProfile.runctx(cmd, globals(), locals(), "prof")
        pstats.Stats("prof").sort_stats("tottime").print_stats(20)
        return
    times = []
    rng = np.random.default_rng(1)
    for _ in range(args.steps):
        b = batch(rng)
        t0 = time.perf_counter()
        opt.zero_grad()
        out = loss(model, b)
        out.backward()
        opt.step()
        times.append(1e3 * (time.perf_counter() - t0))
    med = float(np.median(times))
    print(f"params {model.num_parameters():,}  steps {args.steps}  loss@init {first:.4f}")
    print(f"train step: median {med:.1f} ms (min {min(times):.1f}), budget {BUDGET_MS:.0f} ms")
    print(f"hand-written forward+backward baseline {BASELINE_MS:.0f} ms")
    assert med <= BUDGET_MS, f"{med:.1f} ms/step exceeds the D6 budget of {BUDGET_MS:.0f} ms"


if __name__ == "__main__":
    main()
