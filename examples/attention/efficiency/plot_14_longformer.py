r"""
Longformer: sliding windows with global tokens (Beltagy et al., 2020)
=====================================================================

A sliding window lets each token attend to the :math:`w` keys nearest to it: cost
:math:`O(n w)`, linear in the length, and :math:`L` layers see :math:`L (w - 1)` tokens
back. Beltagy, Peters and Cohan add *global* attention on a few task-chosen tokens (the
classification token, or the question in question answering), which attend to every
position and are attended to by every position,

.. math::

   A_i = \{ j : |i - j| < w \} \cup G \cup
   \begin{cases} \{0, \dots, n - 1\} & i \in G \\ \varnothing & \text{otherwise,} \end{cases}

so without causality every token is two hops from any other through a global one. The
paper models documents of thousands of tokens with linear memory. In a causal model a
global token still sees every earlier key, and every later query sees it.

Here a 16-token sequence starts with a "task" symbol that must be repeated after a
marker 15 positions later: a window of 4 cannot reach it in two layers, a single global
token at position 0 can.
"""

# %%
import functools

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.attention import (
    MaskedAttention,
    TransformerLM,
    reachable,
    sliding_window_mask,
    task_accuracy,
    task_loss,
)
from generativeaikit.attention.visualizers import plot_bars, plot_curves, plot_mask

# %%
# Linear cost
# -----------
# A causal window keeps about :math:`w` keys per query, and a global token adds one more.
window = 4
for n in (64, 256, 1024):
    pairs = int((~sliding_window_mask(n, window, global_positions=[0])).sum())
    print(f"n = {n:4d}: {pairs} pairs, {pairs / n:.2f} per query")
    assert window <= pairs / n <= window + 1

# %%
# The task
# --------
T = 16


def batch(n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Random symbols 0-7, a marker 8 at position 14, then a repeat of the first symbol."""
    tokens = np.random.default_rng(seed).integers(0, 8, size=(n, T))
    tokens[:, -2] = 8
    tokens[:, -1] = tokens[:, 0]
    mask = np.zeros((n, T), dtype=bool)
    mask[:, -1] = True
    return tokens, mask


patterns = {
    "dense": None,
    f"window {window}": functools.partial(sliding_window_mask, window=window),
    f"window {window} + global": functools.partial(
        sliding_window_mask, window=window, global_positions=[0]
    ),
}
local, glob = patterns[f"window {window}"], patterns[f"window {window} + global"]
assert not reachable([local(T), local(T)])[T - 2, 0]
assert reachable([glob(T)])[:, 0].all()  # every query reads token 0 directly

# %%
# Training
# --------
test = batch(512, seed=999)
losses, accuracy = {}, {}
for name, p in patterns.items():
    attention = None if p is None else functools.partial(MaskedAttention, pattern=p)
    lm = TransformerLM(9, 32, 2, 4, 64, seed=0, attention=attention)
    opt = nn.Adam(lm.parameters(), lr=3e-3)
    losses[name] = nn.train(
        lm,
        lambda rng: batch(32, int(rng.integers(1 << 30))),
        lambda m, b: task_loss(m, *b),
        opt,
        steps=400,
        seed=0,
        log_every=10**9,
    ).losses
    accuracy[name] = task_accuracy(lm, *test)
print("accuracy on the repeated symbol:", {k: round(v, 3) for k, v in accuracy.items()})
assert accuracy["dense"] > 0.99 and accuracy[f"window {window} + global"] > 0.99
assert accuracy[f"window {window}"] < 0.2  # chance is 1/8

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
plot_mask(local(T), axes[0], title=f"window {window}")
plot_mask(glob(T), axes[1], title="window + global token 0")
plot_bars(accuracy, axes[2], ylabel="accuracy", reference=1 / 8)
plot_curves(losses, axes[3], logy=True, title="training")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# How many layers does a window of :math:`w` need to carry the first symbol to position
# 15 without global tokens? Check your answer with ``reachable``. See
# :doc:`/exercises/attention`.
