r"""
Pre-LN transformers (Xiong et al., 2020)
========================================

The original transformer normalizes after each residual sum (post-LN),
:math:`x_{l+1} = \operatorname{LN}(x_l + F(x_l))`, and needs a learning-rate warmup to
train at all. Xiong and colleagues move the normalization inside the branch (pre-LN),

.. math::

   x_{l+1} = x_l + F\!\left(\operatorname{LN}(x_l)\right),

so the residual stream is an unnormalized sum and the gradient of every block stays on
the same scale. They show that at initialization post-LN gradients are uneven across
layers, and that pre-LN trains without warmup, faster.

Here a 6-layer model (76k parameters) copies 8 symbols at a learning rate of
:math:`3 \times 10^{-3}`. Pre-LN needs no warmup, while post-LN fails without one and
trains with 200 warmup steps.
"""

# %%
import functools

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.attention import (
    TransformerLM,
    layer_grad_norms,
    task_accuracy,
    task_batch,
    task_loss,
)
from generativeaikit.attention.visualizers import plot_bars, plot_curves

# %%
# Gradients at initialization
# ---------------------------
# In post-LN the norm after the first block rescales the small embedding, so that block
# takes most of the gradient and the later blocks share the rest.
tokens, _ = task_batch("copy", 64, 8, seed=5)
norms = {}
for placement in ("pre", "post"):
    lm = TransformerLM(9, 32, 6, 4, 64, seed=0, placement=placement)
    norms[placement] = layer_grad_norms(lm, tokens[:, :-1], tokens[:, 1:])
    print(placement, "gradient norm per block:", np.round(norms[placement], 3).tolist())
pre, post = norms["pre"], norms["post"]
assert pre.max() / pre.min() < 1.5
assert post[0] > 10 * post[1:].max()

# %%
# Warmup
# ------
lr, steps = 3e-3, 400
test = task_batch("copy", 512, 8, seed=999)
runs = {"pre-LN": ("pre", 0), "post-LN": ("post", 0), "post-LN, 200 warmup": ("post", 200)}
losses, accuracy = {}, {}
for name, (placement, warmup) in runs.items():
    lm = TransformerLM(9, 32, 6, 4, 64, seed=0, placement=placement)
    schedule = functools.partial(nn.linear_warmup, lr=lr, warmup=warmup) if warmup else None
    losses[name] = nn.train(
        lm,
        lambda rng: task_batch("copy", 32, 8, int(rng.integers(1 << 30))),
        lambda m, b: task_loss(m, *b),
        nn.Adam(lm.parameters(), lr=lr),
        steps=steps,
        seed=0,
        log_every=10**9,
        schedule=schedule,
    ).losses
    accuracy[name] = task_accuracy(lm, *test)
print("copy accuracy:", {k: round(v, 3) for k, v in accuracy.items()})
assert accuracy["pre-LN"] > 0.99 and accuracy["post-LN, 200 warmup"] > 0.99
assert accuracy["post-LN"] < 0.3

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (placement, g) in zip(axes[:2], norms.items(), strict=True):
    plot_bars({f"block {i}": v for i, v in enumerate(g)}, ax, ylabel="gradient norm")
    ax.set_title(f"{placement}-LN at initialization")
plot_curves(losses, axes[2], logy=True, title=f"training at lr {lr:g}")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Find the largest learning rate at which post-LN trains without warmup on this task.
# See :doc:`/exercises/attention`.
