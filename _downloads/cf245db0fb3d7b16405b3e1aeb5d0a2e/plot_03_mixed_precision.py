r"""
Mixed precision and loss scaling (Micikevicius et al., 2017)
============================================================

Half-precision floats halve memory and run several times faster on tensor
cores, but float16 has a narrow range: nothing below :math:`2^{-24}\approx
6\times10^{-8}` (it flushes to zero) and nothing above 65,504 (it overflows to
``inf``). Micikevicius et al. kept a float32 *master copy* of the weights and
multiplied the loss by a scale :math:`S` before the backward pass, so the
gradients land in float16's range, then divided by :math:`S` before the
update:

.. math::

   g = \frac{1}{S}\,\mathrm{fp16}\!\left(\nabla_\theta\, (S\cdot L)\right).

Too small an :math:`S` and gradients underflow; too large and they overflow.
*Dynamic* loss scaling finds the range by itself: on an overflow, skip the
step and halve :math:`S`; after a run of clean steps, double it.

Here the forward and backward passes are simulated in float16 over float64
master weights. Multiplying the loss by :math:`10^{-6}` stands in for the tiny
gradients of a large network.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows
from generativeaikit.pretraining.visualizers import plot_curves, plot_loss_scale

T, STEPS, SHRINK = 32, 300, 1e-6

tok, ids = shakespeare_ids("train")


def batches(rng):
    return pt.causal_lm(windows(ids, T + 1, 16, rng))


def tiny_loss(model, batch):
    return pt.objective_loss(model, batch) * SHRINK


def run(scaler):
    model = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, T, seed=0)
    opt = nn.AdamW(model.parameters(), lr=3e-3)
    return pt.mixed_precision_train(model, batches, tiny_loss, opt, STEPS, scaler=scaler, seed=0)


# %%
# Float16's range
# ---------------

print("float16 rounds 1e-8, 1e-4 and 1e5 to:", pt.to_float16(np.array([1e-8, 1e-4, 1e5])))
assert pt.FLOAT16_MAX == 65504.0 and pt.FLOAT16_TINY == 2.0**-24

# %%
# Three ways to scale
# -------------------

runs = {
    "no scaling": run(None),
    "fixed S = 2^40": run(pt.LossScaler(2.0**40, dynamic=False)),
    "dynamic, from 2^40": run(pt.LossScaler(2.0**40, growth_interval=100)),
}
for name, r in runs.items():
    final = np.nanmean(r.losses[-20:]) / SHRINK if not r.diverged else np.nan
    print(
        f"{name:20s} loss {final:.3f}, gradients flushed to zero {r.underflow[-1]:.1%}, "
        f"steps skipped {r.skipped.sum()}"
    )
none, fixed, dynamic = runs.values()
# Without scaling nearly every gradient underflows and training stalls.
assert none.underflow[-1] > 0.9
# A fixed scale that is too large overflows at once and the weights become nan.
assert fixed.diverged
# Dynamic scaling backs off from the overflow and trains.
assert dynamic.skipped.sum() > 0 and dynamic.scales[-1] < 2.0**40
assert dynamic.underflow[-1] < 0.01
assert np.mean(dynamic.losses[-20:]) / SHRINK < np.mean(none.losses[-20:]) / SHRINK - 0.3

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
plot_curves(
    {name: r.losses / SHRINK for name, r in runs.items() if not r.diverged}, ax=axes[0], smooth=10
)
axes[0].set_title("training loss")
plot_loss_scale(dynamic, ax=axes[1])
axes[1].set_title("dynamic loss scale")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Find the range of fixed scales :math:`S = 2^k` that train as well as the
# dynamic scaler. Why is the range so wide with Adam and would it be with SGD?
#
# A worked solution is in :doc:`/exercises/pretraining`.
