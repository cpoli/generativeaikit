r"""
AdaGrad and RMSProp (Duchi et al. 2011, Tieleman and Hinton 2012)
=================================================================

One learning rate rarely suits every parameter. AdaGrad divides each parameter's step by
the root of the sum of its squared gradients, so parameters that seldom receive a
gradient keep large steps. RMSProp replaces the sum by a running average:

.. math::

    s_t = s_{t-1} + g_t^2 \quad\text{or}\quad s_t = \rho\, s_{t-1} + (1 - \rho)\, g_t^2,
    \qquad \theta \leftarrow \theta - \eta\, \frac{g_t}{\sqrt{s_t}}

The sum only grows, so AdaGrad's steps fade; RMSProp's do not. Adam adds momentum to it.
"""

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import AdaGrad, RMSProp

# %%
# Rare features
# -------------
# Linear regression on 20 features, where the probability that a feature is present falls
# from 1 to 0.01. One pass over 1000 noisy samples, repeated on 8 data sets. SGD has to
# compromise: a small rate leaves the rare weights near zero, a large one keeps the
# frequent weights noisy. AdaGrad lets each weight settle at its own pace.

frequency = np.geomspace(1, 0.01, 20)
methods = {
    "SGD": (nn.SGD, [0.01, 0.03, 0.1, 0.2]),
    "AdaGrad": (AdaGrad, [0.1, 0.3, 0.5, 1.0]),
}


def squared_errors(method, rate, seed):
    """Squared error on each weight after one pass over the samples."""
    rng = np.random.default_rng(seed)
    x = (rng.random((1000, 20)) < frequency) * rng.choice([-1.0, 1.0], size=(1000, 20))
    truth = rng.normal(size=20)
    w = nn.Tensor(np.zeros(20), requires_grad=True)
    optimizer = method([w], lr=rate)
    for row, value in zip(x, x @ truth + 0.5 * rng.normal(size=1000), strict=True):
        w.grad = (row @ w.data - value) * row
        optimizer.step()
    return (w.data - truth) ** 2


errors, best = {}, {}
for name, (method, rates) in methods.items():
    for rate in rates:
        runs = [squared_errors(method, rate, seed) for seed in range(8)]
        errors[name, rate] = np.sqrt(np.mean(runs, axis=0))
    totals = [np.sqrt(np.mean(errors[name, rate] ** 2)) for rate in rates]
    best[name] = min(totals)
    print(
        f"{name:>7}:", ", ".join(f"lr {r} -> {e:.3f}" for r, e in zip(rates, totals, strict=True))
    )
assert best["AdaGrad"] < 0.85 * best["SGD"]

# %%
# Steps that fade and steps that don't
# ------------------------------------
# With a constant gradient, AdaGrad's step is exactly :math:`\eta/\sqrt{t}`, and RMSProp's
# is :math:`\eta/\sqrt{1-\rho^t}`, which settles at :math:`\eta`. Neither depends on the
# size of the gradient.

n, lr, rho = 300, 0.1, 0.9
t = np.arange(1, n + 1)
sizes = {}
for name, method in {"AdaGrad": AdaGrad, "RMSProp": RMSProp}.items():
    p = nn.Tensor(np.zeros(2), requires_grad=True)
    optimizer, positions = method([p], lr=lr), [p.data.copy()]
    for _ in t:
        p.grad = np.array([100.0, 0.01])
        optimizer.step()
        positions.append(p.data.copy())
    sizes[name] = -np.diff(positions, axis=0)
assert np.allclose(sizes["AdaGrad"], (lr / np.sqrt(t))[:, None], rtol=1e-6)
assert np.allclose(sizes["RMSProp"], (lr / np.sqrt(1 - rho**t))[:, None], rtol=1e-5)
print(f"step {n}: AdaGrad {sizes['AdaGrad'][-1, 0]:.4f}, RMSProp {sizes['RMSProp'][-1, 0]:.4f}")

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
for (name, rate), style in {
    ("SGD", 0.01): "o:",
    ("SGD", 0.1): "o--",
    ("AdaGrad", 0.5): "s-",
}.items():
    ax0.loglog(frequency, errors[name, rate], style, ms=4, label=f"{name}, rate {rate}")
ax0.set(xlabel="frequency of the feature", ylabel="rms error on its weight", title="After one pass")
ax0.legend()
for name, size in sizes.items():
    ax1.loglog(t, size[:, 0], label=name)
ax1.loglog(t, lr / np.sqrt(t), "k:", label=r"$\eta/\sqrt{t}$")
ax1.set(xlabel="step $t$", ylabel="step size", title="Constant gradient")
ax1.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# How far can AdaGrad travel, and how far can RMSProp? See :doc:`/exercises/neural`.
