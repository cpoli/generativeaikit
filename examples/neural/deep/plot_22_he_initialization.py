r"""
He initialization (He et al. 2015)
==================================

A rectifier sets half of its inputs to zero, and with them half of the signal's mean
square. Weights with the variance of Glorot and Bengio, :math:`1/n` for square layers,
then shrink the signal by :math:`1/\sqrt{2}` per layer. He et al. double the variance:

.. math::

    \mathrm{Var}(W) = \frac{2}{n_\text{in}}

and the signal keeps its size at any depth.
"""

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import activation_scales

# %%
# The signal through 30 rectified layers
# --------------------------------------

depth, width = 30, 256
inits = {"Xavier": nn.xavier_normal, "He": nn.he_normal}
rms, factor = {}, {}
for name, init in inits.items():
    runs = [activation_scales(depth, width, "relu", init, n=64, seed=s) for s in range(5)]
    rms[name] = np.exp(np.mean([np.log(run.forward_rms) for run in runs], axis=0))
    factor[name] = (rms[name][-1] / rms[name][0]) ** (1 / (len(rms[name]) - 1))
    print(f"{name:>6}: rms {rms[name][-1]:.1e} at the last layer, x{factor[name]:.3f} per layer")

assert np.isclose(factor["Xavier"], 1 / np.sqrt(2), rtol=1e-6, atol=0.03)
assert np.isclose(factor["He"], 1, rtol=1e-6, atol=0.03)

# %%
# A 20-layer network that trains, or not
# --------------------------------------
# The same network, data and optimizer. Only the scale of the initial weights differs.

digits = datasets.digits(200, seed=0)
x = digits.images.reshape(200, -1)
x, y = nn.Tensor((x - x.mean()) / x.std()), digits.labels
losses = {}
for name, init in inits.items():
    model, rng = nn.MLP([64] + [64] * 20 + [10], activation="relu", rng=0), np.random.default_rng(0)
    for p in model.parameters():
        if p.data.ndim == 2:
            p.data = init(p.shape, rng)
    optimizer = nn.SGD(model.parameters(), lr=0.02)
    losses[name] = []
    for _ in range(200):
        optimizer.zero_grad()
        loss = nn.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
        losses[name].append(loss.item())
    print(f"{name:>6}: loss {losses[name][0]:.2f} -> {losses[name][-1]:.2f}")

assert np.isclose(losses["Xavier"][-1], np.log(10), rtol=1e-6, atol=0.05)  # still guessing
assert losses["He"][-1] < 0.5

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
for name in inits:
    ax0.semilogy(rms[name], "o-", ms=3, label=name)
    ax1.plot(losses[name], label=name)
ax0.semilogy(rms["Xavier"][0] * 2 ** (-np.arange(len(rms["Xavier"])) / 2), "k:", label="$2^{-l/2}$")
ax0.set(xlabel="layer $l$", ylabel="rms activation", title="Signal through a ReLU network")
ax0.legend()
ax1.axhline(np.log(10), color="0.6", ls="--", lw=1, label="chance, ln 10")
ax1.set(xlabel="step", ylabel="training loss", title="20 layers, plain gradient descent")
ax1.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Which gain does a leaky rectifier need? See :doc:`/exercises/neural`.
