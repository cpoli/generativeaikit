r"""
Glorot and Bengio initialization (2010)
=======================================

Glorot and Bengio tracked activations and gradients through deep tanh networks and
found that the usual initialization, small uniform weights, shrinks both of them layer
after layer. For a linear layer with fan-in :math:`n_\text{in}` the forward pass keeps
the variance when :math:`n_\text{in} \operatorname{Var}(W) = 1`. The backward pass needs
:math:`n_\text{out} \operatorname{Var}(W) = 1`. Their compromise is

.. math::

    \operatorname{Var}(W) = \frac{2}{n_\text{in} + n_\text{out}},
    \qquad W \sim U\Big[-\sqrt{\tfrac{6}{n_\text{in} + n_\text{out}}},\,
    \sqrt{\tfrac{6}{n_\text{in} + n_\text{out}}}\Big].
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import activation_scales

# %%
# Signal propagation through 20 tanh layers of width 64
# -----------------------------------------------------
# A standard deviation of 0.05 shrinks the signal, and the gradient, geometrically. A
# standard deviation of 1 saturates the units at :math:`\pm 1`, and the backward pass
# explodes. Xavier sits between the two.


def normal(std):
    return lambda shape, rng: nn.init_normal(shape, rng, std)


inits = {"N(0, 0.05²)": normal(0.05), "N(0, 1)": normal(1.0), "Xavier": nn.xavier_normal}
scales = {
    name: activation_scales(20, width=64, activation="tanh", init=init, seed=0)
    for name, init in inits.items()
}
for name, s in scales.items():
    print(
        f"{name:12s} forward rms {s.forward_rms[0]:.3f} -> {s.forward_rms[-1]:.2e}, "
        f"backward rms at the input {s.backward_rms[0]:.2e}"
    )
assert scales["N(0, 0.05²)"].forward_rms[-1] < 1e-6
assert scales["N(0, 1)"].forward_rms[-1] > 0.9 and scales["N(0, 1)"].backward_rms[0] > 1e3
assert 0.05 < scales["Xavier"].forward_rms[-1] < 0.5

# %%
# Training an 8-layer tanh network on two moons
# ---------------------------------------------


class TanhStack(nn.Module):
    def __init__(self, init, depth=8, width=32, seed=0):
        super().__init__()
        gen = np.random.default_rng(seed)
        sizes = [2] + [width] * depth + [2]
        self.layers = [
            nn.Linear(a, b, rng=gen, init=init) for a, b in zip(sizes, sizes[1:], strict=False)
        ]

    def forward(self, x):
        for layer in self.layers[:-1]:
            x = nn.tanh(layer(x))
        return self.layers[-1](x)


data = datasets.moons(512, noise=0.1, seed=0)
X, y = data.x, data.labels


def loss_fn(m, batch):
    return nn.cross_entropy(m(nn.Tensor(batch[0])), batch[1])


def batches(rng):
    idx = rng.choice(len(X), size=64, replace=False)
    return X[idx], y[idx]


curves = {}
for name, init in inits.items():
    model = TanhStack(init)
    r = nn.train(
        model,
        batches,
        loss_fn,
        nn.SGD(model.parameters(), lr=0.05, momentum=0.9),
        steps=600,
        seed=0,
        log_every=50,
    )
    curves[name] = r
    print(f"{name:12s} final loss {r.log_losses[-1]:.3f}")
assert curves["Xavier"].log_losses[-1] < 0.5 * curves["N(0, 0.05²)"].log_losses[-1]

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for name, s in scales.items():
    axes[0].semilogy(np.arange(1, 21), s.forward_rms, "o-", ms=3, label=name)
    axes[1].semilogy(np.arange(1, 21), s.backward_rms, "o-", ms=3, label=name)
    axes[2].plot(curves[name].log_steps, curves[name].log_losses, label=name)
axes[0].set(xlabel="layer", ylabel="activation rms", title="Forward signal")
axes[1].set(xlabel="layer", ylabel="gradient rms", title="Backward signal")
axes[2].set(xlabel="step", ylabel="cross-entropy", title="Training, 8 tanh layers")
for ax in axes:
    ax.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Derive the variance of :math:`U[-a, a]` and check the :math:`\sqrt{6 / (n_\text{in} +
# n_\text{out})}` bound. See :doc:`/exercises/neural`.
