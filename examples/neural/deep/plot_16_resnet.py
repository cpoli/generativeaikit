r"""
Residual networks (He et al. 2015)
==================================

A residual block adds its input back to its output, so the layer only has to learn a
correction:

.. math::

    h_{l+1} = h_l + F(h_l), \qquad
    \frac{\partial h_{l+1}}{\partial h_l} = I + \frac{\partial F}{\partial h_l}.

The identity term gives the gradient a path that passes through every block untouched.
A product of :math:`I + J_l` factors does not vanish when the :math:`J_l` are small, so
networks of hundreds of layers train where plain stacks of a few dozen fail.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import layer_gradient_norms

# %%
# The depth sweep with and without skip connections
# ----------------------------------------------------
# The same fresh stacks as in the vanishing-gradient example, width 32 and Xavier
# initialization, with ``h + act(h W)`` in place of ``act(h W)``.

depths = np.arange(2, 21, 2)
ratios = {}
for act in ("sigmoid", "tanh"):
    for residual in (False, True):
        ratios[act, residual] = np.array(
            [layer_gradient_norms(int(d), activation=act, residual=residual).ratio for d in depths]
        )
        print(
            f"{act:8s} residual={residual!s:5s} ratio at depth 20 {ratios[act, residual][-1]:.2e}"
        )
assert ratios["sigmoid", False][-1] < 1e-8 < 0.1 < ratios["sigmoid", True][-1]
assert ratios["tanh", True][-1] > 1.0 > ratios["tanh", False][-1]

# %%
# Training 16 sigmoid layers on two spirals
# -----------------------------------------


class Net(nn.Module):
    def __init__(self, residual, depth=16, width=32, seed=0):
        super().__init__()
        gen = np.random.default_rng(seed)
        self.residual = residual
        self.inp = nn.Linear(2, width, rng=gen)
        self.layers = [nn.Linear(width, width, rng=gen) for _ in range(depth)]
        self.head = nn.Linear(width, 2, rng=gen)

    def forward(self, x):
        h = nn.tanh(self.inp(x))
        for layer in self.layers:
            h = h + nn.sigmoid(layer(h)) if self.residual else nn.sigmoid(layer(h))
        return self.head(h)


data = datasets.spirals(600, noise=0.05, turns=1.25, seed=0)


def batches(rng):
    idx = rng.choice(len(data.x), size=64, replace=False)
    return data.x[idx], data.labels[idx]


def loss_fn(m, batch):
    return nn.cross_entropy(m(nn.Tensor(batch[0])), batch[1])


runs = {}
for residual in (False, True):
    model = Net(residual)
    opt = nn.SGD(model.parameters(), lr=0.1, momentum=0.9)
    r = nn.train(model, batches, loss_fn, opt, steps=1500, seed=0, log_every=50)
    with nn.no_grad():
        acc = (model(nn.Tensor(data.x)).data.argmax(1) == data.labels).mean()
    runs[residual] = (r, acc)
    print(f"residual={residual!s:5s} {model.num_parameters()} parameters, accuracy {acc:.3f}")
assert runs[True][1] > 0.9 and runs[True][1] > runs[False][1] + 0.3

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
for (act, residual), r in ratios.items():
    ax0.semilogy(
        depths,
        r,
        "o-" if residual else "s--",
        label=f"{act}, {'residual' if residual else 'plain'}",
    )
ax0.axhline(1.0, color="k", lw=0.5)
ax0.set(xlabel="depth", ylabel="first / last layer gradient", title="Fresh networks")
ax0.legend(fontsize=8)
for residual, (r, acc) in runs.items():
    ax1.plot(r.log_steps, r.log_losses, label=f"{'residual' if residual else 'plain'} ({acc:.0%})")
ax1.set(xlabel="step", ylabel="cross-entropy", title="16 sigmoid layers on two spirals")
ax1.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Scale each residual branch by :math:`1/\sqrt{L}`. Does the tanh ratio at depth 20
# move back towards 1? See :doc:`/exercises/neural`.
