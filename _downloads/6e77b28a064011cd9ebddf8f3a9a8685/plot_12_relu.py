r"""
Rectified linear units (Nair and Hinton 2010; Glorot et al. 2011)
=================================================================

Nair and Hinton used rectified linear units in restricted Boltzmann machines. Glorot,
Bordes and Bengio then showed that deep supervised networks of rectifiers train well
without unsupervised pretraining. The rectifier

.. math::

    \operatorname{relu}(z) = \max(0, z), \qquad
    \operatorname{relu}'(z) = \mathbf{1}[z > 0],

passes the gradient unchanged through every active unit, where sigmoid and tanh scale
it by :math:`\sigma'(z) \le 1/4` and :math:`1 - \tanh^2 z \le 1`. It is also exactly
zero for about half of its inputs, so the representation is sparse.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn

# %%
# Six layers on two spirals
# -------------------------
# Same width, depth, optimizer and data. Sigmoid and tanh layers use Xavier
# initialization and rectifiers use He initialization.

ACT = {"sigmoid": nn.sigmoid, "tanh": nn.tanh, "relu": nn.relu}


class Stack(nn.Module):
    def __init__(self, activation, depth=6, width=32, seed=0):
        super().__init__()
        gen = np.random.default_rng(seed)
        init = nn.he_normal if activation == "relu" else nn.xavier_normal
        sizes = [2] + [width] * depth + [2]
        self.act = ACT[activation]
        self.layers = [
            nn.Linear(a, b, rng=gen, init=init) for a, b in zip(sizes, sizes[1:], strict=False)
        ]

    def hidden(self, x):
        for layer in self.layers[:-1]:
            x = self.act(layer(x))
        return x

    def forward(self, x):
        return self.layers[-1](self.hidden(x))


data = datasets.spirals(600, noise=0.05, turns=1.25, seed=0)
X, y = data.x, data.labels


def batches(rng):
    idx = rng.choice(len(X), size=64, replace=False)
    return X[idx], y[idx]


def loss_fn(m, batch):
    return nn.cross_entropy(m(nn.Tensor(batch[0])), batch[1])


runs = {}
for name in ACT:
    model = Stack(name)
    opt = nn.SGD(model.parameters(), lr=0.05, momentum=0.9)
    r = nn.train(model, batches, loss_fn, opt, steps=1500, seed=0, log_every=50)
    with nn.no_grad():
        acc = (model(nn.Tensor(X)).data.argmax(1) == y).mean()
        h = model.hidden(nn.Tensor(X)).data
    runs[name] = (r, acc, (h == 0).mean())
    print(f"{name:8s} final loss {r.log_losses[-1]:.3f}, accuracy {acc:.3f}")
sparsity = runs["relu"][2]
print(f"fraction of exactly-zero ReLU activations in the last layer: {sparsity:.2f}")
assert runs["relu"][1] > 0.95 and runs["relu"][1] > runs["sigmoid"][1] + 0.2
assert sparsity > 0.2

z = np.linspace(-4, 4, 401)
sig = 1 / (1 + np.exp(-z))
fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
ax0.plot(z, sig * (1 - sig), label=r"$\sigma'(z)$")
ax0.plot(z, 1 - np.tanh(z) ** 2, label=r"$\tanh'(z)$")
ax0.plot(z, (z > 0).astype(float), label=r"$\mathrm{relu}'(z)$")
ax0.set(xlabel="z", title="Derivatives")
ax0.legend()
for name, (r, acc, _) in runs.items():
    ax1.plot(r.log_steps, r.log_losses, label=f"{name} ({acc:.0%})")
ax1.set(xlabel="step", ylabel="cross-entropy", title="Six layers on two spirals")
ax1.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Count the dead ReLU units, those that are zero on every input, after training with a
# learning rate ten times larger. See :doc:`/exercises/neural`.
