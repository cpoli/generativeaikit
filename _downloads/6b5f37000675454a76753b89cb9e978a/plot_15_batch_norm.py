r"""
Batch normalization (Ioffe and Szegedy 2015)
============================================

Batch normalization standardizes every pre-activation over the mini-batch, then lets the
network undo it with a learned gain and bias:

.. math::

    \hat z_i = \frac{z_i - \mu_B}{\sqrt{\sigma_B^2 + \epsilon}}, \qquad
    y_i = \gamma \hat z_i + \beta,

where :math:`\mu_B` and :math:`\sigma_B^2` are the mean and variance of the feature over
the batch. Whatever the earlier layers do, each layer sees inputs of a fixed scale, so
deep sigmoid networks train and larger learning rates become stable. At test time the
running averages of :math:`\mu_B` and :math:`\sigma_B^2` replace the batch statistics.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import BatchNorm1d

# %%
# Eight sigmoid layers, with and without batch norm
# -------------------------------------------------


class Deep(nn.Module):
    def __init__(self, norm, depth=8, width=32, seed=0):
        super().__init__()
        gen = np.random.default_rng(seed)
        sizes = [2] + [width] * depth
        self.layers = [nn.Linear(a, b, rng=gen) for a, b in zip(sizes, sizes[1:], strict=False)]
        self.norms = [BatchNorm1d(width) for _ in range(depth)] if norm else []
        self.head = nn.Linear(width, 2, rng=gen)

    def hidden(self, x):
        out = []
        for k, layer in enumerate(self.layers):
            z = layer(x)
            if self.norms:
                z = self.norms[k](z)
            x = nn.sigmoid(z)
            out.append(x.data)
        return x, out

    def forward(self, x):
        return self.head(self.hidden(x)[0])


data = datasets.spirals(600, noise=0.05, seed=0)


def batches(rng):
    idx = rng.choice(len(data.x), size=64, replace=False)
    return data.x[idx], data.labels[idx]


def loss_fn(m, batch):
    return nn.cross_entropy(m(nn.Tensor(batch[0])), batch[1])


runs = {}
for norm in (False, True):
    model = Deep(norm)
    opt = nn.SGD(model.parameters(), lr=0.2, momentum=0.9)
    r = nn.train(model, batches, loss_fn, opt, steps=1500, seed=0, log_every=50)
    model.eval()
    with nn.no_grad():
        acc = (model(nn.Tensor(data.x)).data.argmax(1) == data.labels).mean()
        _, acts = model.hidden(nn.Tensor(data.x))
    runs[norm] = (r, acc, acts)
    print(f"batch norm={norm!s:5s} final loss {r.log_losses[-1]:.3f}, accuracy {acc:.3f}")
assert runs[True][1] > runs[False][1] + 0.2

# %%
# Loss curves and the spread of each layer's activations
# ------------------------------------------------------
# Without normalization the sigmoid outputs of the deep layers collapse to a narrow
# band, so the readout sees almost the same vector for every input.

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
for norm, (r, acc, acts) in runs.items():
    label = f"{'with' if norm else 'without'} batch norm ({acc:.0%})"
    ax0.plot(r.log_steps, r.log_losses, label=label)
    ax1.semilogy(np.arange(1, 9), [a.std(axis=0).mean() for a in acts], "o-", label=label)
ax0.set(xlabel="step", ylabel="cross-entropy", title="Training loss")
ax0.legend()
ax1.set(xlabel="layer", ylabel="std over inputs (mean over units)", title="After training")
ax1.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Evaluate the batch-norm network in training mode on batches of size 2 and 64. How
# much do its predictions for the same point change? See :doc:`/exercises/neural`.
