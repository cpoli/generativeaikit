r"""
Layer normalization (Ba, Kiros and Hinton 2016)
===============================================

Layer normalization takes the statistics over the features of one sample instead of
over the batch:

.. math::

    \mu = \frac{1}{d}\sum_{j=1}^{d} z_j, \qquad
    \sigma^2 = \frac{1}{d}\sum_{j=1}^{d} (z_j - \mu)^2, \qquad
    y_j = \gamma_j \frac{z_j - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta_j.

Each sample is normalized on its own, so the output does not depend on the rest of the
batch, training and test behave the same, and it works with batches of one and inside
recurrent networks. It became the normalization of the Transformer.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import BatchNorm1d

# %%
# One sample in different batches
# --------------------------------
# Normalize the same point together with 1 to 63 random companions.

rng = np.random.default_rng(0)
point = rng.normal(size=(1, 16))
bn, ln = BatchNorm1d(16), nn.LayerNorm(16)
spread = {"batch norm": [], "layer norm": []}
sizes = [2, 4, 8, 16, 32, 64]
for b in sizes:
    outs = {"batch norm": [], "layer norm": []}
    for _ in range(20):
        batch = nn.Tensor(np.vstack([point, rng.normal(size=(b - 1, 16))]))
        outs["batch norm"].append(bn(batch).data[0])
        outs["layer norm"].append(ln(batch).data[0])
    for name, o in outs.items():
        spread[name].append(np.std(o, axis=0).mean())
print("std of the point's output over batches:")
for name, s in spread.items():
    print(f"  {name:10s}", np.round(s, 3))
assert max(spread["layer norm"]) < 1e-12 < 0.05 < min(spread["batch norm"])

# %%
# Training with small batches
# ---------------------------
# Four tanh layers on two spirals, trained with Adam on batches of 2, 8 and 64, then
# evaluated on the whole set (batch norm with its running statistics).


class Deep(nn.Module):
    def __init__(self, kind, depth=4, width=32, seed=0):
        super().__init__()
        gen = np.random.default_rng(seed)
        sizes = [2] + [width] * depth
        self.layers = [nn.Linear(a, b, rng=gen) for a, b in zip(sizes, sizes[1:], strict=False)]
        norm = BatchNorm1d if kind == "batch norm" else nn.LayerNorm
        self.norms = [norm(width) for _ in range(depth)]
        self.head = nn.Linear(width, 2, rng=gen)

    def forward(self, x):
        for layer, norm in zip(self.layers, self.norms, strict=True):
            x = nn.tanh(norm(layer(x)))
        return self.head(x)


data = datasets.spirals(600, noise=0.05, seed=0)


def loss_fn(m, batch):
    return nn.cross_entropy(m(nn.Tensor(batch[0])), batch[1])


batch_sizes = [2, 8, 64]
acc = {"batch norm": [], "layer norm": []}
for kind in acc:
    for b in batch_sizes:

        def batches(rng, b=b):
            idx = rng.choice(len(data.x), size=b, replace=False)
            return data.x[idx], data.labels[idx]

        model = Deep(kind)
        nn.train(model, batches, loss_fn, nn.Adam(model.parameters(), lr=0.003), 1500, seed=0)
        model.eval()
        with nn.no_grad():
            acc[kind].append((model(nn.Tensor(data.x)).data.argmax(1) == data.labels).mean())
    print(f"{kind:10s} accuracy for batches of {batch_sizes}:", np.round(acc[kind], 3))
assert min(acc["layer norm"]) > 0.85  # batch norm at size 2 stays near 0.6
assert acc["batch norm"][0] < acc["layer norm"][0] - 0.2

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
for name, s in spread.items():
    ax0.semilogy(sizes, np.maximum(s, 1e-16), "o-", label=name)
ax0.set(
    xscale="log",
    xlabel="batch size",
    ylabel="std of one sample's output",
    title="Dependence on the other samples",
)
ax0.legend()
for kind, a in acc.items():
    ax1.plot(batch_sizes, a, "o-", label=kind)
ax1.set(xscale="log", xlabel="training batch size", ylabel="accuracy", title="Four tanh layers")
ax1.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Show that layer norm is invariant to rescaling one sample, :math:`z \mapsto c z`,
# and batch norm to rescaling one feature. See :doc:`/exercises/neural`.
