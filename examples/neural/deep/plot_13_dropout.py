r"""
Dropout (Hinton et al. 2012; Srivastava et al. 2014)
====================================================

Dropout zeroes each hidden unit with probability :math:`p` at every training step and
scales the survivors so the expected activation is unchanged:

.. math::

    \tilde h = \frac{m \odot h}{1 - p}, \qquad m_i \sim \operatorname{Bernoulli}(1 - p).

Each step trains a different thinned network that shares weights with all the others,
and at test time the full network approximates their average. Units cannot rely on
particular partners, so they co-adapt less, and a large network overfits a small
dataset less.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn

# %%
# A wide network on 40 noisy points
# ---------------------------------


class Net(nn.Module):
    def __init__(self, p, seed=0):
        super().__init__()
        gen = np.random.default_rng(seed)
        self.l1, self.l2, self.l3 = (
            nn.Linear(2, 128, rng=gen),
            nn.Linear(128, 128, rng=gen),
            nn.Linear(128, 2, rng=gen),
        )
        self.drop = nn.Dropout(p, rng=gen)

    def forward(self, x):
        h = self.drop(nn.relu(self.l1(x)))
        h = self.drop(nn.relu(self.l2(h)))
        return self.l3(h)


train_set = datasets.moons(40, noise=0.4, seed=0)
test_set = datasets.moons(2000, noise=0.4, seed=1)


def loss_fn(m, batch):
    return nn.cross_entropy(m(nn.Tensor(batch.x)), batch.labels)


def accuracy(m, d):
    m.eval()
    with nn.no_grad():
        return (m(nn.Tensor(d.x)).data.argmax(1) == d.labels).mean()


models, stats = {}, {}
for p in (0.0, 0.5):
    model = Net(p)
    nn.train(model, [train_set] * 2000, loss_fn, nn.Adam(model.parameters(), lr=0.01), 2000)
    models[p] = model
    stats[p] = (accuracy(model, train_set), accuracy(model, test_set))
    print(
        f"p={p}: {model.num_parameters()} parameters, train {stats[p][0]:.3f}, "
        f"test {stats[p][1]:.3f}"
    )
gap = {p: tr - te for p, (tr, te) in stats.items()}
assert stats[0.5][1] > stats[0.0][1] + 0.03 and gap[0.5] <= gap[0.0]

# %%
# Decision boundaries
# -------------------

g = np.linspace(-2, 3, 151)
gx, gy = np.meshgrid(g, np.linspace(-1.5, 2, 151))
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (p, model) in zip(axes, models.items(), strict=True):
    with nn.no_grad():
        prob = nn.softmax(model(nn.Tensor(np.c_[gx.ravel(), gy.ravel()]))).data[:, 1]
    ax.contourf(gx, gy, prob.reshape(gx.shape), levels=20, cmap="RdBu_r", alpha=0.7)
    ax.scatter(*train_set.x.T, c=train_set.labels, cmap="RdBu_r", edgecolor="k", s=15)
    ax.set(title=f"dropout p={p}: test accuracy {stats[p][1]:.1%}")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Check numerically that the dropout mask leaves the mean activation unchanged in
# training mode. See :doc:`/exercises/neural`.
