r"""
Model compression with MUNGE (2006)
===================================

Buciluǎ, Caruana and Niculescu-Mizil compress a large ensemble into one small
network by labelling a big *unlabelled* set with the ensemble and training the
small model to mimic it. When no such set exists they make one: MUNGE takes
each training example :math:`e` with its nearest neighbour :math:`e'` and, for
each attribute with probability :math:`p`, draws

.. math::

   e_a \leftarrow \mathcal{N}\!\left(e'_a,\; \frac{|e_a - e'_a|}{s}\right),

so the pseudo-examples stay close to the data instead of filling the input box
uniformly. The mimic only needs to match the teacher *where the data lives*.

Here the teacher is an ensemble of five 64-64 MLPs trained on 300 labelled
points of two moons lifted into 10 dimensions (8 thin noise dimensions, then a
random rotation). The student is one 16-unit MLP (210 parameters), 24 times smaller than
one ensemble member. It is trained three ways: on the 300 hard labels, on the
teacher's soft labels of 4,000 uniform points, and on the teacher's soft labels
of 4,000 MUNGE points. *Fidelity* is agreement with the teacher on test data.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import efficiency as ef
from generativeaikit import neural as nn
from generativeaikit.efficiency.visualizers import plots

D = 10
Q = np.linalg.qr(np.random.default_rng(3).normal(size=(D, D)))[0]


def lift(points: datasets.Points2D, seed: int) -> np.ndarray:
    noise = 0.1 * np.random.default_rng(seed).normal(size=(len(points.x), D - 2))
    return np.hstack([points.x, noise]) @ Q


train_set = datasets.moons(300, noise=0.2, seed=0)
test_set = datasets.moons(2000, noise=0.2, seed=1)
x_train, x_test = lift(train_set, 0), lift(test_set, 1)


def fit(model: nn.Module, x: np.ndarray, y: np.ndarray, soft: bool = False) -> nn.Module:
    opt = nn.Adam(model.parameters(), lr=1e-2)
    rng = np.random.default_rng(0)
    for _ in range(800):
        i = rng.integers(0, len(x), 64)
        opt.zero_grad()
        z = model(nn.Tensor(x[i]))
        loss = ef.distillation_loss(z, y[i]) if soft else nn.cross_entropy(z, y[i])
        loss.backward()
        opt.step()
    return model


ensemble = [fit(nn.MLP([D, 64, 64, 2], rng=k), x_train, train_set.labels) for k in range(5)]


def teacher(x: np.ndarray) -> np.ndarray:
    with nn.no_grad():
        return np.mean([nn.log_softmax(m(nn.Tensor(x))).data for m in ensemble], axis=0)


t_pred = teacher(x_test).argmax(axis=1)
pseudo = {
    "uniform": np.random.default_rng(5).uniform(x_train.min(0), x_train.max(0), (4000, D)),
    "MUNGE": ef.munge(x_train, 4000, p=0.5, s=1.0, seed=0),
}
accuracy: dict[str, list[float]] = {"hard labels": [], "uniform": [], "MUNGE": []}
fidelity: dict[str, list[float]] = {k: [] for k in accuracy}
for seed in range(3):
    for name in accuracy:
        student = nn.MLP([D, 16, 2], rng=10 + seed)
        if name == "hard labels":
            fit(student, x_train, train_set.labels)
        else:
            fit(student, pseudo[name], teacher(pseudo[name]), soft=True)
        with nn.no_grad():
            pred = student(nn.Tensor(x_test)).data.argmax(axis=1)
        accuracy[name].append(float(np.mean(pred == test_set.labels)))
        fidelity[name].append(float(np.mean(pred == t_pred)))

print(f"teacher accuracy {np.mean(t_pred == test_set.labels):.3f}")
print(f"student parameters {nn.MLP([D, 16, 2]).num_parameters()}, ", end="")
print(f"one ensemble member {ensemble[0].num_parameters()}")
for name in accuracy:
    print(
        f"{name:12s} accuracy {np.mean(accuracy[name]):.3f}  fidelity {np.mean(fidelity[name]):.3f}"
    )
miss = {k: 1.0 - np.mean(v) for k, v in fidelity.items()}
assert miss["MUNGE"] < 0.7 * miss["hard labels"]
assert miss["MUNGE"] < 0.7 * miss["uniform"]
assert np.mean(accuracy["MUNGE"]) > np.mean(accuracy["uniform"])

# %%
# An independent check
# --------------------
# With :math:`p = 1` every attribute is resampled and with a huge :math:`s`
# the draw collapses onto the neighbour, so the first pass must return each
# point's nearest neighbour, found here by brute force. With :math:`p = 0.5`
# about half the attributes change.

dist = np.linalg.norm(x_train[:, None] - x_train[None], axis=-1)
np.fill_diagonal(dist, np.inf)
neighbour = x_train[dist.argmin(axis=1)]
assert np.allclose(ef.munge(x_train, 300, p=1.0, s=1e12, seed=1), neighbour, atol=1e-10)
changed = np.mean(ef.munge(x_train, 300, p=0.5, s=1.0, seed=2) != x_train)
print(f"fraction of attributes resampled at p = 0.5: {changed:.3f}")
assert abs(changed - 0.5) < 0.02

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.scatter(*(pseudo["uniform"][:600] @ Q.T)[:, :2].T, s=3, c="0.75", label="uniform")
ax1.scatter(*(pseudo["MUNGE"][:600] @ Q.T)[:, :2].T, s=3, label="MUNGE")
ax1.scatter(*train_set.x.T, s=6, c=train_set.labels, cmap="coolwarm", label="training data")
ax1.legend(markerscale=3)
ax1.set_title("Pseudo-data in the moons plane (first 2 axes)")
plots.plot_bars(
    {k: 100 * float(v) for k, v in miss.items()},
    ylabel="disagreement with teacher (%)",
    highlight="MUNGE",
    ax=ax2,
)
ax2.set_title("Student fidelity on test data")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Sweep the local-variance parameter :math:`s` over 0.5, 1, 2, 5 and 20. What
# happens to the spread of the pseudo-data and to the student's fidelity at
# each end of the range?
#
# A worked solution is in :doc:`/exercises/efficiency`.
