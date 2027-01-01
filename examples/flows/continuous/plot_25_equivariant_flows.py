r"""
Equivariant flows for particles (2020)
======================================

The energy of identical particles is unchanged when they are rotated or relabelled. A general
flow must learn this from examples. Köhler, Klein and Noé showed that an invariant base and a
map that commutes with the symmetry give an invariant density, and used a continuous flow with
pairwise radial forces,

.. math:: v_i = \sum_{j \ne i} \varphi(|x_i - x_j|, t)\, (x_i - x_j).

This is :class:`~generativeaikit.flows.EquivariantFlow`. The test system is theirs: four
particles in the plane, each pair in a double well. The configurations come from Metropolis
sampling with :func:`~generativeaikit.flows.sample_particles`.
"""

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import flows
from generativeaikit import neural as nn

# %%
# Two flows, one hundred configurations
# -------------------------------------
# The plain flow is a CNF in the six coordinates left once the centre of mass is fixed, so both
# models give densities on the same space.
train, test = flows.sample_particles(100, seed=0), flows.sample_particles(2000, seed=1)
basis = flows.mean_free_basis(4)
symmetric = flows.EquivariantFlow(4)
plain = flows.CNF(6, hidden=[32, 32], steps=10, rng=0)
log_prob = {
    "equivariant": lambda x: flows.centred_log_prob(symmetric, x),
    "plain CNF": lambda x: flows.log_prob(plain, x @ basis),
}


def fit(model, objective, lr, steps=250):
    optimizer = nn.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        loss = objective(train).mean() * -1.0
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


fit(symmetric, log_prob["equivariant"], lr=0.05)
fit(plain, log_prob["plain CNF"], lr=0.01)
nll = {name: (-f(train).data.mean(), -f(test).data.mean()) for name, f in log_prob.items()}
for name, model in (("equivariant", symmetric), ("plain CNF", plain)):
    print(
        f"{name:11s}: NLL {nll[name][0]:.2f} on the training set, {nll[name][1]:.2f} held out, "
        f"{model.num_parameters()} parameters"
    )
assert abs(nll["equivariant"][1] - nll["equivariant"][0]) < 0.5
assert nll["plain CNF"][1] > nll["equivariant"][1] + 2

# %%
# The symmetry is exact
# ---------------------
# Each test configuration is rotated by a random angle and its particles are shuffled.
gen = np.random.default_rng(2)
angle = gen.uniform(0, 2 * np.pi, size=len(test))
rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
moved = np.einsum("abn,nib->nia", rotation, test.reshape(-1, 4, 2)[:, gen.permutation(4)])
moved = moved.reshape(len(test), -1)
change = {name: np.abs(f(moved).data - f(test).data) for name, f in log_prob.items()}
for name, c in change.items():
    print(f"{name:11s}: log-density changes by {c.mean():.1e} nats on average")
assert change["equivariant"].max() < 1e-8 and change["plain CNF"].mean() > 1

# %%
# The pictures
# ------------
# The energy prefers two distances between particles. Samples of the equivariant flow recover
# both.
base = gen.normal(size=(2000, 8)).reshape(-1, 4, 2)
base = (base - base.mean(axis=1, keepdims=True)).reshape(-1, 8)
with nn.no_grad():
    samples = {
        "equivariant": symmetric.inverse(base).data,
        "plain CNF": plain.inverse(gen.normal(size=(2000, 6))).data @ basis.T,
    }


def distances(x):
    i, j = np.triu_indices(4, 1)
    p = x.reshape(-1, 4, 2)
    return np.linalg.norm(p[:, i] - p[:, j], axis=-1).ravel()


fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for configuration, shift in zip(test[:6].reshape(6, 4, 2), np.arange(6), strict=True):
    offset = np.array([shift % 3, shift // 3]) * 9
    axes[0].scatter(*(configuration + offset).T, s=60)
axes[0].set(title="Six configurations", xticks=[], yticks=[], aspect="equal")
bins = np.linspace(0, 9, 60)
axes[1].hist(distances(test), bins=bins, density=True, color="0.8", label="Metropolis")
for name, x in samples.items():
    axes[1].hist(distances(x), bins=bins, density=True, histtype="step", lw=1.5, label=name)
axes[1].set(xlabel="distance between two particles", ylabel="density", title="Pair distances")
axes[1].legend()
position = np.arange(2)
axes[2].bar(position - 0.2, [nll[k][0] for k in nll], 0.4, label="training set")
axes[2].bar(position + 0.2, [nll[k][1] for k in nll], 0.4, label="held out")
axes[2].set_xticks(position, list(nll))
axes[2].set(ylabel="NLL (nats)", title="Learning from 100 configurations")
axes[2].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Check that the flow never moves the centre of mass, and say why the density is not defined on
# all configurations.
#
# A worked solution is in :doc:`/exercises/flows`.
