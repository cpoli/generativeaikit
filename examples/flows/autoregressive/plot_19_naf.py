r"""
Neural autoregressive flows (2018)
==================================

An affine autoregressive flow can only shift and stretch each coordinate, so every
conditional of one layer is a Gaussian. Huang, Krueger, Lacoste and Courville replaced the
affine map by a small network that is increasing by construction,

.. math:: z_i = \operatorname{logit} \sum_j w_j\, \sigma(a_j x_i + b_j),
   \qquad a_j > 0, \quad \sum_j w_j = 1,

with :math:`a, b, w` computed from :math:`x_{<i}`. Sums of sigmoids can approximate any
increasing function, and with them the flow can approximate any continuous density.
:class:`~generativeaikit.flows.NAF` is one such layer.
"""

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit.flows.visualizers import plots

# %%
# One variable, more and more units
# ---------------------------------
# The target has four separate modes. With one unit the map is affine and the model is a
# Gaussian. The excess negative log-likelihood on held-out data estimates the KL divergence
# from the target to the model.
centres, width = np.array([-2.0, -0.7, 0.7, 2.0]), 0.18


def draw(n, seed):
    gen = np.random.default_rng(seed)
    return (gen.choice(centres, size=n) + width * gen.normal(size=n))[:, None]


def target_log_density(x):
    p = np.exp(-0.5 * ((x - centres) / width) ** 2) / (width * np.sqrt(2 * np.pi))
    return np.log(p.mean(axis=1))


train, test = draw(4000, 0), draw(4000, 1)
kl, models = {}, {}
for units in (1, 2, 4, 8, 16):
    f = flows.NAF(1, hidden=[8], units=units, rng=0)
    flows.fit_flow(f, train, steps=1000, batch=256, lr=0.02)
    kl[units] = (target_log_density(test) - flows.log_prob(f, test).data).mean()
    models[units] = f
    print(f"{units:2d} units: KL {kl[units]:.3f} nats")
assert kl[1] > 0.7 and kl[4] < 0.06 and kl[16] < 0.05

# %%
# Two variables, one layer
# ------------------------
# On the ring of eight Gaussians a single neural layer is compared with a single affine layer
# and with three of them.
data, held_out = datasets.gaussian_mixture(4000, seed=0), datasets.gaussian_mixture(4000, seed=1)
swap = [1, 0]
candidates = {
    "affine, 1 layer": flows.MAF(2, hidden=[32, 32], rng=0),
    "affine, 3 layers": flows.FlowSequence(
        [
            flows.MAF(2, hidden=[32, 32], rng=0),
            flows.Permute(swap),
            flows.MAF(2, hidden=[32, 32], rng=1),
            flows.Permute(swap),
            flows.MAF(2, hidden=[32, 32], rng=2),
        ]
    ),
    "neural, 1 layer": flows.NAF(2, hidden=[32, 32], units=16, rng=0),
}
gap = {}
for name, f in candidates.items():
    flows.fit_flow(f, data.x, steps=1200, lr=0.01)
    gap[name] = (data.log_density(held_out.x) - flows.log_prob(f, held_out.x).data).mean()
    print(f"{name:16s}: KL {gap[name]:.2f} nats, {f.num_parameters()} parameters")
assert gap["neural, 1 layer"] < 0.25 < 0.9 < gap["affine, 3 layers"]

# %%
# The pictures
# ------------
# The learned map is a staircase: flat between the modes, steep on them.
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
grid = np.linspace(-3, 3, 400)[:, None]
for units in (1, 2, 4, 16):
    axes[0].plot(grid, models[units](grid).data, label=f"{units} units")
axes[0].set(xlabel="$x$", ylabel="$z$", title="The increasing maps")
axes[0].legend()
axes[1].fill_between(grid[:, 0], np.exp(target_log_density(grid)), color="0.85", label="target")
for units in (1, 2, 4, 16):
    axes[1].plot(grid, np.exp(flows.log_prob(models[units], grid).data), label=f"{units} units")
axes[1].set(xlabel="$x$", ylabel="density", title="The densities", ylim=(0, 1))
axes[1].legend(ncols=2)
naf = candidates["neural, 1 layer"]
plots.plot_density(lambda x: flows.log_prob(naf, x).data, lim=3, ax=axes[2])
axes[2].set_title("One neural layer, eight modes")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that a one-variable NAF with a single unit is an affine map, whatever its parameters.
#
# A worked solution is in :doc:`/exercises/flows`.
