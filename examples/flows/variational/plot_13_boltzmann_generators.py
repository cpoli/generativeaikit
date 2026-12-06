r"""
Boltzmann generators (2019)
===========================

Frank Noé, Simon Olsson, Jonas Köhler and Hao Wu trained a flow to sample a
Boltzmann distribution :math:`p(x) \propto e^{-u(x)/kT}` in one shot, instead of
waiting for molecular dynamics to cross an energy barrier. The loss mixes
maximum likelihood on configurations from *one* metastable state with the
reverse KL divergence to the energy,

.. math::

   \mathcal L = -w_{\mathrm{ML}}\, \mathbb E_{\mathrm{data}} \log q(x)
   + w_{\mathrm{KL}}\, \mathbb E_{q}\big[u(x) + \log q(x)\big],

and because :math:`q` has an exact density, each sample's importance weight
:math:`w = e^{-u(x)} / q(x)` removes the flow's bias. Reweighted samples give
free-energy differences :math:`\Delta F = -\log(Z_B / Z_A)` between states the
data never visited.

The statistical mechanics (Boltzmann weights, free energies, Langevin and
Metropolis sampling) lives in physicskit's ``statphys`` package; here
:math:`kT = 1` and the energy is the 2D double well

.. math::

   u(x) = \tfrac14 x_1^4 - 2 x_1^2 + \tfrac12 x_1 + \tfrac12 x_2^2,

whose right well is :math:`\Delta F \approx 1.86` higher than its left one.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import flows
from generativeaikit.flows.visualizers import plots

data = flows.well_samples(1000, "left", seed=0)
print(f"training data in the right well: {(data[:, 0] > 0).mean():.0%}")
flow = flows.FlowSequence(
    [
        flows.RQSplineCoupling(2, hidden=[32, 32], bins=8, bound=4.0, parity=i % 2, rng=i)
        for i in range(4)
    ]
)
fit = flows.fit_boltzmann(
    flow, flows.double_well_energy, data, steps=1500, batch=128, w_ml=0.1, w_kl=1.0, lr=5e-3
)
result = flows.reweight(flow, flows.double_well_energy, n=4000)

# %%
# An independent check
# --------------------
# The well is separable, so the exact :math:`\Delta F` is a ratio of two 1D
# integrals. The generator, trained on the left well only, must put mass in the
# right one, and its reweighted estimate must land on the exact value.

exact = flows.double_well_free_energy()
print(f"right-well fraction: raw {result.right_fraction:.3f}, exact {1 / (1 + np.exp(exact)):.3f}")
print(f"Delta F: reweighted {result.free_energy:.3f}, exact {exact:.3f}; ESS {result.ess:.2f}")
assert result.right_fraction > 0.05
assert abs(result.free_energy - exact) < 0.15
assert result.ess > 0.5

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
plots.plot_density(lambda a: -flows.double_well_energy(a).data, lim=3.5, ax=axes[0])
axes[0].scatter(*data[:300].T, s=4, color="white", alpha=0.6)
axes[0].set_title("Energy and training data (left well)")
plots.plot_samples_2d(result.samples[:2000], ax=axes[1])
axes[1].set(xlim=(-3.5, 3.5), ylim=(-3.5, 3.5))
axes[1].set_title("Generator samples")
grid = np.linspace(-3.5, 3.5, 400)
u1 = 0.25 * grid**4 - 2 * grid**2 + 0.5 * grid
p1 = np.exp(-(u1 - u1.min()))
plots.plot_marginal(
    result.samples[:, 0],
    weights=np.exp(result.log_weights),
    reference=(grid, p1 / (p1.sum() * (grid[1] - grid[0]))),
    ax=axes[2],
)
axes[2].set(xlabel="$x_1$")
axes[2].set_title("Reweighted $x_1$ marginal vs exact")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Set ``w_kl=0`` (pure maximum likelihood). What fraction of samples reaches the
# right well, and what happens to the free-energy estimate?
#
# A worked solution is in :doc:`/exercises/flows`.
