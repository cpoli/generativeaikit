r"""
RealNVP (2016)
==============

Laurent Dinh, Jascha Sohl-Dickstein and Samy Bengio let the coupling scale as
well as shift:

.. math::

   z_b = x_b \odot e^{s(x_a)} + t(x_a), \qquad
   \log\left|\det \frac{\partial z}{\partial x}\right| = \sum_j s_j(x_a).

The Jacobian stays triangular, so its determinant is the product of the
diagonal, and the inverse :math:`x_b = (z_b - t)\, e^{-s}` needs no solve.
Unlike NICE, every layer can now contract or expand space where the data needs
it.

Fit six affine couplings to two moons and compare with NICE.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit.flows.visualizers import plots

x = datasets.moons(1000, seed=0).x
x = (x - x.mean(0)) / x.std(0)
models = {
    "RealNVP": flows.FlowSequence(flows.coupling_stack(2, 6, "affine", hidden=[32, 32], seed=0)),
    "NICE": flows.FlowSequence(flows.coupling_stack(2, 6, "additive", hidden=[32, 32], seed=0)),
}
losses = {}
for name, flow in models.items():
    losses[name] = flows.fit_flow(flow, x, steps=1500, batch=128, lr=5e-3, seed=0).losses
    print(f"{name:8s} NLL {float(-flows.log_prob(flow, x).data.mean()):.3f}")
flow = models["RealNVP"]

# %%
# An independent check
# --------------------
# The analytic log-determinant against central differences of the whole
# six-layer map, and the density integrated over a grid.

ld = flow.log_det(x[:100]).data
brute = flows.brute_force_log_det(lambda a: flow.forward(a).data, x[:100])
print(f"largest log-det error {np.max(np.abs(ld - brute)):.2e}")
assert np.allclose(ld, brute, atol=1e-6)
log_z = flows.grid_log_partition(lambda a: -flows.log_prob(flow, a).data, lim=5.0, n=200)
print(f"log integral of the density: {log_z:.4f}")
assert abs(log_z) < 0.01

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
plots.plot_density(lambda a: flows.log_prob(flow, a).data, lim=3, ax=axes[0])
axes[0].set_title("RealNVP density")
plots.plot_samples_2d(flows.sample(flow, 1000, seed=1), real=x, ax=axes[1])
axes[1].set_title("Samples")
plots.plot_curves(losses, ax=axes[2])
axes[2].set_title("Training NLL")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Map a grid of base points through ``flow.inverse`` and draw it. Where does the
# flow stretch space, and where does it compress it?
#
# A worked solution is in :doc:`/exercises/flows`.
