r"""
Masked autoregressive flow (2017)
=================================

George Papamakarios, Theo Pavlakou and Iain Murray stacked MADEs into a flow
for density estimation. Each layer normalizes a coordinate with a shift and
scale computed from the *data* before it:

.. math::

   z_d = \big(x_d - \mu_d(x_{<d})\big)\, e^{-\alpha_d(x_{<d})}, \qquad
   \log\left|\det \frac{\partial z}{\partial x}\right| = -\sum_d \alpha_d(x_{<d}).

The density of any point takes one MADE pass, and sampling takes :math:`D`, the
mirror image of IAF. MAF is also a generalization of RealNVP: a coupling is an
autoregressive layer that conditions on a fixed half only. Reversing the order
between layers lets every coordinate condition on every other.

Fit three MAF layers to two moons.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit.flows.visualizers import plots

x = datasets.moons(1000, seed=0).x
x = (x - x.mean(0)) / x.std(0)
flow = flows.FlowSequence(
    [
        flows.MAF(2, hidden=[32, 32], rng=0),
        flows.Permute([1, 0]),
        flows.MAF(2, hidden=[32, 32], rng=1),
        flows.Permute([1, 0]),
        flows.MAF(2, hidden=[32, 32], rng=2),
    ]
)
fit = flows.fit_flow(flow, x, steps=1500, batch=128, lr=5e-3, seed=0)
nll = float(-flows.log_prob(flow, x).data.mean())
print(f"NLL {nll:.3f} nats")
assert nll < 2.2

# %%
# An independent check
# --------------------
# Central differences of one MAF layer give a lower-triangular Jacobian (output
# 1 ignores input 2), whose diagonal product is the analytic determinant; the
# whole model's density integrates to one over a grid.

layer = flow.layers[0]
J = flows.brute_force_jacobian(lambda a: layer.forward(a).data, x[:100])
assert np.allclose(J[:, 0, 1], 0.0, atol=1e-8)
assert np.allclose(layer.log_det(x[:100]).data, np.log(np.abs(J[:, 0, 0] * J[:, 1, 1])))
log_z = flows.grid_log_partition(lambda a: -flows.log_prob(flow, a).data, lim=5.0, n=200)
print(f"log integral of the density: {log_z:.4f}")
assert abs(log_z) < 0.01
assert np.allclose(flow.inverse(flow.forward(x)).data, x)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
plots.plot_density(lambda a: flows.log_prob(flow, a).data, lim=3, ax=axes[0])
axes[0].set_title("MAF density")
plots.plot_samples_2d(flows.sample(flow, 1000, seed=1), real=x, ax=axes[1])
axes[1].set_title("Samples (two sequential passes per layer)")
plots.plot_curves({"NLL": fit.losses}, ax=axes[2])
axes[2].set_title("Training loss")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Drop the :class:`~generativeaikit.flows.Permute` layers. Which conditional
# :math:`p(x_2 \mid x_1)` or :math:`p(x_1 \mid x_2)` must the model now express,
# and does the NLL suffer?
#
# A worked solution is in :doc:`/exercises/flows`.
