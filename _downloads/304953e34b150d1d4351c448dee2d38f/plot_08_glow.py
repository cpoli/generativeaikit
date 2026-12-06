r"""
Glow (2018)
===========

Diederik Kingma and Prafulla Dhariwal built each step of a flow from three
layers: an *actnorm* (a per-channel affine map initialized from data), an
*invertible* :math:`1 \times 1` *convolution* and an affine coupling. The
convolution is a learned matrix :math:`W`, parameterized by its LU
decomposition so that the determinant is free:

.. math::

   W = P L (U + \operatorname{diag}(s)), \qquad
   \log|\det W| = \sum_j \log |s_j|.

It replaces RealNVP's fixed permutation with a learned rotation of the
channels. On 2D points the "channels" are the two coordinates.

Fit four Glow steps to two moons, with learned and fixed mixing.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit.flows.visualizers import plots

x = datasets.moons(1000, seed=0).x
x = (x - x.mean(0)) / x.std(0)
models = {
    m: flows.FlowSequence(flows.glow_stack(2, 4, m, hidden=[32, 32], seed=0))
    for m in ("lu", "permute")
}
losses = {}
for name, flow in models.items():
    losses[name] = flows.fit_flow(flow, x, steps=1500, batch=128, lr=5e-3, seed=0).losses
    print(f"{name:8s} NLL {float(-flows.log_prob(flow, x).data.mean()):.3f}")
flow = models["lu"]

# %%
# An independent check
# --------------------
# Each :class:`~generativeaikit.flows.InvertibleLinear` is linear, so central
# differences recover :math:`W` exactly; its log-determinant from
# :func:`numpy.linalg.slogdet` must match the LU formula.

for layer in flow.layers:
    if isinstance(layer, flows.InvertibleLinear):
        W = flows.brute_force_jacobian(lambda a, f=layer: f.forward(a).data, x[:1])[0]
        print("W =", np.round(W, 3).tolist())
        assert np.allclose(layer.log_det(x[:5]).data, np.linalg.slogdet(W)[1])
assert np.allclose(flow.inverse(flow.forward(x)).data, x)
assert np.allclose(
    flow.log_det(x[:50]).data,
    flows.brute_force_log_det(lambda a: flow.forward(a).data, x[:50]),
    atol=1e-6,
)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
plots.plot_density(lambda a: flows.log_prob(flow, a).data, lim=3, ax=axes[0])
axes[0].set_title("Glow density")
plots.plot_samples_2d(flows.sample(flow, 1000, seed=1), real=x, ax=axes[1])
axes[1].set_title("Samples")
plots.plot_curves(losses, ax=axes[2])
axes[2].set_title("Training NLL")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Sample with a *temperature*: draw :math:`z \sim \mathcal N(0, T^2 I)` for
# :math:`T = 0.5, 0.7, 1` and push it through ``flow.inverse``. What happens to
# the moons as :math:`T` falls?
#
# A worked solution is in :doc:`/exercises/flows`.
