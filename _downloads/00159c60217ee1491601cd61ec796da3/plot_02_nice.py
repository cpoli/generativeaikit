r"""
NICE (2014)
===========

Laurent Dinh, David Krueger and Yoshua Bengio split the input in two and shift
one half by any network of the other:

.. math::

   z_a = x_a, \qquad z_b = x_b + m(x_a), \qquad x_b = z_b - m(z_a).

The Jacobian is triangular with ones on the diagonal, so each coupling has
:math:`\log|\det| = 0` and costs nothing to invert, whatever :math:`m` is.
Alternating halves lets every coordinate be changed, and a final diagonal
scaling :math:`z \mapsto e^{s} \odot z` carries the whole log-determinant,
:math:`\sum_j s_j`. Training is plain maximum likelihood,

.. math::

   \log p(x) = \log \mathcal N\big(f(x)\big) + \log\left|\det \frac{\partial f}{\partial x}\right|.

Fit four additive couplings to two moons.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit.flows.visualizers import plots

x = datasets.moons(1000, seed=0).x
x = (x - x.mean(0)) / x.std(0)
flow = flows.FlowSequence(flows.coupling_stack(2, 4, "additive", hidden=[32, 32], seed=0))
print([type(f).__name__ for f in flow.layers])
fit = flows.fit_flow(flow, x, steps=1500, batch=128, lr=5e-3, seed=0)
nll = float(-flows.log_prob(flow, x).data.mean())
print(f"NLL {nll:.3f} nats (a fitted Gaussian: {np.log(2 * np.pi) + 1:.3f})")
assert nll < np.log(2 * np.pi) + 1 - 0.4

# %%
# An independent check
# --------------------
# Central differences of each coupling give its Jacobian; the determinant of
# every one is exactly one, and the only volume change is the final scaling.

for layer in flow.layers[:-1]:
    ld = flows.brute_force_log_det(lambda a, f=layer: f.forward(a).data, x[:50])
    assert np.allclose(ld, 0.0, atol=1e-7) and np.allclose(layer.log_det(x[:50]).data, 0.0)
scale = flow.layers[-1]
z_in = flows.FlowSequence(flow.layers[:-1]).forward(x[:50]).data
assert np.allclose(scale.log_det(z_in).data, scale.log_scale.data.sum())
assert np.allclose(flow.inverse(flow.forward(x)).data, x)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
plots.plot_density(lambda a: flows.log_prob(flow, a).data, lim=3, ax=axes[0])
axes[0].set_title("Model density")
plots.plot_samples_2d(flows.sample(flow, 1000, seed=1), real=x, ax=axes[1])
axes[1].set_title("Samples")
plots.plot_curves({"NLL": fit.losses}, ax=axes[2])
axes[2].set_title("Training loss")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Remove the final :class:`~generativeaikit.flows.Scaling`. What NLL can a flow of
# volume-preserving layers reach on data whose spread differs from the base?
#
# A worked solution is in :doc:`/exercises/flows`.
