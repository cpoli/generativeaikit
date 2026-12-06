r"""
Planar flows (2015)
===================

Danilo Rezende and Shakir Mohamed proposed normalizing flows for variational
inference: push a Gaussian through a chain of simple invertible maps and keep
the density by the change of variables. Their planar map bends space along one
hyperplane:

.. math::

   f(z) = z + \hat u\, \tanh(w^\top z + b), \qquad
   \log\left|\det \frac{\partial f}{\partial z}\right| =
   \log\big|1 + \hat u^\top \psi(z)\big|, \quad \psi = \tanh'(w^\top z + b)\, w,

where :math:`\hat u` is :math:`u` adjusted so that :math:`w^\top \hat u \ge -1`,
which keeps the map invertible. The determinant costs :math:`O(D)` by the
matrix determinant lemma. Planar maps are cheap to sample and score, but their
inverse has no closed form, and each one changes the density along a single
direction.

Fit 16 planar layers to the ring energy :math:`U_1` of their figure 3 by the
reverse KL divergence.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import flows
from generativeaikit import neural as nn
from generativeaikit.flows.visualizers import plots

curves, models = {}, {}
for k in (2, 16):
    models[k] = flows.FlowSequence([flows.PlanarFlow(2, rng=i) for i in range(k)])
    fit = flows.fit_reverse_kl(models[k], flows.ring_energy, steps=1500, batch=128, lr=1e-2)
    curves[f"K = {k}"] = fit.losses
flow = models[16]

# %%
# An independent check
# --------------------
# The loss is :math:`\mathrm{KL}(q\,\|\,p) - \log Z`, with :math:`\log Z` from a
# grid. More layers must lower it, and it can never cross :math:`-\log Z`. The
# planar log-determinant also matches central differences of the sampling map,
# and every layer satisfies the invertibility constraint.

log_z = flows.grid_log_partition(lambda a: flows.ring_energy(a).data, lim=4.0)
z = np.random.default_rng(1).normal(size=(20000, 2))
kl = {}
for k, f in models.items():
    with nn.no_grad():
        xs, ld = f.inverse_and_log_det(nn.Tensor(z))
        log_q = flows.standard_normal_log_prob(nn.Tensor(z)).data - ld.data
    kl[k] = float((log_q + flows.ring_energy(xs).data).mean() + log_z)
    print(f"K = {k:2d}: KL(q || p) = {kl[k]:.3f} nats")
assert 0 < kl[16] < kl[2]
brute = -flows.brute_force_log_det(lambda a: flow.inverse(a).data, z[:100])
_, ld = flow.inverse_and_log_det(nn.Tensor(z[:100]))
assert np.allclose(-ld.data, brute, atol=1e-6)
assert all(float(layer.w.data @ layer.u_hat().data) >= -1 - 1e-9 for layer in flow.layers)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
plots.plot_density(lambda a: -flows.ring_energy(a).data, lim=4, ax=axes[0])
axes[0].set_title("Target $e^{-U_1}$")
plots.plot_samples_2d(xs.data[:2000], ax=axes[1])
axes[1].set(xlim=(-4, 4), ylim=(-4, 4))
axes[1].set_title("Samples of 16 planar layers")
plots.plot_curves(curves, ax=axes[2])
axes[2].axhline(-log_z, color="grey", ls=":")
axes[2].set_title("Reverse KL (dotted: $-\\log Z$)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train with K = 4, 8, 32 and plot the final KL against K. Rezende and Mohamed
# needed K = 32 for this target; how many planar layers buy what one affine
# coupling does?
#
# A worked solution is in :doc:`/exercises/flows`.
