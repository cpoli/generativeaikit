r"""
Iterative Gaussianization (2000)
================================

Scott Chen and Ramesh Gopinath turned any density into a standard normal one
step at a time. Each step pushes every coordinate through its own CDF and the
normal quantile, then rotates:

.. math::

   y = R\, \Phi^{-1}\!\big(\hat F(x)\big), \qquad
   \log p(x) = \log \mathcal N(y) + \sum_j \log \frac{\hat f_j(x_j)}
   {\varphi\big(\Phi^{-1}(\hat F_j(x_j))\big)}.

Marginal Gaussianization alone makes each coordinate normal but leaves them
dependent; the rotation mixes the dependence back into the marginals, where the
next step removes it. Nothing is trained by gradients: :math:`\hat F_j` is a
Gaussian kernel CDF fitted to the current sample.

Gaussianize two moons, standardized.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit.flows.visualizers import plots

x = datasets.moons(500, seed=0).x
x = (x - x.mean(0)) / x.std(0)

# %%
# Six steps, three rotation rules
# -------------------------------
# :func:`~generativeaikit.flows.gaussianity` is a moment distance to :math:`\mathcal
# N(0, I)` (zero for a perfect Gaussian sample). It falls under every rule,
# because the kernel CDFs keep smoothing the marginals, but only the rotations
# remove dependence: without them the likelihood stalls far higher.

runs = {
    r: flows.fit_gaussianization(x, iterations=6, rotation=r, centers=500)
    for r in ("random", "pca", "none")
}
for name, r in runs.items():
    print(f"{name:6s} gaussianity {np.round(r.gaussianity, 3)}  NLL {r.nll[-1]:.3f}")
best = runs["random"]
assert best.gaussianity[-1] < 0.1 * best.gaussianity[0]
assert best.nll[-1] < best.nll[0]
assert runs["none"].nll[-1] > best.nll[-1] + 0.2

# %%
# An independent check
# --------------------
# The density of the composed flow must integrate to one. Integrate
# :math:`\exp \log p` over a grid and compare with :math:`\log Z = 0`, then
# invert a few points by the layers' bisection.

flow = best.flow
log_z = flows.grid_log_partition(lambda a: -flows.log_prob(flow, a).data, lim=4.0, n=80)
print(f"log integral of the density: {log_z:.4f}")
assert abs(log_z) < 0.05
assert np.allclose(flow.inverse(flow.forward(x[:20])).data, x[:20], atol=1e-6)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
plots.plot_samples_2d(x, ax=axes[0])
axes[0].set_title("Data")
plots.plot_samples_2d(flow.forward(x).data, ax=axes[1])
axes[1].set_title("After six steps")
plots.plot_density(lambda a: flows.log_prob(flow, a).data, lim=3, n=50, ax=axes[2])
axes[2].set_title("Model density")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Repeat the fit with ``iterations=12``. Does the negative log-likelihood keep
# falling while the held-out NLL of ``datasets.moons(500, seed=1)`` rises?
#
# A worked solution is in :doc:`/exercises/flows`.
