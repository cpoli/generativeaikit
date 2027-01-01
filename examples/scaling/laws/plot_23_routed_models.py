r"""
Scaling laws for routed models (2022)
=====================================

A mixture of experts sends each input through a small part of the network, so it can grow
without costing more per input. Clark et al. fitted its loss with the parameters :math:`N`
each input uses and the number of experts :math:`E`:

.. math:: \log L = a \log N + b \log \hat E + c \log N \log \hat E + d.

Here :math:`\hat E` saturates for large :math:`E`. A positive :math:`c` means that routing
helps large models less.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

sc = generativeaikit.scaling

# %%
# Train routed models
# -------------------
# Each expert is a regression on :math:`N` random features, and the nearest of :math:`E` random
# centroids decides which expert sees an input. The labels carry noise of variance 0.25, which
# no model can remove.
N = np.array([4, 8, 16, 32, 64, 128])
E = np.array([1, 2, 4, 8, 16, 32])
loss = sc.routed_regression_loss(N, E)
size, experts = np.meshgrid(N, E, indexing="ij")
fit = sc.fit_routed(size.ravel(), experts.ravel(), loss.ravel())
print(f"a = {fit.a:.2f}, b = {fit.b:.2f}, c = {fit.c:.2f}, error {fit.rmse:.3f} in log10 L")
assert fit.a < 0 and fit.b < 0 < fit.c
assert fit.rmse < 0.05

# %%
# Effective parameters
# --------------------
# How large a dense model would match each routed one? The multiplier shrinks with size, and
# the law puts its end at :math:`N = 10^{-b/c}`.
effective = fit.effective_parameters(size, experts)
multiplier = effective / size
print(
    f"32 experts multiply N = 4 by {multiplier[0, -1]:.0f} and N = 128 by {multiplier[-1, -1]:.0f}"
)
print(f"routing stops helping at N = {fit.cutoff:.0f}")
assert multiplier[0, -1] > 3 * multiplier[-1, -1] > 3
assert fit.cutoff > N.max()

# %%
# One curve for all of them
# -------------------------
# Plotted against effective parameters, the routed models gather around the dense models' line.
# The points level off at the bottom because of the label noise, which the law leaves out.
fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
colors = plt.cm.viridis(np.linspace(0, 0.9, E.size))
for j, color in enumerate(colors):
    axes[0].loglog(N, loss[:, j], "o", color=color, label=f"E = {E[j]}")
    axes[0].loglog(N, fit.predict(N, E[j]), "-", color=color, lw=1)
    axes[1].loglog(effective[:, j], loss[:, j], "o", color=color)
line = np.geomspace(effective.min(), effective.max(), 50)
axes[1].loglog(line, fit.predict(line, 1), "k-", lw=1, label="fitted dense model")
axes[0].set(xlabel="features per input $N$", ylabel="test loss", title="Measured and fitted")
axes[1].set(xlabel="effective features", title="Collapsed")
axes[0].legend(ncols=2, fontsize=8)
axes[1].legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# For language models with sparse routing, Clark et al. report :math:`a = -0.082`,
# :math:`b = -0.108`, :math:`c = 0.009`, :math:`d = 1.104`, :math:`E_\mathrm{start} = 1.847` and
# :math:`E_\max = 314.5`. At what size does routing stop helping, and what are 64 experts
# worth at a billion parameters?
#
# A worked solution is in :doc:`/exercises/scaling`.
