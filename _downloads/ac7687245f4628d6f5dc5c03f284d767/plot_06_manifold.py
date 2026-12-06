r"""
Scaling from the dimension of the data manifold (2020)
======================================================

Sharma and Kaplan asked where the exponents come from. A model with :math:`N` parameters
that carves a :math:`d`-dimensional data manifold into regions and is accurate to
second order inside each one has regions of size :math:`s \propto N^{-1/d}`, so its
squared error scales as :math:`s^4`:

.. math::

   L(N) \propto N^{-4/d}.

Low-dimensional data gives steep laws; high-dimensional data, shallow ones. Here a
piecewise-linear model on Voronoi cells fits a smooth target on manifolds of dimension
2, 3 and 4, and the TwoNN estimator recovers each dimension from the embedded points
alone.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.scaling.visualizers import plots

sc = generativeaikit.scaling
cells = np.array([16, 32, 64, 128, 256, 512])
runs = {d: sc.piecewise_linear_scaling(d, cells, n_train=20000, seed=0) for d in (2, 3, 4)}
estimated = {d: sc.two_nn_dimension(sc.manifold_data(3000, d, seed=1)[1]) for d in runs}

# %%
# Exponent against dimension
# --------------------------
# The measured exponents follow :math:`4/d`, and :math:`4 / \hat d` from the
# estimated dimension predicts them without knowing :math:`d`.

for d, s in runs.items():
    print(
        f"d = {d}: TwoNN {estimated[d]:.2f}; alpha {s.fit.alpha:.2f}, "
        f"4/d = {4 / d:.2f}, 4/d_hat = {4 / estimated[d]:.2f}"
    )
    assert abs(estimated[d] - d) < 0.5 and abs(s.fit.alpha - 4 / d) < 0.35 * (4 / d)
alphas = [runs[d].fit.alpha for d in runs]
assert alphas[0] > alphas[1] > alphas[2]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
colours = ("#2563eb", "#16a34a", "#dc2626")
for (d, s), c in zip(runs.items(), colours, strict=True):
    plots.plot_power_law(
        s.params,
        s.loss,
        axes[0],
        predict=s.fit.predict,
        label=f"d = {d}",
        xlabel="parameters N",
        ylabel="test MSE",
        colour=c,
    )
axes[0].set_title("piecewise-linear model")
ds = np.array(list(runs))
axes[1].plot(ds, alphas, "o", c="#2563eb", label="measured")
axes[1].plot(ds, 4 / ds, "--", c="#94a3b8", label="4 / d")
axes[1].set(xlabel="manifold dimension d", ylabel="exponent alpha", title="exponent")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Replace the affine fit in each cell by a constant (the cell mean). Which exponent do
# you expect, and what do you measure for ``d = 2``?
#
# A worked solution is in :doc:`/exercises/scaling`.
