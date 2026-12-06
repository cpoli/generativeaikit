r"""
Hyvärinen's score matching (2005)
=================================

A density known up to its normalizer, :math:`p_\theta = \tilde p_\theta / Z(\theta)`,
has a score :math:`\nabla \log \tilde p_\theta` that does not involve :math:`Z`. Hyvärinen
fitted the score to data by minimizing the Fisher divergence, and integrated by parts to
remove the unknown data score:

.. math::

   \tfrac12 \mathbb E\|s_\theta - \nabla\log p\|^2
   = \mathbb E\left[\tfrac12\|s_\theta(x)\|^2 + \operatorname{tr}\nabla s_\theta(x)\right]
   + \tfrac12 \mathbb E\|\nabla\log p\|^2 .

For an exponential family :math:`\log\tilde p = \theta^\top T(x)` the right-hand side is
quadratic in :math:`\theta`, so the fit has a closed form. Here :math:`T` is all monomials
up to a given degree.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df = generativeaikit.diffusion
rng = np.random.default_rng(0)

# %%
# A Gaussian is degree two
# ------------------------
# With quadratic statistics the score is linear, and implicit score matching returns the
# Gaussian with the sample mean and covariance, the same answer as maximum likelihood.

cov = np.array([[1.0, 0.6], [0.6, 0.5]])
x = rng.multivariate_normal([1.0, -0.5], cov, size=20000)
fit = df.ism_fit(x, 2)
probe = x[:500]
mle = -(probe - x.mean(0)) @ np.linalg.inv(np.cov(x.T, bias=True))
assert np.allclose(df.polynomial_score(fit, probe), mle, atol=1e-6)
print("degree 2 equals the Gaussian MLE score")

# %%
# A bimodal density
# -----------------
# For two well separated modes, raising the degree lets the polynomial score bend
# towards each mode. The objective is the Fisher divergence minus a constant, so it falls
# in step with the true divergence measured against the exact mixture score.

m = df.GaussianMixture(np.array([[-1.5, 0.0], [1.5, 0.0]]), np.ones(2) / 2, 0.5)
x = m.sample(20000, 1)[0]
const = 0.5 * (m.score(x) ** 2).sum(1).mean()
fits = {}
for degree in (2, 4, 6):
    fits[degree] = f = df.ism_fit(x, degree)
    fisher = 0.5 * ((df.polynomial_score(f, x) - m.score(x)) ** 2).sum(1).mean()
    print(f"degree {degree}: objective + const {f.objective + const:.3f}  Fisher {fisher:.3f}")
    assert abs(f.objective + const - fisher) < 0.05 * const
fisher = [
    0.5 * ((df.polynomial_score(f, x) - m.score(x)) ** 2).sum(1).mean() for f in fits.values()
]
assert fisher[0] > fisher[1] > fisher[2]

fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
for ax, (degree, f) in zip(axes, fits.items(), strict=False):
    plots.plot_points(x[:600], ax, title=f"degree {degree}")
    plots.plot_score_field(m.score, ax, lim=3, n=11, color="0.7")
    plots.plot_score_field(lambda z, f=f: df.polynomial_score(f, z), ax, lim=3, n=11)
fig.suptitle("Implicit score matching (dark) against the exact score (grey)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The objective needs the Laplacian of every statistic, so its cost grows with the
# dimension. Fit degree 4 to the eight-mode ring of
# ``generativeaikit.datasets.gaussian_mixture(20000, k=8, radius=2.0, scale=0.2)``. Is the fitted
# score close to the exact one?
#
# A worked solution is in :doc:`/exercises/diffusion`.
