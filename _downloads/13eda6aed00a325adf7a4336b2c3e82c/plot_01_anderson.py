r"""
Anderson's reverse-time SDE (1982)
==================================

Anderson showed that a diffusion :math:`dx = f(x, t)\,dt + g(t)\,dw` run forwards in time
has a reverse-time process that is again a diffusion,

.. math::

   dx = \left[f(x, t) - g(t)^2 \nabla_x \log p_t(x)\right] dt + g(t)\, d\bar w,

whose drift needs only the score :math:`\nabla \log p_t` of the noised marginals. Every
score-based diffusion model rests on this identity, together with the deterministic
probability-flow ODE that has the same marginals.

The data here is an eight-component Gaussian ring. Its noised marginals are again Gaussian
mixtures, so the score is exact and the only error left is the discretization.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df = generativeaikit.diffusion
rng = np.random.default_rng(0)
data = generativeaikit.datasets.gaussian_mixture(2000, k=8, radius=2.0, scale=0.2, seed=0)
a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
assert np.allclose(ring.log_prob(data.x), data.log_density(data.x))

# %%
# The forward process
# -------------------
# The variance-preserving SDE has :math:`f = -\tfrac12\beta(t)x` and
# :math:`g = \sqrt{\beta(t)}`. Its marginal at time :math:`t` is
# :math:`x_t = \alpha_t x_0 + \sigma_t \varepsilon`, which for the ring is the mixture
# with means :math:`\alpha_t \mu_k` and variance :math:`\alpha_t^2 s^2 + \sigma_t^2`.
# By :math:`t = 1` it is close to a standard normal.

sde = df.VPSDE()
fig, axes = plt.subplots(1, 4, figsize=(11, 3))
for ax, t in zip(axes, (0.0, 0.2, 0.4, 1.0), strict=False):
    al, sig = sde.marginal(t)
    xt = al * data.x + sig * rng.standard_normal(data.x.shape)
    plots.plot_points(xt[:800], ax, title=f"t = {t}")
    plots.plot_score_field(ring.noised(al, sig).score, ax, lim=2.8, n=9)
fig.suptitle("Forward VP-SDE marginals and their exact scores")
fig.tight_layout()

# %%
# Reversing it
# ------------
# Start from :math:`N(0, I)` and integrate the reverse SDE (Euler-Maruyama) and the
# probability-flow ODE :math:`dx = [f - \tfrac12 g^2 \nabla\log p_t]\,dt` with the exact score.
# Both recover the eight modes with the right weights.

score = df.mixture_score(ring, sde)
x_T = rng.standard_normal((2000, 2))
sde_out = df.reverse_sde_sample(score, sde, x_T, 500, rng, save_every=25)
ode_out = df.probability_flow_sample(score, sde, x_T, 200, save_every=10)
for name, out in (("reverse SDE", sde_out), ("flow ODE", ode_out)):
    cover = df.mode_coverage(out.x, ring)
    print(f"{name:12s} mode weights {cover.round(3)}  MMD {df.mmd(out.x, data.x):.4f}")
    assert np.all(np.abs(cover - 1 / 8) < 0.03)
    assert df.mmd(out.x, data.x) < 0.01

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
plots.plot_trajectories(sde_out.path, axes[0], max_paths=40)
axes[0].set_title("reverse SDE: stochastic paths")
plots.plot_trajectories(ode_out.path, axes[1], max_paths=40)
axes[1].set_title("probability-flow ODE")
fig.tight_layout()

# %%
# Without the score term
# ----------------------
# Dropping :math:`-g^2\nabla\log p_t` leaves the forward drift run backwards. It just
# expands the Gaussian and never finds the modes, so the score carries all the structure.

zero = df.reverse_sde_sample(lambda x, t: np.zeros_like(x), sde, x_T, 500, rng)
print(f"no score     MMD {df.mmd(zero.x, data.x):.4f}")
assert df.mmd(zero.x, data.x) > 10 * df.mmd(sde_out.x, data.x)

plt.show()

# %%
# Exercise
# --------
# Swap the VP-SDE for ``df.VESDE(0.01, 5.0)``, which adds noise without shrinking the data,
# and start from ``N(0, 5^2 I)``. Does the reverse SDE still recover the eight modes with
# 500 steps?
#
# A worked solution is in :doc:`/exercises/diffusion`.
