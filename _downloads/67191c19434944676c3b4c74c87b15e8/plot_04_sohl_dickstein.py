r"""
Sohl-Dickstein's diffusion bound (2015)
=======================================

*Deep Unsupervised Learning using Nonequilibrium Thermodynamics* introduced diffusion
models. A fixed forward Markov chain :math:`q(x_t \mid x_{t-1})` slowly destroys
structure, and a learned reverse chain :math:`p_\theta(x_{t-1}\mid x_t)` rebuilds it. The
model is trained by a variational bound that splits into one KL divergence per step:

.. math::

   -\log p_\theta(x_0) \le
   \underbrace{D_{KL}(q(x_T\mid x_0)\,\|\,p(x_T))}_{L_T}
   + \sum_{t>1}\underbrace{D_{KL}(q(x_{t-1}\mid x_t, x_0)\,\|\,p_\theta(x_{t-1}\mid x_t))}_{L_{t-1}}
   \underbrace{-\log p_\theta(x_0\mid x_1)}_{L_0}.

Every term is a KL divergence between Gaussians, so the bound has a closed form given the
reverse means and variances. Below the reverse means are exact. That leaves the reverse
variance and the number of steps to decide how tight the bound is.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df = generativeaikit.diffusion
rng = np.random.default_rng(0)

# %%
# Gaussian data: a tight bound
# ----------------------------
# For :math:`x_0 \sim N(0, I)` every true reverse kernel is Gaussian, with a variance that
# ``df.gaussian_reverse_variance`` computes in closed form. With those kernels the bound
# equals the exact negative log-likelihood. DDPM's two fixed choices, :math:`\beta_t` and
# the posterior :math:`\tilde\beta_t`, are looser.

s = df.linear_schedule(200, 1e-3, 0.05)
g = df.GaussianMixture(np.zeros((1, 2)), np.ones(1), 1.0)
x = g.sample(2000, 0)[0]
nll = -g.log_prob(x).mean()
eps = df.mixture_eps(g, s)
bounds = {
    "true variance": df.variational_bound(eps, x, s, rng, df.gaussian_reverse_variance(s, 1.0)),
    r"$\beta_t$": df.variational_bound(eps, x, s, rng, "beta"),
    r"$\tilde\beta_t$": df.variational_bound(eps, x, s, rng, "posterior"),
}
print(f"exact NLL {nll:.4f} nats")
for name, b in bounds.items():
    print(f"{name:16s} bound {b.total:.4f}")
assert abs(bounds["true variance"].total - nll) < 0.02
assert bounds[r"$\tilde\beta_t$"].total > bounds["true variance"].total + 0.1

# %%
# The ring: more steps, tighter bound
# -----------------------------------
# For the eight-mode ring the reverse kernels are not Gaussian, but they approach Gaussian
# as the steps shrink. With the exact mean and the cosine schedule the bound falls towards
# the true NLL as :math:`T` grows, which is why diffusion models use hundreds of steps.

a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
xr = ring.sample(2000, 1)[0]
ring_nll = -ring.log_prob(xr).mean()
Ts = [10, 20, 50, 100, 200, 500]
totals = []
for T in Ts:
    sT = df.cosine_schedule(T)
    totals.append(df.variational_bound(df.mixture_eps(ring, sT), xr, sT, rng, "beta").total)
print("ring bound by T:", np.round(totals, 3), f"exact {ring_nll:.3f}")
assert np.all(np.array(totals) > ring_nll - 0.02) and np.all(np.diff(totals) < 0)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for name, b in bounds.items():
    plots.plot_curve(b.terms, axes[0], x=np.arange(2, s.T + 1), label=name, logy=True)
axes[0].set_xlabel("t")
axes[0].set_title(r"Gaussian data: per-step $L_{t-1}$")
plots.plot_curve(np.array(totals), axes[1], x=np.array(Ts), label="bound")
axes[1].axhline(ring_nll, color="0.5", ls="--", label="exact NLL")
axes[1].set_xscale("log")
axes[1].set_xlabel("T")
axes[1].legend()
axes[1].set_title("Ring: bound against the number of steps")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The prior term :math:`L_T` is the price of an imperfect end point. For the Gaussian
# data compute ``bounds["true variance"].prior`` for ``linear_schedule(200, 1e-3, b)`` with
# ``b`` in ``0.01, 0.02, 0.05`` and explain the trend.
#
# A worked solution is in :doc:`/exercises/diffusion`.
