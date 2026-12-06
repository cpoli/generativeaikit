r"""
Score-based generative modeling through SDEs (2021)
===================================================

Song, Sohl-Dickstein, Kingma, Kumar, Ermon and Poole unified NCSN and DDPM as two
discretizations of a forward stochastic differential equation
:math:`dx = f(x, t)\,dt + g(t)\,dw`: the *variance exploding* SDE behind NCSN and the
*variance preserving* SDE behind DDPM. Both are reversed by Anderson's equation, and both
share a deterministic *probability flow* ODE with the same marginals,

.. math::

   \frac{dx}{dt} = f(x, t) - \tfrac12 g(t)^2\, \nabla_x \log p_t(x).

The ODE is a continuous normalizing flow, so it gives exact likelihoods by the
instantaneous change of variables, :math:`\log p_0(x_0) = \log p_1(x_1) + \int_0^1
\nabla\cdot\tilde f(x_t, t)\, dt`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df = generativeaikit.diffusion
rng = np.random.default_rng(0)
a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
data = ring.sample(2000, 0)[0]

# %%
# Two SDEs, one sampler
# ---------------------
# The VP SDE shrinks the data while adding noise; the VE SDE only adds noise, up to a
# large :math:`\sigma_{\max}`. With the exact score of the noised mixture, both reverse
# SDEs and both flow ODEs return the ring.

sdes = {"VP": df.VPSDE(), "VE": df.VESDE(0.01, 5.0)}
results = {}
for name, sde in sdes.items():
    score = df.mixture_score(ring, sde)
    z = sde.prior_std() * rng.standard_normal((2000, 2))
    rev = df.reverse_sde_sample(score, sde, z, 500, rng)
    flow = df.probability_flow_sample(score, sde, z, 200, save_every=20)
    results[name] = (rev, flow)
    print(f"{name}: reverse-SDE MMD {df.mmd(rev.x, data):.4f}, ODE MMD {df.mmd(flow.x, data):.4f}")
    assert df.mmd(rev.x, data) < 0.01 and df.mmd(flow.x, data) < 0.01

# %%
# Exact likelihoods
# -----------------
# Integrate the flow ODE from data to noise and accumulate the divergence. With the exact
# divergence of the mixture score the result matches the true log density of the
# (slightly noised) data distribution; the default finite-difference divergence, which
# only needs the score function, agrees to a few decimals.

sde = sdes["VP"]
score = df.mixture_score(ring, sde)
x = data[:200]
truth = ring.noised(*sde.marginal(1e-3)).log_prob(x)


def exact_div(z, t):
    return ring.noised(*sde.marginal(t)).score_divergence(z)


ll_exact = df.ode_log_likelihood(score, sde, x, 200, divergence=exact_div)
ll_fd = df.ode_log_likelihood(score, sde, x, 200)
print(
    f"mean log p: true {truth.mean():.4f}, ODE exact div {ll_exact.mean():.4f}, "
    f"ODE finite-diff {ll_fd.mean():.4f}"
)
print(
    f"max |error|: exact div {np.abs(ll_exact - truth).max():.2e}, "
    f"finite diff {np.abs(ll_fd - truth).max():.2e}"
)
assert np.abs(ll_exact - truth).max() < 0.01 and np.abs(ll_fd - truth).max() < 0.02

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
plots.plot_trajectories(results["VP"][1].path, axes[0], max_paths=60)
axes[0].set_title("VP probability flow")
plots.plot_trajectories(results["VE"][1].path, axes[1], max_paths=60)
axes[1].set_title("VE probability flow")
axes[2].scatter(truth, ll_exact, s=6)
axes[2].plot([truth.min(), truth.max()], [truth.min(), truth.max()], "k--", lw=1)
axes[2].set_xlabel("true log density")
axes[2].set_ylabel("ODE log likelihood")
axes[2].set_title("exact likelihood from the flow")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Compute the ODE log-likelihood of the same points under the VE SDE. It should agree
# with the VP value even though the two flows take different paths. How many Heun steps
# does each need to reach an error of 0.01?
#
# A worked solution is in :doc:`/exercises/diffusion`.
