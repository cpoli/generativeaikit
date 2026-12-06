r"""
Consistency models (2023)
=========================

Song, Dhariwal, Chen and Sutskever trained a network to jump from any point of a
probability flow trajectory straight to its end. A consistency function satisfies

.. math::

   f(x_\sigma, \sigma) = f(x_{\sigma'}, \sigma') \quad \text{on one trajectory},
   \qquad f(x, \sigma_{\min}) = x,

where the boundary condition is built in by
:math:`f = c_{\text{skip}}(\sigma)\,x + c_{\text{out}}(\sigma)\,F_\theta`. *Consistency
distillation* takes one Heun step of a teacher's ODE from :math:`\sigma_{n+1}` to
:math:`\sigma_n` and asks the network to agree with an EMA copy of itself across that
step. One evaluation then samples; a few more, each re-noising and denoising, refine.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df, nn = generativeaikit.diffusion, generativeaikit.neural
a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
data = generativeaikit.datasets.gaussian_mixture(20000, k=8, radius=2.0, scale=0.2, seed=0).x


def exact(x, sigma):
    return ring.denoise(x, 1.0, sigma)


# %%
# Distillation from the exact ODE
# -------------------------------
# The teacher is the ring's exact denoiser, discretized at 17 Karras noise levels up to
# :math:`\sigma = 20`. The target network is an exponential moving average
# (:math:`\mu = 0.95`) of the online one.

sigmas = df.karras_sigmas(18, 0.002, 20.0)[:-1][::-1].copy()
net = df.ScoreMLP(2, 128, depth=3, rng=0)
target = df.ScoreMLP(2, 128, depth=3, rng=0)
target.load_state_dict(net.state_dict())
noise = np.random.default_rng(1)


def loss(model, batch):
    df.ema_update(target, model, 0.95)
    return df.consistency_loss(model, target, exact, batch, sigmas, noise)


res = nn.train(
    net,
    lambda r: data[r.integers(0, len(data), 256)],
    loss,
    nn.Adam(net.parameters(), lr=2e-3),
    2000,
    seed=0,
    log_every=100,
    schedule=lambda k: nn.cosine(k, 2e-3, 2000),
)

# %%
# One, two and three steps
# ------------------------
# A single evaluation maps noise to the ring. The exact ODE with one step collapses to
# the mean, and even with more evaluations (Heun uses two per step after the first) it
# stays behind; the consistency model already has the modes, and extra steps sharpen them.

f = df.consistency_fn(net)
z = 20.0 * np.random.default_rng(0).standard_normal((2000, 2))
plans = {1: [20.0], 2: [20.0, 0.8], 3: [20.0, 1.5, 0.4]}
cm = {
    n: df.consistency_sample(f, z, np.array(p), np.random.default_rng(2)) for n, p in plans.items()
}
ode = {n: df.edm_sample(exact, z, df.karras_sigmas(n, 0.002, 20.0)) for n in plans}
cm_mmd = [df.mmd(cm[n].x, data[:2000]) for n in plans]
ode_mmd = [df.mmd(ode[n].x, data[:2000]) for n in plans]
print("consistency MMD by steps:", np.round(cm_mmd, 4), "NFE", [cm[n].nfe for n in plans])
print("exact ODE MMD by steps:  ", np.round(ode_mmd, 4), "NFE", [ode[n].nfe for n in plans])
assert cm_mmd[0] < 0.1 * ode_mmd[0] and cm_mmd[2] < cm_mmd[0] and cm_mmd[2] < 0.01

fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
plots.plot_points(ode[1].x, axes[0], reference=ring.means, title="exact ODE, 1 step")
for ax, n in zip(axes[1:], plans, strict=False):
    plots.plot_points(cm[n].x, ax, reference=ring.means, title=f"consistency, {n} step(s)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The intermediate noise levels of multistep sampling are free parameters. With two
# steps, sweep the second level over :math:`[0.1, 5]`. Which gives the lowest MMD?
#
# A worked solution is in :doc:`/exercises/diffusion`.
