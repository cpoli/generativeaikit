r"""
Noise-conditional score networks and annealed Langevin (2019)
=============================================================

Langevin dynamics turns a score into a sampler:

.. math::

   x_{k+1} = x_k + \tfrac{\alpha}{2}\nabla_x\log p(x_k) + \sqrt{\alpha}\, z_k .

The equation itself is Langevin's model of Brownian motion, taught in
`physicskit <https://cpoli.github.io/physicskit/history/statphys_breakthroughs.html#the-langevin-equation>`__.
Song and Ermon used it as a sampler and found two failures of learned scores. Far from
the data the score is never trained, and between separated modes plain Langevin mixes
too slowly to get the weights right. Their fix is to learn one network
:math:`s_\theta(x, \sigma)` for a geometric ladder of noise levels with the denoising
objective, then anneal: run Langevin at the largest :math:`\sigma` first and use each
level to start the next, with step :math:`\alpha_i \propto \sigma_i^2`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df, nn = generativeaikit.diffusion, generativeaikit.neural
rng = np.random.default_rng(0)
a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
data = generativeaikit.datasets.gaussian_mixture(20000, k=8, radius=2.0, scale=0.2, seed=0).x

# %%
# Plain Langevin gets the weights wrong
# -------------------------------------
# Even with the exact score, single-level Langevin from a skewed start barely crosses
# between modes in a few hundred steps: the mode weights keep the imprint of the start.

x0 = rng.uniform(-3, 3, (2000, 2)) * np.array([1.0, 0.3]) + np.array([1.5, 0.0])
plain = df.langevin_sample(ring.score, x0, 2e-3, 1000, rng)
print("plain Langevin weights   ", df.mode_coverage(plain.x, ring).round(3))
exact = df.annealed_langevin(
    lambda x, s: ring.noised(1.0, s).score(x), x0, df.ncsn_sigmas(3.0, 0.05, 10), rng, 100, 5e-4
)
print("annealed, exact score    ", df.mode_coverage(exact.x, ring).round(3))
assert np.ptp(df.mode_coverage(plain.x, ring)) > 3 * np.ptp(df.mode_coverage(exact.x, ring))

# %%
# A noise-conditional network
# ---------------------------
# Train one ``ScoreMLP`` on ten levels from 3 down to 0.05 with ``df.dsm_loss``, then
# anneal with the learned score.

sigmas = df.ncsn_sigmas(3.0, 0.05, 10)
net = df.ScoreMLP(2, 64, depth=3, rng=0)
noise = np.random.default_rng(1)
res = nn.train(
    net,
    lambda r: data[r.integers(0, len(data), 256)],
    lambda model, batch: df.dsm_loss(model, batch, sigmas, noise),
    nn.Adam(net.parameters(), lr=5e-3),
    2000,
    seed=0,
    log_every=200,
    schedule=lambda s: nn.cosine(s, 5e-3, 2000),
)
learned = df.annealed_langevin(df.model_score(net), x0, sigmas, rng, 100, 5e-4)
cover = df.mode_coverage(learned.x, ring)
print(f"{net.num_parameters()} parameters; learned weights {cover.round(3)}")
print(f"MMD to data {df.mmd(learned.x, data[:2000]):.4f}")
assert np.all(np.abs(cover - 1 / 8) < 0.04)
assert df.mmd(learned.x, data[:2000]) < 0.01

fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
plots.plot_points(plain.x, axes[0], reference=data[:2000], title="plain Langevin")
for ax, i in zip(axes[1:], (2, 6, 10), strict=False):
    plots.plot_points(learned.path[i], ax, title=rf"annealed, after $\sigma$ = {sigmas[i - 1]:.2f}")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The step size :math:`\epsilon` matters as much as the network. Rerun the learned
# sampler with the original ``eps = 2e-5`` and with ``eps = 2e-3``. Which one covers the
# modes, and why does the small step fail at :math:`\sigma_{\min} = 0.05`?
#
# A worked solution is in :doc:`/exercises/diffusion`.
