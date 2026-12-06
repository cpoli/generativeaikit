r"""
Spectral normalization (2018)
=============================

Takeru Miyato and colleagues made a discriminator Lipschitz by dividing every
weight matrix by its largest singular value. A leaky-ReLU network
:math:`f = W_L \circ \phi \circ \dots \circ \phi \circ W_1` then satisfies

.. math::

   \|f\|_{L} \le \prod_{l} \frac{\sigma(W_l)}{\sigma(W_l)} = 1, \qquad
   \sigma(W) = \max_{\|v\| = 1} \|W v\|,

since the activation is 1-Lipschitz. Computing :math:`\sigma(W)` by an SVD at
every step is costly, so they run one step of power iteration per update,
:math:`v \leftarrow W^\top u / \|W^\top u\|`, :math:`u \leftarrow W v / \|W v\|`,
:math:`\sigma \approx u^\top W v`, and keep :math:`u` between steps.

Check power iteration against an SVD, then train a Wasserstein GAN on a ring
of eight Gaussians with and without spectral normalization.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import neural as nn
from generativeaikit.adversarial.visualizers import plots

# %%
# Power iteration against the SVD
# -------------------------------

# A matrix with known singular values 3, 1.5, 1, ...: random orthogonal
# factors from QR decompositions around a fixed diagonal.
rng = np.random.default_rng(0)
U, _ = np.linalg.qr(rng.normal(size=(32, 32)))
V, _ = np.linalg.qr(rng.normal(size=(32, 32)))
W = U @ np.diag(np.r_[3.0, 1.5, np.linspace(1.0, 0.1, 30)]) @ V.T
est = adv.power_iteration(W, iterations=30)
sigma = np.linalg.svd(W, compute_uv=False)[0]
print(f"power iteration {est.sigma:.6f}, SVD {sigma:.6f}, exact 3")
assert abs(sigma - 3.0) < 1e-10
assert abs(est.sigma - sigma) < 1e-3 * sigma
assert np.all(np.diff(est.history) >= -1e-12)  # the estimate only grows

# %%
# An unconstrained critic against a spectrally normalized one
# -----------------------------------------------------------
# The Wasserstein loss :math:`\mathbb{E} f(\tilde x) - \mathbb{E} f(x)` needs a
# Lipschitz critic: without one the critic simply grows. Both runs use five
# critic steps per generator step and the same seed.

means = adv.mixture_means(8, 2.0)
sample_real = adv.mixture_sampler(8, 2.0, scale=0.05)
runs, critics = {}, {}
for name in ("no constraint", "spectral norm"):
    G = adv.mlp_generator(2, hidden=32, depth=2, rng=0)
    critics[name] = adv.Critic([2, 32, 32, 1], spectral_norm=name == "spectral norm", rng=10)
    runs[name] = adv.train_gan(
        G, critics[name], sample_real, 2, steps=1000, batch=64, loss="wasserstein",
        n_critic=5, lr_g=2e-3, lr_d=2e-3, betas=(0.5, 0.9), snapshot_size=1000, seed=0,
    )  # fmt: skip
coverage = {k: adv.mode_coverage(r.final_samples, means, scale=0.05) for k, r in runs.items()}

# %%
# An independent check of the Lipschitz bound
# -------------------------------------------
# Finite-difference slopes :math:`|f(x) - f(y)| / \|x - y\|` over random nearby
# pairs bound the Lipschitz constant from below. With spectral normalization
# they stay at most 1 (up to the lag of one power step); the singular values
# of the raw weights, from an SVD, match the power-iteration estimates.

rng = np.random.default_rng(1)
x = rng.normal(size=(4000, 2)) * 2
y = x + rng.normal(size=(4000, 2)) * 0.05
slope = {}
for name, f in critics.items():
    with nn.no_grad():
        diff = np.abs(f(nn.Tensor(x)).data - f(nn.Tensor(y)).data).ravel()
    slope[name] = float(np.max(diff / np.linalg.norm(x - y, axis=1)))
    c = coverage[name]
    print(f"{name:>13}: {c.covered} modes, {c.high_quality:.0%} on a mode, slope {slope[name]:.2f}")
sn = critics["spectral norm"]
svd = np.array([np.linalg.svd(layer.weight.data, compute_uv=False)[0] for layer in sn.layers])
assert np.allclose(sn.sigmas(), svd, rtol=0.05)
assert slope["spectral norm"] <= 1.05 < slope["no constraint"]
assert coverage["spectral norm"].covered >= 7 and coverage["no constraint"].covered <= 2

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
real = sample_real(np.random.default_rng(1), 1000)
for ax, name in zip(axes[:2], runs, strict=True):
    plots.plot_samples_2d(runs[name].final_samples, means=means, real=real, ax=ax)
    ax.set_title(name)
plots.plot_curves({k: np.abs(r.d_losses) for k, r in runs.items()}, smooth=20, log=True, ax=axes[2])
axes[2].set_title("|critic loss|")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Run :func:`~generativeaikit.adversarial.power_iteration` on a matrix whose two
# largest singular values are 1 and 0.9, and on one where they are 1 and 0.5.
# How many iterations does each need for three correct digits, and why?
#
# A worked solution is in :doc:`/exercises/adversarial`.
