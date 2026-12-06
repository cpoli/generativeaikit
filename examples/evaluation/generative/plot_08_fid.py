r"""
Fréchet Inception Distance (2017)
=================================

Heusel, Ramsauer, Unterthiner, Nessler and Hochreiter compared real and
generated samples through the statistics of their Inception features. Each
set is summarised by a Gaussian, and FID is the Fréchet (2-Wasserstein)
distance between the two Gaussians,

.. math::

   \mathrm{FID} = \|\mu_r - \mu_g\|^2
   + \operatorname{tr}\big(\Sigma_r + \Sigma_g - 2 (\Sigma_r \Sigma_g)^{1/2}\big).

Unlike the Inception Score, it compares the samples with real data.

**Stand-in for Inception.** The "images" are points from an 8-component
Gaussian mixture in :math:`\mathbb{R}^8`. The "Inception network" is a
fixed random projection to 32 dimensions followed by ``tanh``.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
means = 2.5 * np.eye(8)
net = ev.random_projection(8, 32, seed=0)
real = ev.extract(net, ev.gaussian_mixture_features(4000, means, 0.5, seed=1).x)

# %%
# FID against two kinds of damage
# -------------------------------

noise = np.array([0.0, 0.25, 0.5, 1.0, 1.5])
fid_noise = []
for s in noise:
    x = ev.gaussian_mixture_features(4000, means, 0.5, seed=2).x
    x = x + s * np.random.default_rng(3).standard_normal(x.shape)
    fid_noise.append(ev.fid(real, ev.extract(net, x)))
modes = np.arange(8, 0, -1)
fid_modes = [
    ev.fid(real, ev.extract(net, ev.gaussian_mixture_features(4000, means[:m], 0.5, seed=4).x))
    for m in modes
]
print("FID with added noise:", np.round(fid_noise, 3))
print("FID with fewer modes:", np.round(fid_modes, 3))
assert np.all(np.diff(fid_noise) > 0) and np.all(np.diff(fid_modes) > 0)
assert fid_noise[0] < 0.05

# %%
# An independent check
# --------------------
# :math:`\operatorname{tr}(\Sigma_r\Sigma_g)^{1/2}` is the sum of square
# roots of the eigenvalues of :math:`\Sigma_r \Sigma_g`.

fake = ev.extract(net, ev.gaussian_mixture_features(4000, means[:4], 0.5, seed=4).x)
mu_r, mu_g = real.mean(0), fake.mean(0)
C_r, C_g = np.cov(real, rowvar=False), np.cov(fake, rowvar=False)
cross = np.sqrt(np.clip(np.linalg.eigvals(C_r @ C_g).real, 0, None)).sum()
by_eig = ((mu_r - mu_g) ** 2).sum() + np.trace(C_r) + np.trace(C_g) - 2 * cross
assert abs(by_eig - ev.fid(real, fake)) < 1e-8

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_feature_scatter({"real": real[:800], "4 of 8 modes": fake[:800]}, ax=axes[0])
axes[0].set_title("projected features")
plots.plot_curves(noise, {"FID": np.array(fid_noise)}, "added noise std", "FID", ax=axes[1])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# FID is biased upwards for small samples. Compute FID between two
# independent samples of the *same* distribution for 100, 300, 1000 and
# 3000 samples. How does the bias scale?
#
# A worked solution is in :doc:`/exercises/evaluation`.
