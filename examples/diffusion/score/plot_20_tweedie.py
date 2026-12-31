r"""
Empirical Bayes and Tweedie's formula (1956)
============================================

Robbins asked how to estimate many unknown means :math:`\lambda_i` from one Poisson count
each. If the prior were known, the best estimate would be the posterior mean, and he
showed that it needs only the distribution :math:`p(k)` of the *counts*:

.. math:: E[\lambda \mid k] = (k+1)\, \frac{p(k+1)}{p(k)}

which the counts themselves reveal. Tweedie's formula, in the same paper, is the version
for Gaussian noise, :math:`x = x_0 + \sigma\varepsilon`:

.. math:: E[x_0 \mid x] = x + \sigma^2 \nabla_x \log p(x).

The best denoiser is the noisy point plus a step along the score. Every diffusion model
uses it, in one direction or the other: to learn the score by denoising, and to turn a
score into a prediction of the clean image.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

df, nn = generativeaikit.diffusion, generativeaikit.neural

# %%
# Robbins: borrowing strength from the other counts
# -------------------------------------------------
# 20,000 units have means drawn from a Gamma prior that the estimator never sees. The
# count itself is the usual estimate. With this prior the exact posterior mean is
# :math:`(k + 2)/2`.

rng = np.random.default_rng(0)
means = rng.gamma(2.0, 1.0, 20000)
counts = rng.poisson(means)
estimates = {
    "count": counts.astype(float),
    "Robbins": df.robbins_estimate(counts),
    "exact Bayes": (counts + 2) / 2,
}
poisson = {name: np.mean((e - means) ** 2) for name, e in estimates.items()}
print("mean squared error:", {name: round(float(e), 3) for name, e in poisson.items()})
assert poisson["Robbins"] < 0.6 * poisson["count"]
assert poisson["Robbins"] < 1.1 * poisson["exact Bayes"]

# %%
# Tweedie: denoising without clean data
# -------------------------------------
# The clean values are :math:`\pm 2` with a small spread, and the noise has
# :math:`\sigma = 1`. Only the noisy values are used to fit the score, by implicit score
# matching on a polynomial; Tweedie's formula then turns it into a denoiser.

clean = rng.choice([-2.0, 2.0], (20000, 1)) + 0.3 * rng.standard_normal((20000, 1))
noisy = clean + rng.standard_normal(clean.shape)
mixture = df.GaussianMixture(np.array([[-2.0], [2.0]]), np.ones(2) / 2, 0.3)
fit = df.ism_fit(noisy, 10)
results = {
    "noisy": noisy,
    "Tweedie, learned score": df.tweedie(noisy, df.polynomial_score(fit, noisy), 1.0, 1.0),
    "Tweedie, exact score": df.tweedie(noisy, mixture.noised(1.0, 1.0).score(noisy), 1.0, 1.0),
}
gaussian = {name: np.mean((e - clean) ** 2) for name, e in results.items()}
print("mean squared error:", {name: round(float(e), 3) for name, e in gaussian.items()})
assert np.allclose(results["Tweedie, exact score"], mixture.denoise(noisy, 1.0, 1.0), rtol=1e-6)
assert gaussian["Tweedie, learned score"] < 0.45 * gaussian["noisy"]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
k = np.arange(9)
axes[0].plot(k, k, "--", color="0.6", label="count")
axes[0].plot(k, (k + 2) / 2, color="C0", label="exact Bayes")
seen = [estimates["Robbins"][counts == i][0] for i in k]
axes[0].plot(k, seen, "o", color="C3", label="Robbins")
axes[0].set(xlabel="count $k$", ylabel=r"estimate of $\lambda$", title="Poisson counts")
axes[0].legend()
grid = np.linspace(-4.5, 4.5, 200)[:, None]
axes[1].plot(grid, grid, "--", color="0.6", label="noisy value")
axes[1].plot(grid, mixture.denoise(grid, 1.0, 1.0), color="C0", label="exact score")
learned = df.tweedie(grid, df.polynomial_score(fit, grid), 1.0, 1.0)
axes[1].plot(grid, learned, color="C3", label="score learned from noisy data")
axes[1].set(xlabel="noisy $x$", ylabel=r"$E[x_0 \mid x]$", title="Gaussian noise", ylim=(-4, 4))
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Robbins' estimate is noisy where few units share a count. Compare its squared error with
# the exact posterior mean's on the units with a count of 8 or more.
#
# A worked solution is in :doc:`/exercises/diffusion`.
