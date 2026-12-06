r"""
Denoising autoencoders (2008)
=============================

Vincent, Larochelle, Bengio and Manzagol trained autoencoders to rebuild clean inputs
from corrupted ones, which forces them to learn structure instead of the identity.
For Gaussian noise the best denoiser is the posterior mean, and Tweedie's formula ties
it to the score of the noise-smoothed density (Vincent 2011):

.. math::

    r^\star(\tilde x) = \mathbb E[x \mid \tilde x]
    = \tilde x + \sigma^2 \nabla_{\tilde x} \log p_\sigma(\tilde x),
    \qquad p_\sigma = p * \mathcal N(0, \sigma^2 I).

For Gaussian data the optimum is linear, the Wiener filter
:math:`\Sigma(\Sigma + \sigma^2 I)^{-1}`. Both facts give closed forms to check against.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.datasets import gaussian_mixture

# %%
# The linear case is the Wiener filter
# ------------------------------------

y = np.random.default_rng(1).standard_normal((2000, 3)) * np.array([2.0, 1.0, 0.5])
linear = ae.Autoencoder((3, 3), rng=0)
ae.train_autoencoder(linear, y, 1000, lr=0.01, batch_size=256, noise=1.0)
learned = linear.encoder.layers[0].weight.data @ linear.decoder.layers[0].weight.data
wiener = ae.optimal_linear_denoiser(np.cov(y.T, bias=True), 1.0)
print("learned map:\n", learned.round(2), "\nWiener filter:\n", wiener.round(2))
assert np.abs(learned - wiener).max() < 0.05

# %%
# A nonlinear denoiser estimates the score
# ----------------------------------------
# On a Gaussian mixture the smoothed density is the same mixture with wider components,
# so its exact score can be compared, direction by direction, with
# :math:`(r(\tilde x) - \tilde x) / \sigma^2`.

sigma = 0.3
data = gaussian_mixture(2000, seed=0)
smoothed = gaussian_mixture(1, scale=float(np.sqrt(0.2**2 + sigma**2))).log_density
assert smoothed is not None
net = ae.Autoencoder((2, 64, 64), activation="relu", rng=0)
ae.train_autoencoder(net, data.x, 1500, lr=3e-3, batch_size=128, noise=sigma)

points = data.x[:300]
score = ae.denoising_score(net, points, sigma)
eps = 1e-5
exact = np.stack([(smoothed(points + eps * e) - smoothed(points - eps * e)) / (2 * eps)
                  for e in np.eye(2)], axis=1)  # fmt: skip
cosine = (score * exact).sum(1) / np.linalg.norm(score, axis=1) / np.linalg.norm(exact, axis=1)
print(f"median cosine between learned and exact score: {np.median(cosine):.3f}")
assert np.median(cosine) > 0.9

fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(*data.x.T, s=3, color="#94a3b8")
ax.quiver(*points.T, *score.T, color="#2563eb", angles="xy", label="learned score")
ax.set(aspect="equal", title=r"$(r(\tilde x) - \tilde x)/\sigma^2$ points to the modes")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Retrain the linear denoiser with ``noise=0.0``. Which matrix does it learn instead
# of the Wiener filter, and why is that solution useless as a representation?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
