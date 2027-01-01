r"""
Probabilistic PCA (1999)
========================

Tipping and Bishop turned principal component analysis into a generative model with a
Gaussian latent and equal noise on every feature:

.. math::

    z \sim \mathcal N(0, I_k), \qquad
    x \mid z \sim \mathcal N(W z + \mu, \sigma^2 I_d).

The maximum-likelihood :math:`W` spans the leading principal components. Because the model
is a density, it can score data it has not seen, which plain PCA cannot. It is also a
variational autoencoder with a linear decoder, whose posterior is known exactly.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.utils.linalg import pca
from generativeaikit.autoencoders.visualizers import plot_curves

# %%
# Data with three hidden factors
# ------------------------------

rng = np.random.default_rng(0)
true_weights = rng.normal(size=(10, 3))


def draw(n):
    """Ten features driven by three factors, plus noise."""
    return rng.normal(size=(n, 3)) @ true_weights.T + rng.normal(size=(n, 10)) * 0.7 + 1.0


train, test = draw(150), draw(2000)

# %%
# How many components?
# --------------------
# The reconstruction error of PCA keeps falling as components are added, even on new data,
# so it cannot say when to stop. The likelihood on new data peaks at the true number.

ranks = np.arange(1, 9)
errors, scores = [], []
for k in ranks:
    axes_k, mean, _ = pca(train, int(k))
    centred = test - mean
    errors.append(float(((centred - centred @ axes_k @ axes_k.T) ** 2).mean()))
    scores.append(float(ae.ppca_log_likelihood(ae.fit_ppca(train, int(k)), test).mean()))
for k, e, s in zip(ranks, errors, scores, strict=True):
    print(f"k={k}: PCA error {e:.3f}, log-likelihood {s:.3f}")
assert np.all(np.diff(errors) < 0) and ranks[int(np.argmax(scores))] == 3

# %%
# The same answer by EM
# ---------------------
# The closed form needs an eigendecomposition. EM alternates between inferring the latents
# and refitting the weights, and its likelihood never falls. The two solutions may differ
# by a rotation of the latents, so the comparison uses :math:`W W^\top`.

closed = ae.fit_ppca(train, 3)
model, curve = ae.fit_ppca_em(train, 3, steps=200, seed=0)
gap = np.abs(model.weights @ model.weights.T - closed.weights @ closed.weights.T).max()
print(f"largest difference {gap:.1e}; noise {model.noise_var:.4f} and {closed.noise_var:.4f}")
assert gap < 1e-3 and np.all(np.diff(curve) > -1e-9)

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
plot_curves({"PCA": (ranks, errors)}, xlabel="components", ylabel="error on new data", ax=axes[0])
plot_curves({"PPCA": (ranks, scores)}, xlabel="components", ylabel="log-likelihood on new data",
            ax=axes[1])  # fmt: skip
axes[1].axvline(3, color="#94a3b8", linestyle="--")
best = float(ae.ppca_log_likelihood(closed, train).mean())
plot_curves({"EM": (np.arange(len(curve)), curve)}, xlabel="EM step", ylabel="log-likelihood",
            reference=best, reference_label="closed form",
            ax=axes[2])  # fmt: skip
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The posterior mean of the latents is not the PCA projection: it is shrunk towards zero.
# Show that the shrinkage grows with the noise.
#
# A worked solution is in :doc:`/exercises/autoencoders`.
