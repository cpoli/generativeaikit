r"""
VQ-VAE-2 and a learned code prior (2019)
========================================

Razavi, van den Oord and Vinyals stacked two VQ levels: a top code for global
structure and bottom codes, conditioned on it, for local detail. The autoencoder is
trained first; then an autoregressive prior is fitted to the discrete codes, and new
images are decoded from sampled codes:

.. math::

    p(x) \approx \sum_{c} p_\theta(c)\, \delta(x - D(c)), \qquad
    p_\theta(c) = \prod_{i=1}^{L} p_\theta(c_i \mid c_{<i}),

with the top code first in the sequence. Here the prior is a two-layer
:class:`~generativeaikit.neural.TinyGPT` over five codes per digit (one top, four bottom), and its
cross-entropy is compared with the entropy of the code sequences it was fitted to.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.visualizers import plot_codebook_usage, plot_image_grid
from generativeaikit.datasets import digits

# %%
# Two levels of codes
# -------------------
# One top code and four bottom codes per digit, each from a codebook of 8. The bottom
# encoder sees the decoded top code, so the two levels split the work. At 8x8 the
# hierarchy is a mechanism to study, not a measurable gain over a flat code of five.

data = digits(512, seed=0)
x = data.images.reshape(512, -1)
model = ae.HierarchicalVQVAE(64, n_top=1, n_bottom=4, codebook_size=8, rng=1)
run = ae.train_vqvae(model, x, 1500, lr=3e-3, batch_size=64, seed=1)
codes = model.encode(x)
baseline = ((x - x.mean(axis=0)) ** 2).sum(axis=1).mean()
error = ((model.reconstruct(x) - x) ** 2).sum(axis=1).mean()
top, bottom = (ae.codebook_perplexity(codes[:, s].ravel(), 8) for s in (slice(0, 1), slice(1, 5)))
print(f"parameters {model.num_parameters():,}; squared error {error:.2f} vs {baseline:.2f}")
print(f"perplexity: top {top:.1f}, bottom {bottom:.1f} of 8")
assert error < 0.15 * baseline and top > 2 and bottom > 4

# %%
# A transformer prior over the codes
# ----------------------------------
# The cross-entropy of a model on its training sequences is at least their empirical
# entropy (Gibbs' inequality), and far below the :math:`5 \log 8` nats of a uniform prior.

prior = ae.code_prior(model.code_shape, d_model=32, n_layers=2, n_heads=2, seed=0)
fit = ae.train_code_prior(prior, codes, 600, lr=3e-3)
_, counts = np.unique(codes, axis=0, return_counts=True)
freq = counts / counts.sum()
entropy = float(-(freq * np.log(freq)).sum())
print(f"prior parameters {prior.num_parameters():,}")
print(f"entropy of the codes {entropy:.2f} <= prior NLL {fit.nll:.2f}"
      f" << uniform {5 * np.log(8):.2f} nats")  # fmt: skip
assert entropy - 1e-10 <= fit.nll < entropy + 0.6 < 5 * np.log(8)

samples = ae.sample_codes(prior, 32, seed=0)
seen = {tuple(row) for row in codes}
novel = np.mean([tuple(row) not in seen for row in samples])
print(f"{novel:.0%} of 32 sampled code sequences never occur in the data")
assert novel < 0.5

fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
plot_codebook_usage(run.usage, labels=["top", "bottom"], ax=axes[0])
plot_image_grid(model.reconstruct(x[:16]).reshape(16, 8, 8), ncols=4,
                title="reconstructions", ax=axes[1])  # fmt: skip
plot_image_grid(np.clip(model.decode(samples[:16]), 0, 1).reshape(16, 8, 8), ncols=4,
                title="decoded prior samples", ax=axes[2])  # fmt: skip
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Sample with ``temperature=0.5`` and ``2.0``. How does the fraction of novel code
# sequences change, and what do the decoded images look like at each extreme?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
