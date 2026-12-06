r"""
Sparse autoencoders and monosemantic features (Bricken et al., 2023; Cunningham et al., 2023)
=============================================================================================

If a model stores more features than it has neurons (superposition), no single
neuron is a feature. Bricken et al. and Cunningham et al. undid the compression with a
*sparse autoencoder* (SAE) trained on the activations :math:`h`. It is an
overcomplete dictionary whose codes are pushed towards zero:

.. math::

   f = \mathrm{ReLU}(h W_\text{enc} + b_\text{enc}), \qquad
   \hat h = f\, W_\text{dec} + b_\text{dec}, \qquad
   \mathcal{L} = \lVert h - \hat h \rVert^2 + \lambda \lVert f \rVert_1 ,

with unit-norm decoder rows. Each decoder row is a candidate feature direction, and
the features it finds are far more *monosemantic* than neurons.

The toy model makes this checkable: its true feature directions are known. The
activations are the 5-dimensional hidden states of the wide superposition model of
the previous example, which packs 13 features into 5 dimensions.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.interpretability import (
    dictionary_stats,
    max_cosine,
    sparse_features,
    train_dictionary,
)
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.visualizers import plot_bars, plot_heatmap

W = unpack(checkpoint("superposition"), "wide").W.data  # (20 features, 5 dimensions)
true = W[np.linalg.norm(W, axis=1) > 0.5]  # the 13 represented feature directions
x = sparse_features(4000, 20, 0.9, seed=1)
h = x @ W
print(f"{len(true)} features in {h.shape[1]} dimensions")

# %%
# Neurons are polysemantic
# ------------------------
# In the neuron basis, the best match of most features has a cosine well below 0.9.
neurons = max_cosine(np.eye(h.shape[1]), true)
print("best neuron per feature", neurons.round(2).tolist())
assert (neurons > 0.9).sum() == 0

# %%
# An SAE recovers the features
# ----------------------------
# A 16-latent SAE with :math:`\lambda = 0.2` finds a decoder row within a few degrees
# of every true feature. Its codes are almost as sparse as the true ones (about 1.3
# features are active per input) at the price of some reconstruction error.
sae = train_dictionary(h, n_latents=16, l1=0.2, steps=2000, seed=0)
cos = max_cosine(sae.decoder(), true)
stats = dictionary_stats(sae, h)
active = float((x[:, np.linalg.norm(W, axis=1) > 0.5] > 0).sum(1).mean())
print("SAE best cosine per feature", cos.round(2).tolist())
print(f"L0 {stats.l0:.2f} (true {active:.2f}), explained variance {stats.explained_variance:.3f}")
assert np.all(cos > 0.95)
assert stats.l0 < 2 * active and stats.explained_variance > 0.9

# %%
# The sparsity trade-off
# ----------------------
# A weak penalty reconstructs almost perfectly but with dense codes, and its decoder
# rows mix features. The L1 coefficient trades reconstruction for interpretability.
weak = train_dictionary(h, n_latents=16, l1=0.01, steps=2000, seed=0)
weak_stats = dictionary_stats(weak, h)
weak_cos = max_cosine(weak.decoder(), true)
print(
    f"lambda 0.01: L0 {weak_stats.l0:.2f}, explained variance {weak_stats.explained_variance:.4f}"
)
print(f"features recovered: {(weak_cos > 0.95).sum()} of {len(true)}")
assert weak_stats.explained_variance > stats.explained_variance
assert weak_stats.l0 > 2 * stats.l0 and (weak_cos > 0.95).sum() < len(true)

# %%
# Plots
# -----
unit = true / np.linalg.norm(true, axis=1, keepdims=True)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
plot_bars(cos, [str(i) for i in range(len(true))], axes[0], reference=neurons)
axes[0].set_title("best cosine per feature: SAE (bars), neurons (reference)")
plot_heatmap(
    np.abs(unit @ sae.decoder().T),
    axes[1],
    [str(j) for j in range(16)],
    [str(i) for i in range(len(true))],
    "|cosine|, features x latents",
)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Train SAEs with 8 and 32 latents at :math:`\lambda = 0.2`. How many of the 13
# features does each recover with cosine above 0.95?
#
# A worked solution is in :doc:`/exercises/interpretability`.
