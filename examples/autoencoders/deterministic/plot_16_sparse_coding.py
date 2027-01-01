r"""
Sparse coding (1996)
====================

Olshausen and Field asked which features describe natural images best if every patch must
be explained by only *a few* of them. The code of a patch :math:`x` minimizes

.. math::

    \tfrac12 \lVert x - a D \rVert^2 + \lambda \lVert a \rVert_1 ,

and the dictionary :math:`D` is learned from the patches. The atoms came out localized,
oriented and band-pass, like the receptive fields of simple cells in the visual cortex.
Principal components of the same patches spread over the whole patch.

The images here are synthetic "dead leaves": overlapping discs of random grey, which share
the edges of natural images.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.utils.linalg import pca
from generativeaikit.autoencoders.visualizers import plot_image_grid

# %%
# Patches
# -------
# Neighbouring pixels are strongly correlated. Whitening removes that, so the model has to
# explain what is left: mostly edges.

raw = ae.dead_leaves_patches(4000, size=8, seed=0)
x = ae.whiten(raw)

# %%
# Learning the dictionary
# -----------------------
# Each step solves for the sparse codes of 100 patches, then moves the atoms to reduce the
# error that remains.

model = ae.train_sparse_coding(x, n_atoms=64, penalty=0.5, steps=600, seed=0)
codes = ae.sparse_codes(x[:500], model.dictionary, model.penalty)
active = float((codes != 0).mean())
error = float(((codes @ model.dictionary - x[:500]) ** 2).mean() / (x[:500] ** 2).mean())
print(f"{active:.0%} of the coefficients are not zero; relative error {error:.2f}")
assert active < 0.35 and error < 0.35

# %%
# Local features against global ones
# ----------------------------------
# The *effective number of pixels* of a feature is 64 when its weight is spread evenly over
# the patch and 1 when it sits on a single pixel.


def effective_pixels(features):
    """The participation ratio of each row."""
    share = features**2 / (features**2).sum(axis=1, keepdims=True)
    return 1.0 / (share**2).sum(axis=1)


components = pca(raw, 64)[0].T
local, spread = effective_pixels(model.dictionary), effective_pixels(components)
print(
    f"median pixels per feature: atoms {np.median(local):.1f}, components {np.median(spread):.1f}"
)
assert np.median(local) < 0.5 * np.median(spread)

# %%
# The atoms are small marks, many of them short oriented edges. The components are ordered
# waves that cover the whole patch.


def scaled(features):
    """Map each feature to grey levels, with zero at mid-grey."""
    peak = np.abs(features).max(axis=1, keepdims=True)
    return (0.5 + 0.5 * features / peak).reshape(-1, 8, 8)


fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
plot_image_grid(raw[:64].reshape(-1, 8, 8), 8, title="dead-leaves patches", ax=axes[0])
plot_image_grid(scaled(model.dictionary), 8, title="sparse-coding atoms", ax=axes[1])
plot_image_grid(scaled(components), 8, title="principal components", ax=axes[2])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Code the same patches with penalties of 0.1, 0.5 and 1. How do the number of active
# coefficients and the error change?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
