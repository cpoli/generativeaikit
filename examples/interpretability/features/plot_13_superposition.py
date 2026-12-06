r"""
Toy models of superposition (Elhage et al., 2022)
=================================================

Why do neurons respond to many unrelated things? Elhage et al. trained the smallest
model that can show it: :math:`n` features compressed into :math:`m < n` dimensions
and read back,

.. math::

   x' = \mathrm{ReLU}(W^\top W x + b), \qquad
   D_i = \frac{\lVert W_i \rVert^2}{\sum_j (\hat W_i \cdot W_j)^2}.

When the features are dense, interference is costly and the model keeps at most
:math:`m` features' worth. When they are *sparse*, two features rarely fire together,
the ReLU can filter the small interference, and the model stores more features than
it has dimensions: *superposition*. The *feature dimensionality* :math:`D_i` is the
fraction of a dimension that feature :math:`i` gets. It is 1/2 for an antipodal pair
and 2/5 for each vertex of a pentagon.

The bundled models squeeze 5 equally important features into 2 dimensions at
sparsities 0 to 0.99, plus one of 20 features of decaying importance in 5 dimensions.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.interpretability import feature_dimensionality
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.visualizers import plot_bars, plot_feature_geometry

arrays = checkpoint("superposition")
sparsity = arrays["sparsity"]
W = [unpack(arrays, f"s{i}").W.data for i in range(len(sparsity))]
D = [feature_dimensionality(w) for w in W]
for s, d in zip(sparsity, D, strict=True):
    print(f"sparsity {s:.2f}: D = {d.round(2).tolist()}, total {d.sum():.2f}")

# %%
# Dense: two dimensions' worth
# ----------------------------
# With no sparsity, the 5 features together get about 2 dimensions (the total
# :math:`\sum_i D_i` is :math:`m`). With equal importances there is no favourite, so
# the capacity is shared unevenly rather than split as one dimension each for two.
assert 1.9 < D[0].sum() < 2.05
assert D[0].max() < 0.9

# %%
# Sparsity 0.7: antipodal pairs
# -----------------------------
# Four features sit in two antipodal pairs, :math:`D = 1/2` each, and the fifth is
# dropped.
assert np.allclose(np.sort(D[1])[1:], 0.5, atol=0.03) and D[1].min() < 0.01

# %%
# Sparser: a pentagon
# -------------------
# From sparsity 0.9 every feature is kept, at :math:`D = 2/5`, on the vertices of a
# regular pentagon: consecutive directions are 72 degrees apart.
for w, d in zip(W[2:], D[2:], strict=True):
    angles = np.sort(np.degrees(np.arctan2(w[:, 1], w[:, 0])))
    gaps = np.diff(np.append(angles, angles[0] + 360))
    assert np.allclose(d, 0.4, atol=0.02)
    assert np.allclose(gaps, 72, atol=4)

# %%
# Twenty features in five dimensions
# ----------------------------------
# With importance decaying as :math:`0.9^i`, the wide model at sparsity 0.9 represents
# the 13 most important features in 5 dimensions and ignores the rest.
wide = unpack(arrays, "wide").W.data
norms = np.linalg.norm(wide, axis=1)
kept = int((norms > 0.5).sum())
total = feature_dimensionality(wide).sum()
print(f"wide model: {kept} of 20 features represented, total D {total:.2f}")
assert kept > 2 * wide.shape[1] and np.all(norms[:kept] > 0.5)
assert abs(total - wide.shape[1]) < 0.1

# %%
# Plots
# -----
fig, axes = plt.subplots(1, 6, figsize=(16, 3.2))
for ax, w, s in zip(axes[:5], W, sparsity, strict=True):
    plot_feature_geometry(w.T, ax)
    ax.set_title(f"sparsity {s:.2f}")
plot_bars(norms, [str(i) for i in range(20)], axes[5], title="wide: feature norms")
axes[5].tick_params(axis="x", labelsize=5)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Train a fresh :func:`~generativeaikit.interpretability.train_toy_model` of 5 features in
# 2 dimensions at sparsity 0.9 for 1000 steps. Does it already find the pentagon?
#
# A worked solution is in :doc:`/exercises/interpretability`.
