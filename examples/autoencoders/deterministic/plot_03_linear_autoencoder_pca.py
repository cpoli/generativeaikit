r"""
A linear autoencoder learns the principal subspace (1988)
=========================================================

Bourlard and Kamp proved that a linear autoencoder trained on squared error gains
nothing from a nonlinear hidden layer and finds exactly the principal subspace of the
data. Baldi and Hornik (1989) showed the error surface has no other local minima.
By Eckart and Young the best rank-:math:`k` reconstruction error is

.. math::

    \min_{\operatorname{rank} M \le k} \tfrac1n \lVert X - M \rVert_F^2
    = \sum_{i > k} \lambda_i ,

the sum of the discarded covariance eigenvalues. The learned weights span the same
subspace as the top singular vectors, though they need not be orthogonal.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.utils.linalg import pca, principal_angles
from generativeaikit.autoencoders.visualizers import plot_curves, plot_directions

# %%
# Six dimensions, two dominant directions
# ---------------------------------------

rng = np.random.default_rng(0)
rotation = np.linalg.qr(rng.standard_normal((6, 6)))[0]
x = rng.standard_normal((400, 6)) * np.array([3, 2, 1, 0.5, 0.3, 0.1]) @ rotation + 1.0
model = ae.Autoencoder((6, 2), rng=0)
r = ae.train_autoencoder(model, x, 2000, lr=0.02, batch_size=64)

_, _, vt = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
decoder = model.decoder.layers[0].weight.data.T  # (6, 2) columns span the code space
angles = principal_angles(decoder, vt[:2].T)
discarded = np.linalg.eigvalsh(np.cov(x.T, bias=True))[:4].sum()
print(f"principal angles to the SVD subspace: {np.degrees(angles).round(2)} degrees")
print(f"final error {r.final_loss:.4f}, Eckart-Young bound {discarded:.4f}")
assert angles.max() < 0.05
assert discarded <= r.final_loss < discarded * 1.02

# %%
# In two dimensions
# -----------------
# A 2-1 linear autoencoder on a tilted Gaussian: its single decoder column lies on the
# first principal axis.

flat = rng.standard_normal((300, 2)) * [2.0, 0.5] @ np.array([[0.8, 0.6], [-0.6, 0.8]])
small = ae.Autoencoder((2, 1), rng=0)
ae.train_autoencoder(small, flat, 1000, lr=0.02, batch_size=64)
components, _, _ = pca(flat, 2)
assert principal_angles(small.decoder.layers[0].weight.data.T, components[:, :1])[0] < 0.05

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.8))
plot_curves({"linear AE": (np.arange(len(r.losses)), r.losses)}, reference=float(discarded),
            reference_label="Eckart-Young", ylabel="squared error", logx=True,
            ax=left)  # fmt: skip
left.set_yscale("log")
plot_directions(flat, small.decoder.layers[0].weight.data.T, components, ax=right)
right.set_title("decoder column against the principal axes")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that the 6-2 autoencoder's decoder columns are generally *not* orthogonal, and
# recover the principal directions themselves from the trained weights with one SVD.
#
# A worked solution is in :doc:`/exercises/autoencoders`.
