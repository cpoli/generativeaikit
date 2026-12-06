r"""
Masked autoencoder (2021)
=========================

He, Chen, Xie, Li, Dollár and Girshick cut an image into patches, hid a large random
fraction of them, and trained a transformer to reconstruct the hidden pixels. The
encoder sees only the visible patches; a small decoder receives their encodings plus a
shared *mask token* at every hidden position. The loss counts the hidden patches only:

.. math::

    \mathcal L = \frac{1}{|M|\,p^2} \sum_{i \in M} \|\hat x_i - x_i\|^2,
    \qquad |M| = \lfloor r N \rfloor,

with mask ratio :math:`r` (0.75 in the paper) of :math:`N` patches of
:math:`p \times p` pixels. A high ratio makes the task hard enough that the model must
use the image's structure rather than copy neighbours.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.visualizers import plot_curves, plot_image_grid
from generativeaikit.datasets import digits

# %%
# Patches and masks
# -----------------
# An 8x8 image becomes 16 patches of 2x2 pixels. Masking keeps a random subset of the
# patches, and the inverse permutation puts the decoder's tokens back in place.

data = digits(512, seed=0)
X, test = data.images[:448], data.images[448:]
patches = ae.patchify(X[:3], 2)
assert patches.shape == (3, 16, 4) and np.array_equal(ae.unpatchify(patches, 8), X[:3])
keep, restore, mask = ae.random_masking(3, 16, 0.75, np.random.default_rng(0))
print("kept patches per image:", keep.tolist())
assert np.all(mask.sum(axis=1) == 12)

# %%
# Training
# --------
# Every step draws fresh masks, so the model never sees the same puzzle twice. The
# baseline fills each hidden patch with the mean training image.

baseline = float(((test - X.mean(axis=0)) ** 2).mean())


def hidden_error(model, ratio):
    """Mean squared error on the hidden pixels of the test images."""
    filled, mask = model.reconstruct(test, ratio, seed=1)
    hidden = np.repeat(np.repeat(mask.reshape(-1, 4, 4), 2, axis=1), 2, axis=2)
    assert np.array_equal(filled[~hidden], test[~hidden])  # visible pixels are kept
    return float(((filled - test) ** 2)[hidden].mean()), filled, hidden


model = ae.MAE(8, 2, d_model=32, n_layers=1, decoder_dim=16, rng=0)
print(f"parameters {model.num_parameters():,}")
run = ae.train_mae(model, X, 1500, lr=3e-3, mask_ratio=0.75, seed=0)
error, filled, hidden = hidden_error(model, 0.75)
print(f"hidden-pixel error {error:.4f} vs mean image {baseline:.4f}")
assert error < 0.8 * baseline

# %%
# How much to hide
# ----------------
# A second model trained with only a quarter of the patches hidden. Each model is best
# at the ratio it was trained on: the easy task teaches local interpolation, which
# fails when large holes appear, while the paper's 0.75 forces a guess from the
# global shape.

easy = ae.MAE(8, 2, d_model=32, n_layers=1, decoder_dim=16, rng=0)
ae.train_mae(easy, X, 1500, lr=3e-3, mask_ratio=0.25, seed=0)
ratios = [0.25, 0.5, 0.75, 0.875]
table = {name: [hidden_error(m, r)[0] for r in ratios]
         for name, m in [("trained at 0.75", model), ("trained at 0.25", easy)]}  # fmt: skip
for name, errors in table.items():
    print(f"{name}: " + "  ".join(f"{r:.3f}->{e:.3f}" for r, e in zip(ratios, errors, strict=True)))
hard_row, easy_row = table["trained at 0.75"], table["trained at 0.25"]
assert easy_row[0] < hard_row[0] and hard_row[2] < easy_row[2]
assert int(np.argmin(hard_row)) == 2 and int(np.argmin(easy_row)) == 0

masked = np.where(hidden, np.nan, test)
fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
plot_curves({"MAE": (np.arange(len(run.losses)), run.losses)}, reference=baseline,
            reference_label="mean image", ylabel="hidden-pixel MSE", ax=axes[0])  # fmt: skip
for (name, errors), colour in zip(table.items(), ["#2563eb", "#dc2626"], strict=True):
    axes[1].plot(ratios, errors, "o-", color=colour, label=name)
axes[1].axhline(baseline, color="#94a3b8", linestyle="--", label="mean image")
axes[1].set(xlabel="mask ratio at test", ylabel="hidden-pixel MSE", title="train vs test ratio")
axes[1].legend()
grid = np.stack([test[:6], masked[:6], filled[:6]])
plot_image_grid(grid, title="original / masked / filled", ax=axes[2])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Use 4x4 patches (``MAE(8, 4, ...)``, four patches per image) at mask ratio 0.75.
# How many patches does the encoder see, and why does the error rise?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
