r"""
VQGAN (2020)
============

Patrick Esser, Robin Rombach and Björn Ommer combined a vector-quantized
autoencoder with an adversarial loss. The encoder output :math:`\hat z` at
each position is replaced by its nearest codebook entry,

.. math::

   z_q = e_k, \quad k = \arg\min_j \|\hat z - e_j\|, \qquad
   \mathcal{L} = \|x - \hat x\|_1 + \|\mathrm{sg}[\hat z] - z_q\|^2
   + \beta \|\hat z - \mathrm{sg}[z_q]\|^2 + \lambda \, \mathcal{L}_{\text{GAN}},

with gradients passed straight through the quantizer. A patch discriminator
makes the decoder produce sharp, locally realistic detail instead of the blur
a pixel loss rewards, so the codebook can stay small and coarse. The grid of
codes then becomes a short sequence for an autoregressive transformer (that
second stage belongs to the ``multimodal`` domain).

Check the quantizer, then train on 8x8 digits with and without the GAN term.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import datasets
from generativeaikit.adversarial.visualizers import plots

# %%
# Nearest codes
# -------------
# Independent check against a brute-force loop.

rng = np.random.default_rng(0)
z, codebook = rng.normal(size=(50, 4)), rng.normal(size=(16, 4))
brute = [int(np.argmin([np.linalg.norm(row - c) for c in codebook])) for row in z]
assert adv.nearest_codes(z, codebook).tolist() == brute

# %%
# Training
# --------
# 800 steps each; the encoder halves the resolution, so each 8x8 digit
# becomes a 4x4 grid of codes from a codebook of 16. GAN training is noisy,
# so each setting is run with three seeds.

data = datasets.digits(1024, 8, seed=0)
X = data.images[:, None]
runs, blur = {}, {0.0: [], 0.1: []}
for w in blur:
    for seed in range(3):
        run = adv.train_vqgan(X, steps=800, width=16, adversarial_weight=w, seed=seed)
        runs.setdefault(w, run)
        used = int((run.codebook_usage > 0).sum())
        blur[w].append(float(np.minimum(run.outputs, 1 - run.outputs).clip(0).mean()))
        print(f"GAN weight {w}, seed {seed}: L1 {run.reconstruction[-50:].mean():.3f}, "
              f"{used}/16 codes used, blur {blur[w][-1]:.3f}")  # fmt: skip
        assert run.reconstruction[-50:].mean() < 0.3 * run.reconstruction[:10].mean()
        assert used >= 4
        assert int(run.codebook_usage.sum()) == 16 * 4 * 4
assert np.mean(blur[0.1]) < np.mean(blur[0.0])

# %%
# The "blur" column is the mean distance of each output pixel from the
# nearer of 0 and 1; the digits are binary, so 0 is perfectly sharp. The
# adversarial term lowers the average blur, though not for every seed. It does
# not reliably change the L1 error, which the pixel loss already targets. The
# figure shows seed 0.

fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
plots.plot_image_grid(X[:16], columns=4, ax=axes[0])
axes[0].set_title("inputs")
plots.plot_image_grid(runs[0.1].outputs, columns=4, ax=axes[1])
axes[1].set_title("VQGAN reconstructions")
plots.plot_curves(
    {f"GAN weight {w}": r.reconstruction for w, r in runs.items()}, smooth=20, ax=axes[2]
)
axes[2].set_ylabel("L1")
plots.plot_codebook_usage(runs[0.1].codebook_usage, ax=axes[3])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Shrink the codebook to 4 codes and grow it to 64. How do the reconstruction
# error and the number of used codes change?
#
# A worked solution is in :doc:`/exercises/adversarial`.
