r"""
Scaling laws for autoregressive generative modeling (2020)
==========================================================

Henighan and colleagues at OpenAI asked whether Kaplan's power laws were a fact about
English or about autoregressive models. They trained the same Transformers on images,
video, multimodal pairs and mathematics and found, for every modality,

.. math::

   L(N) = E + \left(\frac{N_0}{N}\right)^{\alpha_N},

with a different exponent and floor per modality. Here three corpora (Shakespeare
characters, 8x8 shape images read as pixel sequences, and written-out additions) train
the same four model sizes for the same number of steps; the ``modalities`` checkpoint
holds the losses. With four sizes the floor is not identifiable, so we fit pure power
laws and compare exponents.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.scaling.visualizers import plots

sc = generativeaikit.scaling
t = sc.checkpoint_table("modalities")
names = ("text", "image", "math")
fits = {m: sc.fit_power_law(t[f"{m}_params"], t[f"{m}_loss"], irreducible=False) for m in names}

# %%
# One form, three exponents
# -------------------------
# Every modality improves with size along a straight line on log-log axes; the slopes
# differ, as do the losses, because the entropy of each corpus differs.

for m, f in fits.items():
    print(f"{m:>5}: L = {f.A:.2f} N^-{f.alpha:.3f}  (rmse in log L {f.rmse:.3f})")
    assert np.all(np.diff(t[f"{m}_loss"]) < 0)
    assert f.rmse < 0.03 and 0.02 < f.alpha < 0.2
alphas = [fits[m].alpha for m in names]
assert np.max(alphas) / np.min(alphas) > 1.3

fig, ax = plt.subplots(figsize=(6, 4))
for m, colour in zip(names, ("#2563eb", "#dc2626", "#16a34a"), strict=True):
    plots.plot_power_law(
        t[f"{m}_params"],
        t[f"{m}_loss"],
        ax,
        predict=fits[m].predict,
        label=f"{m}: alpha = {fits[m].alpha:.3f}",
        colour=colour,
        xlabel="non-embedding parameters N",
        title="same models, three corpora",
    )
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The image corpus has 9 symbols and the text corpus 84. Divide each loss by
# :math:`\log` of the vocabulary size and refit. Does the ordering of the exponents
# change? Why or why not?
#
# A worked solution is in :doc:`/exercises/scaling`.
