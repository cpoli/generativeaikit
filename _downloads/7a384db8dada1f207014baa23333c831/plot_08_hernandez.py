r"""
Scaling laws for transfer (2021)
================================

Hernandez and colleagues pretrained Transformers on English text, fine-tuned them on
Python code, and asked how many code tokens the pretraining was *worth*. If a model
fine-tuned on :math:`D_F` tokens reaches the loss that training from scratch reaches
with :math:`D_E` tokens, the effective data transferred is :math:`D_T = D_E - D_F`, and
across sizes and data they found

.. math::

   D_T = k\,D_F^{\alpha}\,N^{\beta}.

Here the source is Shakespeare and the target is the same text written backwards
(character order reversed), so the vocabulary is shared but every bigram changes.
Three sizes are each trained from scratch and fine-tuned from a pretrained model on
1k to 64k target tokens; the table is the ``transfer`` checkpoint.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.scaling.visualizers import plots

sc = generativeaikit.scaling
t = sc.checkpoint_table("transfer")
sizes, data = t["params"], t["data"]
scratch, tuned = t["scratch"], t["tuned"]

# %%
# Pretraining is worth data
# -------------------------
# From 4k target tokens on, every fine-tuned model beats its from-scratch twin. At 1k
# tokens the larger models are still unlearning the source and lose to scratch.

for n, s_row, t_row in zip(sizes, scratch, tuned, strict=True):
    gaps = " ".join(f"{g:+.3f}" for g in t_row - s_row)
    print(f"N = {n:>6.0f}: tuned - scratch = {gaps}")
assert np.all(tuned[:, 1:] < scratch[:, 1:])

# %%
# Effective data transferred
# --------------------------
# A pure power law :math:`L(D) = A D^{-\alpha}` through each scratch curve turns a
# fine-tuned loss into the scratch data :math:`D_E` that would match it.

D_T = np.empty_like(tuned)
for i in range(sizes.size):
    curve = sc.fit_power_law(data, scratch[i], irreducible=False)
    D_T[i] = sc.effective_data_transferred(data, tuned[i], curve)
multiplier = (data + D_T) / data
for n, row in zip(sizes, multiplier, strict=True):
    print(f"N = {n:>6.0f}: (D_F + D_T) / D_F = " + " ".join(f"{m:5.1f}" for m in row))
assert np.all(D_T[:, 1:] > 0)
assert np.all(multiplier[:, 1:3] > 2) and np.all(multiplier[:, 3] > 1)

ok = np.isfinite(D_T) & (D_T > 0)
DF, NN = np.meshgrid(data, sizes)
fit = sc.fit_transfer(DF[ok], NN[ok], D_T[ok])
k, alpha, beta = fit.coefficient, fit.alpha, fit.beta
print(f"fit on {ok.sum()} cells: k = {k:.3g}, alpha = {alpha:.2f}, beta = {beta:.2f}")
assert 0 < fit.alpha < 1.5

# %%
# Pretraining is worth two to eleven times the target data from 4k to 16k tokens, and
# the multiplier is largest for the smallest model. By 64k tokens the scratch models have
# nearly caught up and the multiplier falls back towards one. Hernandez found
# :math:`D_T` growing with :math:`N` (:math:`\beta \approx 0.38` for code); here the
# fitted :math:`\beta` is negative, plausibly because at 25k-57k parameters the larger models
# need more target data to unlearn the source order. Three sizes spanning one decade
# show the effective-data measurement, not the law's size exponent.

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
colours = ["#2563eb", "#16a34a", "#dc2626"]
for n, s_row, t_row, c in zip(sizes, scratch, tuned, colours, strict=True):
    ax1.semilogx(data, s_row, "o--", c=c, label=f"scratch N={n:.0f}")
    ax1.semilogx(data, t_row, "o-", c=c, label=f"tuned N={n:.0f}")
ax1.set(xlabel="target tokens D_F", ylabel="validation loss", title="reversed Shakespeare")
ax1.legend(fontsize=7)
for i, c in enumerate(colours):
    keep = ok[i]
    plots.plot_power_law(
        data[keep],
        D_T[i, keep],
        ax2,
        predict=lambda d, n=sizes[i]: fit.predict(d, n),
        label=f"N={sizes[i]:.0f}",
        colour=c,
        xlabel="D_F",
        ylabel="D_T",
        title="effective data transferred",
    )
ax2.legend(fontsize=7)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Which fine-tuned model is furthest ahead of scratch at 16k tokens, in nats and as a
# data multiplier :math:`(D_F + D_T)/D_F`?
#
# A worked solution is in :doc:`/exercises/scaling`.
