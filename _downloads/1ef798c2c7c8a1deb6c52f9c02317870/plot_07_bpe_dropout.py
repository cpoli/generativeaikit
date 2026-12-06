r"""
BPE-dropout (2020)
==================

BPE is deterministic: a word always gets the same segmentation, so a model
never sees how its pieces compose. Ivan Provilkov, Dmitrii Emelianenko and
Elena Voita kept the merge table but skipped each applicable merge with
probability :math:`p` at every step of encoding,

.. math::

   \Pr[\text{merge } (a, b) \text{ applied at a step}] = 1 - p,

so each training pass sees a different, valid segmentation, and :math:`p = 0`
recovers plain BPE at test time. On translation it beat both BPE and
Kudo's subword regularization while being simpler.

Encode one line many times with dropout.
"""

# %%
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.visualizers import plots

tk = generativeaikit.tokens
rng = np.random.default_rng(0)
bpe = tk.train_bpe(generativeaikit.datasets.shakespeare()[:200_000], 1500)
line = "Now is the winter of our discontent"

# %%
# Different segmentations, same text
# ----------------------------------

assert bpe.encode(line, dropout=0.0) == bpe.encode(line)
samples = [bpe.encode(line, dropout=0.1, rng=rng) for _ in range(200)]
assert all(bpe.decode(s) == line for s in samples)
print(len({tuple(s) for s in samples}), "distinct segmentations in 200 samples")

fig, axes = plt.subplots(3, 1, figsize=(8, 3.6))
for ax, ids in zip(axes, [bpe.encode(line), samples[0], samples[1]], strict=True):
    plots.plot_segmentation([bpe.vocab[i].removesuffix("</w>") for i in ids], ax)
axes[0].set_title("p = 0 (plain BPE), then two samples at p = 0.1", fontsize=9)
fig.tight_layout()

# %%
# Length grows with the dropout rate
# ----------------------------------
# At :math:`p = 1` no merge fires and the line is spelled in characters.

rates = [0.0, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0]
mean_len = [np.mean([len(bpe.encode(line, p, rng)) for _ in range(100)]) for p in rates]
distinct = [len(Counter(tuple(bpe.encode(line, p, rng)) for _ in range(100))) for p in rates]
assert np.all(np.diff(mean_len) >= 0) and mean_len[-1] == len(line)
assert distinct[0] == 1 == distinct[-1] and max(distinct) > 50

fig, ax = plt.subplots(figsize=(6, 3.5))
plots.plot_curves(rates, {"mean tokens": mean_len, "distinct / 100": distinct}, "dropout p", "", ax)
ax.set_title(f"{len(line)}-character line, 100 samples per rate")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The paper uses :math:`p = 0.1`. Estimate, for each merge in the table, how
# often it is applied in 1000 encodings of the validation text at
# :math:`p = 0.1`, and compare with :math:`p = 0`. Which merges lose most?
#
# A worked solution is in :doc:`/exercises/tokens`.
