r"""
Byte Latent Transformer patches (2024)
======================================

Artidoro Pagnoni and colleagues at Meta kept ByT5's bytes but grouped them
into variable-length *patches* decided by a small byte language model. A
new patch starts where the next byte is hard to predict, where its entropy

.. math::

   H(x_t) = -\sum_{v=0}^{255} p(v \mid x_{<t}) \log_2 p(v \mid x_{<t})

exceeds a global threshold :math:`\theta_g` (or rises by more than
:math:`\theta_r`). Predictable stretches, like the end of a word, share
one patch and so one step of the large latent model, which spends compute
where the information is. BLT matched Llama 3's tokenizer-based scaling at
8B parameters with fewer inference FLOPs.

Patch Shakespeare with a byte 4-gram model as the entropy model.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.visualizers import plots

tk = generativeaikit.tokens
train = generativeaikit.datasets.shakespeare().encode()
val = generativeaikit.datasets.shakespeare("val")[:20_000].encode()
entropy_model = tk.fit_byte_ngram(train, order=4)

# %%
# Patches follow the surprise
# ---------------------------
# Entropy is high at the start of a word and falls as the word is
# completed.

line = b"Now is the winter of our discontent"
patches = tk.entropy_patches(entropy_model, line, threshold=3.5)
print([p.decode() for p in patches.split(line)])
assert b"".join(patches.split(line)) == line
assert np.mean(patches.entropies[patches.starts[1:]]) > np.mean(patches.entropies)

fig, ax = plt.subplots(figsize=(8, 3.5))
plots.plot_patches(patches, line, threshold=3.5, ax=ax)
fig.tight_layout()

# %%
# The threshold sets the patch size
# ---------------------------------
# A higher threshold makes longer patches and fewer latent steps; compare
# with byte BPE, whose segments are fixed by the vocabulary.

thresholds = [0.5, 1.0, 2.0, 3.0, 4.0]
size = [len(val) / len(tk.entropy_patches(entropy_model, val, t).starts) for t in thresholds]
bpe_size = tk.bytes_per_token(
    tk.train_byte_bpe(train[:200_000].decode(errors="ignore"), 1000), val.decode()
)
print(f"mean patch bytes {np.round(size, 2)}; byte BPE (1000 merges) {bpe_size:.2f}")
assert np.all(np.diff(size) > 0) and size[0] < bpe_size < size[-1]

fig, ax = plt.subplots(figsize=(6, 3.5))
plots.plot_curves(
    thresholds, {"entropy patches": size}, "global threshold (bits)", "bytes per patch", ax
)
ax.axhline(bpe_size, color="#94a3b8", ls="--", label="byte BPE, 1000 merges")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Use the relative rule (``relative=True``) and pick :math:`\theta_r` so the
# mean patch size matches the global rule at 3.5 bits. Which rule keeps
# whole words together more often?
#
# A worked solution is in :doc:`/exercises/tokens`.
