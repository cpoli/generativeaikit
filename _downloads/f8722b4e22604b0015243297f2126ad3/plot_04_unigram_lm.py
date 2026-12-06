r"""
Unigram language model and subword regularization (2018)
========================================================

Taku Kudo replaced BPE's greedy merges with a probabilistic model: each
piece :math:`x` has a probability :math:`p(x)`, a segmentation
:math:`\mathbf{x} = (x_1, \dots, x_m)` of a word has probability

.. math::

   P(\mathbf{x}) = \prod_{i=1}^{m} p(x_i),

and the vocabulary is trained by EM, pruning the pieces whose removal costs
the least likelihood. Because the model scores every segmentation, it can
also *sample* them, :math:`\mathbf{x} \sim P(\mathbf{x})^{\alpha}`, which Kudo
used as data augmentation: subword regularization.

Train a unigram tokenizer and sample segmentations of a word.
"""

# %%
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.visualizers import plots

tk = generativeaikit.tokens
rng = np.random.default_rng(0)
train = generativeaikit.datasets.shakespeare()[:100_000]

# %%
# The most likely segmentation
# ----------------------------
# Viterbi search over the lattice of pieces finds :math:`\arg\max P`.

uni = tk.train_unigram(train, 800)
line = "Now is the winter of our discontent"
print(uni.tokens(line))
assert tk.round_trips(uni, line)

fig, ax = plt.subplots(figsize=(8, 1.6))
plots.plot_segmentation(uni.tokens(line), ax)
ax.set_title("Unigram LM, 800 pieces (Viterbi)")
fig.tight_layout()

# %%
# Sampling segmentations
# ----------------------
# Lower :math:`\alpha` flattens the distribution; every sample still spells
# the word.

word = "discontent"
best = tuple(uni.segment(word))
alphas = [0.1, 0.3, 1.0, 3.0]
share = []
for a in alphas:
    samples = Counter(tuple(uni.sample(word, a, rng)) for _ in range(300))
    share.append(samples[best] / 300)
    assert all(uni.decode(list(s)) == word for s in samples)
top = Counter(tuple(uni.sample(word, 0.3, rng)) for _ in range(300)).most_common(4)
for s, n in top:
    print(n, [uni.pieces[i] for i in s])
assert share[-1] > share[0]

fig, ax = plt.subplots(figsize=(6, 3.5))
plots.plot_curves(alphas, {word: share}, r"$\alpha$", "share of samples that are Viterbi", ax)
ax.set_xscale("log")
ax.set_title("Subword regularization")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Check :meth:`~generativeaikit.tokens.systems.unigram.UnigramTokenizer.sample` against brute force:
# enumerate every segmentation of ``"thee"`` into vocabulary pieces, compute
# :math:`P(\mathbf{x})^\alpha` normalised, and compare with sample
# frequencies.
#
# A worked solution is in :doc:`/exercises/tokens`.
