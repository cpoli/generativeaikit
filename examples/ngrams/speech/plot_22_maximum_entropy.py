r"""
Maximum-entropy language models (1996)
======================================

An n-gram model conditions on one block of words; adding evidence means a longer
block and sparser counts. Berger and the Della Pietras, and Rosenfeld for
adaptive models, used any features :math:`f_i(h, w)` instead. Of all
distributions that give each feature its observed frequency, take the one with
the highest entropy. It has the form

.. math::

   P(w \mid h) = \frac{1}{Z(h)} \exp \sum_i \lambda_i f_i(h, w),

a softmax of a linear score. Here the features are pairs of letters at chosen
distances.
"""

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.ngrams.utils import text

ng = generativeaikit.ngrams
train = text.encode_letters(text.letters(generativeaikit.datasets.shakespeare("train")))
val = text.encode_letters(text.letters(generativeaikit.datasets.shakespeare("val")))
V = 27

# %%
# Matching the observed frequencies
# ---------------------------------
# Generalized iterative scaling nudges each weight by the log-ratio of observed
# to expected count. The loss falls at every round, and at the end the model
# reproduces how often "u" follows "q" and how often "t" comes two before "e".

model = ng.train_maxent(train, V, offsets=(1, 2), iterations=300)
assert np.all(np.diff(model.losses) <= 1e-12)
p = np.exp(model.log_probs(np.stack([train[1:-1], train[:-2]], 1)))
q, u, t, e = text.encode_letters("qute")
pairs = {"qu": (train[1:-1] == q, u), "t_e": (train[:-2] == t, e)}
for name, (on, w) in pairs.items():
    observed, expected = int((train[2:][on] == w).sum()), float(p[on, w].sum())
    print(f"{name:>3}: observed {observed}, expected under the model {expected:.1f}")
    assert np.isclose(observed, expected, rtol=0.02)

# %%
# Two weak clues instead of one sparse block
# ------------------------------------------
# The second clue, the letter two back, takes a fifth of a bit off the bigram
# with about 1,200 weights. A trigram, which sees the two letters *jointly*,
# does better still given 800,000 letters, but it needs about four times as many
# parameters.

bigram_features = ng.train_maxent(train, V, offsets=(1,), iterations=300)
trigram = ng.kneser_ney(train, V, 3)
size = {
    "features 1 back": bigram_features.n_features,
    "features 1, 2 back": model.n_features,
    "trigram counts": len(ng.count_ngrams(train, 3, V).tables[2].keys),
}
bits = {
    "features 1 back": ng.cross_entropy(bigram_features, val, start=2),
    "features 1, 2 back": ng.cross_entropy(model, val, start=2),
    "trigram counts": ng.cross_entropy(trigram, val, start=2),
}
for name in size:
    print(f"{name:>19}: {size[name]:>5} parameters, {bits[name]:.3f} bits per letter")
assert bits["features 1, 2 back"] < bits["features 1 back"] - 0.15
assert bits["trigram counts"] < bits["features 1, 2 back"]
assert size["trigram counts"] > 3.5 * size["features 1, 2 back"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].semilogx(np.arange(1, 301), model.losses / np.log(2), color="C3", label="1 and 2 back")
axes[0].semilogx(np.arange(1, 301), bigram_features.losses / np.log(2), color="C0", label="1 back")
axes[0].set_xlabel("scaling round")
axes[0].set_ylabel("training bits per letter")
axes[0].set_title("Iterative scaling never goes up")
axes[0].legend(title="features")
for (name, n), c in zip(size.items(), ("C0", "C3", "0.4"), strict=True):
    axes[1].plot(n, bits[name], "o", color=c, ms=8)
    axes[1].annotate(name, (n, bits[name]), xytext=(0, 9), textcoords="offset points", ha="center")
axes[1].set_xscale("log")
axes[1].set_xlim(250, 15_000)
axes[1].set_ylim(2.7, 3.5)
axes[1].set_xlabel("parameters")
axes[1].set_ylabel("validation bits per letter")
axes[1].set_title("Evidence added one feature at a time")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Nothing here keeps the weights small. Train on the first 2,000 letters only and
# score the validation text after 5, 20, 100 and 500 rounds. When should the
# scaling stop?
#
# A worked solution is in :doc:`/exercises/ngrams`.
