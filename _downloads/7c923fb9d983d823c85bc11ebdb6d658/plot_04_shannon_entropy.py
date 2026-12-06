r"""
Shannon's entropy of printed English (1951)
===========================================

In *Prediction and Entropy of Printed English* Shannon estimated the entropy
of English two ways. The n-gram entropies :math:`F_N` fall as more context is
used. A human subject guessing each letter of a text gives a sequence of
guess ranks, and the rank frequencies bound the entropy from above and
below; Shannon put English at about one bit per letter.

Compute :math:`F_N` for Shakespeare's letters and replace the human guesser
with a Kneser-Ney 6-gram that ranks every letter.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.ngrams.utils import text
from generativeaikit.ngrams.visualizers import plots

ng = generativeaikit.ngrams
train = text.encode_letters(text.letters(generativeaikit.datasets.shakespeare("train")))
val = text.encode_letters(text.letters(generativeaikit.datasets.shakespeare("val")))[:20_000]

# %%
# N-gram entropies
# ----------------
# :math:`F_N` is the conditional entropy of a letter given the ``N - 1``
# before it, measured on the training letters. Past a few letters of context
# the empirical estimate drops quickly because most long contexts are seen
# only once.

F = ng.ngram_entropies(train, 27, 6)
print("F_N:", F.round(3))
assert abs(F[0] - np.log2(27)) < 1e-12
assert np.all(np.diff(F) < 0)

# %%
# Guessing bounds
# ---------------
# The model ranks the 27 letters at each validation position; the true
# letter's rank plays the role of the subject's number of guesses.

model = ng.kneser_ney(train, 27, 6)
ranks = ng.prediction_ranks(model, val)
bounds = ng.shannon_bounds(ranks, 27)
print(f"first guess right {bounds.rank_frequencies[0]:.1%}")
print(f"{bounds.lower:.2f} <= H <= {bounds.upper:.2f} bits per letter")
print(f"model cross-entropy {ng.cross_entropy(model, val):.2f} bits per letter")
assert bounds.lower < bounds.upper < F[2]

fig, ax = plt.subplots(figsize=(6, 3.5))
plots.plot_entropies(F, ax=ax, bounds=bounds)
ax.set_title("Entropy of Shakespeare's letters")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Shannon's bounds need the ranks to come from a good predictor. Recompute
# them with a bigram model instead of the 6-gram. How do the bounds move,
# and does the upper bound still lie above the 6-gram's cross-entropy?
#
# A worked solution is in :doc:`/exercises/ngrams`.
