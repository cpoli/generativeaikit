r"""
GloVe (2014)
============

Jeffrey Pennington, Richard Socher and Christopher Manning argued that
ratios of co-occurrence probabilities carry meaning, and fitted vectors
directly to the log counts by weighted least squares,

.. math::

   J = \sum_{i, j:\ X_{ij} > 0} f(X_{ij})
   \big(w_i^\top \tilde w_j + b_i + \tilde b_j - \log X_{ij}\big)^2,
   \qquad f(x) = \min\big(1, (x / x_{\max})^{\alpha}\big).

The weighting :math:`f` keeps rare pairs from dominating and caps frequent
ones; the word vector is :math:`w_i + \tilde w_i`. Training visits only the
non-zero cells of :math:`X`, once per epoch, with AdaGrad.

Fit GloVe to a harmonically weighted window-3 co-occurrence matrix.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.utils.text import word_tokens
from generativeaikit.tokens.visualizers import plots

tk = generativeaikit.tokens
tokens = word_tokens(generativeaikit.datasets.shakespeare())
vocab = tk.build_vocab(tokens, min_count=5, max_size=3000)

# %%
# Counts, then least squares
# --------------------------
# Shakespeare's counts are small, so :math:`x_{\max} = 10` instead of the
# paper's 100.

X = tk.cooccurrence(vocab.encode(tokens), len(vocab), window=3, harmonic=True)
print(f"{np.count_nonzero(X)} non-zero cells of {X.size}")
emb = tk.train_glove(X, vocab.words, dim=24, epochs=50, lr=0.1, x_max=10, seed=0)
print(f"loss {emb.losses[0]:.3f} -> {emb.losses[-1]:.3f}")
assert emb.losses[-1] < 0.5 * emb.losses[0]
rank = tk.analogy_rank(emb, "he", "his", "she", "her")
print(f"he : his :: she : her at rank {rank}")
assert rank == 1
for w in ["he", "king", "night"]:
    print(w, [n for n, _ in emb.nearest(w, 5)])

fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.5))
x = np.logspace(-1, 2.5, 100)
a1.semilogx(x, np.minimum(1, (x / 10) ** 0.75), color="#2563eb")
a1.set_xlabel(r"co-occurrence $X_{ij}$")
a1.set_ylabel(r"weight $f(X_{ij})$")
a1.set_title(r"$x_{\max} = 10,\ \alpha = 3/4$")
plots.plot_curves(np.arange(1, len(emb.losses) + 1), {"GloVe": emb.losses}, "epoch", "J", a2)
a2.set_yscale("log")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train without the weighting (:math:`f \equiv 1`, i.e. a very small
# ``x_max``) and with ``harmonic=False``. Which change hurts the analogy
# ranks more?
#
# A worked solution is in :doc:`/exercises/tokens`.
