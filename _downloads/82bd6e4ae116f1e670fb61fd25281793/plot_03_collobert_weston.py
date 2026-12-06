r"""
Collobert and Weston's window ranker (2008)
===========================================

Ronan Collobert and Jason Weston trained word vectors as the first layer of
one network shared across NLP tasks. The unsupervised part needs no labels:
a small network :math:`f` scores a window of words, and a real window
:math:`s` must beat the same window with its centre word replaced by a
random word :math:`w`, by a margin,

.. math::

   \mathcal{L} = \sum_{s} \sum_{w} \max\big(0,\ 1 - f(s) + f(s^{w})\big).

The lookup table that feeds :math:`f` is trained by backpropagation, which
made "pre-trained word embeddings" a component in their own right.

Train the ranker on Shakespeare with hand-written gradients.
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
# Ranking real windows above corrupted ones
# -----------------------------------------
# A 5-word window, 24-dimensional vectors, a 32-unit hidden layer and 1500
# SGD steps.

emb = tk.train_cw(tokens, vocab, dim=24, width=5, hidden=32, steps=1500, seed=0)
first, last = emb.losses[:100].mean(), emb.losses[-100:].mean()
print(f"hinge loss {first:.3f} -> {last:.3f}")
assert last < 0.7 * first
for w in ["he", "my", "love"]:
    print(w, [n for n, _ in emb.nearest(w, 5)])

fig, ax = plt.subplots(figsize=(6, 3.5))
smooth = np.convolve(emb.losses, np.ones(50) / 50, mode="valid")
plots.plot_curves(np.arange(len(smooth)), {"hinge loss (50-step mean)": smooth}, "step", "loss", ax)
ax.set_title("Collobert-Weston ranking loss")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The ranker only needs the centre word to fit its context. Train with
# ``width=3`` and ``width=9``: which neighbours of ``"my"`` change, and
# which window gives the more syntactic neighbours?
#
# A worked solution is in :doc:`/exercises/tokens`.
