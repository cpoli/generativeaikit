r"""
WordPiece (2012)
================

Mike Schuster and Kaisuke Nakajima needed a fixed vocabulary for Japanese
and Korean voice search, where words are not separated by spaces and the
character set is large. Their WordPiece model grows a vocabulary by merging
the pair of units that most increases the likelihood of the training data
under a unigram model, which amounts to the score

.. math::

   \operatorname{score}(a, b) = \frac{c(ab)}{c(a)\, c(b)},

instead of BPE's raw count :math:`c(ab)`. BERT later made the scheme famous
with its ``##`` continuation pieces and greedy longest-match encoding.

Train WordPiece and BPE vocabularies of the same size on Shakespeare and
compare what they merge first and how many tokens they need.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.visualizers import plots

tk = generativeaikit.tokens
train = generativeaikit.datasets.shakespeare()[:200_000]
val = generativeaikit.datasets.shakespeare("val")[:20_000]

# %%
# Likelihood score against frequency
# ----------------------------------
# Dividing by the parts' counts favours pairs whose parts rarely occur
# apart. On a small corpus that means rare pairs (a capital letter and a
# quotation mark, a name) win the first merges, while BPE starts with
# ``th`` and ``the``.

line = "Now is the winter of our discontent"
wp = tk.train_wordpiece(train, 1000)
n_base = sum(len(p.removeprefix("##")) == 1 for p in wp.vocab[1:]) + 1
bpe_base = tk.train_bpe(train, 0).n_base
bpe = tk.train_bpe(train, 1000 - bpe_base)
print("first WordPiece merges:", list(wp.vocab[n_base : n_base + 10]))
print("first BPE merges:      ", list(bpe.vocab[bpe.n_base : bpe.n_base + 10]))
unknown = wp.tokens(val).count("[UNK]")
print(f"{unknown} validation words become [UNK]")
assert bpe.vocab[bpe.n_base] == "th" and 0 < unknown < 20 and tk.round_trips(wp, line)

# %%
# Greedy longest match
# --------------------
# A word is cut by repeatedly taking the longest vocabulary piece; a word
# with no valid cut (a character never seen in that position) becomes
# ``[UNK]``, so unlike byte-level BPE the round trip is not always exact.

pieces = wp.tokens(line)
print(pieces)
assert "".join(p.removeprefix("##") for p in pieces) == line

fig, ax = plt.subplots(figsize=(8, 1.6))
plots.plot_segmentation(pieces, ax)
ax.set_title("WordPiece, 1000 pieces")
fig.tight_layout()

# %%
# Tokens at equal vocabulary size
# -------------------------------
# The likelihood score spends its budget on rare pieces, so at these small
# sizes WordPiece needs more validation tokens than BPE. BERT used 30k
# pieces trained on billions of words, where the difference shrinks.

sizes = [300, 1000, 2000, 4000]
n_wp = [len(tk.train_wordpiece(train, v).encode(val)) for v in sizes]
n_bpe = [len(tk.train_bpe(train, v - bpe_base).encode(val)) for v in sizes]
assert np.all(np.diff(n_wp) < 0) and all(a > b for a, b in zip(n_wp, n_bpe, strict=True))

fig, ax = plt.subplots(figsize=(6, 3.5))
plots.plot_curves(
    sizes, {"WordPiece": n_wp, "BPE": n_bpe}, "vocabulary size", "validation tokens", ax
)
ax.set_title(f"Tokens for {len(val)} validation characters")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Change the score to the raw pair count :math:`c(ab)` and retrain at size
# 1000. How close does the token count get to BPE's, and why is it not
# identical?
#
# A worked solution is in :doc:`/exercises/tokens`.
