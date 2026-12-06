r"""
Subword units for open vocabularies (2016)
==========================================

Neural translation systems of 2015 had a fixed word list of about 50k
entries; everything else became ``<unk>``. Rico Sennrich, Barry Haddow and
Alexandra Birch reused Gage's compression loop on characters within words:
start from single characters (the last one marked ``</w>``), repeatedly
merge the most frequent adjacent pair

.. math::

   (a, b)^\ast = \arg\max_{(a, b)} \sum_{w} f(w)\, \#_{w}(a, b),

and stop after a chosen number of merges. Frequent words end up as single
tokens; rare and unseen words are spelled from smaller pieces, so nothing is
out of vocabulary.

Train BPE on Shakespeare and segment words it has never seen.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.utils.text import word_tokens
from generativeaikit.tokens.visualizers import plots

tk = generativeaikit.tokens
train = generativeaikit.datasets.shakespeare()[:200_000]
val = generativeaikit.datasets.shakespeare("val")[:20_000].replace("è", "e")

# %%
# Frequent words whole, rare words in pieces
# ------------------------------------------
# The marker lets ``"est</w>"`` (a word ending) be a different unit from
# ``"est"`` inside a word.

bpe = tk.train_bpe(train, 1500)
seen = set(word_tokens(train))
unseen = [w for w in dict.fromkeys(word_tokens(val)) if w not in seen and len(w) > 6][:6]
for w in ["the", "king", *unseen]:
    print(f"{w:>14} -> {bpe.tokens(w)}")
assert bpe.tokens("the") == ["the</w>"] and all(len(bpe.tokens(w)) > 1 for w in unseen)
assert tk.round_trips(bpe, val)

word_oov = np.mean([w not in seen for w in word_tokens(val)])
print(f"{word_oov:.1%} of validation words are unseen; BPE produces 0 unknowns")

fig, ax = plt.subplots(figsize=(8, 1.6))
plots.plot_segmentation(bpe.tokens(" ".join(unseen[:3])), ax)
ax.set_title("Unseen words spelled from learned pieces")
fig.tight_layout()

# %%
# The merge budget trades vocabulary for sequence length
# ------------------------------------------------------
# More merges, fewer tokens per validation word; the gains flatten once the
# common words are whole.

merges = [0, 100, 300, 1000, 3000]
words = len(word_tokens(val))
per_word = [len(tk.train_bpe(train, m).encode(val)) / words for m in merges]
assert np.all(np.diff(per_word) < 0)

fig, ax = plt.subplots(figsize=(6, 3.5))
plots.plot_curves(merges, {"BPE": per_word}, "merges", "tokens per word", ax)
ax.set_title("Sequence length against vocabulary")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train without the end-of-word marker (``end_of_word=""``). Which merges
# change, and does the number of validation tokens go up or down?
#
# A worked solution is in :doc:`/exercises/tokens`.
