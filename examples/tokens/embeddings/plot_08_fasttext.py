r"""
fastText subword vectors (2017)
===============================

Piotr Bojanowski, Edouard Grave, Armand Joulin and Tomas Mikolov represented
a word as the sum of vectors for its character n-grams, with ``<`` and ``>``
marking the word boundary,

.. math::

   v_w = \sum_{g \in G(w)} z_g, \qquad
   G(\text{where}) = \{\text{<wh}, \text{whe}, \dots, \text{ere>}, \text{<where>}\},

trained with the same skip-gram negative-sampling loss as word2vec. Words
that share pieces share parameters, so rare and unseen words still get
vectors: an advantage for morphologically rich languages and for
Shakespeare's spelling.

Train fastText with hashed 3-6-grams and query words it never saw.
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
# Vectors for unseen words
# ------------------------
# 1500 hashed n-gram buckets and the word rows, 20 dimensions. A larger
# learning rate than word2vec's: the n-gram rows are shared, so each gets
# a summed, smaller gradient.

ft = tk.train_fasttext(tokens, vocab, dim=20, epochs=2, lr=0.25, seed=0)
print(f"loss {ft.losses[0]:.3f} -> {ft.losses[-1]:.3f}")
assert ft.losses[-1] < ft.losses[0]
emb = ft.embeddings()
print("king", [n for n, _ in emb.nearest("king", 5)])

unseen = ["kingliest", "unloving", "sweetness", "murderously"]
seen = set(vocab.words)
for w in unseen:
    assert w not in seen
    v = ft.vector(w)
    cos = emb.unit() @ (v / np.linalg.norm(v))
    print(w, [emb.words[i] for i in np.argsort(-cos)[:5]])
# Neighbours share n-grams: ``loving`` for ``unloving``, ``-ness`` words
# for ``sweetness``.
v = ft.vector("unloving")
cos = emb.unit() @ (v / np.linalg.norm(v))
assert cos[emb.index("loving")] > np.quantile(cos, 0.99)

fig, ax = plt.subplots(figsize=(6, 4.5))
words = ["king", "kings", "kingdom", "love", "loves", "loving", "sweet", "sweetly", "night", "day"]
plots.plot_embedding_map(emb, [w for w in words if w in seen], ax)
ax.set_title("fastText: shared n-grams pull word families together")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Retrain with ``n_min=n_max=3`` and with ``buckets=200``. Which change
# hurts the neighbours of ``"unloving"`` more, and why do hash collisions
# matter more when buckets are few?
#
# A worked solution is in :doc:`/exercises/tokens`.
