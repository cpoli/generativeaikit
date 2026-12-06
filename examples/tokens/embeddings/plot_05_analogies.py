r"""
Linear regularities and analogies (2013)
========================================

Mikolov, Yih and Zweig noticed that relations show up as roughly constant
offsets between word vectors, so "a is to b as c is to ?" can be answered
by vector arithmetic (3CosAdd),

.. math::

   d^\star = \arg\max_{d \notin \{a, b, c\}}
   \cos(d, b) - \cos(d, a) + \cos(d, c).

The famous example is king - man + woman ≈ queen. Tiny vectors from one
corpus rarely put the answer first, so this example reports the rank of the
right answer and compares it with random vectors.

Score a few kinship and pronoun analogies on PPMI and skip-gram vectors.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.utils.text import word_tokens

tk = generativeaikit.tokens
tokens = word_tokens(generativeaikit.datasets.shakespeare())
vocab = tk.build_vocab(tokens, min_count=5, max_size=3000)
rng = np.random.default_rng(0)

# %%
# Rank of the right answer
# ------------------------
# With 2702 candidates, a random guess has median rank about 1350.

questions = [
    ("king", "queen", "man", "woman"),
    ("he", "his", "she", "her"),
    ("he", "him", "she", "her"),
    ("lord", "lady", "sir", "madam"),
    ("brother", "sister", "son", "daughter"),
    ("king", "queen", "lord", "lady"),
]
methods = {
    "PPMI": tk.ppmi_embeddings(tokens, vocab, window=2),
    "skip-gram": tk.train_word2vec(tokens, vocab, dim=24, seed=0),
    "random": tk.Embeddings(vocab.words, rng.standard_normal((len(vocab), 24))),
}
ranks = {m: [tk.analogy_rank(e, *q) for q in questions] for m, e in methods.items()}
for m, r in ranks.items():
    print(f"{m:10s}", r, f"median {np.median(r):.0f}")
assert np.median(ranks["PPMI"]) < 50 and np.median(ranks["skip-gram"]) < 300
assert np.median(ranks["random"]) > 300
print("king - man + woman:", tk.analogy(methods["PPMI"], "man", "king", "woman", k=5))

fig, ax = plt.subplots(figsize=(6, 3.5))
x = np.arange(len(questions))
for k, (m, r) in enumerate(ranks.items()):
    ax.bar(x + (k - 1) * 0.27, r, width=0.27, label=m)
ax.set_yscale("log")
ax.set_xticks(x, [f"{a}:{b}::{c}:{d}" for a, b, c, d in questions], rotation=30, ha="right")
ax.set_ylabel("rank of the answer (1 = best)")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Replace 3CosAdd with Levy and Goldberg's 3CosMul,
# :math:`\cos(d,b)\cos(d,c) / (\cos(d,a) + \varepsilon)` on cosines shifted
# to :math:`[0, 1]`. Do the ranks improve?
#
# A worked solution is in :doc:`/exercises/tokens`.
