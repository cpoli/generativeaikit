r"""
Kuhn and De Mori's cache language model (1990)
==============================================

An n-gram model forgets everything older than :math:`n - 1` words. Yet a name
or a rare word, used once, is likely to be used again within the page. Kuhn and De
Mori mixed the n-gram model with the word frequencies of the recent past:

.. math::

   P(w_t \mid w_1 \dots w_{t-1}) = (1 - \lambda)\,P_{\text{n-gram}}(w_t \mid h_t)
   + \lambda\,\frac{c_K(w_t)}{K},

where :math:`c_K` counts the last :math:`K` words. The model adapts to the text
in front of it without any training.
"""

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.ngrams.utils import text

ng = generativeaikit.ngrams
words = text.words(generativeaikit.datasets.shakespeare("train"))
vocab = text.build_vocabulary(words, min_count=2)
train = vocab.encode(words)
val = vocab.encode(text.words(generativeaikit.datasets.shakespeare("val")))
V = len(vocab)

# %%
# Words come in bursts
# --------------------
# Take the words of middling frequency and ask how often one returns a given
# distance after it was used. Just after a use it is many times more likely than
# its overall frequency says, and the effect fades over hundreds of words.

count = np.bincount(train, minlength=V)
middling = np.flatnonzero((count >= 10) & (count <= 100))
on = np.isin(train, middling)
distances = np.unique(np.logspace(0.7, 3.7, 16).astype(int))
base = (count[middling] / len(train) * count[middling]).sum() / count[middling].sum()
boost = np.array([np.mean(train[d:][on[:-d]] == train[:-d][on[:-d]]) for d in distances]) / base
print(f"{distances[2]} words after a use: {boost[2]:.0f} times the usual rate")
print(f"{distances[-1]} words after a use: {boost[-1]:.1f} times")
assert boost[2] > 10
assert boost[-1] < boost[2] / 3

# %%
# Adding the cache
# ----------------
# A cache of 200 words with :math:`\lambda = 0.2` cuts the perplexity of the best
# trigram on this page by an eighth.

trigram = ng.kneser_ney(train, V, 3)


def perplexity(size, weight):
    p = ng.cache_probabilities(trigram, val, size, weight, start=2)
    return float(np.exp(-np.log(p).mean()))


plain = ng.perplexity(trigram, val)
assert np.isclose(perplexity(200, 0.0), plain, rtol=1e-6)
weights = np.linspace(0, 0.5, 11)
curves = {K: [perplexity(K, float(w)) for w in weights] for K in (50, 200, 4000)}
with_cache = perplexity(200, 0.2)
print(f"modified Kneser-Ney trigram: {plain:.1f}, with the cache: {with_cache:.1f}")
assert with_cache < 0.88 * plain

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].loglog(distances, boost, "o-", color="C3")
axes[0].axhline(1, color="0.5", ls="--", lw=1)
axes[0].set_xlabel("words since it was used")
axes[0].set_ylabel("chance of the word / its usual rate")
axes[0].set_title("A word used once is soon used again")
for (K, pp), c in zip(curves.items(), ("C0", "C3", "0.5"), strict=True):
    axes[1].plot(weights, pp, ".-", color=c, label=f"last {K} words")
axes[1].set_xlabel(r"cache weight $\lambda$")
axes[1].set_ylabel("validation perplexity")
axes[1].set_title("Trigram with a cache")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Cut the validation text into blocks of 20 words and shuffle the blocks. The
# trigram suffers only at the seams. What happens to the gain from the cache, and why?
#
# A worked solution is in :doc:`/exercises/ngrams`.
