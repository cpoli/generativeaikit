r"""
Katz backoff (1987)
===================

Slava Katz discounted the counts of rare n-grams with Good-Turing and gave
the freed mass to the lower-order model, but only for words never seen
after the context:

.. math::

   P(w \mid h) = \begin{cases} d_{c(hw)}\, \dfrac{c(hw)}{c(h)} & c(hw) > 0, \\
   \alpha(h)\, P(w \mid h') & \text{otherwise,} \end{cases}

with :math:`\alpha(h)` chosen so the probabilities sum to one. Counts above
a threshold :math:`k` (Katz used 5) are trusted as they are.

Score Katz trigrams on Shakespeare and vary the threshold.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.ngrams.utils import text
from generativeaikit.ngrams.visualizers import plots

ng = generativeaikit.ngrams
words = text.words(generativeaikit.datasets.shakespeare("train"))
vocab = text.build_vocabulary(words, min_count=2)
train = vocab.encode(words)
val = vocab.encode(text.words(generativeaikit.datasets.shakespeare("val")))
V = len(vocab)

# %%
# A proper distribution
# ---------------------
# The backoff weights make every context sum to one, seen or not.

model = ng.katz(train, V, 3)
contexts = np.array([[vocab.encode(["my"])[0], vocab.encode(["lord"])[0]], [0, 0]])
for h in contexts:
    p = model.prob(np.repeat(h[None], V, 0), np.arange(V))
    assert abs(p.sum() - 1) < 1e-9
    print(" ".join(vocab.decode(h.tolist())), "->", vocab.decode(np.argsort(-p)[:5].tolist()))

# %%
# The threshold k
# ---------------

ks = [1, 2, 3, 5, 8]
pp = [ng.perplexity(ng.katz(train, V, 3, k=k), val) for k in ks]
print("perplexity by k:", np.round(pp, 1))
# Discounting singletons alone is too crude; past k = 3 the choice hardly matters.
assert pp[0] > 1.1 * pp[3] and abs(pp[3] - pp[4]) < 0.02 * pp[3]

cmp = ng.compare_smoothing(train, val, V, 3, fractions=(0.1, 0.3, 1.0))
katz = cmp.methods.index("Katz")
assert np.all(cmp.perplexity[katz] < cmp.perplexity[cmp.methods.index("Good-Turing")])

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_perplexities([f"k = {k}" for k in ks], pp, ax=axes[0], highlight="k = 5")
axes[0].set_xlabel("validation perplexity")
axes[0].set_title("Katz trigrams by count threshold")
plots.plot_smoothing_comparison(cmp, ax=axes[1])
axes[1].set_title("Trigram perplexity on validation")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Katz backoff never mixes in the lower order for seen n-grams. Compare
# ``katz`` and ``jelinek_mercer`` on validation trigrams split into those
# seen and unseen in training. Which model wins on each part?
#
# A worked solution is in :doc:`/exercises/ngrams`.
