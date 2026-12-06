r"""
Hierarchical Pitman-Yor language models (2006)
==============================================

Yee Whye Teh showed that interpolated Kneser-Ney is an approximation to a
Bayesian model. Each context's next-word distribution :math:`G_h` is drawn
from a Pitman-Yor process whose base measure is the distribution of the
shorter context,

.. math::

   G_h \sim \mathrm{PY}(d_{|h|}, \theta_{|h|}, G_{h'}),

and in the Chinese restaurant representation a word is predicted from the
customers and tables of every level:

.. math::

   P(w \mid h) = \frac{c_{hw} - d\, t_{hw}}{\theta + c_{h}}
   + \frac{\theta + d\, t_{h}}{\theta + c_{h}}\, P(w \mid h').

With one table per word type this is interpolated KN; Gibbs sampling of
the seating and of :math:`d, \theta` does slightly better.

Fit a trigram HPYLM by Gibbs sampling on 60,000 words of Shakespeare.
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
train = vocab.encode(words)[:60_000]
val = vocab.encode(text.words(generativeaikit.datasets.shakespeare("val")))
V = len(vocab)

# %%
# Gibbs sampling
# --------------
# Every sweep removes each word from its restaurants and seats it again;
# the discounts and strengths are resampled with Teh's auxiliary variables.

result = ng.hpylm(train, V, 3, sweeps=3, seed=2006)
print("discounts per order:", result.discounts[-1].round(3))
print("strengths per order:", result.strengths[-1].round(2))
# Longer contexts are discounted more, as Kneser-Ney's fitted discounts are.
assert np.all(np.diff(result.discounts[-1]) > 0)

# %%
# Against Kneser-Ney
# ------------------

pp = {
    "interpolated KN": ng.perplexity(ng.kneser_ney(train, V, 3, modified=False), val),
    "modified KN": ng.perplexity(ng.kneser_ney(train, V, 3), val),
    "HPYLM": ng.perplexity(result.model, val),
}
for name, p in pp.items():
    print(f"{name:>16}: {p:.1f}")
assert pp["HPYLM"] < pp["modified KN"] < pp["interpolated KN"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_hyperparameters(result, ax=axes[0])
axes[0].set_title("Discounts during Gibbs sampling")
plots.plot_perplexities(list(pp), list(pp.values()), ax=axes[1], highlight="HPYLM")
axes[1].set_xlim(150, None)
axes[1].set_xlabel("validation perplexity")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Teh's model reduces to interpolated KN when every word type sits at one
# table. Compare the final total in ``result.tables`` with the number of
# distinct 1-, 2- and 3-grams in the training data. How many word types sit
# at more than one table?
#
# A worked solution is in :doc:`/exercises/ngrams`.
