r"""
Perplexity (1977)
=================

Jelinek, Mercer, Bahl and Baker proposed perplexity as the measure of how
hard a speech recognition task is for a given language model: the
exponential of the cross-entropy on test text,

.. math::

   \mathrm{PP} = \exp\Bigl(-\frac{1}{T}\sum_t \ln P(w_t \mid h_t)\Bigr).

A perplexity of 100 means the model is as uncertain as if it chose uniformly
among 100 words at every step. It is still the headline number for language
models.

Score models of increasing order on held-out Shakespeare words, and see why
perplexity needs smoothing at all.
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
# Perplexity is a branching factor
# --------------------------------
# A uniform model scores exactly ``V``. Maximum likelihood gives some
# validation bigrams probability 0, so its perplexity is infinite.

assert abs(ng.perplexity(ng.uniform(V), val) - V) < 1e-6
ml = ng.maximum_likelihood(train, V, 2)
with np.errstate(divide="ignore"):
    assert np.isinf(ng.perplexity(ml, val))
print("unseen validation bigrams:", int(np.sum(np.isneginf(ng.log_probs(ml, val)))))

# %%
# Perplexity against order
# ------------------------
# All models are scored on the same tokens (``start=3``). Bits per word and
# perplexity carry the same information: ``PP = 2 ** H``.

names = ["uniform"] + [f"KN {n}-gram" for n in range(1, 5)]
models = [ng.uniform(V)] + [ng.kneser_ney(train, V, n) for n in range(1, 5)]
pp = np.array([ng.perplexity(m, val, start=3) for m in models])
for name, model, p in zip(names, models, pp, strict=True):
    h = ng.cross_entropy(model, val, start=3)
    print(f"{name:>10}: {h:5.2f} bits, perplexity {p:7.1f}")
    assert abs(2**h - p) < 1e-6 * p
assert pp[1] > pp[2] > pp[3]

fig, ax = plt.subplots(figsize=(6, 3.5))
plots.plot_perplexities(names, pp, ax=ax, highlight="KN 3-gram")
ax.set_xscale("log")
ax.set_xlabel("validation perplexity per word")
ax.set_title("Perplexity of word models on Shakespeare")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Perplexities are only comparable on the same vocabulary. Rebuild the
# vocabulary with ``min_count=5`` and recompute the trigram perplexity. Why
# does it fall, and what happened to the out-of-vocabulary words?
#
# A worked solution is in :doc:`/exercises/ngrams`.
