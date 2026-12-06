r"""
Shannon's n-gram approximations to English (1948)
=================================================

In *A Mathematical Theory of Communication* Claude Shannon modelled a source
of text as a Markov process and showed a ladder of approximations to
English: random letters, letters with the right frequencies, then letters
and words drawn from bigram and trigram statistics. Each step looked more
like English, and each lowered the information per symbol.

Climb the same ladder with letter n-grams of Shakespeare and measure the
held-out perplexity of each rung.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.ngrams.utils import text
from generativeaikit.ngrams.visualizers import plots

ng = generativeaikit.ngrams
train = text.encode_letters(text.letters(generativeaikit.datasets.shakespeare("train")))
val = text.encode_letters(text.letters(generativeaikit.datasets.shakespeare("val")))[:50_000]
alphabet = " abcdefghijklmnopqrstuvwxyz"

# %%
# Approximations of increasing order
# ----------------------------------
# Order 0 is the uniform source; order ``n`` draws each letter given the
# ``n - 1`` before it. All models are scored on the same validation letters.

models = [ng.uniform(27)] + [ng.kneser_ney(train, 27, n) for n in range(1, 6)]
names = ["zero-order", "first-order", "digram", "trigram", "4-gram", "5-gram"]
pp = [ng.perplexity(m, val, start=4) for m in models]
for name, model, p in zip(names, models, pp, strict=True):
    sample = "".join(alphabet[i] for i in ng.generate(model, 70, seed=1948))
    print(f"{name:>11} pp {p:5.2f}: {sample}")
assert abs(pp[0] - 27) < 1e-9
assert np.all(np.diff(pp) < 0)

fig, ax = plt.subplots(figsize=(6, 3.5))
plots.plot_perplexities(names, pp, ax=ax, highlight="5-gram")
ax.set_xlabel("validation perplexity per letter")
ax.set_title("Shannon's approximations on Shakespeare")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Shannon's word-level approximations drew whole words. Build word bigram
# and trigram models with ``text.words`` and ``text.build_vocabulary`` and
# generate 20 words from each. How much longer do grammatical runs become?
#
# A worked solution is in :doc:`/exercises/ngrams`.
