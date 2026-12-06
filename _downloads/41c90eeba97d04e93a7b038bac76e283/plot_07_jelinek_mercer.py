r"""
Jelinek-Mercer interpolation (1980)
===================================

Frederick Jelinek and Robert Mercer mixed models of every order,

.. math::

   P_n(w \mid h) = \lambda_n \frac{c(hw)}{c(h)} + (1 - \lambda_n)\, P_{n-1}(w \mid h'),

and fitted the weights :math:`\lambda_n` by expectation-maximization on
held-out data, which the counts never see. The deleted-interpolation idea
let IBM's speech recognizer use trigrams without being hurt by sparse ones.

Fit the weights on Shakespeare and watch EM converge.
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
counts, heldout = train[:-20_000], train[-20_000:]

# %%
# EM on held-out data
# -------------------
# Each EM step cannot lower the held-out likelihood. The validation
# perplexity, on text EM never saw, follows it down.

steps = [1, 2, 3, 5, 8, 13, 20]
models = [ng.jelinek_mercer(counts, heldout, V, 3, iterations=i) for i in steps]
held_pp = np.array([ng.perplexity(m, heldout) for m in models])
val_pp = np.array([ng.perplexity(m, val) for m in models])
assert np.all(np.diff(held_pp) < 1e-9)
lambdas = [1 - level.weights[0] for level in models[-1].levels]
print("lambda_1..3:", np.round(lambdas, 3))
print("validation perplexity by EM step:", val_pp.round(1))
# Longer contexts are sparser, so their relative frequencies earn less weight.
assert lambdas[0] > lambdas[1] > lambdas[2]

# %%
# Against the other methods
# -------------------------

cmp = ng.compare_smoothing(train, val, V, 3, fractions=(0.1, 0.3, 1.0))
jm = cmp.methods.index("Jelinek-Mercer")
gt = cmp.methods.index("Good-Turing")
print(f"Jelinek-Mercer {cmp.perplexity[jm, -1]:.1f} vs Good-Turing {cmp.perplexity[gt, -1]:.1f}")
assert np.all(cmp.perplexity[jm] < cmp.perplexity[gt])

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_curve(val_pp, ax=axes[0], label="validation", xlabel="EM step", ylabel="perplexity")
axes[0].set_xticks(range(len(steps)), [str(s) for s in steps])
axes[0].set_title("EM for the interpolation weights")
plots.plot_smoothing_comparison(cmp, ax=axes[1])
axes[1].set_title("Trigram perplexity on validation")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Jelinek and Mercer let :math:`\lambda` depend on how often the context was
# seen. Split the validation contexts by ``c(h)`` (once, 2-10 times, more)
# and compute, for each bucket, the share of the trigram's probability in
# the interpolated model. Is a single :math:`\lambda` a good compromise?
#
# A worked solution is in :doc:`/exercises/ngrams`.
