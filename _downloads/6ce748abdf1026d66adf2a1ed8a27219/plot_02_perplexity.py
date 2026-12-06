r"""
Perplexity (1977)
=================

Jelinek, Mercer, Bahl and Baker proposed perplexity as the measure of a
speech recogniser's language model: the exponentiated cross-entropy on
held-out text,

.. math::

   \mathrm{PPL} = \exp\Big(-\frac1N \sum_{t=1}^{N} \log P(x_t \mid x_{<t})\Big),

the effective number of equally likely choices per token. Lower is better,
and a uniform model over :math:`V` symbols scores exactly :math:`V`.

Fit interpolated character n-gram models of growing order on Shakespeare
and measure perplexity on the held-out plays.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
train = generativeaikit.datasets.shakespeare("train")
val = generativeaikit.datasets.shakespeare("val")[:20000]
vocab = "".join(sorted(set(train + val)))

# %%
# Train and held-out perplexity
# -----------------------------
# Training perplexity keeps falling with order; held-out perplexity turns
# back up once long contexts are too rare to estimate.

orders = np.arange(1, 9)
train_ppl, val_ppl = [], []
for n in orders:
    model = ev.fit_char_ngram(train, int(n), vocab)
    train_ppl.append(ev.perplexity(ev.char_log_probs(model, train[:20000])))
    val_ppl.append(ev.perplexity(ev.char_log_probs(model, val)))
    print(f"order {n}: train {train_ppl[-1]:6.2f}  val {val_ppl[-1]:6.2f}")
best = int(orders[np.argmin(val_ppl)])
assert np.all(np.diff(train_ppl) < 0) and 3 < best < 8

# %%
# An independent check
# --------------------
# A uniform model has perplexity :math:`V`, and perplexity is
# :math:`2^{\text{bits per character}}`.

V = len(vocab)
assert abs(ev.perplexity(np.full(100, -np.log(V))) - V) < 1e-9
lp = ev.char_log_probs(ev.fit_char_ngram(train, best, vocab), val)
assert abs(2 ** ev.bits_per_character(lp) - ev.perplexity(lp)) < 1e-9

fig, ax = plt.subplots(figsize=(6, 3.5))
plots.plot_curves(orders, {"train": np.array(train_ppl), "held out": np.array(val_ppl)}, ax=ax)
ax.set(xlabel="n-gram order", ylabel="perplexity per character", yscale="log")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Perplexities are only comparable with the same tokenization. Fit a word
# unigram model on the training text and convert its word-level perplexity
# to a per-character perplexity that can sit on this plot.
#
# A worked solution is in :doc:`/exercises/evaluation`.
