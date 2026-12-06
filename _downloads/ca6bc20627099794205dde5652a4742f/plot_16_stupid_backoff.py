r"""
Stupid backoff (2007)
=====================

Thorsten Brants and colleagues at Google trained 5-gram models on up to two
trillion words. Normalized smoothing was too costly at that scale, so they
used a score that is not a probability at all:

.. math::

   S(w \mid h) = \begin{cases} \dfrac{c(hw)}{c(h)} & c(hw) > 0, \\
   0.4\, S(w \mid h') & \text{otherwise.} \end{cases}

It needs only raw counts, is trivial to distribute, and as the data grows
its translation quality caught up with Kneser-Ney.

Measure how far the scores are from a distribution, and how the gap to
Kneser-Ney behaves as the training data grows.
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
# Scores, not probabilities
# -------------------------
# Summed over the vocabulary, the scores of a seen context exceed one and
# those of an unseen context fall short of it, so the perplexity of the raw
# scores means little. Renormalizing them over the vocabulary, at 2000
# random positions, gives a fair number.

sb = ng.stupid_backoff(train, V, 3)
h = vocab.encode(["my", "lord"])
total = sb.prob(np.repeat(h[None], V, 0), np.arange(V)).sum()
unseen = vocab.encode(["lord", "my"])
short = sb.prob(np.repeat(unseen[None], V, 0), np.arange(V)).sum()
raw = ng.perplexity(sb, val)
fair = ng.normalized_perplexity(sb, val, seed=2007)
print(f"sum of scores after 'my lord': {total:.3f}, after 'lord my': {short:.3f}")
print(f"raw perplexity {raw:.1f}, renormalized {fair:.1f}")
assert total > 1 > short

# %%
# The gap to Kneser-Ney against data size
# ---------------------------------------
# Every method of this gallery at three training sizes, plus the
# renormalized stupid-backoff perplexity. On 200,000 words stupid backoff is
# far behind; the ratio to modified Kneser-Ney starts to fall with the full
# training set, but Brants et al. needed billions of words to close the gap.

fractions = (0.1, 0.3, 1.0)
cmp = ng.compare_smoothing(train, val, V, 3, fractions=fractions)
stupid = []
for f in fractions:
    part = train[: int(len(train) * f)]
    stupid.append(ng.normalized_perplexity(ng.stupid_backoff(part, V, 3), val, seed=2007))
kn = cmp.perplexity[cmp.methods.index("modified Kneser-Ney")]
ratio = np.array(stupid) / kn
print("stupid backoff / modified KN:", ratio.round(3))
assert np.all(ratio > 1) and ratio[-1] < ratio[0]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_smoothing_comparison(cmp, ax=axes[0])
axes[0].loglog(cmp.train_sizes, stupid, "k--", marker="o", label="stupid backoff")
axes[0].legend(fontsize=7)
axes[0].set_title("Trigram perplexity on validation")
plots.plot_perplexities(
    ["stupid backoff (raw)", "stupid backoff (renormalized)", "modified KN"],
    [raw, fair, kn[-1]],
    ax=axes[1],
    highlight="stupid backoff (raw)",
)
axes[1].set_xlabel("validation perplexity")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Brants et al. fixed the backoff factor at 0.4 without tuning. Sweep
# ``alpha`` from 0.1 to 0.9 and plot the renormalized perplexity. Is 0.4
# close to the best value on Shakespeare?
#
# A worked solution is in :doc:`/exercises/ngrams`.
