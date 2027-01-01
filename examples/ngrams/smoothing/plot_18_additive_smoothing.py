r"""
Laplace and additive smoothing (1774)
=====================================

An event happened :math:`n` times in :math:`n` trials. What is the chance that
it happens next time? Laplace took every success rate as equally likely
beforehand and found :math:`(n + 1) / (n + 2)`: pretend that each outcome was
seen once more than it was. Lidstone (1920) let the extra count be any
:math:`k`, and for a vocabulary of :math:`V` words the rule is

.. math::

   P(w \mid h) = \frac{c(hw) + k}{c(h) + kV}.

It is the oldest cure for zero counts. This example derives it, then shows why
the rest of this history was needed.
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
# The rule of succession
# ----------------------
# After :math:`s` successes in :math:`n` trials, the average success rate over
# the posterior :math:`\propto \theta^s (1 - \theta)^{n - s}` is exactly
# :math:`(s + 1) / (n + 2)`.

theta = np.linspace(0, 1, 100_001)
for s, n in ((0, 0), (1, 1), (3, 4), (10, 10)):
    post = theta**s * (1 - theta) ** (n - s)
    mean = float((theta * post).sum() / post.sum())
    print(f"{s:>2} of {n:>2}: posterior mean {mean:.4f}, (s + 1)/(n + 2) = {(s + 1) / (n + 2):.4f}")
    assert np.isclose(mean, (s + 1) / (n + 2), atol=1e-4)

# %%
# The same rule on words
# ----------------------
# A word has thousands of outcomes instead of two. With :math:`k = 1`, a
# context seen ten times gets ten real counts and 5,903 invented ones, so almost
# all of the probability goes to words never seen there.

share = 1 - 10 / (10 + V)
print(f"invented share after a context seen 10 times: {share:.1%}")
assert share > 0.99

# %%
# Can a better k save it?
# -----------------------
# Sweep :math:`k` for the unigram, bigram and trigram. A small :math:`k` helps a
# lot, but even the best bigram does no better than the unigram, and the trigram
# is far worse: unseen words share their mass *equally*, and nothing tells
# "the" from "exeunt". The methods that follow ask a lower order instead.

ks = np.logspace(-4, 0, 13)
curves = np.array(
    [
        [ng.perplexity(ng.additive(train, V, n, float(k)), val, start=2) for k in ks]
        for n in (1, 2, 3)
    ]
)
best = curves.min(1)
katz = ng.perplexity(ng.katz(train, V, 2), val, start=2)
for n in (1, 2, 3):
    print(f"order {n}: best perplexity {best[n - 1]:.1f} at k = {ks[curves[n - 1].argmin()]:.4f}")
print(f"Katz bigram, which backs off to the unigram: {katz:.1f}")
assert best[1] > 0.98 * best[0]
assert best[2] > 4 * best[0]
assert katz < 0.7 * best[1]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for s, n in ((0, 0), (1, 1), (3, 4), (10, 10)):
    post = theta**s * (1 - theta) ** (n - s)
    (line,) = axes[0].plot(theta, post / post.mean(), label=f"{s} of {n}")
    axes[0].axvline((s + 1) / (n + 2), color=line.get_color(), ls=":", lw=1)
axes[0].set_xlabel("success rate")
axes[0].set_ylabel("posterior density")
axes[0].set_ylim(0, 6)
axes[0].set_title("Rule of succession (dotted: posterior mean)")
axes[0].legend(title="successes")
for n, name in ((1, "unigram"), (2, "bigram"), (3, "trigram")):
    axes[1].loglog(ks, curves[n - 1], ".-", label=f"add-k {name}")
axes[1].axhline(katz, color="0.4", ls="--", label="Katz bigram")
axes[1].set_xlabel("added count k")
axes[1].set_ylabel("validation perplexity")
axes[1].set_title("No k makes up for the missing lower order")
axes[1].legend(fontsize=8)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Share the invented counts in proportion to the unigram model instead of
# equally: :math:`P(w \mid h) = (c(hw) + m P(w)) / (c(h) + m)`. How much does
# the bigram's perplexity fall, and which :math:`m` is best?
#
# A worked solution is in :doc:`/exercises/ngrams`.
