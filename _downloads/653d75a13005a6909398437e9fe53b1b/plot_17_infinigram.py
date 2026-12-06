r"""
Infini-gram (2024)
==================

Jiacheng Liu, Sewon Min, Luke Zettlemoyer, Yejin Choi and Hannaneh
Hajishirzi built suffix arrays over trillions of tokens and revived the
n-gram model with no limit on :math:`n`. The :math:`\infty`-gram backs off
from the whole history to its longest suffix :math:`h'` that occurs in the
corpus,

.. math::

   P_\infty(w \mid h) = \frac{c(h' w)}{c(h')},

and its predictions, sparse but often exact, lowered the perplexity of
neural language models when interpolated with them.

Run the :math:`\infty`-gram on held-out Shakespeare and mix it into
smaller models.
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
# Effective n
# -----------
# Most histories match only a few words back, but some match whole lines.
# Only the longest matches, seven words or more, predict noticeably better
# than the rest.

index = ng.build_suffix_array(train)
res = ng.infinigram(index, val, start=3)
y = val[3:]
print("effective n: median", int(np.median(res.effective_n)), "max", int(np.max(res.effective_n)))
print(f"argmax accuracy {np.mean(res.prediction == y):.3f}")
long, mid = res.effective_n >= 7, (res.effective_n >= 3) & (res.effective_n <= 5)
acc_long, acc_mid = np.mean(res.prediction[long] == y[long]), np.mean(res.prediction[mid] == y[mid])
print(f"accuracy for n >= 7: {acc_long:.3f}, for 3 <= n <= 5: {acc_mid:.3f}")
assert acc_long > 2 * acc_mid

# %%
# An independent count
# --------------------
# Check the longest match against a brute-force scan of the corpus.

j = int(np.argmax(res.effective_n))
t, n = 3 + j, int(res.effective_n[j])
suffix = val[t - n + 1 : t].tolist()
hits = [i for i in range(len(train) - n + 2) if train[i : i + n - 1].tolist() == suffix]
assert len(hits) == res.count[j]
follow = sum(i + n - 1 < len(train) and train[i + n - 1] == val[t] for i in hits)
assert abs(follow / len(hits) - res.prob[j]) < 1e-12
print(f"position {t}: {n - 1}-word match:", " ".join(vocab.decode(suffix)))

# %%
# Interpolation, and why it needs scale
# -------------------------------------
# :math:`P_\infty` is 0 for every token not seen after the matched suffix, so
# alone its perplexity is infinite. Liu et al. mixed it into a neural model
# with a weight that grows with the match length,
# :math:`\lambda = \min(0.1 (n - 2), 0.8)`. It improves a unigram model,
# which has no context at all. On 200,000 tokens, though, it adds nothing to a
# Kneser-Ney 4-gram: the long matches are too rare and too often wrong.
# The gain Liu et al. measured comes from a corpus with trillions of tokens.

lam = np.clip(0.1 * (res.effective_n - 2), 0.0, 0.8)
pp = {}
for name, order in [("unigram", 1), ("KN 4-gram", 4)]:
    p_base = np.exp(ng.log_probs(ng.kneser_ney(train, V, order), val, start=3))
    pp[name] = float(np.exp(-np.mean(np.log(p_base))))
    pp[name + " + inf-gram"] = float(np.exp(-np.mean(np.log(lam * res.prob + (1 - lam) * p_base))))
for name, p in pp.items():
    print(f"{name:>22}: {p:.1f}")
assert np.mean(res.prob == 0) > 0.5
assert pp["unigram + inf-gram"] < 0.95 * pp["unigram"]
assert pp["KN 4-gram + inf-gram"] > pp["KN 4-gram"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_effective_n(res, ax=axes[0])
axes[0].set_title("Longest matching suffix")
plots.plot_perplexities(list(pp), list(pp.values()), ax=axes[1], highlight="unigram + inf-gram")
axes[1].set_xlabel("validation perplexity")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Liu et al. report that the :math:`\infty`-gram agrees with the true next
# token more often when the match is long and its continuation is
# unambiguous. Bin the positions by effective n and plot the argmax accuracy
# for each bin.
#
# A worked solution is in :doc:`/exercises/ngrams`.
