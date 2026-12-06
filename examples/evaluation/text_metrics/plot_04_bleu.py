r"""
BLEU (2002)
===========

Papineni, Roukos, Ward and Zhu scored machine translation by clipped
n-gram precision against several references, with a brevity penalty for
short output,

.. math::

   \mathrm{BLEU} = \mathrm{BP} \cdot \exp\Big(\sum_{n=1}^{4} \tfrac14 \log p_n\Big),
   \qquad \mathrm{BP} = \min(1, e^{1 - r/c}),

where :math:`p_n` counts each candidate n-gram at most as often as it occurs
in any one reference. Both counts are pooled over the corpus before the
logarithm.

Score paraphrases of Shakespeare lines.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.utils import words
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
refs = [
    [
        words("the quality of mercy is not strained"),
        words("mercy is not a quality that is strained"),
    ],
    [
        words("all the world is a stage"),
        words("the whole world is a stage"),
    ],
]
systems = {
    "close": [words("the quality of mercy is not strained"), words("all the world is a stage")],
    "reworded": [words("mercy is a quality not strained"), words("the world is all a stage")],
    "short": [words("mercy is"), words("the world")],
    "babble": [words("the the the the the the"), words("a a a a a")],
}

# %%
# The clipping example
# --------------------
# Papineni et al.'s "the the the the the the the" gets unigram precision 2/7,
# not 7/7, because "the" occurs at most twice in a reference.

clip = ev.modified_precision(
    ["the"] * 7, [words("the cat is on the mat"), words("there is a cat on the mat")], 1
)
assert clip == (2, 7)

scores = {name: ev.bleu(c, refs, smooth=True) for name, c in systems.items()}
for name, s in scores.items():
    print(f"{name:>9}: BLEU {s.score:.3f}  BP {s.brevity_penalty:.3f}  p = {s.precisions.round(2)}")
assert scores["close"].score == 1.0
assert scores["short"].brevity_penalty < 0.2 < scores["reworded"].score
assert scores["babble"].score < scores["reworded"].score

# %%
# An independent check
# --------------------
# Recompute BLEU for the reworded system from raw counts.

cand, rs = systems["reworded"], refs
num = np.zeros(4)
den = np.zeros(4)
for c, r in zip(cand, rs, strict=True):
    for n in range(1, 5):
        grams = [tuple(c[i : i + n]) for i in range(len(c) - n + 1)]
        for g in set(grams):
            best = max(sum(tuple(x[i : i + n]) == g for i in range(len(x) - n + 1)) for x in r)
            num[n - 1] += min(grams.count(g), best)
        den[n - 1] += len(grams)
p = (num + 1) / (den + 1)
p[0] = num[0] / den[0]
c_len = sum(map(len, cand))
r_len = sum(
    min((abs(len(x) - len(c)), len(x)) for x in r)[1] for c, r in zip(cand, rs, strict=True)
)
bp = min(1.0, np.exp(1 - r_len / c_len))
assert abs(bp * np.exp(np.log(p).mean()) - scores["reworded"].score) < 1e-12

fig, ax = plt.subplots(figsize=(6, 3))
plots.plot_metric_bars(list(scores), np.array([s.score for s in scores.values()]), ax=ax)
ax.set_xlabel("corpus BLEU (add-one smoothing for n ≥ 2)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Compute sentence-level BLEU without smoothing for the "reworded" system.
# Why is it zero, and what does Lin and Och's add-one smoothing change?
#
# A worked solution is in :doc:`/exercises/evaluation`.
