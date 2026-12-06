r"""
ROUGE (2004)
============

Chin-Yew Lin's ROUGE scores summaries by recall: how much of the reference
the candidate covers. ROUGE-N counts overlapping n-grams; ROUGE-L uses the
longest common subsequence, which rewards in-order matches without
requiring them to be contiguous,

.. math::

   R = \frac{\mathrm{LCS}(X, Y)}{|Y|}, \quad
   P = \frac{\mathrm{LCS}(X, Y)}{|X|}, \quad
   F_\beta = \frac{(1 + \beta^2) R P}{R + \beta^2 P}.

Compare a word-shuffled summary with an in-order one.
"""

# %%
import itertools

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.utils import words

ev = generativeaikit.evaluation
reference = words("brutus and cassius plot to kill caesar before he becomes king")
candidates = {
    "in order": words("brutus and cassius kill caesar"),
    "shuffled": words("caesar kill cassius and brutus"),
    "paraphrase": words("the conspirators murder caesar to stop him becoming king"),
}

# %%
# Same words, different order
# ---------------------------
# The shuffled candidate has the same ROUGE-1 as the in-order one, but
# ROUGE-2 and ROUGE-L see the order.

rows = {}
for name, c in candidates.items():
    r1, r2, rl = ev.rouge_n(c, reference, 1), ev.rouge_n(c, reference, 2), ev.rouge_l(c, reference)
    rows[name] = [r1.f, r2.f, rl.f]
    print(f"{name:>10}: R-1 {r1.f:.3f}  R-2 {r2.f:.3f}  R-L {rl.f:.3f}")
assert rows["in order"][0] == rows["shuffled"][0]
assert rows["in order"][2] > rows["shuffled"][2]

# %%
# An independent check
# --------------------
# The LCS by brute force over every subsequence of the candidate.


def brute_lcs(a: list[str], b: list[str]) -> int:
    def is_subseq(s: tuple[str, ...], t: list[str]) -> bool:
        it = iter(t)
        return all(x in it for x in s)

    for n in range(len(a), -1, -1):
        if any(is_subseq(s, b) for s in itertools.combinations(a, n)):
            return n
    return 0


for c in candidates.values():
    assert ev.lcs_length(c, reference) == brute_lcs(c, reference)

fig, ax = plt.subplots(figsize=(6, 3.4))
x = np.arange(3)
for i, (name, vals) in enumerate(rows.items()):
    ax.bar(x + 0.27 * (i - 1), vals, width=0.27, label=name)
ax.set_xticks(x, ["ROUGE-1", "ROUGE-2", "ROUGE-L"])
ax.set_ylabel("F1")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# ROUGE-L with ``beta`` large is almost pure recall. Show that the
# paraphrase scores below the in-order candidate on every ROUGE variant
# even though it is a fuller summary, and explain why this motivated
# embedding-based metrics.
#
# A worked solution is in :doc:`/exercises/evaluation`.
