r"""
Levenshtein distance and word error rate (1966)
===============================================

Vladimir Levenshtein defined the distance between two strings as the fewest
insertions, deletions and substitutions that turn one into the other. Speech
recognition later adopted it at the word level as the word error rate,

.. math::

   \mathrm{WER} = \frac{S + D + I}{N},

with :math:`N` the number of reference words. The dynamic programme

.. math::

   D_{ij} = \min(D_{i-1,j} + 1,\; D_{i,j-1} + 1,\; D_{i-1,j-1} + [a_i \ne b_j])

fills the table in :math:`O(nm)` time.

Align a corrupted line of Shakespeare against the original.
"""

# %%
import itertools

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.utils import words
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
ref = words("friends romans countrymen lend me your ears")
hyp = words("friends romans and countrymen lend your tears")

# %%
# The alignment
# -------------
# One insertion ("and"), one deletion ("me") and one substitution
# ("ears" → "tears").

al = ev.levenshtein(ref, hyp)
print(al.operations, al.distance)
assert (al.substitutions, al.deletions, al.insertions) == (1, 1, 1)
wer = ev.word_error_rate([" ".join(ref)], [" ".join(hyp)])
assert abs(wer.rate - 3 / 7) < 1e-12


# %%
# An independent check
# --------------------
# Brute force over short strings: the shortest edit sequence found by
# breadth-first search over all one-edit neighbours equals the DP distance.


def bfs_distance(a: str, b: str, alphabet: str = "ab") -> int:
    frontier, seen, d = {a}, {a}, 0
    while b not in frontier:
        nxt = set()
        for s in frontier:
            for i in range(len(s) + 1):
                for c in alphabet:
                    nxt.add(s[:i] + c + s[i:])
                    if i < len(s):
                        nxt.add(s[:i] + c + s[i + 1 :])
                if i < len(s):
                    nxt.add(s[:i] + s[i + 1 :])
        frontier, d = nxt - seen, d + 1
        seen |= nxt
    return d


strings = ["".join(p) for n in range(4) for p in itertools.product("ab", repeat=n)]
for a, b in itertools.product(strings, repeat=2):
    assert ev.levenshtein(a, b).distance == bfs_distance(a, b)
print(f"DP equals BFS on all {len(strings) ** 2} pairs")

# %%
# The character error rate is lower than the word error rate here, because
# "ears" → "tears" costs one character but a whole word.

cer = ev.character_error_rate([" ".join(ref)], [" ".join(hyp)])
assert cer.rate < wer.rate
fig, ax = plt.subplots(figsize=(8, 2.6))
plots.plot_edit_alignment(al, ref, hyp, ax=ax)
ax.set_title(f"WER = {wer.rate:.3f}, CER = {cer.rate:.3f}")
fig.tight_layout()
assert np.isfinite(cer.rate)

plt.show()

# %%
# Exercise
# --------
# WER can exceed 1. Construct a reference and hypothesis with WER = 2, and
# show that ``word_error_rate`` of two sentences pooled is not the mean of
# their individual rates.
#
# A worked solution is in :doc:`/exercises/evaluation`.
