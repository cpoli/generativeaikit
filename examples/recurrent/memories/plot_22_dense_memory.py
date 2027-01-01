r"""
Dense associative memory (2016)
===============================

Dmitry Krotov and John Hopfield replaced the square in Hopfield's energy with a higher
power :math:`n` of the overlap between the state and each pattern,

.. math::

   E(s) = -\sum_{\mu=1}^{P} \big(\xi^\mu \cdot s\big)^n .

With :math:`n = 2` this is the 1982 network. A steeper function makes the nearest pattern
win over the sum of all the others, and the number of patterns that fit grows from
:math:`\sim N` to :math:`\sim N^{n-1}`. Taken to the limit of an exponential, the same idea
gives the modern Hopfield network and softmax attention.

Recover damaged patterns at powers 2, 3 and 4, far beyond the classical capacity.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

rc = generativeaikit.recurrent

# %%
# Power 2 is the Hopfield network
# -------------------------------
# The same cue, visiting order and patterns give the same states.

N, FLIPS = 64, 6
few = rc.random_patterns(5, N, seed=0)


def damaged(pattern, seed):
    cue = pattern.copy()
    cue[np.random.default_rng(seed).choice(N, FLIPS, replace=False)] *= -1
    return cue


cue = damaged(few[0], 0)
classic = rc.hopfield_recall(rc.hebbian(few), cue, seed=0)
dense = rc.dense_recall(few, cue, degree=2, seed=0)
assert np.array_equal(classic.states, dense.states)

# %%
# The energy still only goes down
# -------------------------------
# Recompute it from the formula at power 3, with 64 patterns in 64 neurons.

many = rc.random_patterns(64, N, seed=0)
recall = rc.dense_recall(many, damaged(many[0], 0), degree=3, seed=0)
energy = -np.sum((recall.states @ many.T) ** 3, axis=1)
assert np.allclose(energy, recall.energies, rtol=1e-6)
assert np.all(np.diff(energy) <= 0) and np.array_equal(recall.final, many[0])
print("energy by sweep:", energy)

# %%
# Capacity by power
# -----------------
# The mean overlap after recall from cues with 6 of 64 bits flipped. Power 2 fails
# between 8 and 16 patterns. Power 3 stores as many patterns as neurons and more, and
# power 4 recalls from over a thousand.

counts = 2 ** np.arange(2, 12)
overlap = {}
for degree in (2, 3, 4):
    overlap[degree] = np.array(
        [
            np.mean(
                [
                    rc.dense_recall(X, damaged(X[q % P], q), degree, sweeps=3, seed=q).final
                    @ X[q % P]
                    / N
                    for q in range(10)
                ]
            )
            for P in counts
            for X in [rc.random_patterns(int(P), N, seed=0)]
        ]
    )
    row = zip(counts.tolist(), overlap[degree].round(2).tolist(), strict=True)
    print(f"power {degree}:", dict(row))
at = {int(P): j for j, P in enumerate(counts)}
assert overlap[2][at[32]] < 0.8 and overlap[3][at[64]] > 0.99
assert overlap[3][at[1024]] < 0.8 and overlap[4][at[1024]] > 0.99

fig, ax = plt.subplots(figsize=(6.5, 4))
for (degree, values), marker in zip(overlap.items(), "osD", strict=True):
    ax.semilogx(counts, values, marker + "-", base=2, label=f"power {degree}")
ax.axvline(0.138 * N, color="0.5", ls="--", label="0.138 N")
ax.set(xlabel="stored patterns P", ylabel="overlap after recall", ylim=(0, 1.05))
ax.set_title("A steeper energy stores far more than N = 64 patterns")
ax.legend(loc="lower left")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Start from a stored pattern and compare the signal with the noise. Show that a bit is
# stable when :math:`2n N^{n-1}` exceeds the spread of the other patterns' terms, and that
# this allows :math:`P \sim N^{n-1}`. Check the spread numerically at power 3.
#
# A worked solution is in :doc:`/exercises/recurrent`.
