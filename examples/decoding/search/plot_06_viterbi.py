r"""
The Viterbi algorithm (1967)
============================

Andrew Viterbi decoded convolutional codes by dynamic programming. Applied to a
hidden Markov model, it finds the single most probable state path in
:math:`O(T S^2)` instead of :math:`O(S^T)`:

.. math::

   \delta_t(j) = \max_i \big[\delta_{t-1}(i) + \log A_{ij}\big] + \log B_j(o_t),

with back pointers to recover the arg max. It is exact search, the ideal that
beam search approximates when the state space is too large.

Decode the occasionally dishonest casino: a fair die and a loaded one that
rolls sixes half the time.
"""

# %%
import itertools

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding
hmm = dec.casino_hmm()
sample = dec.sample_hmm(hmm, 300, seed=0)

# %%
# Exact on a short sequence
# -------------------------
# On ten rolls, compare Viterbi with all :math:`2^{10}` paths.

obs = sample.observations[:10]
best = max(
    (dec.path_log_prob(hmm, np.array(p), obs), p) for p in itertools.product(range(2), repeat=10)
)
short = dec.viterbi(hmm, obs)
print(f"Viterbi log p = {short.log_prob:.4f}, brute force = {best[0]:.4f}")
assert short.states.tolist() == list(best[1])
assert abs(short.log_prob - best[0]) < 1e-10

# %%
# Recovering the loaded die
# -------------------------
# On 300 rolls brute force is hopeless, but Viterbi needs 300 small steps. It
# recovers which die was in play far better than always guessing "fair".

path = dec.viterbi(hmm, sample.observations)
accuracy = np.mean(path.states == sample.states)
baseline = max(np.mean(sample.states == 0), np.mean(sample.states == 1))
print(f"Viterbi accuracy {accuracy:.2f}, majority-state baseline {baseline:.2f}")
assert accuracy > baseline + 0.1

ax = plots.plot_hmm_decoding(sample.states, path.states, sample.observations)
ax.set_yticks([0, 1], ["fair", "loaded"])
ax.set_title("Viterbi decoding of the dishonest casino")

plt.show()

# %%
# Exercise
# --------
# Count the multiplications Viterbi performs on :math:`T` rolls with :math:`S`
# states and compare with brute force for :math:`T = 300`. Then make the casino
# switch dice more often and see how the accuracy changes.
#
# A worked solution is in :doc:`/exercises/decoding`.
