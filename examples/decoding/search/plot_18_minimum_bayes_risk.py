r"""
Minimum Bayes risk decoding (2004)
==================================

The most probable translation may still be wrong in every word. Kumar and
Byrne chose the one with the best *expected* score under a similarity
:math:`u` instead:

.. math::

   \hat y = \arg\max_h \sum_y p(y)\, u(h, y)
   \approx \arg\max_h \frac1N \sum_{i=1}^N u(h, y_i), \quad y_i \sim p .

Eikema and Aziz (2020) revived the sampled form for neural translation: the
mode holds so little probability that it says little about the model. Here the
utility is the F1 overlap of words, on a model small enough to enumerate.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

dec = generativeaikit.decoding

# %%
# The mode against the consensus
# ------------------------------
# With exact match as utility the rule returns the mode. With overlap as
# utility it returns another sequence, less probable but closer to what the
# model usually says. (Word overlap ignores the order, so sequences with the same
# words tie.)

lm = dec.random_markov_lm(4, seed=2, concentration=0.6)
prompt = np.array([0])
seqs, probs = dec.enumerate_sequences(lm, prompt, 4)
everything = list(seqs)
match = dec.mbr_decode(everything, lambda h, r: float(np.array_equal(h, r)), weights=probs)
assert match.index == np.argmax(probs)

risk = dec.mbr_decode(everything, weights=probs)
mode = int(np.argmax(probs))
for name, i in (("mode", mode), ("minimum risk", risk.index)):
    print(f"{name:>12}: {seqs[i]}, p = {probs[i]:.3f}, utility {risk.expected_utility[i]:.3f}")
assert risk.index != mode
assert risk.expected_utility[risk.index] > risk.expected_utility[mode] + 0.01

# %%
# A few samples are enough
# ------------------------
# Draw :math:`N` sequences, let each be both candidate and reference, and score
# the winner with the exact expected utility, averaged over 200 repetitions. Here
# even a single sample beats the mode, and 64 come close to the best sequence.

rng = np.random.default_rng(0)
sizes = np.array([1, 2, 4, 8, 16, 32, 64])
mean_utility = []
for n in sizes:
    got = []
    for _ in range(200):
        ids = rng.choice(len(probs), size=n, p=probs / probs.sum())
        got.append(risk.expected_utility[ids[dec.mbr_decode([seqs[i] for i in ids]).index]])
    mean_utility.append(np.mean(got))
print(dict(zip(sizes.tolist(), np.round(mean_utility, 3).tolist(), strict=True)))
assert mean_utility[-1] > risk.expected_utility[mode]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(probs, risk.expected_utility, s=8, color="0.6")
for name, i, c in (("mode", mode, "#dc2626"), ("minimum risk", risk.index, "#2563eb")):
    axes[0].scatter(probs[i], risk.expected_utility[i], color=c, label=name)
    axes[1].axhline(risk.expected_utility[i], color=c, ls="--", label=name)
axes[0].set(xlabel="probability", ylabel="expected F1", title="All 256 sequences")
axes[0].legend(loc="lower right")
axes[1].semilogx(sizes, mean_utility, "ko-", base=2, label="from N samples")
axes[1].set(xlabel="samples N", ylabel="expected F1", title="Sampled minimum Bayes risk")
axes[1].legend(loc="center right", bbox_to_anchor=(1, 0.3))
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A model says "a b" with probability 0.4, "c d" with 0.3 and "c e" with 0.3.
# Which sequence is the mode, and which has the least Bayes risk under word F1?
#
# A worked solution is in :doc:`/exercises/decoding`.
