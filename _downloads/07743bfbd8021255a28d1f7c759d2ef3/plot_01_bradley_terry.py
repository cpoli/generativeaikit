r"""
Bradley-Terry paired comparisons (1952)
=======================================

Bradley and Terry modelled a contest between items :math:`i` and :math:`j` by a hidden
strength :math:`s` per item,

.. math::

   P(i \succ j) = \sigma(s_i - s_j) = \frac{1}{1 + e^{-(s_i - s_j)}},

so a set of pairwise outcomes determines the strengths up to a constant. Every reward
model in RLHF is this model, with the strength replaced by a network's score of a
response.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.alignment.visualizers import plots

al = generativeaikit.alignment

# %%
# Recovering strengths from duels
# -------------------------------
# Eight items with known strengths play random duels; the minorization-maximization fit
# recovers the strengths, and the error shrinks like :math:`1/\sqrt{n}`.

true = np.linspace(-2.0, 2.0, 8)
errors = {}
for n in (200, 2000, 20000):
    fit = al.fit_bradley_terry(al.simulate_comparisons(true, n, seed=0))
    errors[n] = float(np.abs(fit.scores - (true - true.mean())).max())
    print(f"{n:>6} duels: largest error {errors[n]:.3f} after {fit.iterations} MM steps")
assert errors[20000] < errors[2000] < errors[200] and errors[20000] < 0.15

# %%
# The simulated human
# -------------------
# The rest of this gallery's labeller is a Bradley-Terry human on the hidden gold reward
# :math:`g(y) = e^{-|y - c| / 20}` of an addition answer :math:`y` to a sum :math:`c`.
# Its preference for the closer answer is reliable when the gap is large and a coin flip
# when it is small. Here the sum is 579.

problems = ["123+456="] * 4
near, far = ["598.", "590.", "585.", "579."], ["600."] * 4
human = al.simulated_human()
rng = np.random.default_rng(0)
votes = np.mean([human(problems, near, far, rng) for _ in range(2000)], axis=0)
gap = al.gold_reward(near, problems) - al.gold_reward(far, problems)
for y, g, v in zip(near, gap, votes, strict=True):
    print(f"{y:>5} vs 600.: gold gap {g:+.3f}, preferred {v:.2f} of the time")
assert np.allclose(votes, al.bradley_terry_probability(gap / 0.05, 0.0), atol=0.03)

fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
plots.plot_bradley_terry(true, fit.scores, axes[0])
axes[0].set_title("20,000 duels")
d = np.linspace(-0.3, 0.3, 200)
axes[1].plot(d, al.bradley_terry_probability(d / 0.05, 0.0), color="#2563eb")
axes[1].scatter(gap, votes, color="#dc2626", zorder=3, label="simulated votes")
axes[1].set_xlabel("gold reward gap")
axes[1].set_ylabel("P(first preferred)")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Leave out every duel between items 0 and 7. Does the fit still recover their gap? What
# if items 0 and 1 only ever meet each other?
#
# A worked solution is in :doc:`/exercises/alignment`.
