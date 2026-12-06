r"""
LLM-as-a-judge and position bias (2023)
=======================================

Zheng et al. used strong LLMs to grade chatbot answers pairwise (MT-Bench)
and found the judges agreed with humans about as often as humans agree with
each other, but favoured the answer shown first. Their remedy is to ask
twice with the order swapped and count an inconsistent pair as a tie.

**The judge here is simulated, not an LLM.** It prefers the first-shown
answer with probability

.. math::

   P(\text{first wins}) = \sigma\big(\Delta / s + b\big),

where :math:`\Delta` is the true quality gap and :math:`b` a position bonus.
Fitting this logistic model to the verdicts recovers :math:`b`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.utils import central_difference
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
quality = np.random.default_rng(0).normal(size=(3000, 2))
biases = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
studies = [ev.judge_pairs(quality, float(b), seed=1) for b in biases]

# %%
# Consistency falls as bias grows
# -------------------------------

consistency = np.array([ev.position_consistency(s) for s in studies])
first = np.array([ev.first_position_rate(s) for s in studies])
fits = [ev.fit_position_bias(*ev.judge_design(s)) for s in studies]
for b, c, f, fit in zip(biases, consistency, first, fits, strict=True):
    print(f"b = {b:.1f}: consistent {c:.2f}  first wins {f:.2f}  fitted b {fit.bias:.2f}")
assert np.all(np.diff(consistency) < 0) and np.all(np.diff(first) > 0)
assert np.all(np.abs([f.bias for f in fits] - biases) < 0.12)

# %%
# Swapping fixes the ranking
# --------------------------
# With a strong bias, a single-order verdict often contradicts the true
# quality; averaging both orders agrees with it more often.

s = studies[-1]
truth = quality[:, 0] > quality[:, 1]
single = np.mean(s.a_first == truth)
pref = ev.debiased_preference(s)
decided = pref != 0.5
swapped = np.mean((pref[decided] > 0.5) == truth[decided])
print(f"single-order agreement {single:.2f}, swapped (ties dropped) {swapped:.2f}")
assert swapped > single

# %%
# An independent check
# --------------------
# The hand-written gradient against central differences, and zero at the fit.

d, y = ev.judge_design(s)
w = np.array([0.7, 0.4])
num = central_difference(lambda p: ev.position_bias_nll(p, d, y), w)
assert np.allclose(num, ev.position_bias_gradient(w, d, y), atol=1e-8)
opt = np.array([fits[-1].weight, fits[-1].bias])
assert np.abs(ev.position_bias_gradient(opt, d, y)).max() < 1e-10

fig, ax = plt.subplots(figsize=(6, 3.8))
plots.plot_curves(
    biases,
    {"position consistency": consistency, "first-position win rate": first},
    "true position bonus b",
    "rate",
    reference=0.5,
    ax=ax,
)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Give the judge a "verbosity bias" instead: a bonus for the longer answer,
# where length is independent of quality. Simulate it with ``judge_pairs``
# by adding the bonus to one column of ``quality``, and show that swapping
# the order does *not* remove it.
#
# A worked solution is in :doc:`/exercises/evaluation`.
