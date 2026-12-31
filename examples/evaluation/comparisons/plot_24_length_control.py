r"""
Length-controlled win rates (2024)
==================================

AlpacaEval ranks chat models by how often an LLM judge prefers them to a baseline. The judge
likes long answers, so a model can climb the ranking by saying more, not by saying it
better. Yann Dubois and colleagues asked what the win rate *would be* if both answers had
the same length. They fitted the judge's verdicts with a logistic regression,

.. math::

   P(\text{win}) = \sigma\!\left(\theta + \phi \tanh\frac{\Delta}{s}\right),

where :math:`\Delta` is the difference in length and :math:`s` its standard deviation, and then
predicted at :math:`\Delta = 0`, which leaves :math:`\sigma(\theta)`. In their data the
correlation with the human Chatbot Arena ranking rose from 0.94 to 0.98.

The judge here is simulated, so the fair answer is known. The paper's model also has a term
for the difficulty of each instruction, which this version leaves out.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation

# %%
# Saying more without saying it better
# ------------------------------------
# One model, exactly as good as the baseline, is asked for ever longer answers.
verbosity = np.array([0.5, 0.75, 1.0, 1.5, 2.0])
raw, controlled = [], []
for k in verbosity:
    s = ev.simulate_length_study(5000, quality=0.0, verbosity=k, length_bias=1.0, seed=3)
    fit = ev.length_controlled_win_rate(s.wins, s.lengths, s.baseline)
    raw.append(fit.win_rate)
    controlled.append(fit.controlled_win_rate)
    print(f"{k:4.2f}x length: raw {raw[-1]:.1%}, controlled {controlled[-1]:.1%}, fair 50%")
assert raw[-1] - raw[0] > 0.25
assert np.ptp(controlled) < 0.4 * np.ptp(raw)

# %%
# The control removes most of the effect but not all of it, because this judge does not
# respond to length in the way that the regression assumes.
#
# A leaderboard
# -------------
# Ten models of different quality. Some are terse and some wordy, unrelated to quality.
rng = np.random.default_rng(1)
quality = np.linspace(-0.9, 0.9, 10)
wordiness = np.exp(rng.permutation(np.linspace(-0.8, 0.8, 10)))
rows = []
for i, (q, k) in enumerate(zip(quality, wordiness, strict=True)):
    s = ev.simulate_length_study(2000, q, k, length_bias=1.0, seed=10 + i)
    fit = ev.length_controlled_win_rate(s.wins, s.lengths, s.baseline)
    rows.append((s.fair_win_rate, fit.win_rate, fit.controlled_win_rate))
fair, board, fixed = np.array(rows).T


def rank_correlation(x, y):
    return np.corrcoef(x.argsort().argsort(), y.argsort().argsort())[0, 1]


before, after = rank_correlation(board, fair), rank_correlation(fixed, fair)
print(f"rank correlation with the fair ranking: raw {before:.2f}, controlled {after:.2f}")
assert after > 0.9 and after > before

# %%
# An independent check
# --------------------
# A judge that ignores length should be left alone: the control must not move its win rate.
s = ev.simulate_length_study(20_000, quality=0.4, verbosity=2.0, length_bias=0.0, seed=7)
fit = ev.length_controlled_win_rate(s.wins, s.lengths, s.baseline)
print(f"unbiased judge: raw {fit.win_rate:.3f}, controlled {fit.controlled_win_rate:.3f}")
assert abs(fit.controlled_win_rate - fit.win_rate) < 0.02 and abs(fit.length_effect) < 0.1

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
curves = {"raw": np.array(raw), "length-controlled": np.array(controlled)}
plots.plot_curves(verbosity, curves, "length relative to the baseline", "win rate", ax=axes[0])
axes[0].axhline(0.5, color="0.5", ls="--")
axes[0].set(ylim=(0.2, 0.8), title="A model as good as the baseline")
axes[1].plot(fair, board, "o", label=f"raw ({before:.2f})")
axes[1].plot(fair, fixed, "s", label=f"length-controlled ({after:.2f})")
axes[1].plot([0.25, 0.75], [0.25, 0.75], "--", color="0.5")
axes[1].set(xlabel="win rate with a fair judge", ylabel="measured win rate")
axes[1].legend(title="rank correlation")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Suppose better models really do write longer answers, because the questions need them, and
# the judge has no bias at all. What does the length control do to such a model? Simulate it
# by drawing the quality of each answer together with its length.
#
# A worked solution is in :doc:`/exercises/evaluation`.
