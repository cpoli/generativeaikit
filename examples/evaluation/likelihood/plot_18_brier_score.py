r"""
The Brier score (1950)
======================

How do you grade a forecast of "70% chance of rain"? One day proves nothing either way.
Glenn Brier proposed the mean squared distance between the forecast and what happened,

.. math::

   \mathrm{BS} = \frac1N \sum_i (f_i - o_i)^2 .

Its great virtue is that nobody can improve it by reporting anything other than what they
believe. Allan Murphy later split it into three parts: how far the stated probabilities are
from the observed frequencies, how well the forecasts sort the days, and how variable the
weather is in the first place. The weather below is simulated, so the true probabilities
are known.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation

# %%
# Three forecasters
# -----------------
# Each day has its own true chance of rain. One forecaster knows it, one exaggerates it,
# and one always gives the average.
rng = np.random.default_rng(0)
chance = np.round(rng.beta(1.0, 1.6, 20_000), 1)
rain = (rng.random(len(chance)) < chance).astype(np.int64)

exaggerated = np.round(chance**2 / (chance**2 + (1 - chance) ** 2), 1)
forecasters = {
    "calibrated": chance,
    "overconfident": exaggerated,
    "always the average": np.full(len(chance), rain.mean()),
}
parts = {name: ev.brier_decomposition(f, rain) for name, f in forecasters.items()}
print(f"{'':20}{'score':>8}{'reliab.':>9}{'resol.':>8}{'uncert.':>9}")
for name, d in parts.items():
    print(f"{name:20}{d.score:8.4f}{d.reliability:9.4f}{d.resolution:8.4f}{d.uncertainty:9.4f}")

# %%
# The average is perfectly calibrated and useless: its reliability term is zero, and so is
# its resolution. The overconfident forecaster sorts the days almost as well as the
# calibrated one and loses on reliability.
assert parts["calibrated"].score < parts["overconfident"].score
assert parts["overconfident"].score < parts["always the average"].score
assert np.isclose(parts["always the average"].resolution, 0.0, atol=1e-12)

# %%
# An independent check
# --------------------
# The three parts add up to the score. Brier's own form, summed over "rain" and "no rain",
# is twice as large.
for name, f in forecasters.items():
    d = parts[name]
    assert np.isclose(d.score, d.reliability - d.resolution + d.uncertainty, rtol=1e-6)
    both = np.stack([1 - f, f], 1)
    assert np.isclose(ev.brier_score(both, rain), 2 * d.score, rtol=1e-6)

# %%
# Which rules reward honesty?
# ---------------------------
# Someone who believes in a 70% chance can work out the penalty to expect for each
# possible report. The squared and logarithmic rules are smallest at 0.7. The absolute
# error looks just as natural, but it is smallest at 1: it teaches exaggeration.
belief = 0.7
report = np.linspace(0.01, 0.99, 99)
best = {}
for rule in ("brier", "log", "absolute"):
    best[rule] = report[ev.expected_penalty(report, belief, rule).argmin()]
    print(f"{rule:9} best report {best[rule]:.2f}")
assert np.isclose(best["brier"], belief) and np.isclose(best["log"], belief)
assert np.isclose(best["absolute"], 0.99)

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
for name in ("calibrated", "overconfident"):
    axes[0].plot(parts[name].values, parts[name].frequencies, "o-", label=name)
axes[0].plot([0, 1], [0, 1], "--", color="0.6", label="stated = observed")
axes[0].set(xlabel="forecast", ylabel="fraction of rainy days", title="Reliability")
axes[0].legend()
curves = {
    "squared": ev.expected_penalty(report, belief, "brier"),
    "logarithmic": ev.expected_penalty(report, belief, "log"),
    "absolute": ev.expected_penalty(report, belief, "absolute"),
}
plots.plot_curves(report, curves, "reported probability", "expected penalty", ax=axes[1])
axes[1].axvline(belief, color="0.6", ls=":")
axes[1].set(ylim=(0, 1.6), title="Penalty when you believe 0.7")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Halve the forecaster's information: replace each forecast by the average of the true
# chances in the lower or the upper half. Which of the three parts changes?
#
# A worked solution is in :doc:`/exercises/evaluation`.
