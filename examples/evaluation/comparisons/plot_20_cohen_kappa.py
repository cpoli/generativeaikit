r"""
Cohen's kappa (1960)
====================

Two people label the same items and agree on 82% of them. Is that good? If nine labels in
ten are "fine", two people who never look at the items would agree just as often. Jacob
Cohen subtracted that luck:

.. math::

   \kappa = \frac{p_o - p_e}{1 - p_e} ,

with :math:`p_o` the observed agreement and :math:`p_e` the agreement expected from each
person's label frequencies alone. Kappa is how language-model evaluations report whether
human raters agree with each other, and whether an LLM judge agrees with them. The
annotators below are simulated.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation

# %%
# The same agreement, two verdicts
# --------------------------------
# A careful pair sees balanced items and makes independent mistakes 10% of the time. A lazy
# pair calls 90% of the items "fine" without reading them.
n = 50_000
careful = ev.simulate_annotators(n, prevalence=0.5, accuracy=(0.9, 0.9), seed=0)
rng = np.random.default_rng(1)
lazy = [(rng.random(n) < 0.9).astype(np.int64) for _ in range(2)]
for name, (a, b) in {"careful": careful, "lazy": lazy}.items():
    k = ev.cohen_kappa(a, b, classes=2)
    print(f"{name:8} agree {k.observed:.1%}, by chance {k.expected:.1%}, kappa {k.kappa:.2f}")
k_careful, k_lazy = (ev.cohen_kappa(*pair, classes=2) for pair in (careful, lazy))
assert abs(k_careful.observed - k_lazy.observed) < 0.02
assert k_careful.kappa > 0.6 and abs(k_lazy.kappa) < 0.03

# %%
# The paradox
# -----------
# Now keep the careful annotators exactly as reliable and make one label rarer. Agreement
# stays put while kappa collapses. Feinstein and Cicchetti described this in 1990: a low
# kappa can mean poor annotators, or only a lopsided set of items. Report the raw
# agreement and the label frequencies next to it.
prevalences = np.array([0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98])
results = [
    ev.cohen_kappa(*ev.simulate_annotators(n, q, (0.9, 0.9), seed=2), classes=2)
    for q in prevalences
]
kappas = np.array([r.kappa for r in results])
agreement = np.array([r.observed for r in results])
assert np.ptp(agreement) < 0.02 and kappas[0] > 0.6 and kappas[-1] < 0.2

# %%
# An independent check
# --------------------
# Shuffling one annotator's labels keeps their frequencies and destroys the link between
# the two. The average agreement after shuffling is :math:`p_e`.
a, b = ev.simulate_annotators(2_000, 0.8, (0.9, 0.8), seed=3)
shuffled = np.mean([(a == rng.permutation(b)).mean() for _ in range(2_000)])
expected = ev.cohen_kappa(a, b, 2).expected
print(f"chance agreement: formula {expected:.4f}, shuffling {shuffled:.4f}")
assert np.isclose(shuffled, expected, atol=2e-3)

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
names = ["careful: agreement", "careful: kappa", "lazy: agreement", "lazy: kappa"]
values = np.array([k_careful.observed, k_careful.kappa, k_lazy.observed, k_lazy.kappa])
plots.plot_metric_bars(names, values, highlight="lazy: kappa", ax=axes[0])
curves = {"agreement": agreement, "kappa": kappas}
plots.plot_curves(prevalences, curves, "fraction of items labelled 1", "", ax=axes[1])
axes[1].set(ylim=(0, 1), title="Equally reliable annotators")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# An LLM judge says "good" for 95% of the answers whatever their quality, and people find 85%
# of them good. What agreement and what kappa do you expect? Check by simulation.
#
# A worked solution is in :doc:`/exercises/evaluation`.
