r"""
pass@k for code generation (2021)
=================================

Chen et al. evaluated Codex by functional correctness: sample code, run the
unit tests and report pass@k, the chance that at least one of :math:`k`
samples passes. Drawing :math:`n \ge k` samples of which :math:`c` pass,
the unbiased estimator is

.. math::

   \widehat{\text{pass@}k} = 1 - \binom{n - c}{k} \Big/ \binom{n}{k}
   = 1 - \prod_{i = n - c + 1}^{n} \Big(1 - \frac{k}{i}\Big),

while the plug-in :math:`1 - (1 - c/n)^k` is biased low.

Simulate 200 problems with known per-sample success rates.
"""

# %%
import itertools

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
rates = np.random.default_rng(0).beta(0.3, 1.5, size=200)
ks = [1, 2, 5, 10, 20, 50]
study = ev.simulate_pass_at_k(rates, 100, ks, seed=1)

# %%
# Unbiased against plug-in
# ------------------------

for k, t, u, nv in zip(study.ks, study.true, study.unbiased, study.naive, strict=True):
    print(f"k = {k:2d}: true {t:.3f}  unbiased {u:.3f}  naive {nv:.3f}")
assert np.all(np.abs(study.unbiased - study.true) < 0.03)
assert np.all(study.naive[1:] < study.unbiased[1:])

# %%
# An independent check
# --------------------
# Enumerate every :math:`k`-subset of the :math:`n` samples and count the
# subsets containing a pass.

for n, c, k in [(6, 2, 3), (8, 1, 4), (10, 4, 2), (7, 0, 3), (5, 5, 1)]:
    samples = [True] * c + [False] * (n - c)
    subsets = list(itertools.combinations(samples, k))
    brute = sum(any(s) for s in subsets) / len(subsets)
    assert abs(ev.pass_at_k(n, c, k) - brute) < 1e-12

fig, ax = plt.subplots(figsize=(6, 4))
plots.plot_curves(
    study.ks,
    {"true": study.true, "unbiased": study.unbiased, "naive plug-in": study.naive},
    "k",
    "pass@k",
    ax=ax,
)
ax.set_xscale("log")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The bias of the plug-in shrinks as :math:`n` grows. For one problem with
# :math:`p = 0.05` and :math:`k = 10`, compute the expected plug-in estimate
# exactly (sum over the binomial distribution of :math:`c`) for
# :math:`n = 10, 20, 50, 200`.
#
# A worked solution is in :doc:`/exercises/evaluation`.
