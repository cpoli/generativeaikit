r"""
Precision and recall for distributions (2018)
=============================================

Sajjadi, Bachem, Lucic, Bousquet and Gelly observed that one number such
as FID cannot separate two failures: samples that are unrealistic (low
precision) and modes that are never generated (low recall). After
quantizing reference and model features into :math:`k`-means histograms
:math:`P` and :math:`Q`, they trace a whole curve

.. math::

   \alpha(\lambda) = \sum_\omega \min\big(\lambda P(\omega), Q(\omega)\big), \qquad
   \beta(\lambda) = \alpha(\lambda) / \lambda, \qquad \lambda \in (0, \infty),

and summarise it by :math:`F_8` (recall-weighted) and :math:`F_{1/8}`
(precision-weighted).

**Stand-in for Inception.** Features are Gaussian-mixture points mapped
through a fixed random projection and ``tanh``, not Inception embeddings.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
means = 3.0 * np.eye(6)
net = ev.random_projection(6, 16, seed=0)


def feats(m: np.ndarray, n: int, seed: int) -> np.ndarray:
    return ev.extract(net, ev.gaussian_mixture_features(n, m, 0.4, seed=seed).x)


real = feats(means, 1500, 1)
extra = np.vstack([means, -3.0 * np.eye(6)[:3]])  # three modes that do not exist
models = {
    "good": feats(means, 1500, 2),
    "drops 3 modes": feats(means[:3], 1500, 3),
    "invents 3 modes": feats(extra, 1500, 4),
}

# %%
# Two failure modes, two numbers
# ------------------------------

curves = {
    n: ev.prd_scores(real, x, clusters=18, runs=3, seed=0, n_angles=301) for n, x in models.items()
}
for n, c in curves.items():
    print(f"{n:>16}: F_8 (recall) {c.f_beta(8):.2f}   F_1/8 (precision) {c.f_beta(1 / 8):.2f}")
    print(f"{'':>16}  FID {ev.fid(real, models[n]):.3f}")
drop, invent = curves["drops 3 modes"], curves["invents 3 modes"]
assert drop.f_beta(1 / 8) > 0.9 and drop.f_beta(8) < 0.7
assert invent.f_beta(8) > 0.9 and invent.f_beta(1 / 8) < 0.8
assert curves["good"].f_beta(8) > 0.9 and curves["good"].f_beta(1 / 8) > 0.9

# %%
# An independent check
# --------------------
# For histograms the curve's endpoints are known: as :math:`\lambda \to
# \infty` precision tends to the model mass on reference-supported bins,
# and as :math:`\lambda \to 0` recall tends to the reference mass on
# model-supported bins.

h = ev.quantize(real, models["drops 3 modes"], clusters=18, seed=0)
c = ev.prd_curve(h.p, h.q, 2001)
assert abs(c.precision[-1] - h.q[h.p > 0].sum()) < 1e-2
assert abs(c.recall[0] - h.p[h.q > 0].sum()) < 1e-2

fig, ax = plt.subplots(figsize=(5, 4.5))
plots.plot_prd_curves(curves, ax=ax)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Vary the number of clusters from 5 to 60 for the "drops 3 modes" model.
# Why do the curves become unreliable when there are more clusters than
# the samples can fill?
#
# A worked solution is in :doc:`/exercises/evaluation`.
