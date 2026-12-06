r"""
MAUVE (2021)
============

Pillutla, Swayamdipta, Zellers, Thickstun, Welleck, Choi and Harchaoui
measured the gap between human text :math:`P` and model text :math:`Q` with
the divergence frontier of the two quantized feature distributions. For
the mixtures :math:`R_\lambda = \lambda P + (1 - \lambda) Q` the frontier is

.. math::

   \mathcal{C}(P, Q) = \Big\{\big(e^{-c\,\mathrm{KL}(Q \| R_\lambda)},\;
   e^{-c\,\mathrm{KL}(P \| R_\lambda)}\big) : \lambda \in (0, 1)\Big\},

and MAUVE is the area under it: 1 when :math:`P = Q` and near 0 when they
are disjoint. Both KL directions count, so it penalises the model for text
humans never write and for text it never produces.

**Stand-in for a language model's embeddings.** The original quantizes
GPT-2 features of real text. Here "human" and "model" samples are
Gaussian-mixture points passed through a fixed random projection. The model
degenerates by putting a growing share of its samples on one repetitive mode.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
means = 3.0 * np.eye(5)
net = ev.random_projection(5, 16, seed=0)
human = ev.extract(net, ev.gaussian_mixture_features(2000, means, 0.5, seed=1).x)


def model(repeat: float, seed: int) -> np.ndarray:
    w = np.full(5, (1 - repeat) / 5)
    w[0] += repeat
    return ev.extract(net, ev.gaussian_mixture_features(2000, means, 0.5, seed, w).x)


# %%
# MAUVE as the model degenerates
# ------------------------------

repeats = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
results = {}
for r in repeats:
    h = ev.quantize(human, model(float(r), seed=2), clusters=10, seed=0)
    results[f"{r:.0%} repeated"] = ev.mauve(h.p, h.q)
scores = np.array([m.score for m in results.values()])
print("MAUVE:", np.round(scores, 3))
assert np.all(np.diff(scores) < 0) and scores[0] > 0.97 and scores[-1] < 0.4

# %%
# An independent check
# --------------------
# Rebuild one point of the frontier from the KL definition.

h = ev.quantize(human, model(0.6, seed=2), clusters=10, seed=0)
m = ev.mauve(h.p, h.q, n_points=101)
lam = 30 / 102  # the grid is k / (n_points + 1)
r_mix = lam * h.p + (1 - lam) * h.q
x = np.exp(-5 * ev.kl_divergence(h.q, r_mix))
y = np.exp(-5 * ev.kl_divergence(h.p, r_mix))
assert np.min(np.hypot(m.x - x, m.y - y)) < 1e-12

fig, ax = plt.subplots(figsize=(5.5, 5))
shown = {k: results[k] for k in list(results)[::2]}
plots.plot_mauve_curve(shown, ax=ax)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The scaling constant :math:`c` changes the numbers but not the ranking.
# Recompute the six scores with ``scaling`` 1, 5 and 20 and check that the
# order is the same.
#
# A worked solution is in :doc:`/exercises/evaluation`.
