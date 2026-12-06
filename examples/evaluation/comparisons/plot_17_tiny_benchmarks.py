r"""
tinyBenchmarks (2024)
=====================

Polo et al. showed that a full LLM benchmark can be estimated from about a
hundred well-chosen items. They fit a two-parameter item response theory
(IRT) model on many models' results,

.. math::

   P(\text{model } j \text{ solves item } i) = \sigma\big(a_i(\theta_j - b_i)\big),

pick *anchor* items as cluster medoids, and predict a new model's accuracy
either from the weighted anchor accuracy or with **p-IRT**: keep the anchor
results and fill every other item with its IRT probability at the fitted
:math:`\hat\theta`.

The benchmark here is simulated from the 2PL model itself: 60 "models" and
300 items, with 40 models used to fit the item parameters and 20 held out.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.utils import central_difference
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
data = ev.simulate_responses(60, 300, seed=0)
train, test = data.responses[:40], data.responses[40:]
fit = ev.fit_irt(train)
truth = test.mean(1)

# %%
# Estimating from a few items
# ---------------------------


def errors(n: int, seed: int) -> tuple[float, float, float]:
    anchors, weights = ev.select_anchor_items(train, n, seed)
    est = [
        ev.tiny_benchmark_estimate(
            row[anchors], anchors, weights, fit.discrimination, fit.difficulty
        )
        for row in test
    ]
    rand = np.random.default_rng(seed).choice(300, size=len(anchors), replace=False)
    return (
        float(np.mean(np.abs([e.anchor for e in est] - truth))),
        float(np.mean(np.abs([e.p_irt for e in est] - truth))),
        float(np.mean(np.abs(test[:, rand].mean(1) - truth))),
    )


sizes = np.array([5, 10, 20, 40])
table = np.array([np.mean([errors(int(n), s) for s in range(3)], axis=0) for n in sizes])
for n, (anc, pirt, rnd) in zip(sizes, table, strict=True):
    print(f"{n:3d} items: anchor {anc:.3f}  p-IRT {pirt:.3f}  random {rnd:.3f}")
assert np.all(table[:, 1] < table[:, 2])
assert table[-1, 1] < table[0, 1]

# %%
# An independent check
# --------------------
# The hand-written IRT gradients against central differences.

rng = np.random.default_rng(3)
small = train[:5, :7]
th, al, b = rng.normal(size=5), 0.3 * rng.normal(size=7), rng.normal(size=7)
_, g_th, g_al, g_b = ev.irt_loss_and_gradients(th, al, b, small)
num = central_difference(lambda t: ev.irt_loss_and_gradients(t, al, b, small)[0], th)
assert np.allclose(num, g_th, atol=1e-8)
num = central_difference(lambda x: ev.irt_loss_and_gradients(th, x, b, small)[0], al)
assert np.allclose(num, g_al, atol=1e-8)
num = central_difference(lambda x: ev.irt_loss_and_gradients(th, al, x, small)[0], b)
assert np.allclose(num, g_b, atol=1e-8)
r_b = np.corrcoef(fit.difficulty, data.difficulty)[0, 1]
r_theta = np.corrcoef(fit.ability, data.ability[:40])[0, 1]
print(f"fitted vs true: difficulty r = {r_b:.2f}, ability r = {r_theta:.2f}")
assert r_b > 0.85 and r_theta > 0.95

fig, ax = plt.subplots(figsize=(6, 3.8))
curves = {"anchor": table[:, 0], "p-IRT": table[:, 1], "random subset": table[:, 2]}
plots.plot_curves(sizes, curves, "items evaluated", "mean absolute error", ax=ax)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The fitted item parameters only help if the new model resembles the old
# ones. Shift the held-out abilities by +2 (simulate them separately) and
# compare the p-IRT and random-subset errors again.
#
# A worked solution is in :doc:`/exercises/evaluation`.
