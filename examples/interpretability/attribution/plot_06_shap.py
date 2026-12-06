r"""
SHAP: Shapley values as explanations (Lundberg and Lee, 2017)
=============================================================

Shapley (1953) split the value of a cooperative game among its players as
each player's average marginal contribution over all orders of arrival:

.. math::

   \phi_i = \sum_{S \subseteq N \setminus \{i\}}
   \frac{|S|!\,(m - |S| - 1)!}{m!}\bigl(v(S \cup \{i\}) - v(S)\bigr).

It is the only split that is efficient (:math:`\sum_i \phi_i = v(N) -
v(\emptyset)`), symmetric, linear and gives null players nothing. Lundberg
and Lee unified LIME, DeepLIFT and others as *additive feature attributions*
and showed that weighted least squares with the *Shapley kernel*

.. math::

   \pi(z) = \frac{m - 1}{\binom{m}{|z|}\, |z|\, (m - |z|)}

recovers the Shapley values. That is Kernel SHAP. Here the players are the
four quadrants of a shape image, and :math:`v(S)` is the class logit with
the other quadrants blacked out.
"""

# %%
from itertools import permutations

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.interpretability import (
    all_coalitions,
    coalition_values,
    exact_shapley,
    kernel_shap,
    score_function,
    shape_images,
)
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.utils.models import grid_segments
from generativeaikit.interpretability.visualizers import plot_bars, plot_shapley

model = unpack(checkpoint("image"), "model")
x, shape, _ = shape_images(16, seed=7)
segments = grid_segments()
f = score_function(model, int(shape[0]))

# %%
# The exact values
# ----------------
# Sixteen coalitions. The values satisfy efficiency to machine precision, and
# they match a direct average over all 24 orders of arrival.

exact = exact_shapley(f, x[0], segments, 0.0)
coalitions = all_coalitions(4)
v = dict(
    zip(
        map(tuple, coalitions.astype(int)),
        coalition_values(f, x[0], segments, coalitions),
        strict=True,
    )
)
print("phi", np.round(exact.values, 4), f"v(empty) {exact.base_value:.4f}")
assert abs(exact.values.sum() - (v[(1, 1, 1, 1)] - v[(0, 0, 0, 0)])) < 1e-10

orders = list(permutations(range(4)))
by_order = np.zeros(4)
for order in orders:
    z = np.zeros(4, dtype=int)
    for i in order:
        before = v[tuple(z)]
        z[i] = 1
        by_order[i] += v[tuple(z)] - before
assert np.allclose(by_order / len(orders), exact.values)

# %%
# Kernel SHAP
# -----------
# Over every coalition the weighted regression gives the exact values. With
# sampled coalitions it is an estimate whose error falls with the sample size.

assert np.allclose(kernel_shap(f, x[0], segments, 0.0).values, exact.values)
errors = {
    n: np.mean(
        [
            np.abs(
                kernel_shap(f, x[0], segments, 0.0, n_samples=n, seed=s).values - exact.values
            ).max()
            for s in range(20)
        ]
    )
    for n in (6, 12, 48)
}
print({n: round(float(e), 4) for n, e in errors.items()})
assert errors[48] < errors[6]

fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(11, 3.3))
a0.imshow(x[0].reshape(8, 8, 3))
a0.axis("off")
plot_shapley(kernel_shap(f, x[0], segments, 0.0, n_samples=6, seed=0), exact, a1)
a1.set_title("6 sampled coalitions vs exact")
plot_bars(
    np.array(list(errors.values())),
    [str(n) for n in errors],
    a2,
    title="mean max error by sample size",
)
fig.tight_layout()

# %%
# Symmetry and the null player
# ----------------------------
# A quadrant with no ink and no effect gets exactly zero; two quadrants that
# are swapped by a game's symmetry get equal shares. A hand-made game checks
# both properties.


def game(inputs: np.ndarray) -> np.ndarray:
    # quadrants 0 and 1 interact symmetrically, quadrant 3 is a null player
    q = inputs.reshape(len(inputs), 2, 4, 2, 4, 3).sum(axis=(2, 4, 5)).reshape(-1, 4)
    return q[:, 0] * q[:, 1] + q[:, 2]


toy = exact_shapley(game, np.ones(192), segments, 0.0).values
assert abs(toy[0] - toy[1]) < 1e-10 and abs(toy[3]) < 1e-10

plt.show()

# %%
# Exercise
# --------
# Explain the *probability* of the class instead of its logit
# (``score_function(model, c, prob=True)``). Is the ranking of the quadrants
# the same? Why can the two disagree?
#
# A worked solution is in :doc:`/exercises/interpretability`.
