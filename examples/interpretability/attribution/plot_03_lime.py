r"""
LIME: local surrogate models (Ribeiro, Singh and Guestrin, 2016)
================================================================

LIME explains one prediction of any black box :math:`f` by fitting a simple
model near it. Superpixels are switched on and off at random (:math:`z \in
\{0, 1\}^m`), the black box scores each perturbed image, and a weighted ridge
regression on :math:`z` is the explanation:

.. math::

   g = \arg\min_{g \in G} \sum_z \pi_x(z)\bigl(f(h_x(z)) - g(z)\bigr)^2 + \Omega(g),
   \qquad \pi_x(z) = \exp\!\Bigl(-\frac{d(z, \mathbf 1)^2}{\sigma^2}\Bigr).

The superpixels here are the four quadrants of an 8x8 shape image, so the
surrogate can be compared with the exact Shapley values of the same game.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.interpretability import exact_shapley, lime, score_function, shape_images
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.utils.models import grid_segments
from generativeaikit.interpretability.visualizers import plot_bars

model = unpack(checkpoint("image"), "model")
x, shape, _ = shape_images(16, seed=7)
segments = grid_segments()

# %%
# One explanation
# ---------------
# 200 perturbed images, a kernel width of 0.25 and a unit ridge penalty. The
# score is the weighted :math:`R^2` of the surrogate, its *local fidelity*.

f = score_function(model, int(shape[0]))
fit = lime(f, x[0], segments, 0.0, n_samples=200, seed=0)
print("coefficients", np.round(fit.coef, 3), f"intercept {fit.intercept:.3f}")
print(f"local fidelity R^2 {fit.score:.3f}")
assert 0.5 < fit.score <= 1.0

# %%
# Against exact Shapley values
# ----------------------------
# With four superpixels the 16 coalitions can be enumerated. LIME's
# coefficients are not Shapley values (its kernel is a heuristic), but on
# this nearly additive classifier they rank the quadrants the same way.

agreement = []
for i in range(len(x)):
    fi = score_function(model, int(shape[i]))
    coef = lime(fi, x[i], segments, 0.0, seed=0).coef
    agreement.append(np.corrcoef(coef, exact_shapley(fi, x[i], segments, 0.0).values)[0, 1])
print(f"correlation with exact Shapley: min {min(agreement):.3f}")
assert min(agreement) > 0.95

exact = exact_shapley(f, x[0], segments, 0.0)
fig, (a0, a1) = plt.subplots(1, 2, figsize=(8, 3.4))
a0.imshow(x[0].reshape(8, 8, 3))
a0.axis("off")
plot_bars(
    fit.coef,
    ["top left", "top right", "bottom left", "bottom right"],
    a1,
    reference=exact.values,
    title="LIME (bars) and exact Shapley",
)
fig.tight_layout()

# %%
# Sampling noise
# --------------
# The explanation is random. Ten seeds give ten surrogates; their spread
# shrinks as the number of samples grows.

spread = {
    n: np.std([lime(f, x[0], segments, 0.0, n_samples=n, seed=s).coef for s in range(10)], 0).mean()
    for n in (20, 400)
}
print({n: round(float(v), 4) for n, v in spread.items()})
assert spread[400] < spread[20]

plt.show()

# %%
# Exercise
# --------
# Shrink the kernel width to 0.05. Which coalitions keep any weight, and what
# happens to the fidelity score?
#
# A worked solution is in :doc:`/exercises/interpretability`.
