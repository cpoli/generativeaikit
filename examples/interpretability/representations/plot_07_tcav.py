r"""
Testing with concept activation vectors (Kim et al., 2018)
==========================================================

TCAV asks whether a human concept matters to a class. Collect examples of the
concept and random examples, read their activations at a layer and fit a linear
classifier between them; its unit normal :math:`v_C` is the *concept activation
vector*. The concept's sensitivity for an input is the directional derivative of the
class logit along it, and the TCAV score is the fraction of the class's inputs where
it is positive:

.. math::

   S_{C,k}(x) = \nabla h_k\bigl(f_\ell(x)\bigr) \cdot v_C, \qquad
   \mathrm{TCAV}_{C,k} = \frac{|\{x \in X_k : S_{C,k}(x) > 0\}|}{|X_k|}.

One CAV can be an accident of the random set, so the test is repeated against
several random sets and compared with CAVs between two random sets (the null). A
concept matters when its scores sit away from the null's.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit.interpretability import concept_activation_vector, shape_images, tcav
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.utils.models import mlp_head, mlp_hidden

model = unpack(checkpoint("image"), "model")
x, shape, colour = shape_images(1200, seed=11)
hidden = mlp_hidden(model, x, 1)
head = mlp_head(model, 1)
rng = np.random.default_rng(0)
randoms = [hidden[rng.choice(len(x), 50, replace=False)] for _ in range(6)]

# %%
# Concepts
# --------
# For each shape class, two concepts: 50 *other* images of that shape and 50 red
# images. The inputs scored are 100 further images of the class.

rows = []
for k, name in enumerate(datasets.SHAPES):
    inputs = hidden[shape == k][50:150]
    own = tcav(head, inputs, k, hidden[shape == k][:50], randoms)
    red = tcav(head, inputs, k, hidden[colour == 0][:50], randoms)
    rows.append((name, own, red))
    print(f"{name:8s} shape {own.scores}  red {red.scores}  null {own.null}")

# %%
# The class's own shape is a concept that matters everywhere: every random set gives
# a score of one. Red gives scores that swing with the random set, as the null does.
# That is the test's verdict: the colour is not what the shape classifier relies on.

for _, own, red in rows:
    assert np.all(own.scores == 1.0)
    assert 0.0 < red.scores.mean() < 1.0
null_spread = np.concatenate([own.null for _, own, _ in rows])
assert null_spread.min() < 0.5 < null_spread.max()

# %%
# A CAV is a direction that separates
# -----------------------------------
# Projected on the CAV, held-out squares sit above held-out random images. The CAV
# is a logistic-regression normal, not the difference of means: with 32 correlated
# units the two can point quite differently (their cosine is small here).

square = hidden[shape == 1]
cav = concept_activation_vector(square[:50], randoms[0])
mean_dir = square[:50].mean(0) - randoms[0].mean(0)
cosine = cav @ mean_dir / np.linalg.norm(mean_dir)
held_out = hidden[rng.choice(len(x), 200, replace=False)]
separation = np.mean((square[50:250] @ cav)[:, None] > (held_out @ cav)[None, :])
print(f"P(square projects above a random image) {separation:.3f}; cosine {cosine:.3f}")
assert separation > 0.6

fig, ax = plt.subplots(figsize=(7, 3.5))
for i, (_, own, red) in enumerate(rows):
    ax.plot(np.full(6, i - 0.15), own.scores, "o", color="#2563eb", label="own shape" * (i == 0))
    ax.plot(np.full(6, i), red.scores, "s", color="#dc2626", label="red" * (i == 0))
    ax.plot(np.full(6, i + 0.15), own.null, "x", color="#94a3b8", label="null" * (i == 0))
ax.set_xticks(range(4), list(datasets.SHAPES))
ax.set_ylabel("TCAV score")
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Repeat the test with only two random sets of 10 images each. How often does the
# red concept now look as if it matters?
#
# A worked solution is in :doc:`/exercises/interpretability`.
