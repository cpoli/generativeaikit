r"""
Layer-wise relevance propagation (Bach et al., 2015)
====================================================

A gradient says how the score would change; Bach and colleagues asked how the score is made
up. They send it back through the network under a conservation rule: each neuron
hands its relevance on to its inputs in full,

.. math::

   R_i = \sum_j \frac{a_i w_{ij}}{\sum_{i'} a_{i'} w_{i'j} + b_j}\, R_j.

DeepLIFT (Shrikumar, Greenside and Kundaje, 2017) does the same for the *difference* from a
reference input, with :math:`\Delta a_j / \Delta z_j` in place of the slope of each ReLU, so
that the contributions add up to :math:`f(x) - f(x')`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.interpretability import deeplift, input_gradient, lrp, shape_images
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.visualizers import plot_curves, plot_image_attribution

# %%
# A saturated unit
# ----------------
# :math:`f(x) = 1 - \mathrm{relu}(1 - x_1 - x_2)` rises from 0 to 1 and then stays flat. At
# :math:`x = (1, 1)` the gradient is zero, and so is anything built on it at that point,
# basic relevance propagation included. DeepLIFT compares with the reference
# :math:`x' = 0` and splits the rise equally.

toy = nn.MLP([2, 1, 1], activation="relu", rng=0)
toy.layers[0].weight.data, toy.layers[0].bias.data = np.array([[-1.0], [-1.0]]), np.array([1.0])
toy.layers[1].weight.data, toy.layers[1].bias.data = np.array([[-1.0]]), np.array([1.0])
one = np.array([[1.0, 1.0]])
print("gradient", input_gradient(toy, one, 0)[0], "DeepLIFT", deeplift(toy, one, 0)[0])
assert np.all(input_gradient(toy, one, 0) == 0) and np.all(lrp(toy, one, 0) == 0)
assert np.allclose(deeplift(toy, one, 0), 0.5)

# %%
# Conservation on the shape classifier
# ------------------------------------
# In a ReLU network the basic rule equals gradient times input, and the biases keep part of
# the score. The ``"zplus"`` rule uses positive weights only: it conserves the score up
# to a tiny stabilizer and never gives negative relevance. DeepLIFT is exact for the
# difference from black.

model = unpack(checkpoint("image"), "model")
x, shape, _ = shape_images(400, seed=7)
rows = np.arange(len(x))


def score(images: np.ndarray) -> np.ndarray:
    with nn.no_grad():
        return model(nn.Tensor(images)).data[rows, shape]


maps = {
    "gradient size": np.abs(input_gradient(model, x, shape)),
    "LRP": lrp(model, x, shape),
    "LRP, zplus": lrp(model, x, shape, rule="zplus"),
    "DeepLIFT": deeplift(model, x, shape),
}
assert np.allclose(maps["LRP"], x * input_gradient(model, x, shape), atol=0.02)
assert np.allclose(maps["LRP, zplus"].sum(axis=1), score(x), rtol=0.02)
assert np.allclose(maps["DeepLIFT"].sum(axis=1), score(x) - score(0 * x))
assert maps["LRP, zplus"].min() >= 0

# %%
# Deleting pixels
# ---------------
# If a map is right, blackening its top pixels should lower the score fast. Relevance does
# much better than blackening inked pixels at random. The size of the gradient does no better
# than random, because it often points at background that is black already. On this small
# network the relevance maps differ little from one another.

pixels = {name: m.reshape(-1, 64, 3).sum(axis=2) for name, m in maps.items()}
ink = x.reshape(-1, 64, 3).sum(axis=2) > 0
pixels["random ink"] = np.where(ink, np.random.default_rng(0).random(ink.shape), -1.0)
counts = np.array([0, 1, 2, 4, 6, 8, 12])
drops = {}
for name, p in pixels.items():
    order, drop = np.argsort(-p, axis=1), []
    for k in counts:
        z = x.reshape(-1, 64, 3).copy()
        z[rows[:, None], order[:, :k]] = 0.0
        drop.append((score(x) - score(z.reshape(len(x), -1))).mean())
    drops[name] = np.array(drop)
print({name: round(float(d[3]), 1) for name, d in drops.items()}, "after 4 pixels")
for name in ("LRP", "LRP, zplus", "DeepLIFT"):
    assert drops[name][3] > 2 * drops["random ink"][3]
assert drops["gradient size"][3] < 1.3 * drops["random ink"][3]

fig, axes = plt.subplots(1, 4, figsize=(12, 3.2), width_ratios=[1, 1, 1, 1.9])
i = int(np.flatnonzero(shape == 1)[0])
for ax, name in zip(axes, ("gradient size", "LRP, zplus", "DeepLIFT"), strict=False):
    plot_image_attribution(x[i].reshape(8, 8, 3), pixels[name][i].reshape(8, 8), ax, name)
plot_curves(counts, drops, ax=axes[3], xlabel="pixels deleted", ylabel="drop in logit")
axes[3].set_ylim(top=19)
axes[3].legend(loc="upper left", ncols=2, fontsize=8)
axes[3].set_title(f"score of the true shape (left: {datasets.SHAPES[1]})", fontsize=10)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The rule adds a small ``eps`` to each denominator. Raise it from ``1e-6`` to 10 with the
# ``"zplus"`` rule. What happens to the conservation of relevance?
#
# A worked solution is in :doc:`/exercises/interpretability`.
