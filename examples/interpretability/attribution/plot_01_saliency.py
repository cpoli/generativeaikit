r"""
Saliency maps (Simonyan, Vedaldi and Zisserman, 2013)
=====================================================

For an image classifier with class score :math:`S_c(I)`, Simonyan, Vedaldi and
Zisserman read a first-order Taylor expansion around an image :math:`I_0`,

.. math::

   S_c(I) \approx w^\top I + b, \qquad w = \frac{\partial S_c}{\partial I}\Big|_{I_0},

as saying which pixels the score is most sensitive to. The saliency map is
:math:`M_{ij} = \max_{\text{channel}} |w_{ij,\text{ch}}|`. The same gradient,
ascended from a blank image with an :math:`L_2` penalty, gives a *class model*
image: :math:`\arg\max_I S_c(I) - \lambda \lVert I \rVert^2`.

The model is a ReLU MLP ``192 -> 32 -> 4`` that classifies the shape of 8x8
coloured images (circle, square, triangle, bar), loaded from a checkpoint.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.interpretability import input_gradient, saliency, shape_images
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.visualizers import plot_image_attribution

model = unpack(checkpoint("image"), "model")
x, shape, colour = shape_images(200, seed=7)
with nn.no_grad():
    predicted = model(nn.Tensor(x)).data.argmax(axis=1)
print(f"test accuracy {np.mean(predicted == shape):.3f}")
assert np.mean(predicted == shape) > 0.95

# %%
# The gradient is the gradient
# ----------------------------
# The map is built from ``input_gradient``, one backward pass through the
# engine. A central finite difference on a few pixels checks it independently.

g = input_gradient(model, x[:1], shape[:1])[0]
eps = 1e-5
for j in (0, 50, 101, 191):
    e = np.zeros(192)
    e[j] = eps
    with nn.no_grad():
        up = model(nn.Tensor(x[:1] + e)).data[0, shape[0]]
        down = model(nn.Tensor(x[:1] - e)).data[0, shape[0]]
    assert abs((up - down) / (2 * eps) - g[j]) < 1e-6

# %%
# One map per image
# -----------------
# The maps are class-specific: the same image explained for a different class
# gives a different map. Note where the weight falls. Much of it lands on
# *background* pixels around the shape, because an MLP tells a square from a
# circle partly by the absence of ink at the corners. Saliency shows where the
# score is sensitive, not where the object is.

maps = saliency(model, x, shape, channels=3)
other = saliency(model, x, (shape + 1) % 4, channels=3)
ink = x.reshape(len(x), 64, 3).max(axis=2) > 0
print(f"mean saliency on the shape {maps[ink].mean():.3f}, off it {maps[~ink].mean():.3f}")
assert maps.shape == (200, 64)
assert np.mean(np.abs(maps - other)) > 0.1 * np.mean(maps)

fig, axes = plt.subplots(2, 4, figsize=(9, 4.6))
for k in range(4):
    i = int(np.flatnonzero(shape == k)[0])
    image = x[i].reshape(8, 8, 3)
    axes[0, k].imshow(image)
    axes[0, k].set_title(datasets.SHAPES[k])
    axes[0, k].axis("off")
    plot_image_attribution(image, maps[i].reshape(8, 8), axes[1, k], "saliency")
fig.tight_layout()

# %%
# A class model image
# -------------------
# Gradient ascent on a blank image for 200 steps with :math:`\lambda = 0.05`
# gives an input the model calls a square with near certainty, although no
# training image looks like it.

c, lam = 1, 0.05
image = np.zeros((1, 192))
for _ in range(200):
    image += 0.1 * (input_gradient(model, image, c) - 2 * lam * image)
with nn.no_grad():
    p = nn.softmax(model(nn.Tensor(image))).data[0]
print(f"p({datasets.SHAPES[c]}) = {p[c]:.4f}")
assert p[c] > 0.99

fig, ax = plt.subplots(figsize=(3, 3))
ax.imshow(np.clip(image.reshape(8, 8, 3) / image.max(), 0, 1))
ax.set_title(f"class model: {datasets.SHAPES[c]}")
ax.axis("off")

plt.show()

# %%
# Exercise
# --------
# Raise :math:`\lambda` to 1. What happens to the class model image and to the
# model's confidence in it?
#
# A worked solution is in :doc:`/exercises/interpretability`.
