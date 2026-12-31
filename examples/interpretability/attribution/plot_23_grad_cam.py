r"""
Grad-CAM (Selvaraju et al., 2017)
=================================

Pixel gradients are noisy, while the last convolutional layer of a network still knows
*where* things are and already responds to *what* they are. Selvaraju and colleagues
weighted its channels :math:`A^k` by the average gradient of the class score,

.. math::

   \alpha_k = \frac{1}{Z} \sum_{ij} \frac{\partial y_c}{\partial A^k_{ij}}, \qquad
   L_c = \mathrm{relu}\Bigl(\sum_k \alpha_k A^k\Bigr),

which works for any convolutional network without retraining. Ours ends in average pooling
and one linear layer, the case in which it reduces to the earlier class activation map of
Zhou and colleagues (2016).
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.interpretability import grad_cam, shape_scenes, train_shape_cnn

model = train_shape_cnn()
test = datasets.shapes(400, 8, seed=9)
with nn.no_grad():
    accuracy = (model(test.images).data.argmax(axis=1) == test.shape).mean()
print(f"accuracy on single shapes: {accuracy:.2f}")
assert accuracy > 0.95

# %%
# Two shapes in one image
# -----------------------
# The network learned from images with one shape. Average pooling lets it read a wider scene
# with two different ones. Asked for either shape, a faithful map must point to its side.

scenes, labels = shape_scenes(400, seed=5)
share = np.empty((400, 2))
for side in (0, 1):
    cam = grad_cam(model, scenes, labels[:, side])
    halves = np.stack([cam[:, :, :8].sum(axis=(1, 2)), cam[:, :, 8:].sum(axis=(1, 2))], axis=1)
    share[:, side] = halves[:, side] / halves.sum(axis=1)
pointing = (share > 0.5).mean(axis=0)
print(f"evidence mostly on the right side: {pointing}, mean share {share.mean():.2f}")
assert pointing.min() > 0.85

# %%
# The same image, two questions
# -----------------------------
# Changing only the class moves the map from one shape to the other. Some evidence stays on
# the wrong shape: corners and edges are shared between classes.

fig, axes = plt.subplots(3, 3, figsize=(9, 5.8))
for row, i in zip(axes, range(3), strict=True):
    row[0].imshow(scenes[i])
    row[0].set_title("scene", fontsize=10)
    for ax, k in zip(row[1:], labels[i], strict=True):
        ax.imshow(scenes[i].mean(axis=2), cmap="gray", vmin=0, vmax=1.5)
        ax.imshow(grad_cam(model, scenes[i : i + 1], int(k))[0], cmap="magma", alpha=0.7)
        ax.set_title(f"evidence for {datasets.SHAPES[k]}", fontsize=10)
    for ax in row:
        ax.set(xticks=[], yticks=[])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Ask for a shape that is *not* in the scene. Is the map empty?
#
# A worked solution is in :doc:`/exercises/interpretability`.
