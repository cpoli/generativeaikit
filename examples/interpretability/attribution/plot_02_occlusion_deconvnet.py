r"""
Occlusion and the deconvnet (Zeiler and Fergus, 2014)
=====================================================

Zeiler and Fergus probed a convolutional network two ways. *Occlusion* slides
a grey patch over the image and records how far the correct class score
falls,

.. math::

   \Delta_s = S_c(x) - S_c\bigl(x \odot (1 - m_s) + b\, m_s\bigr),

for patch mask :math:`m_s` and baseline :math:`b`. It needs only forward
passes. The *deconvnet* projects a signal back to pixel space through the
transposed weights, passing it through each ReLU as :math:`\mathrm{relu}(g)`
rather than :math:`g \cdot \mathbb{1}[z > 0]`. Guided backpropagation
(Springenberg et al. 2015) applies both gates.

The model is the shape classifier of the saliency example.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.interpretability import deconvnet, input_gradient, occlusion, shape_images
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.utils.models import grid_segments
from generativeaikit.interpretability.visualizers import plot_image_attribution

model = unpack(checkpoint("image"), "model")
x, shape, _ = shape_images(64, seed=7)
rows = np.arange(len(x))

# %%
# Occlusion with 2x2 patches
# --------------------------
# Sixteen patches give sixteen forward passes per image. Hiding the two most
# damaging patches costs far more score than hiding two random ones.

segments = grid_segments(8, 2, 3)
drops = occlusion(model, x, shape, segments)
print(drops.shape)

with nn.no_grad():
    full = model(nn.Tensor(x)).data[rows, shape]


def hide(patches: np.ndarray) -> np.ndarray:
    masked = np.where((segments[None, :, None] == patches[:, None, :]).any(axis=2), 0.0, x)
    with nn.no_grad():
        return full - model(nn.Tensor(masked)).data[rows, shape]


rng = np.random.default_rng(0)
worst = hide(np.argsort(drops, axis=1)[:, -2:])
random = hide(np.stack([rng.choice(16, 2, replace=False) for _ in rows]))
print(f"drop from the two worst patches {worst.mean():.2f}, two random {random.mean():.2f}")
assert worst.mean() > 2 * random.mean()

# %%
# Three backward rules
# --------------------
# With the gradient rule the backward pass is the true gradient. With the
# deconvnet rule the ReLU gate ignores the forward pass, and this MLP has no
# max-pooling switches to carry it, so the map is the *same for every image*:
# it shows what the class detector looks for, not what this image contains.

grad = deconvnet(model, x, shape, rule="gradient")
assert np.allclose(grad, input_gradient(model, x, shape))
deconv = deconvnet(model, x, shape, rule="deconvnet")
same_class = shape == shape[0]
assert np.allclose(deconv[same_class], deconv[0])
guided = deconvnet(model, x, shape, rule="guided")
assert not np.allclose(guided[same_class], guided[0])

fig, axes = plt.subplots(2, 4, figsize=(9, 4.6))
for k, i in enumerate(np.flatnonzero(same_class)[:2]):
    image = x[i].reshape(8, 8, 3)
    maps = {
        "occlusion": drops[i][segments[::3]],
        "deconvnet": np.abs(deconv[i]).reshape(64, 3).max(axis=1),
        "guided": np.abs(guided[i]).reshape(64, 3).max(axis=1),
        "gradient": np.abs(grad[i]).reshape(64, 3).max(axis=1),
    }
    for j, (name, amap) in enumerate(maps.items()):
        plot_image_attribution(image, amap.reshape(8, 8), axes[k, j], name)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Occlude with a white patch (``baseline=1.0``) instead of black. Do the
# drops change, and why might the baseline matter more on these images than
# on photographs?
#
# A worked solution is in :doc:`/exercises/interpretability`.
