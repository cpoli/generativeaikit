r"""
Activation maximization (Erhan et al., 2009)
============================================

A saliency map explains one image. Erhan, Bengio, Courville and Vincent asked instead
which input a unit likes best, and found it by gradient ascent on the pixels:

.. math::

   x^* = \arg\max_{x \in [0, 1]^d} \; a(x) - \lambda R(x), \qquad
   R(x) = \sum_{i \sim j} (x_i - x_j)^2.

With :math:`\lambda = 0` the search is free to use patterns no real image contains. Olah,
Mordvintsev and Schubert (2017) made readable pictures of large vision networks by
penalizing such high frequencies, here through the roughness :math:`R` over neighbouring
pixels.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.interpretability import maximize_activation, roughness, shape_images
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack

model = unpack(checkpoint("image"), "model")
x, shape, _ = shape_images(3000, seed=7)
with nn.no_grad():
    logits = model(nn.Tensor(x)).data
best = logits.argmax(axis=0)
data_roughness = roughness(x.reshape(-1, 8, 8, 3)).mean()

# %%
# The preferred image of each class
# ---------------------------------
# The optimized images excite each class logit at least twice as much as the best of 3000
# real images. Without a penalty they are also several times rougher than real images.

penalties = [0.0, 0.3, 1.0, 3.0]
found = {
    lam: [
        maximize_activation(lambda q, k=k: model(q)[:, k], smoothness=lam)  # type: ignore[misc]
        for k in range(4)
    ]
    for lam in penalties
}
print("best real image", logits[best, np.arange(4)].round(1), "roughness", data_roughness.round(1))
for lam, results in found.items():
    print(
        f"penalty {lam}:",
        [round(r.activation, 1) for r in results],
        "roughness",
        [round(r.roughness, 1) for r in results],
    )
free = found[0.0]
assert all(r.activation > 1.8 * logits[best[k], k] for k, r in enumerate(free))
assert min(r.roughness for r in free) > 2 * data_roughness
assert all(r.roughness < data_roughness for r in found[1.0])

# %%
# What the images show
# --------------------
# None of them is a clean drawing of its shape. The classifier only has to tell four shapes
# apart, so its favourite input exaggerates the differences between them. The penalty
# removes the speckle and leaves broad regions of colour.

fig, axes = plt.subplots(4, 4, figsize=(7, 7.4))
rows = {"best real image": [x[i].reshape(8, 8, 3) for i in best]}
rows |= {f"penalty {lam:g}": [r.image for r in found[lam]] for lam in (0.0, 0.3, 1.0)}
for row, (name, images) in zip(axes, rows.items(), strict=True):
    for k, (ax, image) in enumerate(zip(row, images, strict=True)):
        ax.imshow(image)
        ax.set(xticks=[], yticks=[])
        if ax in axes[0]:
            ax.set_title(datasets.SHAPES[k])
    row[0].set_ylabel(name)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Start the search from five different seeds. Does it always end at the same image?
#
# A worked solution is in :doc:`/exercises/interpretability`.
