r"""
2016 -- PixelCNN: images one pixel at a time
============================================

PixelCNN (van den Oord et al., 2016) writes an image as a product of per-pixel
conditionals in raster order, :math:`p(x \mid h) = \prod_i p(x_i \mid x_{<i}, h)`, and
computes every conditional in one pass with convolutions masked so pixel :math:`i`
never sees itself or later pixels (mask A in the first layer, B after). The condition
:math:`h`, here one-hot shape, size and position, is added to every layer. Images are
binary silhouettes, so the likelihood is in bits per pixel.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.multimodal import (
    PixelCNN,
    binarize,
    image_text,
    independent_bits,
    train_pixelcnn,
)
from generativeaikit.multimodal.visualizers.plots import plot_image_grid


def condition(d):
    """One-hot shape, size and position of each image."""
    return np.concatenate([np.eye(4)[d.shape], np.eye(2)[d.size], np.eye(4)[d.position]], 1)


data, test = image_text(2000, seed=0), image_text(300, seed=1)
x, xt = binarize(data), binarize(test)
indep = independent_bits(x, xt)
plain = PixelCNN(channels=16, n_layers=3, seed=0)
train_pixelcnn(plain, x, steps=500, batch=32, lr=1e-2, seed=0)
cond = PixelCNN(channels=16, n_layers=3, cond_dim=10, seed=0)
train_pixelcnn(cond, x, condition(data), steps=500, batch=32, lr=1e-2, seed=0)
bits = {
    "independent pixels": indep,
    "PixelCNN": plain.bits_per_pixel(xt),
    "conditional PixelCNN": cond.bits_per_pixel(xt, condition(test)),
}
for name, b in bits.items():
    print(f"{name:22s} {b:.3f} bits/pixel on held-out images")
assert bits["conditional PixelCNN"] < bits["PixelCNN"] < 0.5 * indep

samples = cond.sample(8, h=condition(test)[:8], seed=0)
agree = float((samples == xt[:8]).mean())
print(f"samples agree with the described silhouettes on {agree:.2f} of pixels")
assert agree > 0.8

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3))
plot_image_grid(xt[:8].astype(float), cols=8, ax=ax1)
ax1.set_title("held-out silhouettes")
plot_image_grid(samples.astype(float), cols=8, ax=ax2)
ax2.set_title("samples given their shape, size, position")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Replace mask A by mask B in the first layer. What happens to the training loss and to
# the samples? See :doc:`/exercises/multimodal`.
