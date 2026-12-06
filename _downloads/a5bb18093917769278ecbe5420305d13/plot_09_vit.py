r"""
2020 -- ViT: an image is a sequence of patches
==============================================

The vision transformer (Dosovitskiy et al., 2020) cuts an image into :math:`N` patches,
embeds each linearly, prepends a learned ``[CLS]`` token and adds learned positions,

.. math::

   z_0 = [x_\text{cls};\, x_p^1 E;\, \dots;\, x_p^N E] + E_\text{pos},

then runs bidirectional transformer blocks and classifies from the ``[CLS]`` output.
Without :math:`E_\text{pos}` attention is permutation invariant, so the model cannot
tell where a patch came from: shuffling the patches does not change its answer.
"""

# %%
import dataclasses

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.multimodal import ViT, image_text, patches, train_vit, vit_scores
from generativeaikit.multimodal.visualizers.plots import plot_attribute_scores, plot_image_grid


def shuffle_patches(images, p, seed=0):
    """Permute the ``p x p`` patches of every image the same way."""
    n, H, W, C = images.shape
    g = H // p
    x = images.reshape(n, g, p, g, p, C).transpose(0, 1, 3, 2, 4, 5).reshape(n, g * g, p, p, C)
    x = x[:, np.random.default_rng(seed).permutation(g * g)]
    return x.reshape(n, g, g, p, p, C).transpose(0, 1, 3, 2, 4, 5).reshape(n, H, W, C)


data, test = image_text(1500, seed=0), image_text(300, seed=1)
print(f"an 8x8 image becomes {patches(test.images[:1], 2).shape[1]} patch tokens")
shuffled = dataclasses.replace(test, images=shuffle_patches(test.images, 2))
scores = {}
for pos in (True, False):
    vit = ViT(patch=2, d_model=32, n_layers=2, n_heads=2, positions=pos, seed=0)
    train_vit(vit, data, steps=500, batch=64, lr=3e-3, seed=0)
    name = "positions" if pos else "no positions"
    scores[name], scores[name + ", shuffled"] = vit_scores(vit, test), vit_scores(vit, shuffled)
    print(
        f"{name:12s} {vit.num_parameters()} parameters: position {scores[name].position:.2f}, "
        f"shuffled patches {scores[name + ', shuffled'].position:.2f}"
    )
assert scores["positions"].exact > 0.95 and scores["no positions"].position < 0.75
assert abs(scores["no positions"].position - scores["no positions, shuffled"].position) < 1e-10

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
plot_image_grid(np.concatenate([test.images[:4], shuffled.images[:4]]), cols=4, ax=ax1)
ax1.set_title("images and shuffled patches")
plot_attribute_scores(scores, ax=ax2)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Replace the learned positions with fixed sinusoidal ones. Does the model still learn
# position? See :doc:`/exercises/multimodal`.
