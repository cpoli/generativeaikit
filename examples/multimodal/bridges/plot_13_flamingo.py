r"""
2022 -- Flamingo: gated cross-attention into a frozen LM
========================================================

Flamingo (Alayrac et al., 2022) keeps a pretrained vision encoder and language model
frozen and inserts new cross-attention layers before each LM block, each scaled by a
gate that starts at zero,

.. math::

   x \leftarrow x + \tanh(\alpha)\,\mathrm{XAttn}(x, V), \qquad \alpha_0 = 0,

so at initialisation the model is exactly the frozen LM, and training only opens the
gates as far as the image helps. Here the LM was trained on captions with only some
words visible, so without the image it can only guess.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.multimodal import (
    Flamingo,
    ViT,
    attribute_scores,
    caption_lm,
    image_text,
    text_only_captions,
    train_bridge,
    train_vit,
)
from generativeaikit.multimodal.utils.lm import trainable
from generativeaikit.multimodal.visualizers.plots import plot_attribute_scores, plot_image_grid

data, test = image_text(1500, seed=0), image_text(300, seed=1)
vit = ViT(patch=4, d_model=24, n_layers=1, n_heads=2, seed=0)
train_vit(vit, data, steps=300, batch=64, lr=3e-3, seed=0)
lm = caption_lm(data, d_model=32, n_layers=1, steps=300)
text_only = attribute_scores(text_only_captions(lm, len(test.captions)), test)
print(f"frozen ViT {vit.num_parameters()} and LM {lm.num_parameters()} parameters")

bridge = Flamingo(vit, lm, seed=0)
ids = test.tokens[:8, :-1]
with nn.no_grad():
    before = bridge(test.images[:8], ids).data
    plain = lm(ids).data
print(f"closed gates reproduce the frozen LM: max difference {np.abs(before - plain).max():.1e}")
assert np.allclose(before, plain)
n_train = sum(p.data.size for p in trainable(bridge))
result = train_bridge(bridge, data, steps=800, batch=32, lr=1e-2, seed=0)
got = attribute_scores(bridge.caption(test.images), test)

scores = {"text only": text_only, "Flamingo": got}
print(f"{n_train} trainable parameters, final loss {result.losses[-1]:.3f}")
for k in ("shape", "colour", "size", "position", "exact"):
    print(f"{k:8s} text only {getattr(text_only, k):.2f}  Flamingo {getattr(got, k):.2f}")
assert all(getattr(got, k) > getattr(text_only, k) + 0.2 for k in ("shape", "size", "position"))

captions = bridge.caption(test.images[:4])
for c in captions:
    print(" ", c)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
plot_image_grid(test.images[:4], cols=4, ax=ax1)
ax1.set_title("held-out images, captions printed above")
plot_attribute_scores(scores, ax=ax2)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Freeze the gates at a fixed value of 1 and train only the attention. Is training less stable?
# See :doc:`/exercises/multimodal`.
