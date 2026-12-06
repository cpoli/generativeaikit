r"""
2023 -- BLIP-2: a Q-Former compresses the image
===============================================

BLIP-2 (Li et al., 2023) bridges a frozen image encoder and a frozen LM with a
Q-Former: a few learned queries :math:`Q` cross-attend to the image features :math:`V`
and the result, projected to word-embedding width, is a short soft prompt,

.. math::

   P = W\,\mathrm{FFN}(Q + \mathrm{XAttn}(Q, V)) \in \mathbb{R}^{m \times d}.

However many patches the image has, only :math:`m` tokens reach the LM. Here
:math:`m = 2` queries replace five ViT tokens.
"""

# %%
import matplotlib.pyplot as plt

from generativeaikit.multimodal import (
    BLIP2,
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

bridge = BLIP2(vit, lm, n_queries=2, seed=0)
prefix = bridge.prefix(bridge.features(test.images[:3]))
print(f"{bridge.features(test.images[:1]).shape[1]} ViT tokens become {prefix.shape[1]} queries")
assert prefix.shape == (3, 2, 32)
n_train = sum(p.data.size for p in trainable(bridge))
result = train_bridge(bridge, data, steps=800, batch=32, lr=1e-2, seed=0)
got = attribute_scores(bridge.caption(test.images), test)

scores = {"text only": text_only, "BLIP-2": got}
print(f"{n_train} trainable parameters, final loss {result.losses[-1]:.3f}")
for k in ("shape", "colour", "size", "position", "exact"):
    print(f"{k:8s} text only {getattr(text_only, k):.2f}  BLIP-2 {getattr(got, k):.2f}")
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
# Vary the number of queries from 1 to 4. Which attribute suffers most with one query?
# See :doc:`/exercises/multimodal`.
