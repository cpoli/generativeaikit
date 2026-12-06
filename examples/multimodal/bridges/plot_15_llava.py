r"""
2023 -- LLaVA: one linear projection
====================================

LLaVA (Liu et al., 2023) shows how little a bridge needs to be: one linear map
:math:`W` sends every vision token :math:`v_j` into the LM's word-embedding space, and the
projected tokens are prepended to the text,

.. math::

   [W v_1, \dots, W v_N, e(w_1), \dots, e(w_T)] \to \mathrm{LM}.

Its first stage trains only :math:`W` with both models frozen, as here.
"""

# %%
import matplotlib.pyplot as plt

from generativeaikit.multimodal import (
    LLaVA,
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

bridge = LLaVA(vit, lm, seed=0)
n_train = sum(p.data.size for p in trainable(bridge))
result = train_bridge(bridge, data, steps=800, batch=32, lr=1e-2, seed=0)
got = attribute_scores(bridge.caption(test.images), test)

scores = {"text only": text_only, "LLaVA": got}
print(f"{n_train} trainable parameters, final loss {result.losses[-1]:.3f}")
for k in ("shape", "colour", "size", "position", "exact"):
    print(f"{k:8s} text only {getattr(text_only, k):.2f}  LLaVA {getattr(got, k):.2f}")
assert all(getattr(got, k) > getattr(text_only, k) + 0.2 for k in ("shape", "size", "position"))
assert n_train < 1000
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
# Replace the linear projection with a two-layer MLP, as LLaVA-1.5 did. Does it help?
# See :doc:`/exercises/multimodal`.
