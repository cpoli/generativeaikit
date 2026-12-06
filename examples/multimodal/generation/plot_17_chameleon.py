r"""
2024 -- Chameleon: early fusion in one mixed-modal vocabulary
=============================================================

Chameleon (Chameleon Team, 2024) tokenizes images into discrete codes and puts them
in the same vocabulary as text, so one transformer reads and writes any interleaving
of the two: :math:`p(s) = \prod_i p(s_i \mid s_{<i})` with each :math:`s_i` a word or an
image code. Trained on both orders, caption-then-image and image-then-caption, the same
weights both draw and describe. Fusion is early: there is no separate image encoder
or bridge, only tokens.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.multimodal import (
    ORDERS,
    MixedModal,
    attribute_scores,
    fit_image_tokenizer,
    image_attributes,
    image_text,
    train_mixed_modal,
)
from generativeaikit.multimodal.visualizers.plots import plot_attribute_scores, plot_image_grid

data, test = image_text(1000, seed=0), image_text(300, seed=1)
tokenizer = fit_image_tokenizer(data, codebook_size=32, n_codes=4, hidden=64, steps=2000, seed=0)
model = MixedModal(tokenizer, d_model=32, n_layers=2, n_heads=2, seed=0)
print(
    f"text ids {model.text_ids[0]}-{model.text_ids[-1]}, image ids "
    f"{model.image_ids[0]}-{model.image_ids[-1]}, <img> {model.img}, </img> {model.end_img}"
)
print("one training sequence per order:")
for order in ORDERS:
    print(f"  {order:10s}", model.sequences(test, order)[0].tolist())
train_mixed_modal(model, data, orders=ORDERS, steps=800, batch=32, lr=3e-3, seed=0)

images = model.generate(test.tokens, temperature=0.0, seed=0)
colour, _ = image_attributes(images, data)
captions = model.caption(test.images)
scores = attribute_scores(captions, test)
print(f"drawing: colour {np.mean(colour == test.colour):.2f}; describing: {scores}")
assert np.mean(colour == test.colour) > 0.7 and scores.colour > 0.8 and scores.size > 0.8

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
plot_image_grid(images[:8], cols=4, titles=[c.split()[2] for c in test.captions[:8]], ax=ax1)
ax1.set_title("drawn from captions")
plot_attribute_scores({"captions of test images": scores}, ax=ax2)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Train on ``orders=("text-image",)`` only and caption the test images. Why does it fail?
# See :doc:`/exercises/multimodal`.
