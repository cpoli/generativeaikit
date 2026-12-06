r"""
2021 -- DALL·E: a transformer over text tokens then image tokens
================================================================

DALL·E (Ramesh et al., 2021) first trains a discrete autoencoder that turns an image
into a grid of codebook indices, then trains one autoregressive transformer on the
caption tokens followed by the image tokens,
:math:`p(t, z) = \prod_i p(s_i \mid s_{<i})` over :math:`s = (t_1, \dots, t_m, z_1,
\dots, z_n)`. Drawing an image is continuing a caption. Here a VQ-VAE gives four tokens
per 8x8 image and a two-layer :class:`~generativeaikit.neural.TinyGPT` models the sequence.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.multimodal import (
    MixedModal,
    fit_image_tokenizer,
    image_attributes,
    image_text,
    train_mixed_modal,
)
from generativeaikit.multimodal.visualizers.plots import plot_curves, plot_image_grid

data, test = image_text(1000, seed=0), image_text(300, seed=1)
tokenizer = fit_image_tokenizer(data, codebook_size=32, n_codes=4, hidden=64, steps=2000, seed=0)
recon = tokenizer.decode(tokenizer.encode(test.pixels)).reshape(test.images.shape)
c0, p0 = image_attributes(np.clip(recon, 0, 1), data)
print(
    f"tokenizer round trip keeps colour {np.mean(c0 == test.colour):.2f}, "
    f"position {np.mean(p0 == test.position):.2f}"
)

model = MixedModal(tokenizer, d_model=32, n_layers=2, n_heads=2, seed=0)
r = train_mixed_modal(model, data, orders=("text-image",), steps=800, batch=32, lr=3e-3, seed=0)
print(f"{model.lm.num_parameters()} transformer parameters, vocabulary {model.vocab}")
images = model.generate(test.tokens, temperature=0.0, seed=0)
colour, position = image_attributes(images, data)
held = ~test.train
print(
    f"generated images: colour {np.mean(colour == test.colour):.2f}, position "
    f"{np.mean(position == test.position):.2f}, colour on never-seen combinations "
    f"{np.mean((colour == test.colour)[held]):.2f}"
)
assert np.mean(colour == test.colour) > 0.75 and np.mean((colour == test.colour)[held]) > 0.6

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
words = [" ".join(c.split()[1:4]) for c in test.captions[:8]]
plot_image_grid(images[:8], cols=4, titles=words, ax=ax1)
plot_curves({"caption then image tokens": r.losses}, smooth=20, ax=ax2)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Sample with ``temperature=1.0`` several times for one caption. Which attributes vary?
# See :doc:`/exercises/multimodal`.
