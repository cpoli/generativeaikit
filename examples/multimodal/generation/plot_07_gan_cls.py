r"""
2016 -- Generative adversarial text-to-image synthesis
======================================================

Reed et al. (2016) condition both GAN players on the caption. Their matching-aware
discriminator (GAN-CLS) sees three kinds of pairs, real image with right text, real
image with wrong text, and fake image with right text, and must reject the last two:

.. math::

   L_D = \log D(x, t) + \tfrac12 [\log(1 - D(x, \hat t)) + \log(1 - D(G(z, t), t))].

A plain conditional discriminator only judges realism, so the generator is free to
ignore the words. Images are scored by reading their colour and position back off.
"""

# %%
import matplotlib.pyplot as plt

from generativeaikit.multimodal import TextGAN, image_attributes, image_text, train_text_gan
from generativeaikit.multimodal.visualizers.plots import plot_curves, plot_image_grid

data, test = image_text(2000, seed=0), image_text(300, seed=1)
held = ~test.train
images, losses, acc = {}, {}, {}
for name, matching in (("GAN-CLS", True), ("plain conditional GAN", False)):
    gan = TextGAN(hidden=64, seed=0)
    losses[name] = train_text_gan(
        gan, data, steps=1500, batch=32, lr=2e-3, matching_aware=matching, seed=0
    )
    images[name] = gan.generate(test.tokens, seed=0)
    colour, position = image_attributes(images[name], data)
    acc[name] = float((colour == test.colour).mean())
    print(
        f"{name:22s} colour {acc[name]:.2f} (never-seen combinations "
        f"{(colour == test.colour)[held].mean():.2f}), position "
        f"{(position == test.position).mean():.2f}; chance 1/6 and 1/4"
    )
print(f"{gan.num_parameters()} parameters")
assert acc["GAN-CLS"] > 0.9 > acc["plain conditional GAN"] + 0.3

fig, axes = plt.subplots(1, 3, figsize=(12, 3))
for ax, (name, im) in zip(axes, images.items(), strict=False):
    plot_image_grid(im[:8], cols=4, titles=[c.split()[2] for c in test.captions[:8]], ax=ax)
    ax.set_title(name)
plot_curves({"D": losses["GAN-CLS"][:, 0], "G": losses["GAN-CLS"][:, 1]}, smooth=25, ax=axes[2])
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Give the wrong-text term the full weight instead of one half. Does colour accuracy
# change? See :doc:`/exercises/multimodal`.
