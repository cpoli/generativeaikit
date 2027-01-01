r"""
Conditional and semi-supervised VAE (2014)
==========================================

Kingma, Rezende, Mohamed and Welling gave the class label :math:`y` to the encoder and the
decoder of a VAE. The latent :math:`z` then only has to describe the rest, and the class can
be chosen when sampling. For inputs without a label, a classifier :math:`q(y \mid x)` fills
it in, and the bound averages over the classes:

.. math::

    \log p(x) \ge \sum_y q(y \mid x)\, \mathcal L(x, y) + H[q(y \mid x)] .

Unlabelled data therefore trains the classifier too. Sohn, Lee and Yan (2015) developed the
conditional model for structured outputs.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.visualizers import plot_image_grid
from generativeaikit.datasets import digits

data = digits(3000, size=8, seed=0)
x, labels = data.images.reshape(3000, -1).astype(float), data.labels

# %%
# Choosing the class
# ------------------
# Each row below asks for one digit. The label picks the shape, and the latent moves it. To
# score a sample, find the most similar real image and compare its class.

model = ae.ConditionalVAE(64, 10, latent_dim=2, hidden=(64,), rng=0)
ae.train_conditional_vae(model, x, labels, steps=3000, lr=3e-3, batch_size=64)
wanted = np.repeat(np.arange(10), 30)
samples = model.sample(wanted, seed=1)
nearest = ((samples[:, None] - x[None, :1000]) ** 2).sum(axis=-1).argmin(axis=1)
hit = float((labels[nearest] == wanted).mean())
print(f"samples that look like the requested digit: {hit:.0%} (chance 10%)")
assert hit > 0.7

# %%
# Learning from a few labels
# --------------------------
# Now a classification task: one image per digit, all in the same
# position, with 5% of the pixels flipped. Only one
# example of each class is labelled; 2,000 more have no label.

distinct, where = np.unique(x, axis=0, return_index=True)
prototypes = np.stack([distinct[labels[where] == c][0] for c in range(10)])
rng = np.random.default_rng(0)
classes = rng.integers(0, 10, size=3000)
noisy = np.abs(prototypes[classes] - (rng.random((3000, 64)) < 0.05))
pool, test, answers = noisy[:2000], noisy[2000:], classes[2000:]


def accuracy(seed, unlabelled):
    """Test accuracy with one labelled example per class."""
    gen = np.random.default_rng(seed)
    few = [int(gen.choice(np.flatnonzero(classes[:2000] == c))) for c in range(10)]
    net = ae.ConditionalVAE(64, 10, latent_dim=2, hidden=(32,), rng=seed)
    ae.train_conditional_vae(net, noisy[few], classes[few], steps=1000, unlabelled=unlabelled,
                             lr=3e-3, seed=seed)  # fmt: skip
    return float((net.classify(test).argmax(axis=1) == answers).mean())


supervised = [accuracy(seed, None) for seed in range(3)]
semi = [accuracy(seed, pool) for seed in range(3)]
print("10 labels only:            ", np.round(supervised, 2))
print("10 labels + 2000 unlabelled:", np.round(semi, 2))
assert all(b > a for a, b in zip(supervised, semi, strict=True))
assert np.mean(semi) > np.mean(supervised) + 0.1

# %%
# The gain depends on the task. It needs classes that form separate clusters: with 10% of
# the pixels flipped, one label per class is no longer enough for the unlabelled images to
# help much.

fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
shown = model.sample(np.repeat(np.arange(10), 8), seed=2)
plot_image_grid(shown.reshape(-1, 8, 8), 8, title="one requested digit per row", ax=axes[0])
plot_image_grid(noisy[:40].reshape(-1, 8, 8), 8, title="noisy digits to classify", ax=axes[1])
for name, values, colour in [
    ("10 labels", supervised, "#94a3b8"),
    ("+ 2000 unlabelled", semi, "#2563eb"),
]:
    axes[2].plot(range(3), values, "o-", color=colour, label=name)
axes[2].set(xlabel="seed", ylabel="test accuracy", ylim=(0, 1), xticks=range(3))
axes[2].legend(loc="lower right")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Encode one image, then decode its latent with each of the ten labels. What stays the same
# from one digit to the next?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
