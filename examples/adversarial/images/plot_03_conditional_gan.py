r"""
Conditional GANs (2014)
=======================

Mehdi Mirza and Simon Osindero fed a label :math:`y` to both players, so the
generator learns a whole family of conditional distributions at once:

.. math::

   \min_G \max_D \; \mathbb{E}_{x, y} \log D(x \mid y)
   + \mathbb{E}_{z, y} \log\big(1 - D(G(z \mid y) \mid y)\big).

The generator gets the one-hot label appended to :math:`z`; the
discriminator gets it as ten constant image planes stacked on the input, so
it can reject a well-drawn digit that carries the wrong label.

Train a conditional DCGAN on 8x8 digits and check that the label controls
which digit comes out.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.adversarial.visualizers import plots

# %%
# Conditioning
# ------------
# :func:`~generativeaikit.adversarial.condition` appends labels as columns to a
# vector and as planes to an image.

data = datasets.digits(1024, 8, seed=0)
X, labels = data.images[:, None], data.labels
y = adv.one_hot([3, 7], 10)
assert adv.condition(nn.Tensor(np.zeros((2, 8))), y).shape == (2, 18)
planes = adv.condition(nn.Tensor(np.zeros((2, 1, 8, 8))), y).data
assert planes.shape == (2, 11, 8, 8) and np.all(planes[0, 1 + 3] == 1) and planes[0, 1:].sum() == 64

# %%
# Training
# --------
# Snapshots cycle through the labels 0, 1, ..., 9.

G = adv.ConvGenerator(8 + 10, size=8, width=16, rng=0)
D = adv.ConvDiscriminator(size=8, channels=1 + 10, width=16, rng=1)


def sample_real(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
    i = rng.integers(len(X), size=n)
    return X[i], labels[i]


run = adv.train_gan(
    G, D, sample_real, 8, steps=1000, batch=32, lr_g=2e-3, lr_d=2e-3, num_classes=10,
    snapshot_size=60, seed=0,
)  # fmt: skip
asked = np.arange(60) % 10
print(f"trained in {run.seconds:.1f} s")

# %%
# Does the label pick the digit?
# ------------------------------
# An independent check: classify each sample by its nearest training image
# (a 1-nearest-neighbour classifier in pixel space) and compare with the
# label it was asked for. Chance is 10%.

flat, train = run.final_samples.reshape(60, -1), X.reshape(len(X), -1)
d = np.linalg.norm(flat[:, None] - train[None], axis=-1)
got = labels[d.argmin(axis=1)]
accuracy = np.mean(got == asked)
print(f"nearest training image at {d.min(axis=1).mean():.2f}; label accuracy {accuracy:.0%}")
assert accuracy > 0.3
assert d.min(axis=1).mean() < 2.0

# %%
# Each column was asked for one digit.

order = np.argsort(asked, kind="stable").reshape(10, 6).T.ravel()
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), width_ratios=[2, 1])
plots.plot_image_grid(run.final_samples[order], columns=10, ax=axes[0])
axes[0].set_title("samples for labels 0 ... 9 (one column each)")
confusion = np.zeros((10, 10))
np.add.at(confusion, (asked, got), 1)
axes[1].imshow(confusion, cmap="Blues")
axes[1].set(xlabel="nearest real digit", ylabel="requested label", title="label agreement")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Remove the condition from the discriminator only (it sees images, the
# generator still gets labels). What happens to the label accuracy, and why?
#
# A worked solution is in :doc:`/exercises/adversarial`.
