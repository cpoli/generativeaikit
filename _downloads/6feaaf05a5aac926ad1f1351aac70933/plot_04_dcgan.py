r"""
DCGAN: convolutional GANs that train (2015)
===========================================

Alec Radford, Luke Metz and Soumith Chintala found a set of architecture
rules under which convolutional GANs train reliably: no pooling (strided
convolutions to downsample, learned upsampling to grow), batch normalization
in both networks, ReLU in the generator and leaky ReLU in the
discriminator, and Adam with :math:`\beta_1 = 0.5`. The objective is still the
non-saturating GAN loss,

.. math::

   \max_D \; \mathbb{E}_x \log D(x) + \mathbb{E}_z \log(1 - D(G(z))), \qquad
   \max_G \; \mathbb{E}_z \log D(G(z)).

Here the generator upsamples :math:`2 \to 4 \to 8` with nearest-neighbour
upsampling followed by a convolution, which avoids the checkerboard artefacts
of transposed convolutions.

Train a DCGAN on 8x8 seven-segment digits and measure how close its samples
are to the training set.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import datasets
from generativeaikit.adversarial.visualizers import plots

# %%
# Training
# --------

data = datasets.digits(1024, 8, seed=0)
X = data.images[:, None]
G = adv.ConvGenerator(8, size=8, width=16, rng=0)
D = adv.ConvDiscriminator(size=8, channels=1, width=16, rng=1)
print(f"parameters: G {G.num_parameters()}, D {D.num_parameters()}")
run = adv.train_gan(
    G, D, lambda rng, n: X[rng.integers(len(X), size=n)], 8,  # noqa: E731
    steps=1000, batch=32, lr_g=2e-3, lr_d=2e-3, snapshot_every=250, snapshot_size=64, seed=0,
)  # fmt: skip
print(f"trained in {run.seconds:.1f} s")

# %%
# How close are the samples to real digits?
# -----------------------------------------
# An independent check in plain NumPy: the distance from each sample to its
# nearest training image, against the same distance for uniform noise and for
# the untrained generator. The digit of that nearest image also shows whether
# the samples spread over the classes or collapse onto a few.


def nearest(samples: np.ndarray) -> tuple[float, np.ndarray]:
    flat, train = samples.reshape(len(samples), -1), X.reshape(len(X), -1)
    d = np.linalg.norm(flat[:, None] - train[None], axis=-1)
    return float(d.min(axis=1).mean()), data.labels[d.argmin(axis=1)]


noise = np.random.default_rng(0).random((64, 1, 8, 8))
dist = {
    "uniform noise": nearest(noise)[0],
    "untrained G": nearest(run.snapshots[0])[0],
    "trained G": nearest(run.final_samples)[0],
}
for name, value in dist.items():
    print(f"{name:>13}: nearest training image at distance {value:.2f}")
classes = np.bincount(nearest(run.final_samples)[1], minlength=10)
print("nearest digits:", classes.tolist())
assert dist["trained G"] < 0.5 * dist["untrained G"] < dist["uniform noise"]
assert (classes > 0).sum() >= 8
assert run.final_samples.min() >= 0 and run.final_samples.max() <= 1

# %%
# Samples during training
# -----------------------

fig, axes = plt.subplots(1, 4, figsize=(15, 4))
for ax, step, images in zip(axes[:3], run.snapshot_steps[1:], run.snapshots[1:], strict=False):
    plots.plot_image_grid(images[:16], columns=4, ax=ax)
    ax.set_title(f"step {step}")
plots.plot_curves({"D": run.d_losses, "G": run.g_losses}, smooth=25, ax=axes[3])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Retrain with ``batch_norm=False`` in the generator. Does the nearest-image
# distance change, and how many digit classes do the samples reach?
#
# A worked solution is in :doc:`/exercises/adversarial`.
