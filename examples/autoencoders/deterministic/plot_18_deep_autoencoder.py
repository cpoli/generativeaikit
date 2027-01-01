r"""
Deep autoencoder (2006)
=======================

Hinton and Salakhutdinov trained autoencoders with many layers, which had been hard to do
from random starting weights. They first trained a stack of restricted Boltzmann machines,
one layer at a time, then *unrolled* it into an encoder and its mirror-image decoder,

.. math::

    x \xrightarrow{W_1} h_1 \xrightarrow{W_2} \cdots \rightarrow \text{code}
    \rightarrow \cdots \xrightarrow{W_2^\top} \hat h_1 \xrightarrow{W_1^\top} \hat x ,

and fine-tuned all the weights by backpropagation. The codes kept far more of an image than
the same number of principal components.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.utils.linalg import pca
from generativeaikit.autoencoders.visualizers import plot_curves, plot_image_grid
from generativeaikit.datasets import digits

x = digits(2000, size=8, seed=0).images.reshape(2000, -1).astype(float)


def error(rebuilt):
    """Mean squared error per image."""
    return float(((rebuilt - x) ** 2).sum(axis=1).mean())


# %%
# The baseline: three principal components
# ----------------------------------------

components, mean, _ = pca(x, 3)
linear = np.clip((x - mean) @ components @ components.T + mean, 0, 1)
print(f"PCA with 3 numbers per image: error {error(linear):.2f}")

# %%
# Pretrained against random weights
# ---------------------------------
# Two identical networks, 64-64-32-16-3 and back, with sigmoid units as in the paper. One
# starts from the RBM stack, the other from random weights. Both then get the same
# fine-tuning.

sizes = (64, 32, 16, 3)
pretrained = ae.unroll(ae.pretrain_stack(x, sizes, steps=1500, seed=0))
scratch = ae.Autoencoder((64, *sizes), activation="sigmoid", output="bernoulli", rng=0)
curves, final = {}, {}
for name, model in [("RBM start", pretrained), ("random start", scratch)]:
    run = ae.train_autoencoder(model, x, steps=1500, lr=3e-3, seed=0)
    smooth = np.convolve(run.losses, np.ones(25) / 25, mode="valid")
    curves[name] = (np.arange(len(smooth)), smooth)
    final[name] = error(model.reconstruct(x))
    print(f"{name}: error {final[name]:.2f}")
assert final["RBM start"] < 0.5 * final["random start"]
assert final["RBM start"] < 0.25 * error(linear)

# %%
# The random start does learn, but it lags far behind. Later work found other cures for the
# same problem: better initial scales, rectified units and normalization. With those, deep
# networks are now trained from random weights.

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
plot_curves(curves, xlabel="fine-tuning step", ylabel="cross-entropy (nats)", ax=axes[0])
rows = np.concatenate(
    [m[:10] for m in (x, linear, scratch.reconstruct(x), pretrained.reconstruct(x))]
)
plot_image_grid(
    rows.reshape(-1, 8, 8), 10, title="data / PCA / random start / RBM start", ax=axes[1]
)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Measure the gradient that reaches the first layer of each network before any fine-tuning.
# Why does the randomly started one learn slowly?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
