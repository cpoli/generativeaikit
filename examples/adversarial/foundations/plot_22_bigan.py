r"""
BiGAN and adversarially learned inference (2016)
================================================

A GAN maps latents to samples but not back. Jeff Donahue, Philipp Krähenbühl
and Trevor Darrell (BiGAN), and Vincent Dumoulin and co-authors (ALI), trained
an encoder :math:`E` in the same game, by showing the discriminator pairs:

.. math::

   \min_{G, E} \max_D \; \mathbb{E}_{x}[\log D(x, E(x))]
   + \mathbb{E}_{z}[\log(1 - D(G(z), z))].

At the optimum the pairs :math:`(x, E(x))` and :math:`(G(z), z)` have the same
distribution, which for deterministic maps forces :math:`E = G^{-1}`. No
reconstruction error appears anywhere in the loss.

Train one on a curve in the plane and see whether the encoder inverts the
generator.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import neural as nn

# %%
# Data on a curve, one latent dimension
# -------------------------------------


def sample_real(rng, n):
    t = rng.uniform(-2, 2, size=(n, 1))
    return np.hstack([t, np.sin(1.5 * t)]) + 0.05 * rng.normal(size=(n, 2))


G = nn.MLP([1, 64, 64, 2], "relu", rng=0)
E = nn.MLP([2, 64, 64, 1], "relu", rng=10)
D = adv.Critic([2 + 1, 64, 64, 1], rng=20)
x = sample_real(np.random.default_rng(99), 1000)
with nn.no_grad():
    before = G(E(nn.Tensor(x))).data
run = adv.train_bigan(G, E, D, sample_real, latent_dim=1, steps=2000, seed=0)

# %%
# The encoder inverts the generator
# ---------------------------------
# Encode unseen points and decode them again. The squared error is compared
# with the untrained networks and with decoding another point's latent.

with nn.no_grad():
    z = E(nn.Tensor(x)).data
    back = G(nn.Tensor(z)).data


def error(y):
    return np.mean(np.sum((x - y) ** 2, axis=1))


shuffled = error(back[np.random.default_rng(0).permutation(len(x))])
print(f"untrained {error(before):.3f}, shuffled {shuffled:.3f}, BiGAN {error(back):.3f}")
print(f"encoded data: mean {z.mean():+.2f}, standard deviation {z.std():.2f}")
assert error(back) < 0.15 < 1.0 < shuffled
assert 0.6 < z.std() < 1.3

# %%
# The discriminator cannot tell the two kinds of pair apart: its loss ends near
# :math:`2 \log 2`.

late = run.d_losses[-200:].mean()
print(f"discriminator loss {late:.3f}, 2 log 2 = {2 * np.log(2):.3f}")
assert 1.2 < late < 1.45

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
dots = axes[0].scatter(*x.T, c=z.ravel(), s=8, cmap="viridis")
fig.colorbar(dots, ax=axes[0], label="encoded latent E(x)")
axes[0].set(title="Real points, coloured by latent")
axes[1].scatter(*x.T, s=8, color="0.7", label="x")
axes[1].scatter(*back.T, s=8, label="G(E(x))")
axes[1].legend()
axes[1].set(title="Reconstruction, never trained for")
axes[2].plot(np.convolve(run.d_losses, np.ones(50) / 50, mode="valid"))
axes[2].axhline(2 * np.log(2), color="0.6", ls="--")
axes[2].set(xlabel="step", ylabel="discriminator loss", title=r"Loss approaches $2 \log 2$")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The curve has an order, from left to right. Measure the rank correlation
# between the first coordinate of :math:`x` and :math:`E(x)`. Why can its sign not
# be predicted?
#
# A worked solution is in :doc:`/exercises/adversarial`.
