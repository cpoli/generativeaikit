r"""
Truncation and the diversity-quality trade-off (2018)
=====================================================

Andrew Brock, Jeff Donahue and Karen Simonyan trained BigGAN with
:math:`z \sim \mathcal{N}(0, I)` but sampled it from a *truncated* normal,
resampling every entry with :math:`|z_i| > a`. A smaller threshold gives more
typical, higher-quality and less varied images. StyleGAN's version shrinks
intermediate codes towards their mean :math:`\bar w`,

.. math::

   w' = \bar w + \psi \, (w - \bar w), \qquad
   \operatorname{Var}(z_i \mid |z_i| \le a) = 1 - \frac{2 a \phi(a)}{2 \Phi(a) - 1},

and at :math:`\psi = 0` every sample is the same "average" image.

Check the truncated normal and the :math:`w` shrinkage, then sweep
:math:`\psi` on the StyleGAN of the previous example.
"""

# %%
import math

import matplotlib.pyplot as plt
import numpy as np

from llmkit import adversarial as adv
from llmkit import datasets
from llmkit import neural as nn
from llmkit.adversarial.visualizers import plots

# %%
# The truncated normal
# --------------------
# Independent check: the sample variance matches the closed form, which is
# also computed here by numerical integration of the density.

for a in (0.5, 1.0, 2.0):
    z = adv.truncated_normal((200_000,), a, rng=0)
    grid = np.linspace(-a, a, 20_001)
    pdf = np.exp(-0.5 * grid**2)
    integrated = float((grid**2 * pdf).sum() / pdf.sum())  # uniform grid: Riemann sum
    closed = adv.truncated_normal_variance(a)
    print(f"a = {a}: sample variance {z.var():.4f}, closed form {closed:.4f}")
    assert abs(z.var() - closed) < 5e-3 and abs(integrated - closed) < 1e-4
    assert np.abs(z).max() <= a
assert abs(adv.truncated_normal_variance(1.0) - (1 - 2 * math.exp(-0.5) / math.sqrt(2 * math.pi)
                                                 / math.erf(1 / math.sqrt(2)))) < 1e-12  # fmt: skip

# %%
# Train the StyleGAN
# ------------------
# The same 1000-step run as the StyleGAN example, with the minibatch
# standard deviation channel in the discriminator.

data = datasets.digits(1024, 8, seed=0)
X = data.images[:, None]


def sample_real(gen: np.random.Generator, n: int) -> np.ndarray:
    return X[gen.integers(len(X), size=n)]


def nearest(samples: np.ndarray) -> tuple[float, int]:
    a, b = samples.reshape(len(samples), -1), X.reshape(len(X), -1)
    d = np.linalg.norm(a[:, None] - b[None], axis=-1)
    return float(d.min(axis=1).mean()), len(set(data.labels[d.argmin(axis=1)].tolist()))


G = adv.StyleGenerator(8, 8, size=8, width=16, rng=0)
D = adv.ConvDiscriminator(size=8, width=16, minibatch_std=True, rng=10)
adv.train_gan(
    G, D, sample_real, 8, steps=1000, batch=32, lr_g=2e-3, lr_d=2e-3, snapshot_size=64, seed=0
)  # fmt: skip

# %%
# Sweeping psi
# ------------
# :math:`\bar w` is the mean of the mapping over 4096 latents. Truncation is
# linear in :math:`w`, so the shrunk codes lie on the segments to the mean.

rng = np.random.default_rng(1)
psis = [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]
with nn.no_grad():
    w_mean = G.mapping(nn.Tensor(rng.normal(size=(4096, 8)))).data.mean(axis=0)
    w = G.mapping(nn.Tensor(rng.normal(size=(256, 8)))).data
    samples = {p: G.synthesize(nn.Tensor(adv.truncate_w(w, w_mean, p))).data for p in psis}
assert np.allclose(adv.truncate_w(w, w_mean, 0.5), (w + w_mean) / 2)

diversity, distance, classes = [], [], []
for p in psis:
    dist, k = nearest(samples[p])
    diversity.append(adv.pairwise_diversity(samples[p]))
    distance.append(dist)
    classes.append(k)
    print(f"psi {p:.1f}: diversity {diversity[-1]:.2f}, nearest real {dist:.2f}, {k} classes")
assert np.all(np.diff(diversity) < 0) and diversity[-1] < 1e-8
assert classes[0] >= 8 and classes[-1] == 1

# %%
# The diversity side of the trade-off is clear: shrinking towards
# :math:`\bar w` removes variety until one image is left. The quality side is
# not reproduced: the distance to the nearest real digit *grows* as
# :math:`\psi` falls, because :math:`\bar w` decodes to a blend of digits, not
# a typical one. Truncation helps when a generator's rarely sampled latents
# give poor images; this small model is no worse at the edges of its latent
# space than at the centre, so there is nothing for truncation to cut off.
assert distance[-1] > distance[0]

fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
grid = np.concatenate([samples[p][:6] for p in psis])
plots.plot_image_grid(grid, columns=6, ax=axes[0])
axes[0].set_title(r"rows: $\psi$ = 1, 0.8, ..., 0")
plots.plot_tradeoff(
    diversity, distance, [f"psi={p}" for p in psis], ylabel="distance to nearest real", ax=axes[1]
)
axes[2].bar([str(p) for p in psis], classes, color="0.5")
axes[2].set(xlabel=r"$\psi$", ylabel="digit classes among 256 samples")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Truncate in :math:`z` instead: sample with
# :func:`~llmkit.adversarial.truncated_normal` at thresholds 2, 1 and 0.5 and
# compare the diversity with the :math:`\psi` sweep. Why does
# :math:`z`-truncation change it so little here?
#
# A worked solution is in :doc:`/exercises/adversarial`.
