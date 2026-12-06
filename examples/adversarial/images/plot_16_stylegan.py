r"""
StyleGAN (2018)
===============

Tero Karras, Samuli Laine and Timo Aila moved the latent code out of the
generator's input. A *mapping network* turns :math:`z` into an intermediate
code :math:`w = f(z)`; synthesis starts from a learned constant, and before
every convolution *adaptive instance normalization* re-styles each feature map
:math:`x_i` with a scale and bias computed from :math:`w`,

.. math::

   \mathrm{AdaIN}(x_i, y) = y_{s,i} \, \frac{x_i - \mu(x_i)}{\sigma(x_i)} + y_{b,i},
   \qquad (y_s, y_b) = A(w).

Because every layer gets its own style, two codes can be *mixed*: coarse
layers take :math:`w_1` and fine layers :math:`w_2`. The mapping network lets
:math:`w`-space be less entangled than the fixed Gaussian :math:`z`-space.

Check AdaIN and style mixing, then train a two-layer StyleGAN on 8x8 digits.
The discriminator needs the minibatch standard deviation channel of
progressive growing; without it this tiny generator collapses to one digit.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.adversarial.visualizers import plots

# %%
# AdaIN and style mixing
# ----------------------
# Independent check: after AdaIN each map has mean :math:`y_b` and standard
# deviation :math:`y_s` over its pixels. Mixing at crossover 0 or
# ``num_styles`` gives back the unmixed images.

rng = np.random.default_rng(0)
x, scale, bias = rng.normal(size=(3, 4, 4, 4)), rng.random((3, 4)) + 0.5, rng.normal(size=(3, 4))
y = adv.adain(nn.Tensor(x), nn.Tensor(scale), nn.Tensor(bias)).data
assert np.allclose(y.mean(axis=(2, 3)), bias)
assert np.allclose(y.std(axis=(2, 3)), scale, atol=1e-5)

G = adv.StyleGenerator(8, 8, size=8, width=16, rng=0)
z1, z2 = nn.Tensor(rng.normal(size=(8, 8))), nn.Tensor(rng.normal(size=(8, 8)))
assert np.allclose(adv.style_mix(G, z1, z2, 0).data, G(z2).data)
assert np.allclose(adv.style_mix(G, z1, z2, G.num_styles).data, G(z1).data)
print(f"StyleGenerator: {G.num_parameters()} parameters, {G.num_styles} styled layers")

# %%
# Training, with and without the minibatch statistic
# --------------------------------------------------
# 1000 steps each. Diversity is the mean distance between pairs of samples;
# real digits score about 4.6, a collapsed generator near 0.

data = datasets.digits(1024, 8, seed=0)
X = data.images[:, None]


def sample_real(gen: np.random.Generator, n: int) -> np.ndarray:
    return X[gen.integers(len(X), size=n)]


def nearest(samples: np.ndarray) -> tuple[float, int]:
    a, b = samples.reshape(len(samples), -1), X.reshape(len(X), -1)
    d = np.linalg.norm(a[:, None] - b[None], axis=-1)
    return float(d.min(axis=1).mean()), len(set(data.labels[d.argmin(axis=1)].tolist()))


runs = {}
for flag in (False, True):
    G = adv.StyleGenerator(8, 8, size=8, width=16, rng=0)
    D = adv.ConvDiscriminator(size=8, width=16, minibatch_std=flag, rng=10)
    runs[flag] = adv.train_gan(
        G, D, sample_real, 8, steps=1000, batch=32, lr_g=2e-3, lr_d=2e-3,
        snapshot_size=64, seed=0,
    )  # fmt: skip
    dist, classes = nearest(runs[flag].final_samples)
    div = adv.pairwise_diversity(runs[flag].final_samples)
    print(f"minibatch std {flag!s:>5}: diversity {div:.2f}, nearest real {dist:.2f}, "
          f"{classes} digit classes")  # fmt: skip
real_div = adv.pairwise_diversity(X[:64])
collapsed, healthy = (adv.pairwise_diversity(runs[f].final_samples) for f in (False, True))
assert collapsed < 0.3 * real_div < healthy
assert nearest(runs[True].final_samples)[1] >= 6 > nearest(runs[False].final_samples)[1]

# %%
# Mixing styles of the trained generator. The top row is :math:`G(z_2)` for
# four codes; row :math:`i` below keeps those fine (8x8) styles but takes the
# coarse (4x4) style from a code :math:`z_1^{(i)}`, whose own image is in the
# first column. Measured on 4x4 average-pooled images, the mixes sit closer to
# their coarse parent than to their fine one: the 4x4 layer sets the layout.

trained = G  # the generator of the last loop pass, trained with the statistic
za, zb = rng.normal(size=(4, 8)), rng.normal(size=(4, 8))


def pool(images: np.ndarray) -> np.ndarray:
    return images.reshape(len(images), -1, 4, 2, 4, 2).mean(axis=(3, 5)).reshape(len(images), -1)


with nn.no_grad():
    coarse_parent, fine_parent = trained(nn.Tensor(za)).data, trained(nn.Tensor(zb)).data
    rows = [np.concatenate([np.ones((1, 1, 8, 8)), fine_parent])]
    to_coarse, to_fine = [], []
    for i in range(4):
        zi = nn.Tensor(np.repeat(za[i : i + 1], 4, axis=0))
        mixed = adv.style_mix(trained, zi, nn.Tensor(zb), 1).data
        rows.append(np.concatenate([coarse_parent[i : i + 1], mixed]))
        to_coarse.append(np.linalg.norm(pool(mixed) - pool(coarse_parent[[i] * 4]), axis=1))
        to_fine.append(np.linalg.norm(pool(mixed) - pool(fine_parent), axis=1))
near_coarse, near_fine = float(np.mean(to_coarse)), float(np.mean(to_fine))
print(
    f"pooled distance of mixes: to coarse parent {near_coarse:.2f}, to fine parent {near_fine:.2f}"
)
assert near_coarse < near_fine

fig, axes = plt.subplots(1, 4, figsize=(15, 4.2))
plots.plot_image_grid(runs[False].final_samples[:32], columns=8, ax=axes[0])
axes[0].set_title("without minibatch std")
plots.plot_image_grid(runs[True].final_samples[:32], columns=8, ax=axes[1])
axes[1].set_title("with minibatch std")
plots.plot_image_grid(np.concatenate(rows), columns=5, ax=axes[2])
axes[2].set_title("style mixing: coarse from column 1, fine from row 1")
plots.plot_curves({"D": runs[True].d_losses, "G": runs[True].g_losses}, smooth=25, ax=axes[3])
axes[3].set_ylabel("loss")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train with a one-layer mapping network (``mapping_layers=1``) and compare
# the diversity and the number of digit classes with the two-layer mapping
# above. Then move the crossover to 2 and explain what the mixes show.
#
# A worked solution is in :doc:`/exercises/adversarial`.
