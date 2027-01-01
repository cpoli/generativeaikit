r"""
Adversarial and Wasserstein autoencoders (2015)
===============================================

An ordinary autoencoder cannot generate: nobody knows which codes to decode. A VAE fixes
that by pushing the posterior of *every* input towards the prior. Makhzani and colleagues
only asked that the codes of the whole data set, taken together, look like the prior, and
trained a critic network to tell them apart. Tolstikhin and colleagues (2017) derived the
same recipe from optimal transport, with a kernel distance as an alternative to the critic:

.. math::

    \min \; \mathbb E\, c\big(x, \mathrm{dec}(\mathrm{enc}(x))\big) + \lambda\, D(q(z), p(z)),
    \qquad q(z) = \mathbb E_x\, q(z \mid x).
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.visualizers import plot_image_grid, plot_latents
from generativeaikit.datasets import digits

data = digits(2000, size=8, seed=0)
x = data.images.reshape(2000, -1).astype(float)
real = np.unique(x, axis=0)

# %%
# Three ways to treat the codes
# -----------------------------
# The same small network each time, with two latents. Samples decode draws from a standard
# normal distribution. A good set of samples lies close to real images and covers many of
# the 100 distinct ones.

settings = {"plain": ("mmd", 0.0), "kernel (MMD)": ("mmd", 30.0), "critic": ("adversarial", 3.0)}
models, results = {}, {}
for name, (method, penalty) in settings.items():
    model = ae.Autoencoder((64, 64, 2), output="bernoulli", rng=0)
    ae.train_wae(model, x, steps=1500, penalty=penalty, method=method, lr=3e-3, seed=0)
    samples = ae.sample_wae(model, 500, seed=1)
    distance = ((samples[:, None] - real[None]) ** 2).sum(axis=-1)
    rebuilt = float(((model.reconstruct(x) - x) ** 2).sum(axis=1).mean())
    models[name] = (model, samples)
    results[name] = (rebuilt, distance.min(axis=1).mean(), len(np.unique(distance.argmin(axis=1))))
    print(f"{name:>13}: reconstruction {rebuilt:.2f}, sample distance {results[name][1]:.2f}, "
          f"images covered {results[name][2]} of {len(real)}, "
          f"code spread {model.encode(x).std():.1f}")  # fmt: skip

for name in ("kernel (MMD)", "critic"):
    assert results[name][1] < 0.6 * results["plain"][1]
    assert results[name][2] > 2 * results["plain"][2]

# %%
# The plain autoencoder spreads its codes far beyond the prior, so prior samples all fall
# into a small central region and give the same few images. Both penalties pull the codes
# into the unit Gaussian without making reconstruction worse.

fig, axes = plt.subplots(2, 3, figsize=(11, 7))
for column, (name, (model, samples)) in enumerate(models.items()):
    plot_latents(model.encode(x), data.labels, title=f"{name}: codes", ax=axes[0, column])
    axes[0, column].add_patch(plt.Circle((0, 0), 2, fill=False, color="#0f172a", linestyle="--"))
    axes[0, column].set_aspect("equal", adjustable="datalim")
    plot_image_grid(samples[:48].reshape(-1, 8, 8), 8, title="samples", ax=axes[1, column])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# How many samples does the kernel distance need to notice that codes have a standard
# deviation of 1.2 instead of 1?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
