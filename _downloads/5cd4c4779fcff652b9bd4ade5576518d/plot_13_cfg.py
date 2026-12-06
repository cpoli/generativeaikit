r"""
Classifier-free guidance (2022)
===============================

Ho and Salimans removed the separate classifier. One network is trained both with and
without the label, by replacing the label with a null token a fraction of the time. At
sampling time the two predictions are extrapolated,

.. math::

   \tilde\varepsilon(x_t, y) = (1 + w)\,\varepsilon_\theta(x_t, y) - w\,\varepsilon_\theta(x_t),

which is classifier guidance with the *implicit* classifier
:math:`p(y \mid x_t) \propto p(x_t \mid y) / p(x_t)` and scale :math:`1 + w`. It is the
guidance behind most text-to-image systems.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df, nn = generativeaikit.diffusion, generativeaikit.neural
a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
x, labels = ring.sample(20000, 0)
s = df.linear_schedule(200, 1e-3, 0.05)

# %%
# One network, two models
# -----------------------
# A ScoreMLP with nine label embeddings (eight modes and the null label 8) learns both
# :math:`\varepsilon(x_t, y)` and :math:`\varepsilon(x_t)`, with the label dropped 20% of
# the time.

net = df.ScoreMLP(2, 128, depth=3, n_classes=8, rng=0)
noise = np.random.default_rng(1)


def batch(r):
    i = r.integers(0, len(x), 256)
    return x[i], labels[i]


res = nn.train(
    net,
    batch,
    lambda m, b: df.ddpm_loss(m, b[0], s, noise, y=b[1], p_uncond=0.2, null_class=8),
    nn.Adam(net.parameters(), lr=5e-3),
    2000,
    seed=0,
    log_every=100,
    schedule=lambda k: nn.cosine(k, 5e-3, 2000),
)
print(
    f"{net.num_parameters()} parameters, loss {res.log_losses[0]:.3f} -> {res.log_losses[-1]:.3f}"
)

# %%
# The guidance weight
# -------------------
# Ask for mode 2 at increasing :math:`w`. The conditional model (:math:`w = 0`) already
# puts nearly every sample there. Guidance does not improve that; it sharpens the implicit
# classifier instead, so the samples collapse along the ring and drift outwards, away
# from the neighbouring classes: higher fidelity to the label, less diversity.

sub = df.respace(s, 50)
uncond = df.model_eps(net, 200, 8)
ws = [0.0, 1.0, 3.0]
hit, spread, radius, out = [], [], [], {}
for w in ws:
    e = df.cfg_eps(df.model_eps(net, 200, 2), uncond, w)
    z = np.random.default_rng(2).standard_normal((1000, 2))
    out[w] = df.ddim_sample(e, z, sub).x
    hit.append((np.linalg.norm(out[w] - ring.means[2], axis=1) < 3 * ring.std).mean())
    angle = np.arctan2(out[w][:, 1], out[w][:, 0]) - a[2]
    spread.append((2 * np.sin(angle)).std())
    radius.append(np.linalg.norm(out[w], axis=1).mean())
free = df.ddim_sample(uncond, np.random.default_rng(2).standard_normal((1000, 2)), sub).x
print("fraction in mode 2 by w:", np.round(hit, 3))
print("spread along the ring:  ", np.round(spread, 3))
print("mean radius:            ", np.round(radius, 3))
print(f"null-label coverage error {np.abs(df.mode_coverage(free, ring) - 1 / 8).max():.3f}")
assert min(hit) > 0.95 and spread[-1] < 0.1 * spread[0] and np.all(np.diff(radius) > 0)
assert np.abs(df.mode_coverage(free, ring) - 1 / 8).max() < 0.08

# %%
# Images
# ------
# The pretrained class-conditional U-Net on 16x16 shapes (``ddpm_shapes``, trained with
# 10% label dropout) uses the same rule. Each row asks for one shape class: circle,
# square, triangle, bar. The tiny model draws blobs more than clean shapes, but the
# same trade appears: with guidance the samples of each class become more alike.

img = df.ConvDenoiser(3, width=24, n_classes=4, rng=0)
img.load_state_dict(df.checkpoint_state("ddpm_shapes"))
si = df.linear_schedule(200, 1e-4, 0.05)
y = np.repeat(np.arange(4), 4)
grids = {}
for w in (0.0, 3.0):
    e = df.cfg_eps(df.model_eps(img, 200, y), df.model_eps(img, 200, 4), w)
    z = np.random.default_rng(0).standard_normal((16, 3, 16, 16))
    grids[w] = df.ddim_sample(e, z, df.respace(si, 50)).x.clip(-1, 1)
within = {w: float(g.reshape(4, 4, -1).std(1).mean()) for w, g in grids.items()}
print("pixel std within a class by w:", {k: round(v, 3) for k, v in within.items()})
assert within[3.0] < within[0.0]

fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
plots.plot_points(out[0.0], axes[0], reference=ring.means, title="w = 0 (conditional)")
plots.plot_points(out[3.0], axes[1], reference=ring.means, title="w = 3")
plots.plot_images(grids[0.0], axes[2], cols=4)
axes[2].set_title("images, w = 0")
plots.plot_images(grids[3.0], axes[3], cols=4)
axes[3].set_title("images, w = 3")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Negative weights also work. Sample mode 2 with :math:`w = -1`, which is the
# unconditional model, and with :math:`w = -2`. Where does the second put its samples?
#
# A worked solution is in :doc:`/exercises/diffusion`.
