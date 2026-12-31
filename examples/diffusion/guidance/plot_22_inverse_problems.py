r"""
Editing and inverse problems (2021-2022)
========================================

A trained diffusion model is a prior, and a prior can be used for more than sampling.
Three methods use one without any retraining:

- **SDEdit** noises a rough input part of the way and denoises it;
- **RePaint** fills in missing coordinates by overwriting the known ones, noised to the
  current level, at every step;
- **DPS** handles any measurement :math:`y = A x_0 + n` by adding its likelihood to the
  score, evaluated at the predicted clean point:

.. math:: \nabla_{x_t} \log p(x_t \mid y) \approx \nabla_{x_t} \log p(x_t)
    - \zeta\, \nabla_{x_t} \lVert y - A\,\hat x_0(x_t) \rVert^2

All three are approximations. Here the prior is a mixture of Gaussians, whose posterior is
known exactly, so we can see how good they are.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.diffusion.visualizers import plots

df = generativeaikit.diffusion
a = 2 * np.pi * np.arange(8) / 8
ring = df.GaussianMixture(2 * np.stack([np.cos(a), np.sin(a)], 1), np.ones(8) / 8, 0.2)
s = df.linear_schedule(200, 5e-4, 0.1)
eps = df.mixture_eps(ring, s)


def realistic(x):
    """Fraction of the points within three standard deviations of a mode."""
    d = np.linalg.norm(x[:, None] - ring.means[None], axis=2).min(1)
    return float(np.mean(d < 3 * ring.std))


# %%
# SDEdit: faithful or realistic
# -----------------------------
# The guide is a blob off the ring. Little noise keeps it close to where it was; a lot of
# noise makes it realistic but forgets it.

rng = np.random.default_rng(0)
guide = np.array([1.0, 1.0]) + rng.uniform(-0.3, 0.3, (1000, 2))
edits = {t: df.sdedit(eps, guide, s, t, rng) for t in (5, 20, 60, 200)}
moved = {t: float(np.linalg.norm(x - guide, axis=1).mean()) for t, x in edits.items()}
real = {t: realistic(x) for t, x in edits.items()}
for t in edits:
    print(f"start {t:3d}: moved by {moved[t]:.2f}, realistic {real[t]:.0%}")
assert moved[5] < moved[20] < moved[60] < moved[200]
assert real[5] < real[20] < real[60] and real[60] > 0.95

# %%
# RePaint and DPS against the exact posterior
# -------------------------------------------
# Only the first coordinate is known, :math:`x_1 = \sqrt 2`. Two modes agree with it, so
# the answer should split between them, with :math:`x_2 = \pm\sqrt 2`. Points near
# :math:`x_2 = 0` lie between the two.

known = np.sqrt(2)
A = np.array([[1.0, 0.0]])
weights, means, cov = df.linear_posterior(ring, np.array([known]), A, 1e-3)
pick = rng.choice(8, 1000, p=weights)
exact = means[pick] + rng.standard_normal((1000, 2)) * np.sqrt(np.diag(cov))
row, mask = np.tile([known, 0.0], (1000, 1)), np.tile([True, False], (1000, 1))
samples = {
    "exact": exact,
    "RePaint, 1 pass": df.repaint_sample(eps, row, mask, s, rng),
    "RePaint, 10 passes": df.repaint_sample(eps, row, mask, s, rng, resample=10),
    "DPS": df.dps_sample(eps, np.full((1000, 1), known), A, s, rng, scale=0.1),
}
good = {name: float(np.mean(np.abs(x[:, 1]) > 0.7)) for name, x in samples.items()}
for name, x in samples.items():
    miss = np.sqrt(np.mean((x[:, 0] - known) ** 2))
    print(
        f"{name:18s} on the two modes {good[name]:.1%}, upper mode {np.mean(x[:, 1] > 0):.0%}, "
        f"error on x1 {miss:.3f}"
    )
assert good["RePaint, 1 pass"] < good["RePaint, 10 passes"] - 0.02
assert good["DPS"] > 0.98 and good["exact"] > 0.98
assert all(0.4 < np.mean(x[:, 1] > 0) < 0.6 for x in samples.values())

# %%
# RePaint keeps the known coordinate exactly, but one pass leaves points between the modes,
# because the unknown coordinate is chosen before it has seen the known one. Going back and
# forth ten times removes about a third of them. DPS stays on the modes and meets the
# measurement only approximately.

fig, axes = plt.subplots(2, 4, figsize=(12.5, 6.4))
for ax, (t, x) in zip(axes[0], edits.items(), strict=True):
    ax.scatter(*guide.T, s=3, color="0.75")
    plots.plot_points(x, ax, reference=ring.means, title=f"SDEdit, start {t}")
for ax, (name, x) in zip(axes[1], samples.items(), strict=True):
    ax.axvline(known, color="0.8", zorder=0)
    plots.plot_points(x, ax, reference=ring.means, title=name)
for ax in axes.flat:
    ax.set(xlim=(-3, 3), ylim=(-3, 3))
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The strength of DPS is a compromise. Try ``scale=0.5``: what happens to the error on the
# measurement and to the fraction of samples on the two modes?
#
# A worked solution is in :doc:`/exercises/diffusion`.
