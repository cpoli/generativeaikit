r"""
Generative adversarial networks (2014)
======================================

Ian Goodfellow and colleagues trained a generator :math:`G` against a
discriminator :math:`D` that tells real samples from generated ones:

.. math::

   \min_G \max_D\; V(D, G) = \mathbb{E}_{x \sim p}\log D(x)
   + \mathbb{E}_{z}\log\bigl(1 - D(G(z))\bigr).

For a fixed generator with density :math:`q`, the best discriminator is
:math:`D^*(x) = p(x) / (p(x) + q(x))`, and then
:math:`V(D^*, G) = 2\,\mathrm{JS}(p \,\|\, q) - \log 4`, so the generator
minimizes a Jensen-Shannon divergence. In practice the generator maximizes
:math:`\log D(G(z))` instead (the *non-saturating* loss), which gives strong
gradients early on, when :math:`D` rejects every sample.

Fit a ring of eight Gaussians with two small MLPs and count the modes covered.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit.adversarial.visualizers import plots

# %%
# The optimal discriminator
# -------------------------
# On a finite set, maximize :math:`V` over each :math:`D(x)` by a grid search
# and compare with Proposition 1 and the Jensen-Shannon identity.

p = np.array([0.4, 0.3, 0.2, 0.1, 0.0])
q = np.array([0.1, 0.1, 0.2, 0.3, 0.3])
grid = np.linspace(1e-6, 1 - 1e-6, 200_001)
values = p[:, None] * np.log(grid) + q[:, None] * np.log1p(-grid)
best = grid[values.argmax(axis=1)]
d_star = adv.optimal_discriminator(p, q)
print("D* =", d_star.round(4), " grid search =", best.round(4))
assert np.allclose(best, d_star, atol=1e-4)
assert abs(adv.gan_value(d_star, p, q) - (2 * adv.jensen_shannon(p, q) - np.log(4))) < 1e-10

# %%
# Training on a ring of Gaussians
# -------------------------------
# Eight modes of standard deviation 0.05 on a circle of radius 2; a 2D latent,
# two hidden layers of 32 units on each side and 2000 Adam steps.

means = adv.mixture_means(8, 2.0)
sample_real = adv.mixture_sampler(8, 2.0, scale=0.05)
G = adv.mlp_generator(2, hidden=32, depth=2, rng=0)
D = adv.Critic([2, 32, 32, 1], rng=10)
print("parameters:", G.num_parameters() + D.num_parameters())
result = adv.train_gan(
    G, D, sample_real, 2, steps=2000, loss="nonsaturating", lr_g=2e-3, lr_d=2e-3,
    snapshot_every=500, snapshot_size=1000, seed=0,
)  # fmt: skip
samples = result.final_samples
cov = adv.mode_coverage(samples, means, scale=0.05)
print(f"{result.seconds:.1f} s, counts {cov.counts.tolist()}, on a mode {cov.high_quality:.0%}")
assert cov.covered == 8 and cov.high_quality > 0.6

# %%
# An independent count
# --------------------
# Assign each sample to a mode by its angle alone, and call it on the mode
# when its radius is within 0.15 of 2 and its angle within 0.075 rad.

angle = np.arctan2(samples[:, 1], samples[:, 0]) % (2 * np.pi)
sector = np.round(angle / (2 * np.pi / 8)).astype(int) % 8
off = np.abs(np.angle(np.exp(1j * (angle - sector * 2 * np.pi / 8))))
near = (np.abs(np.linalg.norm(samples, axis=1) - 2) < 0.15) & (off < 0.075)
by_angle = np.bincount(sector[near], minlength=8)
print("by angle:", by_angle.tolist())
assert np.all(by_angle >= 0.1 * len(samples) / 8)

fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
real = sample_real(np.random.default_rng(1), 1000)
for ax, i in zip(axes[:3], (0, 1, 4), strict=True):
    step, snap = result.snapshot_steps[i], result.snapshots[i]
    plots.plot_samples_2d(snap, means=means, real=real, ax=ax)
    ax.set_title(f"step {step}")
plots.plot_mode_counts(cov, ax=axes[3])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train the same networks with ``loss="minimax"``, where the generator
# minimizes :math:`\log(1 - D(G(z)))`. Plot the generator's gradient norm over
# the first 100 steps for both losses. Which one saturates?
#
# A worked solution is in :doc:`/exercises/adversarial`.
