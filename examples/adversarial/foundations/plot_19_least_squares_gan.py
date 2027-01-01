r"""
Least-squares GAN (2016)
========================

Xudong Mao and co-authors replaced the cross-entropy of the GAN by a squared
error. The discriminator regresses real samples onto 1 and generated samples
onto 0, and the generator pulls its samples towards 1:

.. math::

   \min_D \tfrac12 \mathbb{E}_{p_d}[(D(x) - 1)^2] + \tfrac12 \mathbb{E}_{p_g}[D(x)^2],
   \qquad \min_G \tfrac12 \mathbb{E}_{p_g}[(D(x) - 1)^2].

The cross-entropy stops pushing a generated sample once the discriminator
calls it real, however far it is from the data. The squared error keeps
pulling until :math:`D(x) = 1`.

Compare the two gradients, check which divergence the game measures, and train
on a ring of eight Gaussians.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import neural as nn
from generativeaikit.adversarial.visualizers import plots

# %%
# The gradient that reaches a generated sample
# --------------------------------------------
# Differentiate both generator losses with respect to the discriminator's
# output :math:`t`. A sample far on the real side (:math:`t = 6`) gets almost
# no gradient from the cross-entropy, :math:`-(1 - \sigma(t))`, while the
# squared error gives :math:`t - 1`.

outputs = np.linspace(-6, 6, 121)
slopes = {}
for loss in ("nonsaturating", "least_squares"):
    t = nn.Tensor(outputs, requires_grad=True)
    (adv.generator_loss(t, loss) * len(outputs)).backward()
    slopes[loss] = t.grad.copy()
    print(f"{loss:>14}: gradient at t = 6 is {slopes[loss][-1]:+.4f}")
assert np.allclose(slopes["nonsaturating"], -1 / (1 + np.exp(outputs)), rtol=1e-6)
assert np.allclose(slopes["least_squares"], outputs - 1, rtol=1e-6, atol=1e-12)

# %%
# Which distance does it measure?
# -------------------------------
# For targets :math:`a` (fake), :math:`b` (real) and :math:`c` (what the generator
# wants) the optimal discriminator is
# :math:`D^* = (b p_d + a p_g) / (p_d + p_g)`. With :math:`b - c = 1` and
# :math:`b - a = 2`, twice the generator's objective (with the matching term on
# real data, which does not depend on :math:`G`) is the Pearson divergence
#
# .. math::
#
#    \chi^2(p_d + p_g \,\|\, 2 p_g) = \int \frac{(p_d - p_g)^2}{p_d + p_g} \, dx,
#
# which is 0 for equal densities and at most 2. Integrate both sides for two
# unit Gaussians a distance :math:`\delta` apart.

x = np.linspace(-12, 16, 20001)
dx = x[1] - x[0]


def gaussian(mean):
    return np.exp(-((x - mean) ** 2) / 2) / np.sqrt(2 * np.pi)


a, b, c = -1.0, 1.0, 0.0
shifts = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
pearson = []
for shift in shifts:
    p, q = gaussian(0.0), gaussian(shift)
    best = (b * p + a * q) / (p + q)
    objective = np.sum((p + q) * (best - c) ** 2) * dx
    pearson.append(np.sum((p - q) ** 2 / (p + q)) * dx)
    assert np.isclose(objective, pearson[-1], rtol=1e-6, atol=1e-12)
    print(f"shift {shift}: objective {objective:.4f}, Pearson {pearson[-1]:.4f}")
assert np.all(np.diff(pearson) > 0) and pearson[-1] < 2

# %%
# Training on the ring
# --------------------
# The same networks and learning rates as with the cross-entropy. Both cover
# all eight modes; on a problem this easy neither loss has an edge.

means = adv.mixture_means(8, 2.0)
sample_real = adv.mixture_sampler(8, 2.0, scale=0.1)
runs = {}
for loss in ("nonsaturating", "least_squares"):
    G = adv.mlp_generator(2, hidden=32, rng=0)
    D = adv.Critic([2, 32, 32, 1], rng=10)
    runs[loss] = adv.train_gan(G, D, sample_real, 2, steps=1500, loss=loss, seed=0)
    coverage = adv.mode_coverage(runs[loss].final_samples, means, scale=0.1)
    print(f"{loss:>14}: {coverage.covered} modes, {coverage.high_quality:.0%} on a mode")
    assert coverage.covered == 8

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for loss, slope in slopes.items():
    axes[0].plot(outputs, slope, label=loss.replace("_", " "))
axes[0].axhline(0, color="0.7", lw=0.8)
axes[0].set(xlabel="discriminator output on a fake", ylabel="gradient", title="Generator's signal")
axes[0].legend()
axes[1].plot(shifts, pearson, "o-")
axes[1].axhline(2, color="0.7", ls="--")
axes[1].set(xlabel=r"shift $\delta$", ylabel="Pearson divergence", title="What the game measures")
real = sample_real(np.random.default_rng(1), 1000)
plots.plot_samples_2d(runs["least_squares"].final_samples, means=means, real=real, ax=axes[2])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The package uses the targets 0, 1 and 1, which do not satisfy the two
# conditions above. Show that the integral is then :math:`(\chi^2 + 2) / 4`, so
# it has the same minimum, and check it for the shift :math:`\delta = 1`.
#
# A worked solution is in :doc:`/exercises/adversarial`.
