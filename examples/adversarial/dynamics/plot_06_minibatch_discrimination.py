r"""
Feature matching and minibatch discrimination (2016)
====================================================

Tim Salimans and colleagues proposed two fixes for a generator that collapses
onto one mode. *Feature matching* replaces the generator loss with a match of
the discriminator's hidden features :math:`f`,
:math:`\| \mathbb{E}_x f(x) - \mathbb{E}_z f(G(z)) \|^2`. *Minibatch
discrimination* lets the discriminator compare samples within a batch: rows
:math:`M_i = f(x_i) T \in \mathbb{R}^{B \times C}` give features

.. math::

   o(x_i)_b = \sum_{j} \exp\bigl(-\| M_{i,b} - M_{j,b} \|_{1}\bigr),

which are large when a batch is made of near-copies, so a collapsed generator
is easy to spot and the generator is pushed apart.

Make a GAN collapse on a ring of eight Gaussians by slowing its
discriminator, then try both fixes.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit import neural as nn
from generativeaikit.adversarial.visualizers import plots

means = adv.mixture_means(8, 2.0)
sample_real = adv.mixture_sampler(8, 2.0, scale=0.05)

# %%
# Three runs from the same start
# ------------------------------
# All three use the same generator and seed, a batch of 64, and a
# discriminator ten times slower than the generator (learning rates 2e-4 and
# 2e-3), a setting in which the plain GAN collapses.

runs, coverage = {}, {}
for name in ("plain", "feature matching", "minibatch discrimination"):
    G = adv.mlp_generator(2, hidden=32, depth=2, rng=2)
    if name == "minibatch discrimination":
        D = adv.MinibatchCritic([2, 32], kernels=5, dims=3, rng=12)
    else:
        D = adv.Critic([2, 32, 32, 1], rng=12)
    runs[name] = adv.train_gan(
        G, D, sample_real, 2, steps=1000, batch=64, lr_g=2e-3, lr_d=2e-4,
        feature_matching=name == "feature matching", snapshot_size=1000, seed=2,
    )  # fmt: skip
    coverage[name] = adv.mode_coverage(runs[name].final_samples, means, scale=0.05)
    c = coverage[name]
    print(
        f"{name:>24}: {c.covered} modes, {c.high_quality:.0%} on a mode, {runs[name].seconds:.1f} s"
    )
assert coverage["plain"].covered <= 1
assert coverage["minibatch discrimination"].covered >= 6

# %%
# Feature matching does not help here: matching the *mean* feature of the
# real data can be done by a generator that sits between the modes. Salimans
# et al. used it for semi-supervised learning, where the classifier, not the
# samples, is what matters.
#
# An independent check of the batch features
# ------------------------------------------
# Recompute :math:`o(x_i)` with explicit loops for a batch in which three of
# four rows are identical: those rows score close to 3 on every kernel.

mbd = adv.MinibatchDiscrimination(2, kernels=3, dims=2, rng=0)
xb = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [-3.0, 2.0]])
M = (xb @ mbd.T.data).reshape(4, 3, 2)
loops = np.array(
    [
        [sum(np.exp(-np.abs(M[i, b] - M[j, b]).sum()) for j in range(4)) for b in range(3)]
        for i in range(4)
    ]
)
got = mbd.similarity(nn.Tensor(xb)).data
assert np.allclose(got, loops) and np.all(got[:3] > 3) and np.all(got[3] < got[0])

fig, axes = plt.subplots(2, 3, figsize=(12, 7))
real = sample_real(np.random.default_rng(1), 1000)
for col, name in enumerate(runs):
    plots.plot_samples_2d(runs[name].final_samples, means=means, real=real, ax=axes[0, col])
    axes[0, col].set_title(name)
    plots.plot_mode_counts(coverage[name], ax=axes[1, col])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Repeat the minibatch-discrimination run with seeds 0 to 3 and with
# ``kernels`` 2 and 10. How reliable is the fix at this budget?
#
# A worked solution is in :doc:`/exercises/adversarial`.
