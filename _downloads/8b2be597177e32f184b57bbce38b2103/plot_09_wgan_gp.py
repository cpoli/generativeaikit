r"""
WGAN with gradient penalty (2017)
=================================

Ishaan Gulrajani and colleagues replaced weight clipping, which pushes the
critic's weights to :math:`\pm c` and the critic towards very simple
functions, with a soft constraint. The optimal critic has gradient norm 1
almost everywhere on lines between real and generated points, so they
penalize deviations there:

.. math::

   L_D = \mathbb{E}_{\tilde x \sim P_g} f(\tilde x) - \mathbb{E}_{x \sim P_r} f(x)
   + \lambda \, \mathbb{E}_{\hat x} \bigl(\|\nabla_{\hat x} f(\hat x)\|_2 - 1\bigr)^2,
   \qquad \hat x = \epsilon x + (1 - \epsilon) \tilde x, \; \epsilon \sim U[0, 1].

The penalty depends on :math:`\nabla_x f`, so training it needs the gradient
of a gradient.

Train a WGAN-GP and a weight-clipped WGAN on a ring of eight Gaussians, and
check the critic's input gradient by finite differences.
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
# The input gradient, checked by finite differences
# -------------------------------------------------
# :meth:`~generativeaikit.adversarial.Critic.input_gradient` writes the backward pass
# as forward operations, so that the penalty itself can be differentiated.

f = adv.Critic([2, 16, 16, 1], rng=0)
xs = np.random.default_rng(0).normal(size=(5, 2))
analytic = f.input_gradient(nn.Tensor(xs)).data
h, numeric = 1e-6, np.zeros_like(xs)
for j in range(2):
    e = np.zeros(2)
    e[j] = h
    up, down = f(nn.Tensor(xs + e)).data, f(nn.Tensor(xs - e)).data
    numeric[:, j] = (up - down) / (2 * h)
assert np.allclose(analytic, numeric, atol=1e-7)
# and the penalty is the mean squared gap of their norms from 1
norms = np.linalg.norm(analytic, axis=1)
gp = adv.gradient_penalty(f, xs, xs, np.random.default_rng(1)).item()
assert abs(gp - np.mean((norms - 1) ** 2)) < 1e-10

# %%
# Gradient penalty against weight clipping
# ----------------------------------------
# Both use five critic steps per generator step, the Wasserstein loss and
# Adam with :math:`\beta = (0.5, 0.9)`. With modes this narrow, a penalty
# weight :math:`\lambda = 0.1` trains better than the paper's 10. Over seeds 0 to 3,
# the penalized GAN covers 6 to 8 modes at this budget; seed 1 is shown.

runs = {}
for name in ("gradient penalty", "weight clipping"):
    G = adv.mlp_generator(2, hidden=32, depth=2, rng=1)
    D = adv.Critic([2, 32, 32, 1], rng=11)
    extra = {"gradient_penalty": 0.1} if name == "gradient penalty" else {"weight_clip": 0.05}
    runs[name] = adv.train_gan(
        G, D, sample_real, 2, steps=1000, batch=64, loss="wasserstein", n_critic=5,
        lr_g=2e-3, lr_d=1e-3, betas=(0.5, 0.9), snapshot_size=1000, seed=1, **extra,
    )  # fmt: skip
coverage = {k: adv.mode_coverage(r.final_samples, means, scale=0.05) for k, r in runs.items()}
for name, c in coverage.items():
    print(
        f"{name:>17}: {c.covered} modes, {c.high_quality:.0%} on a mode, {runs[name].seconds:.1f} s"
    )
assert coverage["gradient penalty"].covered >= 7
assert coverage["gradient penalty"].high_quality > coverage["weight clipping"].high_quality

fig, axes = plt.subplots(2, 2, figsize=(9, 8))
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
# Rerun the gradient-penalty GAN with :math:`\lambda` = 0.01, 0.1, 1 and 10.
# Which values cover all eight modes in 1000 steps?
#
# A worked solution is in :doc:`/exercises/adversarial`.
