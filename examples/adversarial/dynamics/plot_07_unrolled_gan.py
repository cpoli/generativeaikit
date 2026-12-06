r"""
Mode collapse and unrolled GANs (2016)
======================================

When the discriminator is slow, the generator can put all its mass on the one
mode the discriminator currently likes best. The discriminator then learns to
reject that mode, and the generator hops to another: the game cycles instead
of converging. Luke Metz and colleagues proposed letting the generator *look
ahead*: it minimizes the loss after :math:`K` simulated discriminator steps,

.. math::

   \theta_D^{0} = \theta_D, \qquad
   \theta_D^{k+1} = \theta_D^{k} + \eta \, \nabla_{\theta_D} V(\theta_G, \theta_D^{k}), \qquad
   f_K(\theta_G) = V\bigl(\theta_G, \theta_D^{K}(\theta_G)\bigr),

and differentiates through the unrolled steps, so the generator sees how the
discriminator would react to a move.

Watch a collapsed GAN hop between the modes of a ring, then check the unrolled
gradient against finite differences.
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
# Collapse and mode hopping
# -------------------------
# The discriminator learns ten times slower than the generator. Every hundred
# steps we record which mode holds the most samples.

G = adv.mlp_generator(2, hidden=32, depth=2, rng=0)
D = adv.Critic([2, 32, 32, 1], rng=10)
run = adv.train_gan(
    G, D, sample_real, 2, steps=1000, batch=64, lr_g=2e-3, lr_d=2e-4,
    snapshot_every=100, snapshot_size=1000, seed=0,
)  # fmt: skip
dominant = []
for step, s in zip(run.snapshot_steps, run.snapshots, strict=True):
    c = adv.mode_coverage(s, means, scale=0.05, threshold=6)
    dominant.append(int(np.argmax(c.counts)) if c.counts.max() > 0 else -1)
    print(f"step {step:4d}: most samples on mode {dominant[-1]}, counts {c.counts.tolist()}")
final = adv.mode_coverage(run.final_samples, means, scale=0.05)
hops = sum(a != b for a, b in zip(dominant[2:-1], dominant[3:], strict=True) if a >= 0 and b >= 0)
print(f"{hops} hops; final run covers {final.covered} of 8 modes in {run.seconds:.1f} s")
assert hops >= 3 and final.covered <= 2

# %%
# The unrolled gradient, checked by finite differences
# ----------------------------------------------------
# :func:`~generativeaikit.adversarial.unrolled_gradient` back-propagates through
# :math:`K = 3` discriminator steps. Central differences of the surrogate
# :math:`f_K`, computed by re-running the unrolled steps, must agree; and the
# gradient must differ from the ordinary one, :math:`K = 0`.

g_small = nn.MLP([2, 3, 2], activation="tanh", rng=0)
d_small = adv.Critic([2, 4, 1], activation="tanh", rng=1)
rng = np.random.default_rng(0)
z, x = rng.normal(size=(6, 2)), rng.normal(1.0, 0.5, size=(6, 2))
r = adv.unrolled_gradient(g_small, d_small, z, x, steps=3, lr=0.5)
h, worst = 1e-5, 0.0
for p, g in zip(g_small.parameters(), r.grads, strict=True):
    for idx in np.ndindex(p.data.shape):
        old = p.data[idx]
        p.data[idx] = old + h
        up = adv.unrolled_surrogate(g_small, d_small, z, x, 3, 0.5)
        p.data[idx] = old - h
        down = adv.unrolled_surrogate(g_small, d_small, z, x, 3, 0.5)
        p.data[idx] = old
        worst = max(worst, abs(g[idx] - (up - down) / (2 * h)))
change = max(np.abs(a - b).max() for a, b in zip(r.grads, r.first_order, strict=True))
print(f"max finite-difference error {worst:.1e}; look-ahead changes the gradient by {change:.3f}")
assert worst < 1e-6 and change > 1e-4

# %%
# At this budget, training with ``unroll=5`` did not reliably prevent the
# collapse in our runs: the look-ahead only sees five small discriminator
# steps, while the hopping happens over hundreds. Metz et al. needed tens of
# unrolled steps for their 2D mixture.

fig, axes = plt.subplots(1, 4, figsize=(15, 4))
real = sample_real(np.random.default_rng(1), 1000)
for ax, i in zip(axes[:3], (3, 4, 5), strict=True):
    plots.plot_samples_2d(run.snapshots[i], means=means, real=real, ax=ax)
    ax.set_title(f"step {run.snapshot_steps[i]}")
axes[3].plot(run.snapshot_steps, dominant, "o-")
axes[3].set(xlabel="step", ylabel="mode with the most samples", ylim=(-1.5, 7.5))
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train the collapsed setting with ``unroll=10`` and ``unroll_lr=0.5`` for
# 500 steps. Does it cover more modes than the plain run at the same step?
#
# A worked solution is in :doc:`/exercises/adversarial`.
