r"""
R1 regularization and the Dirac-GAN (2018)
==========================================

Lars Mescheder, Andreas Geiger and Sebastian Nowozin asked which GAN training
methods actually converge, using the smallest possible example. The data is a
point mass at 0, the generator a point mass at :math:`\theta` and the
discriminator :math:`D(x) = \psi x`. With :math:`f(t) = -\log(1 + e^{-t})` the
game is :math:`L(\theta, \psi) = f(\psi \theta) + f(0)`, and the gradient
field at the equilibrium :math:`(0, 0)` has Jacobian

.. math::

   J = \begin{pmatrix} 0 & -f'(0) \\ f'(0) & -\gamma \end{pmatrix}, \qquad
   \lambda_{\pm} = \frac{-\gamma \pm \sqrt{\gamma^2 - 4 f'(0)^2}}{2}, \qquad f'(0) = \tfrac12,

where :math:`\gamma` weights the *R1 penalty*
:math:`\tfrac{\gamma}{2} \mathbb{E}_{x \sim P_r} \|\nabla_x D(x)\|^2`. Without
it (:math:`\gamma = 0`) the eigenvalues :math:`\pm i/2` are purely imaginary:
the players circle the equilibrium forever, and simultaneous gradient steps
spiral away from it.

Check the eigenvalues, run the game with and without R1, and train a GAN with
R1 on a ring of eight Gaussians.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit.adversarial.visualizers import plots

# %%
# Eigenvalues in closed form
# --------------------------

for gamma in (0.0, 0.5, 1.0, 2.0):
    closed = (-gamma + np.array([1, -1]) * np.sqrt(complex(gamma**2 - 1.0))) / 2
    numeric = adv.dirac_gan(1.0, 1.0, steps=1, lr=0.1, gamma=gamma).eigenvalues
    assert np.allclose(np.sort_complex(closed), np.sort_complex(numeric))
    print(f"gamma {gamma}: eigenvalues {np.round(closed, 4)}")
assert np.allclose(adv.dirac_jacobian(0.0), [[0, -0.5], [0.5, 0]])
assert np.allclose(np.linalg.eigvals(adv.dirac_jacobian(0.0)).real, 0)

# %%
# Trajectories
# ------------
# 500 steps of size 0.1 from :math:`(1, 1)`. An independent check: the
# continuous flow without R1 conserves :math:`\theta^2 + \psi^2` near the
# equilibrium, so simultaneous Euler steps, which multiply each radius by
# :math:`|1 + h\lambda| = \sqrt{1 + h^2/4} > 1` to first order, can only move
# outwards.

trajectories = {
    "simultaneous, no R1": adv.dirac_gan(1.0, 1.0, steps=500, lr=0.1),
    "alternating, no R1": adv.dirac_gan(1.0, 1.0, steps=500, lr=0.1, method="alternating"),
    "simultaneous, R1 gamma=1": adv.dirac_gan(1.0, 1.0, steps=500, lr=0.1, gamma=1.0),
}
for name, t in trajectories.items():
    print(f"{name:>25}: distance {t.distance[0]:.3f} -> {t.distance[-1]:.3g}")
sim = trajectories["simultaneous, no R1"].distance
assert np.all(np.diff(sim) > 0)
assert abs(trajectories["alternating, no R1"].distance[-1] - np.sqrt(2)) < 0.05
assert trajectories["simultaneous, R1 gamma=1"].distance[-1] < 1e-6

# %%
# R1 on a ring of Gaussians
# -------------------------
# The penalty :math:`\tfrac{\gamma}{2} \|\nabla_x D\|^2` on real points needs
# the gradient of the input gradient; here :math:`\gamma = 0.5`. On this easy
# problem the unregularized GAN also covers every mode, so this run only shows
# that the penalized GAN trains; the case for R1 is the convergence above.

means = adv.mixture_means(8, 2.0)
sample_real = adv.mixture_sampler(8, 2.0, scale=0.05)
G = adv.mlp_generator(2, hidden=32, depth=2, rng=1)
D = adv.Critic([2, 32, 32, 1], rng=11)
run = adv.train_gan(
    G, D, sample_real, 2, steps=2000, batch=64, lr_g=2e-3, lr_d=2e-3, r1=0.5,
    snapshot_size=1000, seed=1,
)  # fmt: skip
coverage = adv.mode_coverage(run.final_samples, means, scale=0.05)
print(f"R1: {coverage.covered} modes, {coverage.high_quality:.0%} on a mode, {run.seconds:.1f} s")
assert coverage.covered == 8

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
plots.plot_trajectories(trajectories, ax=axes[0])
axes[0].set(xlabel=r"generator $\theta$", ylabel=r"discriminator slope $\psi$")
real = sample_real(np.random.default_rng(1), 1000)
plots.plot_samples_2d(run.final_samples, means=means, real=real, ax=axes[1])
plots.plot_mode_counts(coverage, ax=axes[2])
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# For the Dirac-GAN with R1 and simultaneous steps of size :math:`h`, find the
# :math:`\gamma` that makes convergence fastest, first from the eigenvalues
# of :math:`I + hJ` and then by running :func:`~generativeaikit.adversarial.dirac_gan`.
#
# A worked solution is in :doc:`/exercises/adversarial`.
