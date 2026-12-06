r"""
Two time-scale update rule (2017)
=================================

Martin Heusel and colleagues proved that a GAN trained by stochastic gradients
converges to a local Nash equilibrium if the discriminator learns on a faster
time scale than the generator, and recommended separate learning rates
(*TTUR*). The smallest game that shows why is the quadratic

.. math::

   f(x, y) = -\tfrac{a}{2} x^2 + b\, x y - \tfrac{c}{2} y^2, \qquad
   \dot x = -\partial_x f, \quad \dot y = r \, \partial_y f,

with generator :math:`x`, discriminator :math:`y` and step ratio :math:`r`.
For :math:`b^2 > a c` the origin is a local minimax point but not a Nash
equilibrium. The Jacobian :math:`J = \begin{pmatrix} a & -b \\ r b & -r c \end{pmatrix}`
has trace :math:`a - r c` and determinant :math:`r (b^2 - a c)`, so gradient
descent-ascent is stable there exactly when :math:`r > a / c`.

Check the stability threshold, then vary the learning-rate ratio of a GAN on
a ring of eight Gaussians.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit.adversarial.visualizers import plots

# %%
# The threshold in closed form
# ----------------------------
# With :math:`a = 1, b = 2, c = 1/2` the threshold is :math:`r = 2`. The
# eigenvalues from the trace and determinant agree with
# :func:`numpy.linalg.eigvals` on every ratio.

a, b, c = 1.0, 2.0, 0.5
ratios = np.linspace(0.5, 6.0, 111)
largest = []
for r in ratios:
    tr, det = a - r * c, r * (b * b - a * c)
    closed = (tr + np.array([1, -1]) * np.sqrt(complex(tr * tr - 4 * det))) / 2
    numeric = np.linalg.eigvals(adv.quadratic_game_jacobian(a, b, c, r))
    assert np.allclose(np.sort_complex(closed), np.sort_complex(numeric.astype(complex)))
    largest.append(closed.real.max())
largest = np.array(largest)
assert np.all((largest < 0) == (ratios > a / c))

trajectories = {
    f"ratio {r:g}": adv.quadratic_game(1.0, 1.0, steps=300, lr=0.05, ratio=r) for r in (1.0, 4.0)
}
for name, t in trajectories.items():
    print(f"{name}: distance from the origin after 300 steps {t.distance[-1]:.3g}")
assert trajectories["ratio 1"].distance[-1] > 10 > 1 > trajectories["ratio 4"].distance[-1]

# %%
# Learning-rate ratios on a mixture
# ---------------------------------
# The same generator and seed, with the discriminator ten times slower than,
# as fast as, and four times faster than the generator.

means = adv.mixture_means(8, 2.0)
sample_real = adv.mixture_sampler(8, 2.0, scale=0.05)
settings = {"D 10x slower": (2e-3, 2e-4), "equal": (2e-3, 2e-3), "D 4x faster": (5e-4, 2e-3)}
runs, coverage = {}, {}
for name, (lr_g, lr_d) in settings.items():
    G = adv.mlp_generator(2, hidden=32, depth=2, rng=0)
    D = adv.Critic([2, 32, 32, 1], rng=10)
    runs[name] = adv.train_gan(
        G, D, sample_real, 2, steps=1000, batch=64, lr_g=lr_g, lr_d=lr_d,
        snapshot_size=1000, seed=0,
    )  # fmt: skip
    coverage[name] = adv.mode_coverage(runs[name].final_samples, means, scale=0.05)
    print(
        f"{name:>12}: {coverage[name].covered} modes, {coverage[name].high_quality:.0%} on a mode"
    )
assert coverage["D 10x slower"].covered <= 1
assert coverage["D 4x faster"].covered >= 7

# %%
# Over seeds 0 to 2 the slow discriminator always collapses (0 or 1 modes),
# while equal and faster discriminators cover 7 or 8 modes.

fig, axes = plt.subplots(1, 5, figsize=(20, 4))
axes[0].plot(ratios, largest)
axes[0].axhline(0, color="grey", lw=0.8)
axes[0].axvline(a / c, color="grey", ls="--", lw=0.8)
axes[0].set(xlabel="ratio r", ylabel="largest real part of an eigenvalue")
plots.plot_trajectories(trajectories, ax=axes[1])
axes[1].set(xlim=(-3, 3), ylim=(-3, 3))
real = sample_real(np.random.default_rng(1), 1000)
for ax, name in zip(axes[2:], runs, strict=True):
    plots.plot_samples_2d(runs[name].final_samples, means=means, real=real, ax=ax)
    ax.set_title(name)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# For the quadratic game, find the largest step size ``lr`` at which
# simultaneous updates with ratio 4 still converge, and compare it with the
# bound :math:`\mathrm{lr} < 2 |\mathrm{Re}\,\lambda| / |\lambda|^2` for each
# eigenvalue :math:`\lambda` of :math:`J`.
#
# A worked solution is in :doc:`/exercises/adversarial`.
