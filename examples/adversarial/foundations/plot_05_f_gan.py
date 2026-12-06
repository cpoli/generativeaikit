r"""
f-GAN: training samplers with any f-divergence (2016)
=====================================================

Sebastian Nowozin, Botond Cseke and Ryota Tomioka showed that the GAN
discriminator is one case of a general recipe. For convex :math:`f` with
:math:`f(1) = 0`, the f-divergence
:math:`D_f(P \| Q) = \mathbb{E}_Q\, f(p/q)` has the variational lower bound
of Nguyen, Wainwright and Jordan,

.. math::

   D_f(P \,\|\, Q) \;\ge\; \sup_T\; \mathbb{E}_{x \sim P}[T(x)]
   - \mathbb{E}_{x \sim Q}[f^*(T(x))],

with :math:`f^*` the Fenchel conjugate, tight at :math:`T^* = f'(p/q)`. A
network outputs :math:`V(x)` and an output activation :math:`T = g_f(V)`
keeps :math:`T` in the domain of :math:`f^*`. The ``"gan"`` row is the
original GAN objective, :math:`2\,\mathrm{JS} - \log 4`.

Estimate six divergences between :math:`N(1, 1)` and :math:`N(0, 1)` from
samples alone, by training a small critic on each bound.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit.adversarial.visualizers import plots


def sample_p(rng, n):
    return rng.normal(1.0, 1.0, (n, 1))


def sample_q(rng, n):
    return rng.normal(0.0, 1.0, (n, 1))


# %%
# Exact values
# ------------
# Discretize both densities on a fine grid and apply :math:`\sum_x q f(p/q)`.
# Four of the divergences also have closed forms for two unit Gaussians a
# distance :math:`\mu = 1` apart.

x = np.linspace(-9, 10, 40_001)
p = np.exp(-0.5 * (x - 1) ** 2)
q = np.exp(-0.5 * x**2)
p, q = p / p.sum(), q / q.sum()
exact = {name: adv.f_divergence(p, q, name) for name in adv.F_DIVERGENCES}
closed = {
    "kl": 0.5,
    "reverse_kl": 0.5,
    "pearson": np.e - 1,
    "hellinger": 2 * (1 - np.exp(-1 / 8)),
}
for name, value in closed.items():
    assert abs(exact[name] - value) < 1e-6
assert abs(exact["gan"] - (2 * exact["jensen_shannon"] - np.log(4))) < 1e-10

# %%
# Variational estimates
# ---------------------
# Each critic has two tanh layers of 16 units and trains for 300 Adam steps on
# batches of 256; the estimate is the bound on 8192 fresh samples.

estimates = {
    name: adv.estimate_divergence(sample_p, sample_q, name, steps=300, lr=2e-2, seed=0)
    for name in adv.F_DIVERGENCES
}
for name in adv.F_DIVERGENCES:
    print(f"{name:>15}: exact {exact[name]:7.4f}  estimate {estimates[name].estimate:7.4f}")
    gap = exact[name] - estimates[name].estimate
    assert -0.05 < gap < 0.15 * abs(exact[name]) + 0.03, name

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
names = list(adv.F_DIVERGENCES)
idx = np.arange(len(names))
ax1.bar(idx - 0.2, [exact[n] for n in names], 0.4, label="exact")
ax1.bar(idx + 0.2, [estimates[n].estimate for n in names], 0.4, label="variational")
ax1.set_xticks(idx, names, rotation=30)
ax1.axhline(0, color="grey", lw=0.8)
ax1.set_title("D(N(1,1) || N(0,1))")
ax1.legend()
plots.plot_curves(
    {n: estimates[n].history for n in ("kl", "pearson", "hellinger")}, smooth=20, ax=ax2
)
for n in ("kl", "pearson", "hellinger"):
    ax2.axhline(exact[n], color="grey", ls=":", lw=0.8)
ax2.set(xlabel="step", ylabel="bound on the batch")
ax2.set_title("The bound rises to the divergence")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# For the KL row the optimal critic is :math:`T^*(x) = 1 + \log p(x)/q(x)`,
# here :math:`x + 1/2`. Train a critic with ``adv.variational_bound`` yourself
# and compare its output with this line on :math:`[-2, 3]`.
#
# A worked solution is in :doc:`/exercises/adversarial`.
