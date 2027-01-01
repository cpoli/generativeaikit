r"""
Optimistic and extragradient training (2018)
============================================

Simultaneous gradient steps circle the solution of a min-max problem. Two
groups proposed the same cure in 2018: look one step ahead. With the update
field :math:`v` and the step :math:`h`, the *extragradient* rule (Korpelevich's
method from 1976) uses the field at a trial point, and the *optimistic* rule
guesses it from the last two evaluations:

.. math::

   u_{t+1} = u_t + h \, v(u_t + h \, v(u_t)), \qquad
   u_{t+1} = u_t + 2h \, v(u_t) - h \, v(u_{t-1}).

Constantinos Daskalakis and co-authors brought optimism to GANs, and Gauthier
Gidel and co-authors extragradient with reusing past gradients.

Run four rules on the bilinear game :math:`\min_x \max_y xy` and on the
Dirac-GAN.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import adversarial as adv
from generativeaikit.adversarial.visualizers import plots

# %%
# The bilinear game
# -----------------
# The field is a rotation, :math:`v(x, y) = (-y, x)`. A simultaneous step
# multiplies the distance to the equilibrium by :math:`\sqrt{1 + h^2}`, an
# extragradient step by :math:`\sqrt{1 - h^2 + h^4}`.

h = 0.2
bilinear = {
    method: adv.quadratic_game(1.0, 1.0, steps=300, lr=h, a=0.0, b=1.0, c=0.0, method=method)
    for method in adv.METHODS
}
for method, run in bilinear.items():
    print(f"{method:>13}: distance {run.distance[0]:.3f} -> {run.distance[-1]:.3g}")


def factor(run):
    return run.distance[1:] / run.distance[:-1]


assert np.allclose(factor(bilinear["simultaneous"]), np.sqrt(1 + h**2), rtol=1e-6)
assert np.allclose(factor(bilinear["extragradient"]), np.sqrt(1 - h**2 + h**4), rtol=1e-6)
assert bilinear["extragradient"].distance[-1] < 0.01
assert bilinear["optimistic"].distance[-1] < 0.01
assert 0.5 < bilinear["alternating"].distance[-1] < 3

# %%
# The optimistic rate
# -------------------
# On this game the optimistic rule is a linear recursion over two steps. With
# :math:`\lambda = \pm i` its growth factors solve
# :math:`r^2 - (1 + 2h\lambda) r + h\lambda = 0`, and the larger root sets the rate.

roots = np.roots([1, -(1 + 2j * h), 1j * h])
rate = np.abs(roots).max()
measured = (bilinear["optimistic"].distance[-1] / bilinear["optimistic"].distance[100]) ** (1 / 200)
print(f"optimistic rate: predicted {rate:.6f}, measured {measured:.6f}")
assert np.isclose(rate, measured, rtol=1e-6) and rate < 1

# %%
# The Dirac-GAN without a penalty
# -------------------------------
# R1 makes this game converge by changing the loss. The two look-ahead rules
# make it converge with the loss unchanged.

dirac = {
    method: adv.dirac_gan(1.0, 1.0, steps=600, lr=0.3, method=method) for method in adv.METHODS
}
for method, run in dirac.items():
    print(f"{method:>13}: distance {run.distance[0]:.3f} -> {run.distance[-1]:.3g}")
assert dirac["simultaneous"].distance[-1] > np.sqrt(2)
assert dirac["extragradient"].distance[-1] < 0.01
assert dirac["optimistic"].distance[-1] < 0.01

fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
converging = {k: bilinear[k] for k in ("alternating", "extragradient", "optimistic")}
plots.plot_trajectories(converging, ax=axes[0])
axes[0].set(xlabel="x", ylabel="y", title="Bilinear game", aspect="equal")
for ax, runs, title in ((axes[1], bilinear, "Bilinear game"), (axes[2], dirac, "Dirac-GAN")):
    for method, run in runs.items():
        ax.semilogy(run.distance, label=method)
    ax.set(xlabel="step", ylabel="distance to equilibrium", title=title)
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Which step size makes extragradient fastest on the bilinear game, and how
# much does each step then shrink the distance? Above which step does it
# diverge?
#
# A worked solution is in :doc:`/exercises/adversarial`.
