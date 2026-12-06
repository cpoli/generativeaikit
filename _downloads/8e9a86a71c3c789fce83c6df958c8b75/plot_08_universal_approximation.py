r"""
Universal approximation (Cybenko 1989)
======================================

Cybenko proved that sums of sigmoids,

.. math::

    G(x) = \sum_{k=1}^{N} \alpha_k\, \sigma\big(w_k^\top x + b_k\big),

are dense in the continuous functions on the unit cube. One hidden layer can approximate
any continuous function as closely as you like, given enough units. The proof is
non-constructive. In one dimension, though, a staircase of steep sigmoids shows the idea
directly. For a Lipschitz target the error falls like :math:`1/N`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import staircase, sup_error

# %%
# A staircase of sigmoids
# -----------------------
# Each unit switches on halfway between two grid points with a step equal to the
# change in :math:`f` between them.


def f(x):
    return np.sin(3 * x) + 0.5 * x


x = np.linspace(-2, 2, 2001)
widths = [4, 8, 16, 32, 64, 128]
errors = [sup_error(staircase(f, -2.0, 2.0, n), f, x) for n in widths]
for n, e in zip(widths, errors, strict=True):
    print(f"N={n:4d} sigmoids: sup error {e:.4f}")
assert all(e1 > 1.6 * e2 for e1, e2 in zip(errors, errors[1:], strict=False))
assert errors[-1] < 3.5 * 4 / 128  # Lipschitz constant 3.5 times the grid spacing

# %%
# Trained one-hidden-layer networks on a 2D grid
# ----------------------------------------------
# Gradient descent finds its own sigmoid units. We fit
# :math:`g(u, v) = \sin(\pi u) \cos(\pi v)` on a 21 x 21 grid with 2, 8 and 32 hidden
# units.

g = np.linspace(-1, 1, 21)
gu, gv = np.meshgrid(g, g)
inputs = np.c_[gu.ravel(), gv.ravel()]
target = (np.sin(np.pi * gu) * np.cos(np.pi * gv)).reshape(-1, 1)


def loss_fn(m, batch):
    return ((m(nn.Tensor(batch)) - target) ** 2).mean()


fits = {}
for hidden in (2, 8, 32):
    model = nn.MLP([2, hidden, 1], activation="sigmoid", rng=hidden)
    opt = nn.Adam(model.parameters(), lr=0.03)
    r = nn.train(model, [inputs] * 1500, loss_fn, opt, steps=1500, log_every=100)
    with nn.no_grad():
        fits[hidden] = (model(nn.Tensor(inputs)).data.reshape(gu.shape), r.losses[-1])
    print(f"{hidden:3d} hidden units ({model.num_parameters()} parameters): MSE {r.losses[-1]:.5f}")
mse = [fits[h][1] for h in (2, 8, 32)]
assert mse[0] > mse[1] > mse[2] and mse[2] < 0.01

fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
axes[0].loglog(widths, errors, "o-")
axes[0].loglog(widths, 3.5 * 4 / np.array(widths), "k:", label="$L h$")
axes[0].set(xlabel="sigmoids N", ylabel="sup error", title="1D staircase")
axes[0].legend()
axes[1].contourf(gu, gv, target.reshape(gu.shape), levels=20, cmap="RdBu_r")
axes[1].set(title="target", aspect="equal")
for ax, hidden in zip(axes[2:], (2, 8, 32), strict=True):
    ax.contourf(gu, gv, fits[hidden][0], levels=20, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set(title=f"{hidden} hidden units", aspect="equal")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Use the staircase on :math:`|x|` and on a discontinuous step. Which one breaks the
# :math:`1/N` rate? See :doc:`/exercises/neural`.
