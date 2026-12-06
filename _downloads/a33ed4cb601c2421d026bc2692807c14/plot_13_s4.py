r"""
HiPPO and S4: structured state spaces (2021)
============================================

Gu and colleagues asked which linear system :math:`\dot c = A c + B f` keeps the best
polynomial summary of an input's entire history. The HiPPO-LegS answer, with
:math:`A_{nk} = -\sqrt{(2n+1)(2k+1)}` below the diagonal and :math:`A_{nn} = -(n+1)`,
holds Legendre coefficients of everything seen so far. S4 discretizes such a system,

.. math::

   x_k = \bar A x_{k-1} + \bar B u_k, \quad y_k = C x_k
   \;\Longleftrightarrow\; y = \bar K * u,\quad \bar K_j = C \bar A^{j} \bar B,

so it trains as a long convolution and generates as an RNN.

Reconstruct a signal from its HiPPO coefficients, then check the two forms of S4.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# The HiPPO-LegS matrices
# -----------------------

A, B = rc.hippo_legs(6)
n, m = np.indices(A.shape)
expected = np.where(n > m, -np.sqrt((2 * n + 1) * (2 * m + 1)), 0.0) - np.diag(np.arange(1, 7))
assert np.allclose(A, expected) and np.allclose(B, np.sqrt(2 * np.arange(6) + 1))

# %%
# Memory of the whole history
# ---------------------------
# Feed a signal one sample at a time, then rebuild the entire history from the final
# ``N`` coefficients. The error falls with ``N`` until it meets the floor set by the
# discretization step.

T = 400
x = np.linspace(0, 1, T)
f = np.sin(6 * x) + 0.5 * np.cos(17 * x)
orders = (4, 8, 16, 32)
recon, errs = {}, []
for N in orders:
    c = rc.hippo_project(f, N)
    recon[N] = rc.legendre_reconstruct(c[-1], x)
    errs.append(np.sqrt(np.mean((recon[N] - f) ** 2)))
print("RMS error by N:", dict(zip(orders, np.round(errs, 4).tolist(), strict=True)))
assert errs[0] > errs[1] > errs[2] and errs[2] < 0.01

# a constant input is a fixed point, since A e_0 = -B
assert np.allclose(rc.hippo_project(np.full(50, 2.0), 8)[-1], 2.0 * np.eye(8)[0])

# %%
# Convolution and recurrence agree
# --------------------------------

N, L, dt = 16, 128, 0.02
A, B = rc.hippo_legs(N)
Ab, Bb = rc.discretize_bilinear(A, B, dt)
C = np.random.default_rng(0).normal(size=N) / np.sqrt(N)
u = np.random.default_rng(1).normal(size=L)
K = rc.ssm_kernel(Ab, Bb, C, L)
assert np.allclose(K[3], C @ np.linalg.matrix_power(Ab, 3) @ Bb)
y_conv = rc.ssm_convolution(K, u)
y_rnn = rc.ssm_recurrent(Ab, Bb, C, u).outputs
assert np.allclose(y_conv, y_rnn)
assert np.allclose(y_conv, [K[: t + 1][::-1] @ u[: t + 1] for t in range(L)])

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_sequence(
    np.column_stack([recon[N] for N in (4, 8, 16)]),
    ax=axes[0],
    labels=["N = 4", "N = 8", "N = 16"],
    reference=f,
    ylabel="f",
)
axes[0].set_xlabel("sample")
plots.plot_sequence(K, ax=axes[1], ylabel="kernel")
axes[1].set_xlabel("lag j")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Discretize the diagonal system ``a = [-1, -10]`` with
# :func:`~generativeaikit.recurrent.discretize_zoh_diagonal` and check
# :math:`\bar a = e^{\Delta a}` and :math:`\bar b = (\bar a - 1)\, b / a`.
#
# A worked solution is in :doc:`/exercises/recurrent`.
