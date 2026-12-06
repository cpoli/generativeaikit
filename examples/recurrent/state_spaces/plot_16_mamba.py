r"""
Mamba: selective state spaces (2023)
====================================

S4's matrices are the same at every step, so it cannot decide what to remember. Gu
and Dao made the step size :math:`\Delta_t` and the projections :math:`B_t, C_t`
functions of the input,

.. math::

   h_t = e^{\Delta_t A}\, h_{t-1} + \Delta_t B_t\, x_t, \qquad y_t = C_t h_t .

A large :math:`\Delta_t` overwrites the state with the current token; a zero
:math:`\Delta_t` leaves it untouched, skipping the token. The recurrence is no longer a
convolution, but it is still a first-order linear scan, which an associative
(parallel prefix) scan computes in :math:`\lceil\log_2 T\rceil` rounds.

Check the scan, then build a selective latch that ignores noise.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# The parallel scan
# -----------------

rng = np.random.default_rng(0)
a, b = rng.uniform(0.5, 1.0, size=(37, 3)), rng.normal(size=(37, 3))
h, loop = np.zeros(3), []
for t in range(37):
    h = a[t] * h + b[t]
    loop.append(h)
assert np.allclose(rc.associative_scan(a, b), loop)

T, D, N = 30, 3, 4
x = rng.normal(size=(T, D))
delta = rc.softplus(rng.normal(size=(T, D)))
A = -np.exp(rng.normal(size=(D, N)))
Bt, Ct = rng.normal(size=(T, N)), rng.normal(size=(T, N))
seq = rc.selective_scan(x, delta, A, Bt, Ct)
par = rc.selective_scan_parallel(x, delta, A, Bt, Ct)
assert np.allclose(seq.outputs, par.outputs) and np.allclose(seq.state, par.state)

# %%
# A selective latch
# -----------------
# One channel, one state, :math:`A = -1`. Signal tokens get :math:`\Delta = 20` and
# :math:`B = 1/20`, which resets the state to the token; noise tokens get
# :math:`\Delta = 0`. A time-invariant scan with a fixed :math:`\Delta` has no such
# choice and averages signal and noise together.

T = 80
is_signal = np.zeros(T, dtype=bool)
is_signal[[3, 25, 52]] = True
x = np.where(
    is_signal, np.array([1.0, -1.0, 0.5])[np.cumsum(is_signal) - 1], rng.normal(scale=2.0, size=T)
)
held = np.array([1.0, -1.0, 0.5])[np.maximum(np.cumsum(is_signal) - 1, 0)]
held[:3] = 0.0
d_sel = np.where(is_signal, 20.0, 0.0)[:, None]
B_sel = np.where(is_signal, 1 / 20, 1.0)[:, None]
ones = np.ones((T, 1))
selective = rc.selective_scan(x[:, None], d_sel, -np.ones((1, 1)), B_sel, ones).outputs[:, 0]
fixed_step = np.full((T, 1), 0.3)
lti = rc.selective_scan(x[:, None], fixed_step, -np.ones((1, 1)), ones, ones).outputs[:, 0]
err_sel, err_lti = np.abs(selective - held).max(), np.abs(lti - held).max()
print(f"max error from the held signal: selective {err_sel:.1e}, fixed step {err_lti:.2f}")
assert err_sel < 1e-8 and err_lti > 1.0

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(np.flatnonzero(~is_signal), x[~is_signal], ".", color="0.7", label="noise input")
plots.plot_sequence(
    np.column_stack([selective, lti]),
    ax=ax,
    labels=["selective scan", "fixed step (S4-like)"],
    reference=held,
    ylabel="output",
)
ax.set_xlabel("step")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that a selective scan whose :math:`\Delta, B, C` do not depend on the step is
# a convolution: compare it with :func:`~generativeaikit.recurrent.ssm_convolution` and the
# kernel :math:`C \bar A^j \bar B`.
#
# A worked solution is in :doc:`/exercises/recurrent`.
