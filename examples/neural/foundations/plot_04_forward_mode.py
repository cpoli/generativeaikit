r"""
Wengert's forward-mode differentiation (1964)
=============================================

Wengert wrote a program as a list of elementary steps and carried each step's
derivative alongside its value. A dual number :math:`v + \dot v\,\varepsilon` with
:math:`\varepsilon^2 = 0` does the same bookkeeping automatically:

.. math::

    f(v + \dot v\,\varepsilon) = f(v) + f'(v)\,\dot v\,\varepsilon .

One pass with seed :math:`\dot x = 1` gives the exact derivative, with no truncation
error, alongside the value.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.neural.systems.history import Dual, dual_exp, dual_sin, dual_tanh, jvp

# %%
# A Wengert list
# --------------
# We evaluate :math:`f(x_1, x_2) = x_1 x_2 + \sin x_1` at :math:`(2, 3)` one step at a
# time, seeding :math:`\dot x_1 = 1`. The tangent column is :math:`\partial / \partial x_1`.

x1, x2 = Dual(2.0, 1.0), Dual(3.0, 0.0)
w3 = x1 * x2
w4 = dual_sin(x1)
w5 = w3 + w4
for name, w in [("x1", x1), ("x2", x2), ("w3 = x1 x2", w3), ("w4 = sin x1", w4), ("w5", w5)]:
    print(f"{name:12s} value {float(w.value):8.4f}   tangent {float(w.tangent):8.4f}")
assert abs(float(w5.tangent) - (3.0 + np.cos(2.0))) < 1e-12

# %%
# Exact derivatives on a grid
# ---------------------------
# Dual numbers work elementwise on arrays, so one pass differentiates the whole grid.
# Finite differences carry a truncation error that dual numbers do not.


def f(x):
    return dual_sin(x * 2.0) * dual_exp(x * (-1.0 / 3.0)) + dual_tanh(x - 2.0)


def f_np(x):
    return np.sin(2 * x) * np.exp(-x / 3) + np.tanh(x - 2)


def df_np(x):
    return (2 * np.cos(2 * x) - np.sin(2 * x) / 3) * np.exp(-x / 3) + 1 - np.tanh(x - 2) ** 2


x = np.linspace(0.0, 6.0, 301)
value, deriv = jvp(f, x, np.ones_like(x))
assert np.allclose(value, f_np(x)) and np.max(np.abs(deriv - df_np(x))) < 1e-12
steps = np.logspace(-12, -1, 23)
fd_error = [np.max(np.abs((f_np(x + h) - f_np(x - h)) / (2 * h) - df_np(x))) for h in steps]
print(f"best central-difference error {min(fd_error):.1e}")
assert min(fd_error) > 1e-12

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4))
ax0.plot(x, value, label="$f(x)$")
ax0.plot(x, deriv, label="$f'(x)$ by dual numbers")
ax0.set(xlabel="x", title="One forward pass: value and derivative")
ax0.legend()
ax1.loglog(steps, fd_error, "o-", label="central difference")
ax1.axhline(np.max(np.abs(deriv - df_np(x))) + 1e-17, color="tab:red", label="dual numbers")
ax1.set(xlabel="step h", ylabel="max error", title="Truncation and round-off")
ax1.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Add a ``dual_cos`` and differentiate :math:`\cos(x^2)`. See :doc:`/exercises/neural`.
