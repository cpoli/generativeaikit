r"""
ADALINE and the LMS rule (1960)
===============================

Widrow and Hoff's ADALINE learns from the error of the linear output *before* the
threshold, :math:`e = d - (w^\top x + b)`. After every sample it takes a stochastic
gradient step on :math:`e^2 / 2`:

.. math::

    w \leftarrow w + \eta\, e\, x, \qquad b \leftarrow b + \eta\, e.

Unlike the perceptron, it converges on noisy data that no line separates, and it
converges to the least-squares solution. The step size has a stability limit set by
the input scale.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.neural.systems.history import least_squares, lms

# %%
# Noisy linear regression
# -----------------------

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 3))
d = X @ np.array([0.5, -1.0, 2.0]) + 0.3 + 0.5 * rng.normal(size=200)
w_star, b_star = least_squares(X, d)
best = np.mean((d - X @ w_star - b_star) ** 2)

runs = {lr: lms(X, d, lr=lr, epochs=60, seed=1) for lr in (0.0005, 0.002, 0.01)}
for lr, r in runs.items():
    print(f"lr={lr}: final MSE {r.mse[-1]:.4f} (least squares {best:.4f})")
r = runs[0.002]
assert np.allclose(r.weights, w_star, atol=0.02) and abs(r.bias - b_star) < 0.02
assert r.mse[-1] - best < 1e-3

# %%
# Too large a step diverges
# -------------------------
# The update is stable only for :math:`\eta \|x\|^2 < 2`. Here
# :math:`\|x\|^2 \approx 4` (three features plus the bias input), so
# :math:`\eta = 0.7` diverges.

with np.errstate(over="ignore", invalid="ignore"):
    unstable = lms(X, d, lr=0.7, epochs=10, seed=1)
assert not np.isfinite(unstable.mse[-1]) or unstable.mse[-1] > 1e3

fig, ax = plt.subplots(figsize=(6, 4))
for lr, run in runs.items():
    ax.semilogy(np.arange(1, 61), run.mse - best + 1e-6, label=rf"$\eta={lr}$")
ax.set(xlabel="epoch", ylabel="MSE - least-squares MSE", title="LMS converges to least squares")
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Find the largest stable step size and compare it with :math:`2 / \max_i \|x_i\|^2`.
# See :doc:`/exercises/neural`.
