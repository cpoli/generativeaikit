r"""
Rosenblatt's perceptron (1958)
==============================

The perceptron learns its weights from examples. Whenever it misclassifies a sample
:math:`(x, y)` with :math:`y \in \{-1, +1\}`, it moves the weights toward that sample:

.. math::

    w \leftarrow w + \eta\, y\, x, \qquad b \leftarrow b + \eta\, y.

On linearly separable data it stops after finitely many mistakes. Novikoff (1962) bounded
the total number of mistakes by :math:`(R / \gamma)^2`, where :math:`R` is the data
radius and :math:`\gamma` the margin of any separating hyperplane.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.neural.systems.history import novikoff_bound, perceptron, perceptron_predict

# %%
# Separable data with a margin
# ----------------------------
# We sample points around the line :math:`x_1 - 0.5 x_2 + 0.2 = 0` and remove every point
# closer to it than 0.25. That leaves a margin of at least 0.25.

rng = np.random.default_rng(0)
X = rng.uniform(-1, 1, size=(400, 2))
w_true, b_true = np.array([1.0, -0.5]), 0.2
score = X @ w_true + b_true
keep = np.abs(score) / np.linalg.norm(w_true) > 0.25
X, y = X[keep], np.where(score[keep] > 0, 1.0, -1.0)

result = perceptron(X, y, epochs=100, seed=0)
bound = novikoff_bound(X, y, w_true, b_true)
print(f"{len(y)} samples, {result.total_mistakes} mistakes, bound {bound:.0f}")
assert result.converged and np.array_equal(perceptron_predict(result, X), y)
assert result.total_mistakes <= bound

# %%
# Every visiting order respects the bound
# ---------------------------------------
# The bound does not depend on the order in which samples arrive.

totals = [perceptron(X, y, epochs=100, seed=s).total_mistakes for s in range(20)]
assert max(totals) <= bound

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4))
ax0.scatter(*X[y > 0].T, s=10, label="+1")
ax0.scatter(*X[y < 0].T, s=10, label="-1")
xs = np.linspace(-1, 1, 2)
w, b = result.weights, result.bias
ax0.plot(xs, -(w[0] * xs + b) / w[1], "k", label="learned")
ax0.plot(xs, -(w_true[0] * xs + b_true) / w_true[1], "k:", label="generating")
ax0.set(xlim=(-1, 1), ylim=(-1, 1), title="Decision boundary", aspect="equal")
ax0.legend(fontsize=8)
ax1.hist(totals, bins=10, color="tab:blue")
ax1.axvline(bound, color="tab:red", label=r"Novikoff $(R/\gamma)^2$")
ax1.set(xlabel="total mistakes", ylabel="orders", title="Mistakes over 20 visiting orders")
ax1.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Shrink the margin and watch the mistake count grow like :math:`1/\gamma^2`. See
# :doc:`/exercises/neural`.
