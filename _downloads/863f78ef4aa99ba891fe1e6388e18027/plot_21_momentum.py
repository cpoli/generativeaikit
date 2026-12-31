r"""
Momentum (Polyak 1964, Nesterov 1983)
=====================================

On a loss whose curvatures run from :math:`\ell` to :math:`L`, gradient descent needs a
number of steps proportional to the condition number :math:`\kappa = L/\ell`. Polyak's
heavy ball keeps a velocity; Nesterov also takes the gradient where that velocity leads:

.. math::

    v \leftarrow \mu v + \nabla f(\theta) \quad\text{or}\quad
    v \leftarrow \mu v + \nabla f(\theta - \eta\mu v), \qquad
    \theta \leftarrow \theta - \eta v

Both need about :math:`\sqrt{\kappa}` steps on a quadratic. Only Nesterov's keeps its
guarantee on every smooth, strongly convex function.
"""

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import Nesterov

# %%
# Steps against the condition number
# ----------------------------------
# A quadratic with curvatures between 1 and :math:`\kappa`, each method with its best
# constants for that range.


def steps_to_converge(make, curvature, tol=1e-6):
    """Number of steps until the iterate has shrunk by ``tol``."""
    theta = nn.Tensor(np.ones(curvature.size), requires_grad=True)
    optimizer, count = make(theta), 0
    while np.linalg.norm(theta.data) > tol * np.sqrt(curvature.size):
        theta.grad = curvature * theta.data
        optimizer.step()
        count += 1
    return count


kappas = np.array([10, 100, 1000, 10000])
counts = {"gradient descent": [], "heavy ball": [], "Nesterov": []}
for k in kappas:
    curvature, r = np.geomspace(1, k, 20), np.sqrt(k)
    ratio = (r - 1) / (r + 1)
    makers = {
        "gradient descent": lambda p, k=k: nn.SGD([p], lr=2 / (k + 1)),
        "heavy ball": lambda p, r=r, m=ratio: nn.SGD([p], lr=4 / (r + 1) ** 2, momentum=m**2),
        "Nesterov": lambda p, k=k, m=ratio: Nesterov([p], lr=1 / k, momentum=m),
    }
    for name, make in makers.items():
        counts[name].append(steps_to_converge(make, curvature))

slopes = {}
for name, count in counts.items():
    slopes[name] = np.log10(count[-1] / count[-2])
    print(f"{name:>16}: {count} steps, last slope {slopes[name]:.2f}")
assert np.isclose(slopes["gradient descent"], 1, rtol=1e-6, atol=0.02)
assert np.isclose(slopes["heavy ball"], 0.5, rtol=1e-6, atol=0.05)
assert np.isclose(slopes["Nesterov"], 0.5, rtol=1e-6, atol=0.05)

# %%
# Where the heavy ball never converges
# ------------------------------------
# Lessard, Recht and Packard (2016) join pieces of slope 25, 1 and 25 into a convex
# function with its minimum at 0. With the constants that are optimal on quadratics, the
# heavy ball ends in a cycle of three points; Nesterov's method converges.


def gradient(x):
    """Gradient with curvature 25, except 1 between 1 and 2."""
    return np.where(x < 1, 25 * x, np.where(x < 2, x + 24, 25 * x - 24))


def path(make, steps=60):
    """Iterates from 3.3."""
    x = nn.Tensor(np.array([3.3]), requires_grad=True)
    optimizer, points = make(x), [3.3]
    for _ in range(steps):
        x.grad = gradient(x.data)
        optimizer.step()
        points.append(float(x.data[0]))
    return np.array(points)


ball = path(lambda x: nn.SGD([x], lr=1 / 9, momentum=4 / 9))
nesterov = path(lambda x: Nesterov([x], lr=1 / 25, momentum=2 / 3))
print(
    "heavy ball cycles through", np.round(ball[-3:], 4), "| Nesterov ends at", f"{nesterov[-1]:.1e}"
)
assert np.allclose(ball[-3:], ball[-6:-3], rtol=1e-6)
assert np.ptp(ball[-3:]) > 3
assert np.isclose(nesterov[-1], 0, atol=1e-6)

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
for name, count in counts.items():
    ax0.loglog(kappas, count, "o-", label=name)
ax0.loglog(kappas, 6 * kappas, "k:", lw=1, label=r"$\propto\kappa$")
ax0.loglog(kappas, 10 * np.sqrt(kappas), "k--", lw=1, label=r"$\propto\sqrt{\kappa}$")
ax0.set(xlabel=r"condition number $\kappa$", ylabel="steps to $10^{-6}$", title="Quadratic loss")
ax0.legend(fontsize=8)
ax1.plot(ball, "o-", ms=3, color="C1", label="heavy ball")
ax1.plot(nesterov, "s-", ms=3, color="C2", label="Nesterov")
ax1.axhline(0, color="0.7", lw=0.8)
ax1.set(xlabel="step", ylabel=r"$\theta$", title="A convex loss with a cycle")
ax1.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# How far does momentum carry a step along a constant slope? See :doc:`/exercises/neural`.
