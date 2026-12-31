r"""
The neural tangent kernel (Jacot et al. 2018)
=============================================

Gradient descent moves the outputs of a network through the kernel formed by the
gradients of its outputs:

.. math::

    K(x, x') = \nabla_\theta f(x) \cdot \nabla_\theta f(x'), \qquad
    f_{t+1} - y \approx (1 - \eta K)\,(f_t - y)

Jacot, Gabriel and Hongler show that as the width grows, :math:`K` becomes deterministic
at initialization and stays constant during training. An infinitely wide network trained
by gradient descent is kernel regression.
"""

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import NTKNet, empirical_ntk, relu_ntk

# %%
# The kernel against the width
# ----------------------------
# A two-layer ReLU network on 20 points of the unit sphere, trained for 300 steps at each
# width, from 3 initializations.

rng = np.random.default_rng(0)
x = rng.normal(size=(20, 10))
x /= np.linalg.norm(x, axis=1, keepdims=True)
y = np.sin(3 * x[:, 0])
limit = relu_ntk(x, x)


def train(model, steps=300):
    """Residuals f - y at each step, with the initial kernel and the learning rate."""
    kernel = empirical_ntk(model, x)
    lr = 1 / np.linalg.eigvalsh(kernel)[-1]
    optimizer, residuals = nn.SGD(model.parameters(), lr=lr), []
    for _ in range(steps):
        optimizer.zero_grad()
        residual = model(x) - y
        residuals.append(residual.data.copy())
        (residual * residual).sum().backward()
        for p in model.parameters():
            p.grad = p.grad / 2  # the loss is half the sum of squares
        optimizer.step()
    return np.array(residuals), kernel, lr


widths = np.array([64, 256, 1024, 4096])
distance, change, mismatch = np.zeros((3, widths.size, 3))
curves = {}
for i, width in enumerate(widths):
    for seed in range(3):
        model = NTKNet(10, int(width), seed=seed)
        residuals, kernel, lr = train(model)
        predicted = [residuals[0]]
        for _ in range(len(residuals) - 1):
            predicted.append(predicted[-1] - lr * kernel @ predicted[-1])
        distance[i, seed] = np.linalg.norm(kernel - limit) / np.linalg.norm(limit)
        moved = empirical_ntk(model, x) - kernel
        change[i, seed] = np.linalg.norm(moved) / np.linalg.norm(kernel)
        gap = np.linalg.norm(residuals - predicted, axis=1).max()
        mismatch[i, seed] = gap / np.linalg.norm(residuals[0])
        if seed == 0 and width in (64, 4096):
            curves[width] = [np.linalg.norm(r, axis=1) for r in (residuals, np.array(predicted))]
    print(
        f"width {width:5d}: {distance[i].mean():.3f} from the limit, "
        f"changes by {change[i].mean():.4f} in training"
    )

slope = np.polyfit(np.log(widths), np.log(distance.mean(axis=1)), 1)[0]
print(f"distance to the limit falls as width^{slope:.2f}")
assert np.isclose(slope, -0.5, rtol=1e-6, atol=0.1)
assert change[-1].mean() < change[0].mean() / 5
assert mismatch[-1].mean() < 0.02

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
ax0.loglog(widths, distance.mean(axis=1), "o-", label="distance to the infinite-width kernel")
ax0.loglog(widths, change.mean(axis=1), "s-", label="change during training")
ax0.loglog(widths, 3 / np.sqrt(widths), "k:", label=r"$\propto 1/\sqrt{\mathrm{width}}$")
ax0.set(xlabel="width", ylabel="relative difference", title="The kernel settles")
ax0.legend(fontsize=8)
for color, (width, (trained, linear)) in zip(("C1", "C0"), curves.items(), strict=True):
    ax1.semilogy(trained, color=color, label=f"network, width {width}")
    ax1.semilogy(
        linear, "--", color="k", lw=1, label="kernel prediction" if width == 4096 else None
    )
ax1.set(xlabel="step", ylabel=r"$\|f - y\|$", title="Training follows the kernel")
ax1.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Which part of the error does the kernel remove first? See :doc:`/exercises/neural`.
