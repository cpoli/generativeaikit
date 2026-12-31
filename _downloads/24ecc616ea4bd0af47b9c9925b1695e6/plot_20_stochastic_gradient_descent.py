r"""
Stochastic gradient descent (Robbins and Monro 1951)
====================================================

Robbins and Monro look for the root of a function :math:`M(\theta)` that can only be
measured with noise. They step against each noisy measurement, with shrinking steps:

.. math::

    \theta_{t+1} = \theta_t - a_t\, g_t, \qquad \mathbb{E}[g_t] = M(\theta_t), \qquad
    \sum_t a_t = \infty, \quad \sum_t a_t^2 < \infty

The first condition lets the iterate travel any distance, the second lets the noise
average out. With :math:`M` the gradient of a loss and :math:`g_t` the gradient on a few
samples, this is the algorithm that trains neural networks.
"""

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn

# %%
# Three step sizes
# ----------------
# Take :math:`M(\theta) = \theta`, measured with unit noise, from :math:`\theta_0 = 3`,
# 4000 times over. Steps :math:`1/t` satisfy both conditions, and the mean squared error
# falls as :math:`1/t`. A constant step :math:`a` breaks the second one: the error levels
# off at :math:`a/(2-a)`. Steps :math:`1/t^2`, taken here from :math:`t = 2`, break the
# first: the total distance is finite and the iterate stops on the way.

rng = np.random.default_rng(0)
steps, a = 2000, 0.1
schedules = {
    "$1/t$": lambda t: 1 / t,
    f"constant {a}": lambda t: a,
    "$1/(t+1)^2$": lambda t: 1 / (t + 1) ** 2,
}
errors = {}
for name, schedule in schedules.items():
    theta = np.full(4000, 3.0)
    errors[name] = np.empty(steps)
    for t in range(1, steps + 1):
        theta -= schedule(t) * (theta + rng.normal(size=theta.size))
        errors[name][t - 1] = np.mean(theta**2)
    print(f"{name:>13}: mean squared error {errors[name][-1]:.5f} after {steps} steps")

t = np.arange(1, steps + 1)
assert np.allclose(errors["$1/t$"] * t, 1, rtol=1e-6, atol=0.12)
assert np.isclose(errors[f"constant {a}"][-500:].mean(), a / (2 - a), rtol=1e-6, atol=2e-3)
assert errors["$1/(t+1)^2$"][-1] > 2

# %%
# A small batch goes further per sample
# -------------------------------------
# Softmax regression on noisy digits. One full-batch step reads the 1000 samples. In the
# same reading time, batches of 20 give 50 steps, each noisy but right on average.

digits = datasets.digits(1000, seed=0)
noise = np.random.default_rng(1).normal(scale=0.3, size=(1000, 64))
x, y = digits.images.reshape(1000, -1) + noise, digits.labels


def train(batch, epochs=10, lr=0.5):
    """Loss over all the samples after each epoch."""
    model, order = nn.Linear(64, 10, rng=0), np.random.default_rng(2)
    optimizer = nn.SGD(model.parameters(), lr=lr)
    losses = [nn.cross_entropy(model(nn.Tensor(x)), y).item()]
    for _ in range(epochs):
        for rows in order.permutation(1000).reshape(-1, batch):
            optimizer.zero_grad()
            nn.cross_entropy(model(nn.Tensor(x[rows])), y[rows]).backward()
            optimizer.step()
        losses.append(nn.cross_entropy(model(nn.Tensor(x)), y).item())
    return losses


full, mini = train(1000), train(20)
print(f"loss after one pass over the data: full batch {full[1]:.2f}, batches of 20 {mini[1]:.2f}")
assert mini[1] < full[-1]

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
for name, error in errors.items():
    ax0.loglog(t, error, label=f"step {name}")
ax0.loglog(t, 1 / t, "k:", label="$1/t$ (theory)")
ax0.axhline(a / (2 - a), color="0.6", ls="--", label="$a/(2-a)$ (theory)")
ax0.set(xlabel="measurement $t$", ylabel="mean squared error", title="Root finding with noise")
ax0.legend(fontsize=8)
ax1.semilogy(full, "o-", label="full batch: 1 step per epoch")
ax1.semilogy(mini, "s-", label="batches of 20: 50 steps per epoch")
ax1.set(xlabel="epochs (1000 samples read)", ylabel="training loss", title="Softmax regression")
ax1.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# What estimator do the steps :math:`1/t` compute? See :doc:`/exercises/neural`.
