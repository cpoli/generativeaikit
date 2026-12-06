r"""
Adam (Kingma and Ba 2014)
=========================

Adam keeps exponential moving averages of the gradient and of its square, corrects
their bias toward zero at the start and takes a step scaled per parameter:

.. math::

    m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad
    v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \quad
    \theta_t = \theta_{t-1} - \eta\,
    \frac{m_t / (1 - \beta_1^t)}{\sqrt{v_t / (1 - \beta_2^t)} + \epsilon}.

Dividing by :math:`\sqrt{v_t}` makes each step roughly :math:`\eta` in size whatever the
scale of the gradient, so one learning rate suits directions of very different
curvature.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn

# %%
# An ill-conditioned quadratic
# ----------------------------
# :math:`f(a, b) = \tfrac12 (100 a^2 + b^2)`. For plain gradient descent the steep
# direction caps the step size at :math:`2/100`, which crawls along the shallow one.


def optimize(make_opt, steps=150):
    theta = nn.Tensor(np.array([1.0, 1.0]), requires_grad=True)
    opt = make_opt([theta])
    path = [theta.data.copy()]
    for _ in range(steps):
        opt.zero_grad()
        (0.5 * (theta * theta * np.array([100.0, 1.0])).sum()).backward()
        opt.step()
        path.append(theta.data.copy())
    return np.array(path)


makers = {
    "SGD": lambda p: nn.SGD(p, lr=0.019),
    "SGD + momentum": lambda p: nn.SGD(p, lr=0.005, momentum=0.9),
    "Adam": lambda p: nn.Adam(p, lr=0.1),
}
paths = {name: optimize(make) for name, make in makers.items()}
for name, path in paths.items():
    print(f"{name:15s} distance to optimum after 150 steps {np.linalg.norm(path[-1]):.2e}")
assert np.linalg.norm(paths["Adam"][-1]) < 0.01 < np.linalg.norm(paths["SGD"][-1])

# %%
# A 4-layer network on two spirals
# --------------------------------

data = datasets.spirals(600, noise=0.05, seed=0)


def batches(rng):
    idx = rng.choice(len(data.x), size=64, replace=False)
    return data.x[idx], data.labels[idx]


def loss_fn(m, batch):
    return nn.cross_entropy(m(nn.Tensor(batch[0])), batch[1])


curves = {}
for name, make in [
    ("SGD", lambda p: nn.SGD(p, lr=0.1)),
    ("SGD + momentum", lambda p: nn.SGD(p, lr=0.05, momentum=0.9)),
    ("Adam", lambda p: nn.Adam(p, lr=0.01)),
]:
    model = nn.MLP([2, 32, 32, 32, 2], activation="tanh", rng=0)
    curves[name] = nn.train(
        model, batches, loss_fn, make(model.parameters()), steps=1500, seed=0, log_every=50
    )
    print(f"{name:15s} final loss {curves[name].log_losses[-1]:.3f}")
assert curves["Adam"].log_losses[-1] < curves["SGD"].log_losses[-1]

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
ga, gb = np.meshgrid(np.linspace(-1.2, 1.2, 121), np.linspace(-0.2, 1.2, 121))
ax0.contour(ga, gb, 0.5 * (100 * ga**2 + gb**2), levels=np.logspace(-2, 2, 12), colors="0.7")
for name, path in paths.items():
    ax0.plot(path[:, 0], path[:, 1], ".-", ms=2, lw=0.8, label=name)
ax0.set(xlabel="a", ylabel="b", title=r"$\frac{1}{2}(100a^2 + b^2)$, 150 steps")
ax0.legend(fontsize=8)
for name, r in curves.items():
    ax1.plot(r.log_steps, r.log_losses, label=name)
ax1.set(xlabel="step", ylabel="cross-entropy", title="4-layer tanh network on spirals")
ax1.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Remove the bias correction. How large is the first step, with
# :math:`\beta_2 = 0.999`? See :doc:`/exercises/neural`.
