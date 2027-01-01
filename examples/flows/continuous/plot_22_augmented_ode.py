r"""
Augmented neural ODEs (2019)
============================

Solutions of an ODE do not cross. A neural ODE on the line therefore keeps the order of its
inputs and cannot represent :math:`x \mapsto -x`; in the plane it cannot take a disc out of the
ring around it without tearing. Dupont, Doucet and Teh appended extra coordinates that start at
zero,

.. math:: \frac{d}{dt} \begin{pmatrix} h \\ a \end{pmatrix} = f(h, a, t),
   \qquad h(0) = x, \quad a(0) = 0,

and the paths pass over each other. :class:`~generativeaikit.flows.AugmentedODE` with
``extra=0`` is the plain model.
"""

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import flows

# %%
# A map no flow on the line can learn
# -----------------------------------
# The best order-preserving fit to :math:`-x` on a symmetric interval is the constant zero, so
# the error of a plain ODE cannot go below the mean of :math:`x^2`. One extra coordinate removes
# the limit.
x = np.linspace(-1, 1, 64)[:, None]
floor = np.mean(x**2)
line, mse = {}, {}
for extra in (0, 1):
    line[extra] = flows.AugmentedODE(1, extra=extra, hidden=[32, 32], rng=0)
    flows.fit_ode_map(line[extra], x, -x, steps=400)
    mse[extra] = np.mean((line[extra](x).data + x) ** 2)
    print(f"{extra} extra: error {mse[extra]:.1e} (order-preserving limit {floor:.3f})")
assert mse[0] >= floor and mse[1] < 1e-3

# %%
# A disc inside a ring
# --------------------
# The two classes are separated by a linear readout of the final state.
gen = np.random.default_rng(0)
inside = np.arange(1000) < 500
r = np.where(inside, 0.5 * np.sqrt(gen.uniform(size=1000)), np.sqrt(gen.uniform(1, 2.25, 1000)))
angle = gen.uniform(0, 2 * np.pi, 1000)
points = np.stack([r * np.cos(angle), r * np.sin(angle)], axis=1)
label = np.where(inside, -1.0, 1.0)[:, None]
plane, accuracy, length = {}, {}, {}
for extra in (0, 1):
    plane[extra] = flows.AugmentedODE(2, extra=extra, hidden=[32, 32], readout=1, rng=0)
    flows.fit_ode_map(plane[extra], points, label, steps=400, lr=3e-3)
    accuracy[extra] = np.mean(np.sign(plane[extra](points).data) == label)
    print(f"{extra} extra: accuracy {accuracy[extra]:.3f}")
assert accuracy[1] > 0.99 > 0.95 > accuracy[0]

# %%
# The pictures
# ------------
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
time = np.linspace(0, 1, line[0].steps + 1)
for extra, ax in zip((0, 1), axes[:2], strict=True):
    ax.plot(time, line[extra].trajectory(x[::7])[..., 0], color=f"C{extra}")
    ax.set(xlabel="$t$", ylabel="$h(t)$", ylim=(-1.3, 1.3))
axes[0].set_title("Plain: the paths collapse to zero")
axes[1].set_title("One extra coordinate: they cross")
end = plane[1].trajectory(points)[-1]
spread = end[~inside]
axes[2].remove()
ax = fig.add_subplot(1, 3, 3, projection="3d")
ax.scatter(*end[inside].T, s=4, label="disc")
ax.scatter(*spread.T, s=4, label="ring")
ax.set_title("The disc lifted out of the ring")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Check that an untrained plain ODE on the line already preserves order, and compute the
# smallest error it can reach on :math:`x \mapsto -x`.
#
# A worked solution is in :doc:`/exercises/flows`.
