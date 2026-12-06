r"""
Kramer's nonlinear PCA (1991)
=============================

Kramer put nonlinear layers on both sides of the bottleneck: a mapping layer, a
one-unit code, and a demapping layer,

.. math::

    x \xrightarrow{\ \tanh\ } h \xrightarrow{\ \text{linear}\ } z \in \mathbb R
    \xrightarrow{\ \tanh\ } h' \xrightarrow{\ \text{linear}\ } \hat x,
    \qquad \min \tfrac1n \sum_i \lVert x_i - \hat x_i \rVert^2 .

The code then parametrises a curve instead of a line. Data on a noisy half-circle has
one intrinsic dimension, but a single linear component must leave the whole second
principal variance unexplained.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import autoencoders as ae
from generativeaikit.autoencoders.utils.linalg import pca

# %%
# A one-dimensional arc
# ---------------------

rng = np.random.default_rng(0)
theta = rng.uniform(0, np.pi, 300)
arc = np.c_[np.cos(theta), np.sin(theta)] + 0.03 * rng.standard_normal((300, 2))

linear = ae.Autoencoder((2, 1), rng=0)
lin = ae.train_autoencoder(linear, arc, 1000, lr=0.02, batch_size=64)
kramer = ae.Autoencoder((2, 16, 1), rng=0)
nonlin = ae.train_autoencoder(kramer, arc, 2000, lr=0.02, batch_size=64)

_, _, variance = pca(arc, 2)
print(f"linear error {lin.final_loss:.4f} (second PCA variance {variance[1]:.4f})")
print(f"Kramer error {nonlin.final_loss:.4f}")
assert abs(lin.final_loss - variance[1]) < 0.01  # failure case: the line misses the bend
assert nonlin.final_loss < 0.05 * lin.final_loss

# %%
# The code is an angle
# --------------------
# The one-unit code is a monotone function of the position along the arc.

code = kramer.encode(arc)[:, 0]
rank = np.corrcoef(np.argsort(np.argsort(code)), np.argsort(np.argsort(theta)))[0, 1]
print(f"rank correlation of code and angle: {rank:+.3f}")
assert abs(rank) > 0.99

curve = kramer.decode(np.linspace(code.min(), code.max(), 200)[:, None])
line = linear.reconstruct(arc)

fig, ax = plt.subplots(figsize=(6, 3.8))
ax.scatter(*arc.T, s=6, color="#94a3b8", label="data")
ax.plot(*line[np.argsort(line[:, 0])].T, color="#dc2626", linestyle="--", label="linear PCA")
ax.plot(*curve.T, color="#2563eb", label="Kramer decoder")
ax.set(aspect="equal", title="one-dimensional codes")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train the same 2-16-1 network on a *full* circle. Why can no continuous one-unit code
# represent it, and where does the reconstruction break?
#
# A worked solution is in :doc:`/exercises/autoencoders`.
