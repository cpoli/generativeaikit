r"""
Minsky and Papert: XOR needs a hidden layer (1969)
==================================================

A single threshold unit draws one line through the input plane, so it can only split
linearly separable classes. XOR is not linearly separable. If one unit computed it, its
weights would have to satisfy

.. math::

    0 < \theta, \qquad w_1 \ge \theta, \qquad w_2 \ge \theta, \qquad w_1 + w_2 < \theta,

and these contradict each other: the middle two give :math:`w_1 + w_2 \ge 2\theta >
\theta`. One hidden layer is enough. Here a network with four hidden units, trained by
gradient descent, carves the plane into the four XOR quadrants.
"""

# %%
import itertools

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import perceptron, threshold_unit

# %%
# No single unit computes XOR
# ---------------------------
# We search exhaustively over integer weights and thresholds. The perceptron rule also
# never stops making mistakes on XOR.

bits = np.array(list(itertools.product([0, 1], repeat=2)))
xor = bits[:, 0] ^ bits[:, 1]
grid = np.arange(-4, 5)
hits = sum(
    np.array_equal(threshold_unit(bits, (w1, w2), t), xor)
    for w1, w2, t in itertools.product(grid, grid, grid)
)
assert hits == 0
r = perceptron(bits.astype(float), np.where(xor, 1.0, -1.0), epochs=50)
assert not r.converged and (r.mistakes > 0).all()
print(f"{len(grid) ** 3} weight settings tried, 0 compute XOR; perceptron mistakes/epoch:")
print(r.mistakes[:10])

# %%
# A hidden layer solves it
# ------------------------
# The training points are noisy copies of the four corners, centred at the origin.

rng = np.random.default_rng(0)
corners = 2.0 * bits - 1.0
X = np.repeat(corners, 50, axis=0) + 0.25 * rng.normal(size=(200, 2))
y = np.repeat(xor, 50)
model = nn.MLP([2, 4, 2], activation="tanh", rng=1)


def loss_fn(m, batch):
    return nn.cross_entropy(m(nn.Tensor(batch[0])), batch[1])


result = nn.train(model, [(X, y)] * 500, loss_fn, nn.Adam(model.parameters(), lr=0.05), 500)
with nn.no_grad():
    accuracy = (model(nn.Tensor(X)).data.argmax(1) == y).mean()
    corner_pred = model(nn.Tensor(corners)).data.argmax(1)
print(f"{model.num_parameters()} parameters, train accuracy {accuracy:.3f}")
assert np.array_equal(corner_pred, xor) and accuracy > 0.97

g = np.linspace(-2, 2, 121)
gx, gy = np.meshgrid(g, g)
with nn.no_grad():
    prob = nn.softmax(model(nn.Tensor(np.c_[gx.ravel(), gy.ravel()]))).data[:, 1]

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4))
ax0.contourf(gx, gy, prob.reshape(gx.shape), levels=20, cmap="RdBu_r", alpha=0.8)
ax0.scatter(*X.T, c=y, cmap="RdBu_r", edgecolor="k", s=12)
ax0.set(title="2-4-2 network: XOR regions", aspect="equal")
ax1.plot(result.losses)
ax1.set(xlabel="step", ylabel="cross-entropy", yscale="log", title="Training loss")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# How many hidden units does XOR need at least? Try a 2-1-2 and a 2-2-2 network. See
# :doc:`/exercises/neural`.
