r"""
Adaptive mixtures of local experts (1991)
=========================================

Jacobs, Jordan, Nowlan and Hinton train several expert networks and a gating
network together. The gate :math:`g(x) = \operatorname{softmax}(x W_g)` picks
how much each expert's output :math:`o_i(x)` counts, and the loss is the
negative log-likelihood of a Gaussian mixture,

.. math::

   E = -\log \sum_i g_i(x)\, e^{-\lVert d - o_i(x) \rVert^2 / 2},

which makes the experts *compete*: the gradient for expert :math:`i` is its
posterior responsibility times its own error,
:math:`\partial E / \partial o_i = h_i\, (o_i - d)` with
:math:`h_i = g_i e^{-\lVert d - o_i \rVert^2/2} / \sum_j g_j e^{-\lVert d - o_j \rVert^2/2}`.
An expert that already fits a case takes the credit for it and the others stop
learning from it, so each expert ends up owning a region of the input space.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn

rng = np.random.default_rng(0)
x = rng.uniform(-1.0, 1.0, size=(256, 1))
d = np.where(x < 0.0, 2.0 * x + 1.0, -1.5 * x)  # two linear pieces with a jump at 0
d = d + 0.05 * rng.normal(size=d.shape)
X = nn.Tensor(x)

moe = ef.MixtureOfExperts(1, 1, n_experts=2, rng=1)
opt = nn.Adam(moe.parameters(), lr=0.05)
losses = []
for _ in range(400):
    opt.zero_grad()
    loss = moe.loss(X, d)
    loss.backward()
    opt.step()
    losses.append(loss.item())

with nn.no_grad():
    g = moe.gates(X).data
    pred = moe(X).data
owner = g.argmax(axis=1)
left, right = owner[x[:, 0] < -0.1], owner[x[:, 0] > 0.1]
mse_moe = float(np.mean((pred - d) ** 2))
A = np.hstack([x, np.ones_like(x)])
single = A @ np.linalg.lstsq(A, d, rcond=None)[0]
mse_single = float(np.mean((single - d) ** 2))
print(f"left region owned by expert {np.bincount(left).argmax()}: {np.mean(left == left[0]):.2f}")
print(
    f"right region owned by expert {np.bincount(right).argmax()}: {np.mean(right == right[0]):.2f}"
)
print(f"MSE: mixture {mse_moe:.4f}, best single line {mse_single:.4f}")
assert np.mean(left == left[0]) > 0.95 and np.mean(right == right[0]) > 0.95
assert left[0] != right[0]  # the two experts split the line at the jump
assert mse_moe < 0.1 * mse_single

# %%
# An independent check
# --------------------
# Recompute the responsibilities :math:`h_i` in plain NumPy and compare
# :math:`\frac{1}{N}\sum_n h_i (o_i - d)` with the autograd gradient of the
# loss with respect to each expert's bias.

for p in moe.parameters():
    p.grad = None
moe.loss(X, d).backward()
outs = np.stack([e.weight.data[0] * x + e.bias.data for e in moe.experts], axis=1)  # (N, 2, 1)
log_w = np.log(g) - 0.5 * np.sum((d[:, None, :] - outs) ** 2, axis=-1)
h = np.exp(log_w - log_w.max(axis=1, keepdims=True))
h /= h.sum(axis=1, keepdims=True)
for i, expert in enumerate(moe.experts):
    closed = np.mean(h[:, i : i + 1] * (outs[:, i] - d), axis=0)
    assert np.allclose(expert.bias.grad, closed, atol=1e-10)
print("bias gradients equal the responsibility-weighted errors")

grid = np.linspace(-1, 1, 200)[:, None]
with nn.no_grad():
    gg = moe.gates(nn.Tensor(grid)).data
    og = [e(nn.Tensor(grid)).data[:, 0] for e in moe.experts]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.scatter(x[:, 0], d[:, 0], s=6, c="0.6", label="data")
for i, o in enumerate(og):
    ax1.plot(grid[:, 0], o, label=f"expert {i}")
ax1.set_ylim(-2.0, 1.5)
ax1.legend()
ax1.set_title("Each expert fits one piece")
for i in range(2):
    ax2.plot(grid[:, 0], gg[:, i], label=f"g_{i}(x)")
ax2.set_xlabel("x")
ax2.legend()
ax2.set_title("The gate switches at the jump")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Replace the competitive loss by the cooperative one,
# :math:`\lVert d - \sum_i g_i o_i \rVert^2`, and train again. Measure how
# often the gate's argmax changes across each region: do the experts still
# specialize?
#
# A worked solution is in :doc:`/exercises/efficiency`.
