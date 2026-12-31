r"""
Gradient clipping (Pascanu et al. 2013)
=======================================

A recurrent network applies the same weights many times, and its loss can have cliffs:
narrow walls where the gradient is hundreds of times larger than around them. One step
taken on the wall throws the weights far away. Pascanu, Mikolov and Bengio limit the
length of the gradient and keep its direction:

.. math::

    g \leftarrow g\, \min\left(1, \frac{c}{\|g\|}\right)
"""

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn

# %%
# One recurrent unit
# ------------------
# The state follows :math:`x_t = w\,\sigma(x_{t-1}) + b` for 50 steps from 0.5, and the
# loss asks for :math:`\sigma(x_{50}) = 0.7`. Where the unit starts to have two stable
# states, a small change of :math:`(w, b)` switches the final one: that is the cliff.


def loss_at(w, b):
    """Loss after 50 steps, for tensors or arrays."""
    sigmoid = nn.sigmoid if isinstance(w, nn.Tensor) else lambda u: 1 / (1 + np.exp(-u))
    x = 0.5
    x = w * (1 / (1 + np.exp(-x))) + b
    for _ in range(49):
        x = w * sigmoid(x) + b
    return (sigmoid(x) - 0.7) ** 2


def descend(max_norm, start=(6.0, -3.05), lr=0.3, steps=300):
    """Gradient descent; returns the path, the gradient norms and the last loss."""
    w, b = (nn.Tensor(np.array(v), requires_grad=True) for v in start)
    optimizer, path, norms = nn.SGD([w, b], lr=lr), [start], []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = loss_at(w, b)
        loss.backward()
        norms.append(nn.clip_grad_norm([w, b], max_norm))
        optimizer.step()
        path.append((w.item(), b.item()))
    return np.array(path), np.array(norms), loss.item()


plain, plain_norms, plain_loss = descend(1e9)  # a threshold never reached
clipped, clipped_norms, clipped_loss = descend(0.2)
hit = int(plain_norms.argmax())
jump = np.linalg.norm(plain[hit + 1] - plain[hit])
print(f"plain:   gradient {plain_norms[hit]:.0f} at step {hit}, then a jump of {jump:.0f}")
print(f"         final loss {plain_loss:.2f}")
print(f"clipped: longest step {0.3 * 0.2:.2f}, loss {clipped_loss:.1e}")
assert plain_norms[hit] > 100 * np.median(plain_norms[:hit])
assert plain_loss > 0.05
assert np.linalg.norm(np.diff(clipped, axis=0), axis=1).max() < 0.0601
assert np.isclose(clipped_loss, 0, atol=1e-4)

# %%
# The cliff, and the two descents
# -------------------------------

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
lo, hi = clipped.min(axis=0) - 0.3, clipped.max(axis=0) + 0.3
w, b = np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300))
image = ax0.pcolormesh(w, b, loss_at(w, b), cmap="Blues", shading="auto", rasterized=True)
fig.colorbar(image, ax=ax0, label="loss")
ax0.plot(*clipped.T, "-", color="C1", lw=2, label="clipped at 0.2")
ax0.plot(*plain[: hit + 2].T, "--", color="C3", label=f"plain: jumps by {jump:.0f}")
ax0.plot(*clipped[0], "ko", ms=5, label="start")
ax0.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), xlabel="$w$", ylabel="$b$", title="The cliff")
ax0.legend(fontsize=8)
ax1.semilogy(np.maximum(plain_norms, 1e-6), "--", color="C3", label="plain")
ax1.semilogy(np.maximum(clipped_norms, 1e-6), color="C1", label="clipped (norm before clipping)")
ax1.axhline(0.2, color="0.5", ls=":", label="threshold")
ax1.set(xlabel="step", ylabel="gradient norm", title="Gradient along the descent")
ax1.legend(fontsize=8)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Does clipping change the direction of the step? See :doc:`/exercises/neural`.
