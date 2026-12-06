r"""
Gradient checkpointing (Chen et al. 2016)
=========================================

Backpropagation through :math:`n` layers normally keeps all :math:`n` activations for
the backward pass. Chen, Xu, Zhang and Guestrin store only the inputs of :math:`k`
segments and recompute each segment's activations when the backward pass reaches it:

.. math::

    \text{memory} \approx k + \frac{n}{k}, \qquad
    \min_k \Big(k + \frac{n}{k}\Big) = 2\sqrt{n} \ \text{at}\ k = \sqrt{n},

for the price of one extra forward pass. The gradients are exactly the same, since the
recomputed activations are the same numbers.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import checkpointed_backward

# %%
# A 64-layer tanh network
# -----------------------
# Each "layer" is a linear map followed by tanh. Memory is counted in stored layer
# activations.

n = 64
gen = np.random.default_rng(0)
linears = [nn.Linear(16, 16, rng=gen) for _ in range(n)]
layers = [lambda h, lin=lin: nn.tanh(lin(h)) for lin in linears]
x = np.random.default_rng(1).normal(size=(8, 16))


def loss_fn(h):
    return (h * h).mean()


def grads():
    return [p.grad.copy() for lin in linears for p in lin.parameters()]


def zero():
    for lin in linears:
        lin.zero_grad()


h = nn.Tensor(x)
for layer in layers:
    h = layer(h)
loss_fn(h).backward()
reference = grads()

segments = [1, 2, 4, 6, 8, 11, 16, 24, 32, 64]
peaks, calls = [], []
for k in segments:
    zero()
    r = checkpointed_backward(layers, x, loss_fn, segments=k)
    assert all(np.allclose(a, b, atol=1e-12) for a, b in zip(grads(), reference, strict=True))
    peaks.append(r.peak_activations)
    calls.append(r.forward_calls)
    print(f"k={k:2d}: peak {r.peak_activations:2d} activations, {r.forward_calls} layer calls")
best = segments[int(np.argmin(peaks))]
print(f"lowest peak at k={best}; sqrt(n)={np.sqrt(n):.0f}")
assert best == 8 and min(peaks) <= 2 * np.sqrt(n) + 1 < peaks[0]
assert max(calls) < 2 * n

fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 4))
kk = np.linspace(1, n, 200)
ax0.plot(segments, peaks, "o-", label="measured peak")
ax0.plot(kk, kk + n / kk, "k--", lw=0.8, label=r"$k + n/k$")
ax0.axvline(np.sqrt(n), color="0.6", lw=0.8)
ax0.set(xscale="log", xlabel="segments k", ylabel="stored activations", title=f"n = {n}")
ax0.legend()
ax1.plot(segments, calls, "o-")
ax1.axhline(n, color="k", lw=0.5)
ax1.set(xscale="log", xlabel="segments k", ylabel="layer evaluations", title="Compute cost")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Checkpoint the segments recursively. How does the memory grow with :math:`n` then?
# See :doc:`/exercises/neural`.
