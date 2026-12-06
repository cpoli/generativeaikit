r"""
Linnainmaa's reverse mode (1970)
================================

Linnainmaa's master's thesis described the reverse mode of automatic differentiation:
record the computation, then sweep it backwards propagating adjoints
:math:`\bar v = \partial L / \partial v`,

.. math::

    \bar v_i = \sum_{j \,:\, i \to j} \bar v_j \, \frac{\partial v_j}{\partial v_i}.

For a scalar loss of :math:`n` inputs, forward mode needs :math:`n` passes, one per
input direction. Reverse mode gets the whole gradient in one backward sweep, at a small
constant multiple of the cost of evaluating the function. Backpropagation is this
algorithm applied to a network, and :mod:`generativeaikit.neural` implements it as a tape.
"""

# %%
import time

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.neural.systems.history import dual_tanh, forward_gradient

# %%
# Same gradient, different cost
# -----------------------------
# The function is :math:`L(x) = c^\top \tanh(W^\top x)` with :math:`x \in \mathbb{R}^n`
# and 32 hidden units. We time both modes as :math:`n` grows.

rng = np.random.default_rng(0)
dims = [4, 16, 64, 256]
fwd_times, rev_times = [], []
for n in dims:
    W = rng.normal(size=(n, 32)) / np.sqrt(n)
    c = rng.normal(size=32)
    x0 = rng.normal(size=(1, n))

    t0 = time.perf_counter()
    fg = forward_gradient(lambda d, W=W, c=c: (dual_tanh(d @ W) * c).sum(), x0)
    fwd_times.append(time.perf_counter() - t0)

    t0 = time.perf_counter()
    x = nn.Tensor(x0, requires_grad=True)
    loss = (nn.tanh(x @ W) * c).sum()
    loss.backward()
    rev_times.append(time.perf_counter() - t0)

    assert fg.passes == n and np.allclose(fg.grad, x.grad) and abs(fg.value - loss.item()) < 1e-10
    print(
        f"n={n:4d}: forward {fg.passes:4d} passes {fwd_times[-1] * 1e3:7.2f} ms, "
        f"reverse 1 sweep {rev_times[-1] * 1e3:5.2f} ms"
    )
assert fwd_times[-1] > 5 * rev_times[-1]

fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(dims, fwd_times, "o-", label="forward mode (n passes)")
ax.loglog(dims, rev_times, "s-", label="reverse mode (1 sweep)")
ax.set(xlabel="number of inputs n", ylabel="seconds", title="Gradient of a scalar function")
ax.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# For a function :math:`\mathbb{R} \to \mathbb{R}^m` the roles swap. Explain why, and
# time it. See :doc:`/exercises/neural`.
