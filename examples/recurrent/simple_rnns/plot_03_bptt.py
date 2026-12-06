r"""
Backpropagation through time (1990)
===================================

Paul Werbos unrolled a recurrent network over its input into a deep feed-forward
network with shared weights, and summed the gradients of every copy. For
:math:`h_t = \tanh(a_t)` with :math:`a_t = x_t W_x + h_{t-1} W_h + b`, the error on
the pre-activations flows backward as

.. math::

   g_t = \Big(\frac{\partial \mathcal L_t}{\partial h_t} + g_{t+1} W_h^\top\Big)
   \odot (1 - h_t^2), \qquad
   \frac{\partial \mathcal L}{\partial W_h} = \sum_t h_{t-1}^\top g_t .

Truncating the backward pass to a few steps saves time but cuts every dependency
longer than the truncation.

Check BPTT against finite differences, then train with full and truncated gradients.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# Gradient check
# --------------

rng = np.random.default_rng(0)
params = rc.init_rnn(5, 6, seed=0)
inputs, targets = rng.integers(0, 5, size=12), rng.integers(0, 5, size=12)
res = rc.bptt(params, inputs, targets)
eps = 1e-6
for name, (i, j) in (("W_h", (0, 1)), ("W_x", (2, 3)), ("W_y", (4, 1))):
    W = getattr(params, name)
    plus, minus = W.copy(), W.copy()
    plus[i, j] += eps
    minus[i, j] -= eps
    lp = rc.bptt(rc.RNNParams(**{**vars(params), name: plus}), inputs, targets).loss
    lm = rc.bptt(rc.RNNParams(**{**vars(params), name: minus}), inputs, targets).loss
    assert abs((lp - lm) / (2 * eps) - getattr(res.grads, name)[i, j]) < 1e-7

# %%
# A dependency five steps long
# ----------------------------
# Blocks ``3 b 2 2 2 2 2 b``: after a marker comes a random bit, five fillers, and
# the same bit again. Predicting the final bit needs a gradient that reaches back six
# steps.

bits = rng.integers(0, 2, size=400)
seq = np.concatenate([[3, b, 2, 2, 2, 2, 2, b] for b in bits])
final = np.arange(6, seq.size - 1, 8)
curves, accuracy = {}, {}
for label, truncate in (("full BPTT", None), ("truncated to 4", 4), ("truncated to 2", 2)):
    trained, losses = rc.train_bptt(
        rc.init_rnn(4, 8, seed=0), seq, steps=2000, seq_len=16, lr=0.1, truncate=truncate
    )
    _, logits = rc.rnn_forward(trained, seq[:-1])
    accuracy[label] = float(np.mean(logits[final].argmax(1) == seq[final + 1]))
    curves[label] = np.convolve(losses, np.ones(50) / 50, "valid")
print("accuracy on the final bit:", accuracy)
assert accuracy["full BPTT"] > 0.95
assert accuracy["truncated to 2"] < 0.7 and accuracy["truncated to 4"] < 0.7

fig, ax = plt.subplots(figsize=(7, 4))
plots.plot_curves(curves, ax=ax, ylabel="cross-entropy (moving average)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that with ``truncate=1`` the gradient of ``W_h`` is the sum of
# :math:`h_{t-1}^\top (\partial\mathcal L_t/\partial a_t)` only, with no backward
# recursion, by computing it by hand.
#
# A worked solution is in :doc:`/exercises/recurrent`.
