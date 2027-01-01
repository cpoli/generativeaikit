r"""
Real-time recurrent learning (1989)
===================================

Backpropagation through time has to store the whole sequence and wait for its end. Ronald
Williams and David Zipser computed the same gradient *forwards*. Along with the state they
carried its sensitivity to every weight,

.. math::

   S_t = \frac{\partial h_t}{\partial \theta}
       = \Big(S_{t-1} W_h + \frac{\partial^+ z_t}{\partial \theta}\Big)
         \operatorname{diag}(1 - h_t^2), \qquad
   \frac{\partial L_t}{\partial \theta} = S_t \frac{\partial L_t}{\partial h_t},

so the exact gradient of each loss is there as soon as the token is read and the network
can learn while it runs. The price is the size of :math:`S_t`: with :math:`H` units it
holds about :math:`H^3` numbers, and updating it takes :math:`H^4` operations per step.

Check the gradient against backpropagation, compare the memory, then learn from a stream.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent
rng = np.random.default_rng(0)

# %%
# The same gradient, in the other direction
# -----------------------------------------
# RTRL agrees with full BPTT to rounding. BPTT cut off after a few steps does not.

params = rc.init_rnn(5, 12, seed=0)
ids = rng.integers(0, 5, size=61)
exact = rc.rtrl(params, ids[:-1], ids[1:])
full = rc.bptt(params, ids[:-1], ids[1:])
assert np.isclose(exact.loss, full.loss, rtol=1e-6)
assert np.allclose(exact.grads.W_h, full.grads.W_h, rtol=1e-6, atol=1e-12)
assert np.allclose(exact.grads.W_x, full.grads.W_x, rtol=1e-6, atol=1e-12)

cuts = np.array([1, 2, 4, 8, 16, 32])
size = np.linalg.norm(full.grads.W_h)
errors = np.array(
    [
        np.linalg.norm(
            rc.bptt(params, ids[:-1], ids[1:], truncate=int(k)).grads.W_h - exact.grads.W_h
        )
        / size
        for k in cuts
    ]
)
print(
    "relative error of truncated BPTT:",
    dict(zip(cuts.tolist(), errors.round(4).tolist(), strict=True)),
)
assert errors[0] > 0.1 and errors[-1] < errors[0]

# %%
# What it costs
# -------------
# RTRL stores one sensitivity per unit and recurrent weight, whatever the length. BPTT
# stores one state per step. For 128 units the two meet at 16384 steps.

lengths = np.logspace(1, 6, 50)
H = 128
rtrl_memory, bptt_memory = np.full_like(lengths, H**3), H * lengths
assert H**3 // H == 16384

# %%
# Learning online
# ---------------
# The stream repeats ``0 0 0 0 1``. Guessing from the last token alone cannot tell the
# fourth zero from the first, so the best such loss is 0.45 nats per token. The network
# updates its weights after every token and learns to count.

stream = np.tile([0, 0, 0, 0, 1], 800)
trained, losses = rc.train_rtrl(rc.init_rnn(2, 12, seed=0), stream, lr=0.1)
floor = 4 / 5 * -(0.75 * np.log(0.75) + 0.25 * np.log(0.25))
print(f"first 100 tokens: {losses[:100].mean():.3f}, last 100: {losses[-100:].mean():.3f}")
print(f"best from the last token alone: {floor:.3f}")
assert losses[-100:].mean() < 0.25 * floor

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
axes[0].loglog(cuts, errors, "o-")
axes[0].set(xlabel="BPTT truncated after k steps", ylabel="relative error of the gradient")
axes[0].set_title("RTRL is exact, truncation is not")
plots.plot_curves(
    {"RTRL": rtrl_memory, "BPTT": bptt_memory},
    x=lengths,
    ax=axes[1],
    xlabel="sequence length T",
    ylabel="numbers stored, H = 128",
    logy=True,
)
axes[1].set_xscale("log")
axes[1].set_title("Memory: $H^3$ against $TH$")
smooth = losses[: losses.size // 50 * 50].reshape(-1, 50).mean(axis=1)
plots.plot_curves(
    {"RTRL, one pass": smooth},
    x=50.0 * np.arange(smooth.size),
    ax=axes[2],
    xlabel="token",
    ylabel="cross-entropy",
)
axes[2].axhline(floor, color="0.5", ls="--", label="last token only")
axes[2].set_title("Learning to count online")
axes[2].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# For a linear network with one unit, :math:`h_t = w h_{t-1} + x_t`, write the RTRL
# recursion for :math:`s_t = \partial h_t / \partial w` and show that it gives
# :math:`\sum_k k\, w^{k-1} x_{t-k}`.
#
# A worked solution is in :doc:`/exercises/recurrent`.
