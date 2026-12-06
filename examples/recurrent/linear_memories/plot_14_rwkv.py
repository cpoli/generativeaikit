r"""
RWKV: an RNN with a transformer's training (2023)
=================================================

Peng and colleagues built a language model whose time mixing is a weighted average of
past values with a learned per-channel decay :math:`w` and a bonus :math:`u` for the
current token,

.. math::

   \mathrm{wkv}_t = \frac{\sum_{i<t} e^{-(t-1-i)w + k_i} v_i + e^{u + k_t} v_t}
                         {\sum_{i<t} e^{-(t-1-i)w + k_i} + e^{u + k_t}} .

It can be computed for all steps at once in training, or as an RNN with a numerator,
a denominator and a running maximum exponent that keeps the exponentials finite.

Check the RNN against the formula, and see how the decay sets the memory span.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.recurrent.visualizers import plots

rc = generativeaikit.recurrent

# %%
# Recurrent equals parallel equals the formula
# --------------------------------------------

rng = np.random.default_rng(0)
T, D = 32, 4
k, v = rng.normal(size=(T, D)), rng.normal(size=(T, D))
w = np.array([0.05, 0.3, 1.0, 3.0])
u = np.full(D, 0.5)
rnn = rc.wkv_recurrent(k, v, w, u)
par = rc.wkv_parallel(k, v, w, u)
assert np.allclose(rnn.outputs, par)

brute = np.zeros((T, D))
for t in range(T):
    i = np.arange(t)
    weight = np.vstack([np.exp(-(t - 1 - i)[:, None] * w + k[:t]), np.exp(u + k[t])])
    brute[t] = (weight * v[: t + 1]).sum(0) / weight.sum(0)
assert np.allclose(par, brute)

# %%
# No overflow
# -----------
# Keys of size 800 would overflow ``exp``; the running maximum keeps the RNN finite.

big = rc.wkv_recurrent(k * 800, v, w, u)
assert np.all(np.isfinite(big.outputs))

# %%
# Decay sets the span
# -------------------
# The weight of a token ``j`` steps back is :math:`e^{-(j-1)w}`: channel 0 remembers a
# long window, channel 3 almost only the current token.

lags = np.arange(1, 20)
spans = np.exp(-(lags[:, None] - 1) * w)
assert np.all(np.diff(spans, axis=0) <= 0)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_sequence(spans, ax=axes[0], labels=[f"w = {x}" for x in w], ylabel="weight")
axes[0].set_xlabel("steps back - 1")
plots.plot_sequence(
    rnn.outputs[:, [0, 3]],
    ax=axes[1],
    labels=["slow channel", "fast channel"],
    reference=v[:, 3],
    ylabel="wkv",
)
axes[1].set_xlabel("step")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that with ``w = 0`` and ``u = 0`` the first channel of WKV is softmax attention
# over the keys :math:`k_i` with a constant query.
#
# A worked solution is in :doc:`/exercises/recurrent`.
