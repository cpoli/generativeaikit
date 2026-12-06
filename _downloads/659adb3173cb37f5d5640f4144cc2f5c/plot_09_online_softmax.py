r"""
Online normalizer for softmax (2018)
====================================

The safe softmax reads its input three times: once for the max :math:`m`, once
for the normalizer :math:`d = \sum_j e^{x_j - m}`, once to write
:math:`e^{x_i - m} / d`. Milakov and Gimelshein keep both statistics in one
pass, rescaling the running sum whenever the max grows:

.. math::

   m_j = \max(m_{j-1}, x_j), \qquad
   d_j = d_{j-1}\, e^{m_{j-1} - m_j} + e^{x_j - m_j} .

The same rescaling merges the statistics of two chunks,
:math:`(m, d) = (\max(m_1, m_2),\; d_1 e^{m_1 - m} + d_2 e^{m_2 - m})`, an
associative operation: the trick FlashAttention is built on.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit.efficiency.visualizers import plots

rng = np.random.default_rng(0)
x = rng.normal(scale=30.0, size=(4, 200))  # large logits: the naive exp overflows
x[0, 50] = 800.0
online = ef.online_softmax(x)
m = x.max(axis=-1, keepdims=True)
safe = np.exp(x - m) / np.exp(x - m).sum(axis=-1, keepdims=True)
with np.errstate(over="ignore", invalid="ignore"):
    naive = np.exp(x) / np.exp(x).sum(axis=-1, keepdims=True)
print("naive softmax finite:", bool(np.all(np.isfinite(naive))))
print("max |online - safe| =", float(np.max(np.abs(online.probs - safe))))
assert not np.all(np.isfinite(naive))
assert np.max(np.abs(online.probs - safe)) < 1e-12
assert np.allclose(online.max, m[:, 0])

# %%
# Memory accesses per element
# ---------------------------
# The unsafe softmax reads twice and writes once but overflows; the safe
# softmax reads three times and writes once; the online softmax gets safety at
# the unsafe price, two reads and one write.

accesses = {"naive (unsafe)": 3, "safe": 4, "online": online.accesses}
print("memory accesses per element:", accesses)
assert accesses["online"] == accesses["naive (unsafe)"] < accesses["safe"]

# %%
# An independent check
# --------------------
# Split each row into chunks of random sizes, compute every chunk's statistics
# separately and merge them in a random order: the result is the same max and
# normalizer as one pass over the whole row, to rounding.

row = x[1]
cuts = np.sort(rng.choice(np.arange(1, row.size), size=9, replace=False))
chunks = np.split(row, cuts)
stats = [(np.array(c.max()), np.array(np.exp(c - c.max()).sum())) for c in chunks]
for _ in range(5):
    order = rng.permutation(len(stats))
    mm, dd = np.array(-np.inf), np.array(0.0)
    for i in order:
        mm, dd = ef.merge_softmax_stats(mm, dd, *stats[i])
    assert abs(float(mm) - online.max[1]) < 1e-12
    assert abs(float(dd) / online.normalizer[1] - 1.0) < 1e-12
print("merged in 5 random orders: equal to the single pass")

# Running normalizer along the row, rescaled each time a new max arrives.
m_run, d_run, trace_m, trace_d = -np.inf, 0.0, [], []
for v in row:
    new = max(m_run, v)
    d_run = d_run * np.exp(m_run - new) + np.exp(v - new)
    m_run = new
    trace_m.append(m_run)
    trace_d.append(d_run)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_curves({"running max": trace_m}, smooth=1, ax=ax1)
ax1.set_title("Running max m_j along one row")
plots.plot_curves({"running normalizer": trace_d}, smooth=1, ax=ax2)
ax2.set_title("d_j drops each time the max jumps")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Extend the online pass to also accumulate :math:`\sum_j e^{x_j - m} v_j` for
# a value vector :math:`v`. Show that one pass then gives the attention output
# :math:`\operatorname{softmax}(x)^\top v` without storing the probabilities.
#
# A worked solution is in :doc:`/exercises/efficiency`.
