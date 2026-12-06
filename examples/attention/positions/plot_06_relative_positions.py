r"""
Relative positions (Shaw et al., 2018)
======================================

What a token usually needs from position is not "I am at 37" but "that key is 3 back".
Shaw, Uszkoreit and Vaswani add a learned vector for each clipped offset to the keys:

.. math::

   e_{ij} = \frac{q_i \cdot \left(k_j + a_{\mathrm{clip}(j - i, -K, K)}\right)}{\sqrt{d_k}} .

Offsets beyond :math:`K` share one vector, so no input length produces an unseen
embedding. That is the promise for length generalization; the catch is that a lookup
farther than :math:`K` becomes invisible.

Recall here queries the most recent key, whose value sits two places back at every
length. Copying :math:`L` symbols needs a lookup :math:`L` back, inside :math:`K = 8`
at training length 6 but outside it at test length 12.
"""

# %%
import matplotlib.pyplot as plt

from generativeaikit.attention import (
    fit_task,
    loss_by_position,
    position_model,
    relative_buckets,
    task_accuracy,
    task_batch,
)
from generativeaikit.attention.visualizers import plot_attention, plot_position_loss

# %%
# Clipped offsets
# ---------------
# The bucket of query :math:`i` and key :math:`j` is :math:`\mathrm{clip}(j - i) + K`.
buckets = relative_buckets(12, 12, 0, max_distance=3)
print(buckets[8])
assert buckets[8].tolist() == [0] * 6 + [1, 2, 3, 4, 5, 6]

# %%
# Train short, test long
# ----------------------
lengths = {"copy": (6, 12), "recall": (4, 8)}
acc, curves = {}, {}
for kind, (short, long) in lengths.items():
    test_short, test_long = task_batch(kind, 256, short, 999), task_batch(kind, 256, long, 998)
    for scheme in ("sinusoidal", "relative"):
        lm = position_model(scheme, kind, seed=0)
        fit_task(lm, kind, short, steps=600, seed=0)
        acc[kind, scheme] = task_accuracy(lm, *test_short), task_accuracy(lm, *test_long)
        curves[kind, scheme] = loss_by_position(lm, *test_long)
for key, (a, b) in acc.items():
    print(f"{key[0]:6s} {key[1]:10s} accuracy short {a:.2f}  long {b:.2f}")

# %%
# Relative positions solve recall at twice the length; on copy the lookup leaves the
# clipping window and they do no better than sinusoids.
assert acc["recall", "relative"][1] > 0.95 > 0.5 > acc["recall", "sinusoidal"][1]
assert acc["copy", "relative"][0] > 0.99 and acc["copy", "relative"][1] < 0.5

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
plot_attention(buckets / 6, axes[0], title="bucket of $(i, j)$ / $2K$, $K = 3$")
for ax, (kind, (short, _)) in zip(axes[1:], lengths.items(), strict=True):
    tokens = 2 * short + (1 if kind == "copy" else 2)
    res = {s: curves[kind, s] for s in ("sinusoidal", "relative")}
    plot_position_loss(res, ax, train_length=tokens, title=f"{kind}, twice the training length")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Retrain copy with ``max_distance=16``. Do the offsets 9 to 12, never trained, help?
# See :doc:`/exercises/attention`.
