r"""
ALiBi: attention with linear biases (Press et al., 2022)
========================================================

"Train short, test long." Press, Smith and Lewis drop position embeddings altogether and
subtract a penalty proportional to distance from every attention logit,

.. math::

   e_{ij} = \frac{q_i \cdot k_j}{\sqrt{d_k}} - m_h (i - j), \qquad
   m_h = 2^{-8h/H}, \quad h = 1, \dots, H,

with a fixed geometric slope per head: steep heads look locally, shallow heads far.
A longer input only adds keys with larger penalties, so nothing the model meets at
test time is out of range, and the paper's models extrapolate to several times their
training length.

Here recall is trained on 4 pairs and tested from 2 to 8, the most distinct keys. The
answer sits a fixed distance back, the kind of lookup a recency bias makes easy.
Copying, whose lookup distance grows with the length, is harder for ALiBi even at the
training length.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.attention import (
    alibi_slopes,
    fit_task,
    loss_by_position,
    position_model,
    task_accuracy,
    task_batch,
)
from generativeaikit.attention.visualizers import plot_curves, plot_position_loss

# %%
# The slopes
# ----------
slopes = alibi_slopes(8)
print("slopes, 8 heads:", slopes.tolist())
assert np.allclose(slopes, 2.0 ** (-np.arange(1, 9)))

# %%
# Recall from 2 pairs to 8
# ------------------------
schemes, pairs = ("learned", "rope", "alibi"), [2, 3, 4, 5, 6, 7, 8]
tests = {p: task_batch("recall", 256, p, seed=900 + p) for p in pairs}
acc, curves = {}, {}
for scheme in schemes:
    lm = position_model(scheme, "recall", seed=0)
    fit_task(lm, "recall", 4, steps=600, seed=0)
    acc[scheme] = np.array([task_accuracy(lm, *tests[p]) for p in pairs])
    curves[scheme] = loss_by_position(lm, *tests[8])
    print(f"{scheme:8s} accuracy at {pairs} pairs: {acc[scheme].round(2).tolist()}")
assert acc["alibi"].min() > 0.9
assert acc["learned"][-1] < 0.5 and acc["rope"][-1] < 0.5
# Learned positions fail even below the training length: they learned where the last
# pair sits in a 4-pair sequence.

# %%
# Copy: a long-range lookup
# -------------------------
copy = {}
for scheme in ("rope", "alibi"):
    lm = position_model(scheme, "copy", seed=0)
    fit_task(lm, "copy", 6, steps=600, seed=0)
    copy[scheme] = task_accuracy(lm, *task_batch("copy", 256, 6, 999))
print("copy accuracy at the training length:", {k: round(v, 2) for k, v in copy.items()})
assert copy["alibi"] < copy["rope"]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_curves(acc, axes[0], x=np.array(pairs), xlabel="pairs", ylabel="recall accuracy")
axes[0].axvline(4, color="grey", ls=":")
plot_position_loss(curves, axes[1], train_length=10, title="recall, 8 pairs (trained on 4)")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Give every head the same slope. What happens to recall at 8 pairs? See
# :doc:`/exercises/attention`.
