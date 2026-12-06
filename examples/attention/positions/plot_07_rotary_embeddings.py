r"""
Rotary position embeddings (Su et al., 2021)
============================================

RoPE encodes position by rotating queries and keys instead of adding vectors to the
input. Each pair of dimensions :math:`(x_{2i}, x_{2i+1})` of a query or key at
position :math:`m` is rotated by the angle :math:`m\theta_i`, with
:math:`\theta_i = 10000^{-2i/d}`. Rotations compose, so the score depends on the
offset alone:

.. math::

   \langle R_m q, R_n k \rangle = \langle q, R_{n - m} k \rangle .

Position then enters only through relative angles, with no learned table and no extra
parameters. Yet a longer input still brings offsets, and so angles, that training
never showed.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.attention import (
    apply_rotary,
    fit_task,
    loss_by_position,
    position_model,
    task_accuracy,
    task_batch,
)
from generativeaikit.attention.visualizers import plot_curves, plot_position_loss

# %%
# Scores depend on the offset
# ---------------------------
# Rotate one query and one key to positions :math:`(m, m + 3)` for many :math:`m`:
# every score is the same.
rng = np.random.default_rng(0)
q, k = nn.Tensor(rng.normal(size=(1, 1, 1, 16))), nn.Tensor(rng.normal(size=(1, 1, 1, 16)))
scores = np.array(
    [(apply_rotary(q, [m]).data * apply_rotary(k, [m + 3]).data).sum() for m in range(40)]
)
far = np.array([(q.data * apply_rotary(k, [d]).data).sum() for d in range(40)])
print("spread of the score at offset 3:", np.ptp(scores))
assert np.allclose(scores, scores[0])
assert np.allclose(scores[0], far[3])

# %%
# Train short, test long
# ----------------------
lengths = {"copy": (6, 12), "recall": (4, 8)}
acc, curves = {}, {}
for kind, (short, long) in lengths.items():
    test_short, test_long = task_batch(kind, 256, short, 999), task_batch(kind, 256, long, 998)
    for scheme in ("learned", "rope"):
        lm = position_model(scheme, kind, seed=0)
        fit_task(lm, kind, short, steps=600, seed=0)
        acc[kind, scheme] = task_accuracy(lm, *test_short), task_accuracy(lm, *test_long)
        curves[kind, scheme] = loss_by_position(lm, *test_long)
for key, (a, b) in acc.items():
    print(f"{key[0]:6s} {key[1]:8s} accuracy short {a:.2f}  long {b:.2f}")

# %%
# RoPE copies further than learned positions, but neither carries recall to eight
# pairs: relative scores alone do not make an unseen length familiar.
assert acc["copy", "rope"][0] > 0.99 and acc["copy", "rope"][1] > acc["copy", "learned"][1]
assert acc["recall", "rope"][1] < 0.5

fig, axes = plt.subplots(1, 3, figsize=(16, 4))
plot_curves(
    {"$q \\cdot R_d k$": far}, axes[0], x=np.arange(40), xlabel="offset $d$", ylabel="score"
)
for ax, (kind, (short, _)) in zip(axes[1:], lengths.items(), strict=True):
    tokens = 2 * short + (1 if kind == "copy" else 2)
    res = {s: curves[kind, s] for s in ("learned", "rope")}
    plot_position_loss(res, ax, train_length=tokens, title=f"{kind}, twice the training length")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Prove the offset property for one pair of dimensions. See :doc:`/exercises/attention`.
