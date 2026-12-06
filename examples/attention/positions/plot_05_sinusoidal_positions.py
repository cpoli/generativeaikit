r"""
Sinusoidal positions (Vaswani et al., 2017)
===========================================

Attention is permutation-equivariant: shuffle the inputs and the outputs shuffle with
them. The transformer adds a position vector to each token embedding,

.. math::

   PE_{p, 2i} = \sin\!\left(p / 10000^{2i/d}\right), \qquad
   PE_{p, 2i+1} = \cos\!\left(p / 10000^{2i/d}\right),

so each pair of dimensions is a clock at its own frequency. Shifting by :math:`k`
rotates every pair by a fixed angle, so :math:`PE_{p+k}` is a linear function of
:math:`PE_p`. Vaswani et al. chose sinusoids over learned vectors hoping the model
"may extrapolate to sequence lengths longer than the ones encountered during
training".

Here a learned table and sinusoids are trained on short copy (6 symbols) and recall
(4 pairs) sequences and tested at twice the length. (The sinusoids are scaled by
:math:`1/\sqrt{d}` so that they do not drown embeddings of standard deviation 0.02.)
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.attention import (
    fit_task,
    loss_by_position,
    position_model,
    task_accuracy,
    task_batch,
)
from generativeaikit.attention.visualizers import plot_position_loss

# %%
# A shift is a rotation
# ---------------------
# For each frequency :math:`\omega_i`, the pair at :math:`p + k` is the pair at
# :math:`p` rotated by :math:`k \omega_i`: one fixed matrix for every :math:`p`.
d, k = 16, 5
pe = nn.sinusoidal_positions(64, d)
omega = 1.0 / 10000 ** (np.arange(0, d, 2) / d)
c, s = np.cos(k * omega), np.sin(k * omega)
sin_p, cos_p = pe[:-k, 0::2], pe[:-k, 1::2]
rotated = np.stack([sin_p * c + cos_p * s, cos_p * c - sin_p * s], -1).reshape(-1, d)
print("max |PE[p + k] - R_k PE[p]| =", np.abs(rotated - pe[k:]).max())
assert np.allclose(rotated, pe[k:])

# %%
# Train short, test long
# ----------------------
lengths = {"copy": (6, 12), "recall": (4, 8)}
acc, curves = {}, {}
for kind, (short, long) in lengths.items():
    test_short, test_long = task_batch(kind, 256, short, 999), task_batch(kind, 256, long, 998)
    for scheme in ("learned", "sinusoidal"):
        lm = position_model(scheme, kind, seed=0)
        fit_task(lm, kind, short, steps=600, seed=0)
        acc[kind, scheme] = task_accuracy(lm, *test_short), task_accuracy(lm, *test_long)
        curves[kind, scheme] = loss_by_position(lm, *test_long)
for key, (a, b) in acc.items():
    print(f"{key[0]:6s} {key[1]:10s} accuracy short {a:.2f}  long {b:.2f}")

# %%
# Both fit the training length and both fail beyond it: neither the learned table
# (whose unseen rows are still random) nor the sinusoids extrapolate here.
assert all(a > 0.99 for a, _ in acc.values())
assert all(b < 0.5 for _, b in acc.values())

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, (kind, (short, _)) in zip(axes, lengths.items(), strict=True):
    tokens = 2 * short + (1 if kind == "copy" else 2)
    res = {s: curves[kind, s] for s in ("learned", "sinusoidal")}
    plot_position_loss(res, ax, train_length=tokens, title=f"{kind}, twice the training length")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Show that :math:`PE_p \cdot PE_{p+k}` depends on :math:`k` only. See
# :doc:`/exercises/attention`.
