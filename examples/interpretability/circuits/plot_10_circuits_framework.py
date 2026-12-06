r"""
A mathematical framework for transformer circuits (Elhage et al., 2021)
=======================================================================

An attention-only transformer is a sum of paths. With the attention patterns
:math:`A^h` held fixed, every head is linear in the residual stream, so the logits
expand exactly into a direct path, one term per head and one per *virtual head*
through two layers:

.. math::

   T = \mathrm{Id} \otimes W_U W_E
     + \sum_{h \in L_1} A^h \otimes W_U W_{OV}^h W_E
     + \sum_{h \in L_1,\, h' \in L_2} (A^{h'} A^h) \otimes W_U W_{OV}^{h'} W_{OV}^h W_E
     + \dots

Each head then splits into two matrices that can be read off the weights. The **QK
circuit** :math:`W_E W_Q W_K^\top W_E^\top` says which tokens attend to which, and
the **OV circuit** :math:`W_E W_V W_O W_U` says what attending to a token does to the
logits. A head whose OV circuit has mostly positive eigenvalues *copies*. Heads of
different layers *compose* when one reads what another writes: through its query
(Q-), key (K-) or value (V-composition).

The model is the bundled 2-layer, 4-head attention-only transformer trained on random
16-token sequences that end in a repeated block. A model at random init is the
baseline for every score.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    HookedTransformer,
    composition_scores,
    copying_score,
    ov_circuit,
    path_logits,
    repeated_tokens,
)
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.visualizers import plot_bars, plot_heatmap

model = unpack(checkpoint("induction"), "model")
baseline = HookedTransformer(16, 32, 2, 4, 24, seed=1, mlp=False, norm=False)
heads = [f"L{layer}H{h}" for layer in range(2) for h in range(4)]

# %%
# OV circuits: who copies?
# ------------------------
# Every layer-1 head has a copying score near 1: attending to a token raises that
# token's logit. At random init the scores scatter around 0.
trained = np.array([copying_score(ov_circuit(model, i // 4, i % 4)) for i in range(8)])
random = np.array([copying_score(ov_circuit(baseline, i // 4, i % 4)) for i in range(8)])
print("copying, trained", trained.round(2).tolist())
print("copying, random ", random.round(2).tolist())
assert np.all(trained[4:] > 0.95)
assert np.all(np.abs(random) < 0.5)

# %%
# Composition
# -----------
# The layer-1 heads read layer 0 through their keys. K-composition from L0H3 is well
# above the random-init level, while Q- and V-composition stay at or below it. Example
# 11 shows L0H3 is the previous-token head, and the one layer-1 head it barely feeds
# (L1H3) is the one that is not an induction head.
K = composition_scores(model, "k")
null = np.concatenate([composition_scores(baseline, kind).ravel() for kind in "qkv"])
print("K-composition from L0H3", K[3].round(2).tolist(), f"random max {null.max():.2f}")
assert np.all(K[3, :3] > null.max())
assert composition_scores(model, "q").max() < null.max()
assert composition_scores(model, "v").max() < null.max()

# %%
# The path expansion
# ------------------
# Split the logits of repeated sequences into 25 paths. They add up to the model's
# logits to rounding error. On the second copy, the correct next token's logit comes
# from the layer-1 heads acting alone: each copies the token it attends to, which the
# QK circuit (keyed by L0H3) selects.
ids = repeated_tokens(32, 12, 16, seed=99)
paths = path_logits(model, ids)
with nn.no_grad():
    logits = model(ids).data
assert np.allclose(sum(paths.values()), logits, atol=1e-10)

second = np.s_[:, 12:-1]
nxt = ids[:, 13:, None]
contribution = {k: float(np.take_along_axis(v[second], nxt, -1).mean()) for k, v in paths.items()}
top = sorted(contribution, key=contribution.get, reverse=True)[:6]
for k in top:
    print(f"{k:>10}: {contribution[k]:+.2f}")
assert all(k.startswith("L1") and ">" not in k for k in top[:4])

# %%
# Plots
# -----
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
plot_bars(trained, heads, axes[0], reference=random, title="OV copying score")
plot_heatmap(
    K, axes[1], [f"L1H{h}" for h in range(4)], [f"L0H{h}" for h in range(4)], "K-composition"
)
labels = sorted(contribution, key=contribution.get, reverse=True)[:10]
plot_bars(np.array([contribution[k] for k in labels]), labels, axes[2], title="correct-token logit")
axes[2].tick_params(axis="x", rotation=60)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Compute the QK circuit of each layer-1 head with
# :func:`~generativeaikit.interpretability.qk_circuit` and its copying score. Is a token most
# attracted to itself?
#
# A worked solution is in :doc:`/exercises/interpretability`.
