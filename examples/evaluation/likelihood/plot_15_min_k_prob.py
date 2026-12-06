r"""
Detecting pretraining data with Min-K% Prob (2023)
==================================================

Shi, Ajith, Xia, Huang, Liu, Blevins, Chen and Zettlemoyer asked whether a
passage was in a model's training data. Seen text has fewer surprising
tokens, so they average only the :math:`k\%` lowest token log-probabilities,

.. math::

   \text{Min-}k\%(x) = \frac{1}{|S_k|} \sum_{x_t \in S_k} \log P(x_t \mid x_{<t}),

where :math:`S_k` are the :math:`\lceil kN \rceil` least likely tokens. The
plain loss averages all of them and is diluted by easy tokens. Detection
quality is the AUROC between seen and unseen passages.

Fit an order-4 character model on some 32-character passages of
Shakespeare, then ask which passages it saw.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
text = generativeaikit.datasets.shakespeare("train")
chunks = [text[i : i + 32] for i in range(0, 32 * 6000, 32)]
rng = np.random.default_rng(0)
is_seen = rng.random(len(chunks)) < 0.8
seen = [c for c, s in zip(chunks, is_seen, strict=True) if s]
unseen = [c for c, s in zip(chunks, is_seen, strict=True) if not s]
model = ev.fit_char_ngram("".join(seen), 4, "".join(sorted(set(text))))

# %%
# Min-K% against the loss
# -----------------------

ks = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0])
auc = []
for k in ks:
    pos = ev.membership_scores(model, seen[:1000], "min_k", float(k))
    neg = ev.membership_scores(model, unseen[:1000], "min_k", float(k))
    auc.append(ev.auroc(pos, neg))
loss_auc = ev.auroc(
    ev.membership_scores(model, seen[:1000], "loss"),
    ev.membership_scores(model, unseen[:1000], "loss"),
)
print("AUROC by k:", dict(zip(ks.tolist(), np.round(auc, 3).tolist(), strict=True)))
print(f"loss AUROC {loss_auc:.3f}")
assert max(auc) > loss_auc + 0.03 and abs(auc[-1] - loss_auc) < 1e-12

# %%
# An independent check
# --------------------
# AUROC is the probability that a random seen passage outscores a random
# unseen one: count all pairs.

pos = ev.membership_scores(model, seen[:300], "min_k", 0.1)
neg = ev.membership_scores(model, unseen[:300], "min_k", 0.1)
pairs = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
assert abs(pairs - ev.auroc(pos, neg)) < 1e-12

fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
plots.plot_curves(ks, {"Min-K%": np.array(auc)}, "k", "AUROC", reference=loss_auc, ax=axes[0])
axes[0].set_title("dashed: average loss")
both = np.concatenate([neg, pos])
plots.plot_score_histograms(both, [0] * len(neg) + [1] * len(pos), ax=axes[1])
axes[1].set_xlabel("Min-10% log-probability")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Raise the n-gram order to 6. AUROC climbs towards 1 for every method.
# Why does a model that memorises more make membership easier to detect,
# and why does this make 32-character passages a fairer test than 400?
#
# A worked solution is in :doc:`/exercises/evaluation`.
