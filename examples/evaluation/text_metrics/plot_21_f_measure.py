r"""
Precision, recall and the F-measure (1967)
==========================================

In the Cranfield experiments Cyril Cleverdon tested library indexing systems by asking them
questions whose relevant papers were already known. Accuracy was useless: a system that
returns nothing is right about almost every paper. He reported two numbers instead,

.. math::

   P = \frac{\text{relevant and returned}}{\text{returned}}, \qquad
   \mathrm{Rec} = \frac{\text{relevant and returned}}{\text{relevant}},

and found that raising one usually lowers the other. Van Rijsbergen's 1974 theory of
effectiveness gave the usual way to join them, the harmonic mean
:math:`F_1 = 2 P\,\mathrm{Rec} / (P + \mathrm{Rec})`. ROUGE, BERTScore, question answering
and entity recognition all report it.
"""

# %%
import re

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.utils import words
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation


# %%
# Finding the questions in Shakespeare
# ------------------------------------
# Hide the final mark of each sentence and guess from its words whether it was a question.
def sentences(text):
    parts = re.findall(r"[^.?!:]+[.?!]", text.replace("\n", " "))
    kept = [s for s in parts if len(words(s)) >= 3]
    return [words(s) for s in kept], np.array([s.endswith("?") for s in kept])


train_x, train_y = sentences(generativeaikit.datasets.shakespeare("train"))
test_x, question = sentences(generativeaikit.datasets.shakespeare("val"))
model = ev.fit_naive_bayes(train_x, train_y.astype(np.int64), classes=2)
log_p = ev.naive_bayes_scores(model, test_x)
score = log_p[:, 1] - log_p[:, 0]
print(f"{len(question)} test sentences, {question.mean():.1%} are questions")

# %%
# Accuracy hides the failure
# --------------------------
# Answering "never a question" is 86% accurate and finds none of them. Its precision
# counts as 1 by convention, because it never raised a false alarm.
curve = ev.precision_recall_curve(score, question)
f1 = np.array([ev.f_measure(p, r) for p, r in zip(curve.precision, curve.recall, strict=True)])
best = int(f1.argmax())
for name, selected in {
    "never": np.zeros(len(question), dtype=bool),
    "word counts": score >= curve.thresholds[best],
}.items():
    p, r = ev.precision_recall(selected, question)
    accuracy = (selected == question).mean()
    print(f"{name:12} accuracy {accuracy:.2f}  P {p:.2f}  R {r:.2f}  F1 {ev.f_measure(p, r):.2f}")
    if name == "never":
        assert accuracy > 0.8 and ev.f_measure(p, r) == 0.0
assert f1[best] > 0.5

# %%
# The threshold here was chosen on the test sentences, which flatters the score a little.
#
# Moving the threshold
# --------------------
# A strict threshold is precise and misses most questions. A loose one finds them all along
# with much else. Average precision, the area under the curve, sums up every threshold.
ap = ev.average_precision(curve)
print(f"average precision {ap:.2f}, a random ranking would score about {question.mean():.2f}")
assert ap > 3 * question.mean()

# %%
# An independent check
# --------------------
# :math:`F_1` can be written with counts alone, as twice the hits over the two set sizes.
selected = score >= curve.thresholds[best]
direct = 2 * (selected & question).sum() / (selected.sum() + question.sum())
assert np.isclose(f1[best], direct, rtol=1e-6)

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
axes[0].plot(curve.recall, curve.precision, color="C0", label=f"word counts (AP {ap:.2f})")
axes[0].plot(curve.recall[best], curve.precision[best], "o", color="C3", label="best $F_1$")
axes[0].axhline(question.mean(), color="0.6", ls="--", label="random ranking")
axes[0].set(xlabel="recall", ylabel="precision", ylim=(0, 1.02))
axes[0].legend()
share = np.array([(score >= t).mean() for t in curve.thresholds])
curves = {"precision": curve.precision, "recall": curve.recall, "$F_1$": f1}
plots.plot_curves(share, curves, "fraction of sentences selected", "", ax=axes[1])
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Use :math:`F_2`, which values recall more, and :math:`F_{0.5}`, which values precision more.
# How do the best thresholds move?
#
# A worked solution is in :doc:`/exercises/evaluation`.
