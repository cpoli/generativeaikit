r"""
Annotation artifacts (2018)
===========================

Natural language inference asks whether a premise entails a hypothesis, contradicts it, or
does neither. Nobody can answer that without the premise. Yet in 2018 two groups trained
classifiers on the *hypothesis alone* and did far better than chance: Gururangan and
colleagues got about 67% on SNLI, where guessing gives 33%.

The clues came from the crowd workers who wrote the hypotheses. Asked for a contradiction,
they reached for "nobody"; asked for something neutral, they added a purpose or a detail.
Words that give a label away show up in the pointwise mutual information

.. math::

   \mathrm{PMI}(w, c) = \log \frac{p(w, c)}{p(w)\, p(c)} .

The dataset below is generated from templates so that the habits can be switched on and off.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.utils import words
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation

# %%
# A benchmark with habits
# -----------------------
# Half of the pairs are written with a habit. Every label is still correct.
train = ev.nli_dataset(6000, artifact=0.5, seed=0)
test = ev.nli_dataset(3000, artifact=0.5, seed=1)
clean = ev.nli_dataset(3000, artifact=0.0, seed=2)
for i in range(4):
    print(f"{train.premises[i]:46} | {train.hypotheses[i]:36} {ev.NLI_LABELS[train.labels[i]]}")

pmi = ev.artifact_pmi(train.hypotheses, train.labels, classes=3)
for c, label in enumerate(ev.NLI_LABELS):
    print(f"{label:14}", sorted(pmi, key=lambda w: -pmi[w][c])[:2])
assert max(pmi, key=lambda w: pmi[w][2]) == "nobody"


# %%
# Solving it without the premise
# ------------------------------
def hypothesis_words(data):
    return [words(h) for h in data.hypotheses]


def both_sentences(data):
    pairs = zip(data.premises, data.hypotheses, strict=True)
    return [ev.pair_features(p, h) for p, h in pairs]


def correct(model, features, data):
    return ev.naive_bayes_scores(model, features).argmax(1) == data.labels


blind = ev.fit_naive_bayes(hypothesis_words(train), train.labels, classes=3)
reader = ev.fit_naive_bayes(both_sentences(train), train.labels, classes=3)
blind_right = correct(blind, hypothesis_words(test), test)
reader_right = correct(reader, both_sentences(test), test)
print(f"hypothesis only: {blind_right.mean():.0%}, both sentences: {reader_right.mean():.0%}")
assert 0.6 < blind_right.mean() < 0.75

# %%
# The hard part of the test
# -------------------------
# Split the test into pairs that the blind model gets right and the rest. The model that
# reads both sentences learned the habits as well, and its score rests on the easy pairs.
# On data without habits it falls further behind a copy trained without them.
easy, hard = reader_right[blind_right].mean(), reader_right[~blind_right].mean()
fresh = correct(reader, both_sentences(clean), clean).mean()
honest_train = ev.nli_dataset(6000, artifact=0.0, seed=3)
honest = ev.fit_naive_bayes(both_sentences(honest_train), honest_train.labels, classes=3)
honest_score = correct(honest, both_sentences(clean), clean).mean()
print(f"easy {easy:.0%}, hard {hard:.0%}")
print(f"on clean data: {fresh:.0%}, against {honest_score:.0%} when trained without habits")
assert easy - hard > 0.2 and honest_score - fresh > 0.08

# %%
# An independent check
# --------------------
# Without habits the hypothesis says nothing about the label, so the blind model must fall
# to chance. With habits in a fraction :math:`a` of the pairs, it should score about
# :math:`a + (1 - a)/3`.
fractions = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
scores = []
for a in fractions:
    m_data, t_data = ev.nli_dataset(4000, a, seed=4), ev.nli_dataset(4000, a, seed=5)
    m = ev.fit_naive_bayes(hypothesis_words(m_data), m_data.labels, classes=3)
    scores.append(correct(m, hypothesis_words(t_data), t_data).mean())
assert np.allclose(scores, fractions + (1 - fractions) / 3, atol=0.04)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
names = ["all test pairs", "easy pairs", "hard pairs", "no habits"]
values = np.array([reader_right.mean(), easy, hard, fresh])
plots.plot_metric_bars(names, values, highlight="hard pairs", ax=axes[0])
axes[0].set(xlabel="accuracy, reading both sentences", xlim=(0, 1))
axes[0].axvline(1 / 3, color="0.5", ls="--")
axes[1].plot(fractions, scores, "o", label="hypothesis only")
axes[1].plot(fractions, fractions + (1 - fractions) / 3, "--", color="0.5", label="$a + (1-a)/3$")
axes[1].set(xlabel="fraction written with a habit", ylabel="accuracy", ylim=(0, 1.02))
axes[1].legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Filter the training set: drop every pair that the hypothesis-only model gets right. Does a
# model trained on the rest do better on data without habits?
#
# A worked solution is in :doc:`/exercises/evaluation`.
