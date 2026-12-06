r"""
Multiple-choice benchmarks: MMLU (2020)
=======================================

Hendrycks, Burns, Basart, Zou, Mazeika, Song and Steinhardt's MMLU asks
57 subjects' worth of four-option questions and scores a model by which
option it assigns the highest likelihood. How the options are scored
matters as much as the model:

.. math::

   s_{\text{sum}}(a) = \sum_t \log P(a_t \mid q, a_{<t}), \quad
   s_{\text{mean}}(a) = \frac{s_{\text{sum}}(a)}{|a|}, \quad
   s_{\text{pmi}}(a) = s_{\text{sum}}(a) - \log P(a \mid \text{“\\n”}).

Summed log-likelihood favours short options; per-character and
pointwise-mutual-information scoring correct for that.

The questions here are cloze items cut from held-out Shakespeare: a stem,
its true continuation and three random spans of other lengths. An order-5
character model answers them. This shows the scoring rules, not knowledge;
an n-gram model cannot use few-shot demonstrations either.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.evaluation.visualizers import plots

ev = generativeaikit.evaluation
train = generativeaikit.datasets.shakespeare("train")
val = generativeaikit.datasets.shakespeare("val")
model = ev.fit_char_ngram(train, 5, "".join(sorted(set(train + val))))
qs = ev.cloze_questions(val, 300, seed=0)
print(f"stem: ...{qs.contexts[0][-40:]!r}")
for i, c in enumerate(qs.choices[0]):
    print(f"  {'*' if i == qs.answers[0] else ' '} {c!r}")

# %%
# Three scoring rules, one model
# ------------------------------

results = {m: ev.evaluate_multiple_choice(model, qs, m) for m in ("sum", "mean", "pmi")}
for m, r in results.items():
    print(f"{m:>4}: accuracy {r.accuracy:.3f} ± {r.standard_error:.3f}")
lengths = np.array([[len(c) for c in ch] for ch in qs.choices])
shortest = np.mean(results["sum"].predictions == lengths.argmin(1))
print(f"'sum' picks the shortest option {shortest:.0%} of the time")
assert results["sum"].accuracy < results["mean"].accuracy < results["pmi"].accuracy
assert shortest > 0.4

# %%
# An independent check
# --------------------
# Score one question by hand from per-character log-probabilities.

c0, ch0 = qs.contexts[0], qs.choices[0]
by_hand = [ev.char_log_probs(model, a, context=c0).sum() for a in ch0]
assert np.allclose(by_hand, ev.score_choices(model, c0, ch0, "sum"))
assert (
    abs(
        results["sum"].standard_error
        - np.sqrt(results["sum"].accuracy * (1 - results["sum"].accuracy) / 300)
    )
    < 1e-12
)

fig, ax = plt.subplots(figsize=(6, 2.8))
acc = np.array([r.accuracy for r in results.values()])
se = np.array([r.standard_error for r in results.values()])
plots.plot_metric_bars(list(results), acc, se, highlight="pmi", xlabel="accuracy", ax=ax)
ax.axvline(0.25, color="grey", linestyle="--")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Hold the option length fixed (``min_length = max_length = 24``). Which
# scoring rules now agree, and why?
#
# A worked solution is in :doc:`/exercises/evaluation`.
