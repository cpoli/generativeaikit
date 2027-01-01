r"""
The repetition penalty (2019)
=============================

At low temperature a language model likes to loop. Keskar et al. released
CTRL with a small fix at decoding time: discount the score of every token that
has already been used,

.. math::

   p(x) \propto \exp\big(\ell_x / (T\, \theta_x)\big), \qquad
   \theta_x = \theta \text{ if } x \text{ was used, else } 1,

with :math:`\theta \approx 1.2`. As written this *raises* negative scores, so
implementations multiply those by :math:`\theta` instead, and so does
:func:`~generativeaikit.decoding.repetition_penalty`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding
lm = dec.random_markov_lm(60, seed=0, concentration=0.3)
starts = range(20)


def greedy(penalty):
    """Greedy text from every start, with the penalty."""
    process = [dec.repetition_penalty_processor(penalty)]
    return [dec.generate(lm, np.array([s]), 60, temperature=0, processors=process) for s in starts]


# %%
# Loops, and their price
# ----------------------
# Greedy text from this random Markov model soon falls into a cycle. A growing
# penalty breaks it, at the price of less probable tokens.

penalties = np.array([1.0, 1.1, 1.2, 1.5, 2.0, 3.0])
runs = [greedy(float(t)) for t in penalties]
repeats = np.array([np.mean([dec.repetition_rate(g.tokens, 3) for g in r]) for r in runs])
log_p = np.array([np.mean([g.log_probs.mean() for g in r]) for r in runs])
for t, r, q in zip(penalties, repeats, log_p, strict=True):
    print(f"penalty {t:.1f}: {r:5.1%} repeated 3-grams, {q:.2f} nats per token")
assert repeats[0] > 0.7 and repeats[-1] < 0.1
assert log_p[-1] < log_p[0]

# %%
# It depends on the zero of the logits
# ------------------------------------
# Adding a constant to all logits does not change a model's distribution, but
# it does change what the penalty does. Here the used token 0 loses its lead
# only for one of two equivalent sets of logits.

logits = np.array([1.2, 1.0, 0.0])
for shift in (0.0, 10.0):
    out = dec.repetition_penalty(logits + shift, np.array([0]), 1.1)
    print(f"shift {shift:4.1f}: gap to token 1 goes from 0.20 to {out[0] - out[1]:+.2f}")
assert np.argmax(dec.repetition_penalty(logits, np.array([0]), 1.1)) == 0
assert np.argmax(dec.repetition_penalty(logits + 10, np.array([0]), 1.1)) == 1

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_curves(
    penalties, {"repeated 3-grams": repeats}, "penalty", "fraction repeated", ax=axes[0]
)
axes[0].set_title("The penalty breaks loops")
plots.plot_curves(penalties, {"greedy text": log_p}, "penalty", "log p per token", ax=axes[1])
axes[1].set_title("and costs probability")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Token 0 leads token 1 by a gap :math:`g` and both logits are positive. For
# which penalties does a used token 0 lose to an unused token 1?
#
# A worked solution is in :doc:`/exercises/decoding`.
