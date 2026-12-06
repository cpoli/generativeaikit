r"""
Diverse beam search (2016)
==========================

The hypotheses in one beam usually differ only in their last few tokens.
Vijayakumar et al. split the beam into :math:`G` groups decoded in turn, and
penalise group :math:`g` for choosing tokens that earlier groups chose at the
same step:

.. math::

   \log p(y \mid y_{<t}) - \lambda \sum_{h < g} \#\{\text{group } h \text{ picked } y
   \text{ at step } t\}.

With :math:`\lambda = 0` every group is the same beam search. Larger
:math:`\lambda` trades a little likelihood for genuinely different outputs.

Compare plain and diverse beams on a Shakespeare TinyGPT.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.utils import shakespeare_ids, train_char_gpt
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding
tok, train, val = shakespeare_ids()
lm = dec.GPTLM(train_char_gpt(train, tok.vocab_size, 600, seed=0))
prompt = np.asarray(tok.encode("JULIUS CAESAR:\n"))
score = dec.lm_scorer(lm, prompt)

# %%
# Distinct n-grams across the hypotheses
# --------------------------------------
# Four groups of two beams, 20 characters each. The count of distinct 3-grams
# over all eight hypotheses measures how different they are.


def diversity(res):
    grams = {tuple(s[i : i + 3].tolist()) for s in res.sequences for i in range(len(s) - 2)}
    return len(grams)


lambdas = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
div, best_lp = [], []
for lam in lambdas:
    res = dec.diverse_beam_search(score, 4, 2, 20, diversity=float(lam))
    div.append(diversity(res))
    best_lp.append(float(np.max(res.log_probs)))
    print(f"lambda {lam}: {div[-1]} distinct 3-grams, best log p {best_lp[-1]:.2f}")
assert div[-1] > div[0]

res = dec.diverse_beam_search(score, 4, 2, 20, diversity=2.0)
for s, g in zip(res.sequences, res.groups, strict=True):
    print(f"group {g}: {tok.decode(s)!r}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_curves(
    lambdas, {"distinct 3-grams": np.array(div)}, "diversity strength", "count", ax=axes[0]
)
axes[0].set_title("Diversity across the beam")
plots.plot_hypotheses(res, ax=axes[1])
axes[1].set_title("Hypotheses coloured by group")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Replace the 3-gram count with the mean pairwise Hamming distance between
# hypotheses and redo the sweep.
#
# A worked solution is in :doc:`/exercises/decoding`.
