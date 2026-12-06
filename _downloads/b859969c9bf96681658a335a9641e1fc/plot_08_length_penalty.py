r"""
GNMT length and coverage penalties (2016)
=========================================

Beam search on raw log probability prefers short outputs, because every extra
token can only lower the score. Wu et al.'s Google Neural Machine Translation
system ranked finished hypotheses by

.. math::

   s(Y, X) = \frac{\log P(Y \mid X)}{\mathrm{lp}(Y)} + \mathrm{cp}(X; Y), \qquad
   \mathrm{lp}(Y) = \frac{(5 + |Y|)^\alpha}{6^\alpha},

with a coverage penalty
:math:`\mathrm{cp} = \beta \sum_i \log \min(\sum_j a_{ij}, 1)` that punishes
source words the attention never covered.

Sweep :math:`\alpha` on random Markov models with an end token, then on a
Shakespeare TinyGPT that stops at a newline.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.utils import shakespeare_ids, train_char_gpt
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding
alphas = np.array([0.0, 0.5, 1.0, 2.0])

# %%
# Longer outputs as alpha grows
# -----------------------------
# On 20 random 6-token Markov models, where token 0 ends the sequence, a width-6
# beam with :math:`\alpha = 0` almost always returns the shortest finished
# hypothesis. Raising :math:`\alpha` divides the log probability by a growing
# :math:`\mathrm{lp}`, which favours longer outputs.

markov = np.zeros(len(alphas))
for seed in range(20):
    lm = dec.random_markov_lm(6, seed=seed, concentration=1.0)
    score = dec.lm_scorer(lm, np.array([1]))
    for j, a in enumerate(alphas):
        markov[j] += len(dec.beam_search(score, 6, 20, eos=0, length_penalty=float(a)).best) / 20
print("Markov best length:", np.round(markov, 2))
assert np.all(np.diff(markov) >= 0) and markov[-1] > 5 * markov[0]

# %%
# The same on TinyGPT
# -------------------
# After a speaker name the tiny model's most probable line is a bare ``"T."``.
# Width 8 with a strong penalty prefers a full 30-character line instead, even
# though that line is repetitive.

tok, train, val = shakespeare_ids()
gpt = dec.GPTLM(train_char_gpt(train, tok.vocab_size, 600, seed=0))
eos = tok.encode("\n")[0]
score = dec.lm_scorer(gpt, np.asarray(tok.encode("MARK ANTONY:\n")))
gpt_len = []
for a in alphas:
    res = dec.beam_search(score, 8, 30, eos=eos, length_penalty=float(a), n_best=8)
    gpt_len.append(len(res.best))
    print(f"alpha {a}: best {tok.decode(res.best)!r}")
assert gpt_len[0] == 3 and gpt_len[-1] == 30

# %%
# The penalties by hand
# ---------------------
# A 7-token output with :math:`\alpha = 1` has :math:`\mathrm{lp} = 12/6 = 2`.
# Attention that leaves one source word half covered costs
# :math:`\beta \log 0.5`.

assert abs(float(dec.length_penalty(7, 1.0)) - 2.0) < 1e-12
att = np.array([[0.7, 0.5], [0.4, 0.0]])  # source word 1 gets 0.5 in total
cp = dec.coverage_penalty(att, 0.2)
print(f"coverage penalty {cp:.4f} = 0.2 log 0.5 = {0.2 * np.log(0.5):.4f}")
assert abs(cp - 0.2 * np.log(0.5)) < 1e-12

curves = {"Markov models (mean)": markov, "TinyGPT": np.array(gpt_len, dtype=float)}
ax = plots.plot_curves(alphas, curves, "alpha", "length of best output")
ax.set_title("GNMT length penalty")

plt.show()

# %%
# Exercise
# --------
# Find the value of :math:`\alpha` at which two finished hypotheses, with log
# probabilities :math:`-6` at length 4 and :math:`-9` at length 10, tie.
#
# A worked solution is in :doc:`/exercises/decoding`.
