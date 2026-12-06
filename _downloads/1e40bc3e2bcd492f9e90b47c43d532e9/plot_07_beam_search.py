r"""
Beam search in Harpy (1976)
===========================

Bruce Lowerre's Harpy speech-recognition system at Carnegie Mellon could not
afford a full Viterbi search over its network of word pronunciations. Instead
it kept only the best few partial hypotheses at each step, the *beam*:

.. math::

   B_t = \operatorname{top}_W \big\{ (y_{<t}, y) : y_{<t} \in B_{t-1},\, y \in V \big\}
   \quad \text{by} \quad \log p(y_{<t}) + \log p(y \mid y_{<t}).

Width 1 is greedy decoding. As the width grows the result approaches the exact
arg max, at :math:`W` times the cost. Neural machine translation later adopted
the same search.

Compare beam widths against exhaustive search on a random Markov language model.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding
length = 6
prompt = np.array([0])

# %%
# Gap to the exact optimum
# ------------------------
# For 20 random models with 5 tokens, enumerate all :math:`5^6` continuations
# to find the most probable one, then measure how far each beam width falls
# short.

widths = np.array([1, 2, 4, 8, 16])
gaps = np.zeros((20, len(widths)))
for seed in range(20):
    lm = dec.random_markov_lm(5, seed=seed, concentration=0.5)
    _, probs = dec.enumerate_sequences(lm, prompt, length)
    best = np.log(np.max(probs))
    for j, w in enumerate(widths):
        res = dec.beam_search(dec.lm_scorer(lm, prompt), int(w), length)
        gaps[seed, j] = best - res.log_probs[0]
mean_gap = gaps.mean(axis=0)
exact = (gaps < 1e-10).mean(axis=0)
for w, g, e in zip(widths, mean_gap, exact, strict=True):
    print(f"width {w:2d}: mean gap {g:.3f} nats, exact in {e:.0%} of models")
assert np.all(gaps >= -1e-10)
assert mean_gap[0] > mean_gap[-1] and exact[-1] > exact[0]

# %%
# The final beam
# --------------
# The hypotheses of one width-8 search, all of full length.

lm = dec.random_markov_lm(5, seed=0, concentration=0.5)
res = dec.beam_search(dec.lm_scorer(lm, prompt), 8, length)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_curves(widths, {"mean gap": mean_gap}, "beam width", "nats below optimum", ax=axes[0])
axes[0].set_xscale("log", base=2)
axes[0].set_title("Wider beams find better sequences")
plots.plot_hypotheses(res, ax=axes[1])
axes[1].set_title("Width-8 beam (best circled)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Construct a two-step Markov model where greedy decoding (width 1) misses the
# best sequence but width 2 finds it.
#
# A worked solution is in :doc:`/exercises/decoding`.
