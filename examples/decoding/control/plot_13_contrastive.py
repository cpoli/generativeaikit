r"""
Contrastive decoding (2022)
===========================

Li et al. observed that the failures of a large model, such as repetition and
blandness, are even stronger in a small one. Contrastive decoding scores each
token by how much more the *expert* likes it than the *amateur*, restricted to
tokens the expert finds plausible:

.. math::

   s(x) = \log p_{\text{exp}}(x) - \log p_{\text{ama}}(x), \qquad
   x \in \{x : p_{\text{exp}}(x) \ge \alpha \max_y p_{\text{exp}}(y)\}.

Greedy search on :math:`s` avoids the loops of plain greedy decoding without
any sampling.

Here the expert is a Shakespeare TinyGPT and the amateur a character bigram
model.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.utils import shakespeare_ids, train_char_gpt
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding
tok, train, val = shakespeare_ids()
expert = dec.GPTLM(train_char_gpt(train, tok.vocab_size, 600, seed=0))
amateur = dec.NGramLM.fit(train, tok.vocab_size, order=2)
prompts = ["BRUTUS:\n", "PORTIA:\nI ", "First Citizen:\n", "CASSIUS:\nWhy, "]


def greedy_repetition(processors=()):
    """Mean fraction of repeated 4-grams over 150 greedy characters per prompt."""
    reps = []
    for p in prompts:
        ids = np.asarray(tok.encode(p))
        out = dec.generate(expert, ids, 150, temperature=0, processors=processors).tokens
        reps.append(dec.repetition_rate(out, 4))
    return float(np.mean(reps))


# %%
# Fewer loops than greedy
# -----------------------
# Decode 150 characters greedily from four prompts, with and without the
# contrastive processor, and measure the fraction of repeated 4-grams.

alphas = np.array([0.02, 0.05, 0.1, 0.3, 0.6])
greedy_rep = greedy_repetition()
contrast_rep = []
for a in alphas:
    contrast_rep.append(greedy_repetition([dec.contrastive_processor(amateur, float(a))]))
    print(f"alpha {a}: repeated 4-grams {contrast_rep[-1]:.2f} (greedy {greedy_rep:.2f})")
assert min(contrast_rep) < greedy_rep

prompt = np.asarray(tok.encode(prompts[0]))
print("greedy:     ", repr(tok.decode(dec.generate(expert, prompt, 80, temperature=0).tokens)))
proc = dec.contrastive_processor(amateur, 0.1)
cd = dec.generate(expert, prompt, 80, temperature=0, processors=[proc]).tokens
print("contrastive:", repr(tok.decode(cd)))

ax = plots.plot_curves(
    alphas,
    {"contrastive": np.array(contrast_rep), "greedy": np.full(len(alphas), greedy_rep)},
    "plausibility alpha",
    "repeated 4-grams",
)
ax.set_xscale("log")
ax.set_title("Contrastive decoding against greedy")

plt.show()

# %%
# Exercise
# --------
# Show that with :math:`\alpha = 1` contrastive decoding equals greedy
# decoding, and explain why :math:`\alpha \to 0` lets in implausible tokens.
#
# A worked solution is in :doc:`/exercises/decoding`.
