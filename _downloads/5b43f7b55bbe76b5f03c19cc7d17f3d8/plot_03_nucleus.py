r"""
Nucleus sampling (2019)
=======================

Holtzman, Buys, Du, Forbes and Choi pointed out that a fixed :math:`k` is wrong
for both a flat and a peaked distribution. Nucleus (top-p) sampling keeps the
smallest set of tokens whose probability reaches :math:`p`:

.. math::

   V^{(p)} = \text{smallest } V' \text{ with } \sum_{x \in V'} p(x) \ge p .

The nucleus is large when the model is unsure and tiny when it is confident.

Compare the kept sets on a confident and an unsure step of a Shakespeare
TinyGPT, then check that sampling follows the renormalised nucleus exactly.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.utils import shakespeare_ids, softmax, train_char_gpt
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding
tok, train, val = shakespeare_ids()
lm = dec.GPTLM(train_char_gpt(train, tok.vocab_size, 600, seed=0))

# %%
# A confident and an unsure step
# ------------------------------
# After ``"What is th"`` the model is fairly sure of the next letter. After a
# speaker name and a pronoun it has many choices. Top-k keeps 10 tokens either
# way. Top-p keeps a handful in the first case and many in the second.

steps = {"confident": "What is th", "unsure": "MARCUS:\nI "}
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
sizes = {}
for ax, (name, text) in zip(axes, steps.items(), strict=True):
    logits = lm.logits(np.asarray(tok.encode(text)))
    kept = {
        "top-k, k = 10": np.isfinite(dec.top_k_filter(logits, 10)),
        "top-p, p = 0.9": np.isfinite(dec.top_p_filter(logits, 0.9)),
    }
    sizes[name] = int(kept["top-p, p = 0.9"].sum())
    print(f"{name}: top-p keeps {sizes[name]} tokens")
    plots.plot_truncation(softmax(logits), kept, ax=ax)
    ax.set_xlim(-1, 30)
    ax.set_title(f"after {text!r}")
assert 4 * sizes["confident"] < sizes["unsure"]
fig.tight_layout()

# %%
# Sampling follows the renormalised nucleus
# -----------------------------------------
# Draw 5000 tokens with ``sample_top_p`` at the unsure step and compare with the
# nucleus probabilities.

logits = lm.logits(np.asarray(tok.encode(steps["unsure"])))
rng = np.random.default_rng(0)
draws = np.array([dec.sample_top_p(logits, 0.9, rng) for _ in range(5000)])
nucleus = softmax(dec.top_p_filter(logits, 0.9))
test = dec.chi_square_test(draws, nucleus)
print(f"chi-square p = {test.p_value:.3f}")
assert test.p_value > 0.01

plt.show()

# %%
# Exercise
# --------
# Measure the average nucleus size over the first 500 validation characters for
# :math:`p \in \{0.5, 0.9, 0.99\}`. How does it compare with the fixed top-k?
#
# A worked solution is in :doc:`/exercises/decoding`.
