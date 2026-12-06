r"""
Locally typical sampling (2022)
===============================

Meister, Pimentel, Wiher and Cotterell asked which tokens a human writer would
pick. Their answer is the ones whose surprisal is close to the expected
surprisal, the entropy :math:`H(p)`. They rank tokens by

.. math::

   \big| -\log p(x) - H(p) \big|

and keep the closest ones until their mass reaches :math:`\tau`. Unlike top-k
and top-p, this can drop the *most* likely token when it is far more probable
than typical.

Build such a distribution by hand, then check on a Shakespeare TinyGPT that
typical sampling keeps the surprisal of the generated text near the entropy.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.utils import shakespeare_ids, softmax, train_char_gpt
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding

# %%
# The top token can be atypical
# -----------------------------
# One token holds 30% of the mass and seventy more share the rest at 1% each.
# The entropy is about 3.6 nats. The top token's surprisal is 1.2, far from
# typical, so typical sampling at :math:`\tau = 0.6` drops it, while nucleus
# sampling always keeps it.

probs = np.array([0.3] + [0.01] * 70)
logits = np.log(probs)
H = -(probs * logits).sum()
typ = np.isfinite(dec.typical_filter(logits, 0.6))
nuc = np.isfinite(dec.top_p_filter(logits, 0.6))
print(f"H = {H:.2f} nats; typical keeps the top token: {typ[0]}, nucleus: {nuc[0]}")
assert not typ[0] and nuc[0]

# %%
# Surprisal of generated text
# ---------------------------
# Generate with each decoder and track the gap between each token's surprisal
# and the entropy of the distribution it came from. Typical sampling has the
# smallest gap.

tok, train, val = shakespeare_ids()
lm = dec.GPTLM(train_char_gpt(train, tok.vocab_size, 600, seed=0))
prompt = np.asarray(tok.encode("CASSIUS:\n"))


def surprisal_gap(**kw):
    g = dec.generate(lm, prompt, 200, rng=3, **kw)
    seq = np.concatenate([prompt, g.tokens])
    gaps = []
    for i, lp in enumerate(g.log_probs):
        p = softmax(lm.logits(seq[: len(prompt) + i]))
        h = -(p[p > 0] * np.log(p[p > 0])).sum()
        gaps.append(abs(-lp - h))
    return float(np.mean(gaps)), tok.decode(g.tokens[:100])


gaps = {}
for name, kw in {
    "pure": {},
    "top-p 0.9": {"top_p": 0.9},
    "typical 0.9": {"typical_p": 0.9},
}.items():
    gaps[name], text = surprisal_gap(**kw)
    print(f"--- {name}: mean |surprisal - entropy| = {gaps[name]:.2f}\n{text}")
assert gaps["typical 0.9"] < gaps["pure"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_truncation(probs, {"typical 0.6": typ, "top-p 0.6": nuc}, ax=axes[0])
axes[0].set_title("Typical sampling drops the top token")
axes[1].bar(list(gaps), list(gaps.values()), color="#2563eb")
axes[1].set_ylabel("mean |surprisal - entropy| (nats)")
axes[1].set_title("Typicality of generated text")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that as :math:`\tau \to 1` the typical filter keeps every token, and find
# the smallest :math:`\tau` at which the 30% token above comes back.
#
# A worked solution is in :doc:`/exercises/decoding`.
