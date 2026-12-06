r"""
A green-list watermark (2023)
=============================

Kirchenbauer et al. hash the previous token to split the vocabulary into a
"green" fraction :math:`\gamma` and a red rest, and add :math:`\delta` to every
green logit. Anyone holding the key counts green tokens :math:`|s|_G` in
:math:`T` scored tokens and computes

.. math::

   z = \frac{|s|_G - \gamma T}{\sqrt{T \gamma (1 - \gamma)}} .

Unwatermarked text is green with probability :math:`\gamma` per token, so
:math:`z` is roughly standard normal and a threshold of 4 gives a false
positive rate near :math:`3 \times 10^{-5}`. Repeated n-grams break the
independence, so each distinct (previous, token) pair is scored once.

Watermark a Shakespeare TinyGPT and measure detection, false positives and
the cost in log probability.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.utils import shakespeare_ids, train_char_gpt
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding
tok, train, val = shakespeare_ids()
gpt = dec.GPTLM(train_char_gpt(train, tok.vocab_size, 600, seed=0))
V = tok.vocab_size

# %%
# Plain and watermarked text
# --------------------------
# Sample 100 characters after 60 different prompts from the validation text,
# once plainly and once with the watermark, and score each. Each text gets its
# own key: with only 84 characters, a few common bigrams dominate, and a single
# key's green lists would favour or penalise them all alike.

rng = np.random.default_rng(0)
starts = rng.integers(0, len(val) - 10, size=60)
plain_z, marked_z, plain_lp, marked_lp = [], [], [], []
for i, s in enumerate(starts):
    prompt, key = val[s : s + 8], 1000 + i
    mark = dec.watermark_processor(V, key, gamma=0.5, delta=2.0)
    for proc, zs, lps in ((), plain_z, plain_lp), ((mark,), marked_z, marked_lp):
        gen = dec.generate(gpt, prompt, 100, i, processors=proc)
        det = dec.detect_watermark(gen.tokens, V, key, prev=int(prompt[-1]), unique=True)
        zs.append(det.z_score)
        lps.append(float(np.mean(gen.log_probs)))
plain_z, marked_z = np.array(plain_z), np.array(marked_z)
print(f"mean z: plain {plain_z.mean():.2f}, watermarked {marked_z.mean():.2f}")
print(
    f"detected at z > 4: {np.mean(marked_z > 4):.0%} watermarked, {np.mean(plain_z > 4):.0%} plain"
)
assert np.mean(marked_z > 4) > 0.9 and np.all(plain_z < 4)

# %%
# False positives and cost
# ------------------------
# At lower thresholds the empirical false positive rate on plain text is close
# to the normal tail. The watermark costs some log probability per token under
# the unwatermarked model.

for t in (1.0, 1.5, 2.0):
    print(
        f"z > {t}: plain {np.mean(plain_z > t):.2f}, normal tail {dec.false_positive_rate(t):.2f}"
    )
cost = np.mean(plain_lp) - np.mean(marked_lp)
print(f"log-prob cost {cost:.2f} nats per token")
assert cost > 0 and np.mean(plain_z > 2.0) < 0.1

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_z_scores(plain_z, marked_z, 4.0, ax=axes[0])
axes[0].set_title("Detection z-scores, T = 100")
axes[1].hist(plain_lp, bins=15, color="#94a3b8", alpha=0.8, label="plain")
axes[1].hist(marked_lp, bins=15, color="#2563eb", alpha=0.8, label="watermarked")
axes[1].set(xlabel="mean log p per token", ylabel="texts", title="Quality cost")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# How many tokens does a watermark with green probability 0.75 per token need
# for an expected :math:`z` of 4 at :math:`\gamma = 0.5`?
#
# A worked solution is in :doc:`/exercises/decoding`.
