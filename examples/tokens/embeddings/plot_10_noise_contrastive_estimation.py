r"""
Noise-contrastive estimation (2010)
===================================

Michael Gutmann and Aapo Hyvärinen turned density estimation into
classification: tell a data point from :math:`k` samples of a known noise
distribution :math:`q`. With the classifier

.. math::

   P(\text{data} \mid w) = \sigma\bigl(s(w) - \log k\, q(w)\bigr),

the optimal score is :math:`s(w) = \log p(w)` itself, so the model learns to
be normalized without ever summing over the vocabulary. Andriy Mnih and Yee
Whye Teh brought this to language models in 2012. Negative sampling in
word2vec drops the :math:`\log k\,q(w)` correction, and with it the
probabilities.

Train a bigram model on Shakespeare with NCE and compare it with the full
softmax.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.utils.text import word_tokens

tk = generativeaikit.tokens
words = word_tokens(generativeaikit.datasets.shakespeare().lower())
vocab = tk.build_vocab(words, max_size=150)
ids = vocab.encode(words)

# %%
# Same quality, eleven scores instead of 150
# ------------------------------------------

full = tk.train_output_layer(ids, len(vocab), "softmax", steps=1500)
nce = tk.train_output_layer(ids, len(vocab), "nce", negatives=10, steps=1500)
for name, fit in (("softmax", full), ("NCE", nce)):
    print(f"{name:8s} {fit.cross_entropy[-1]:.3f} nats, {fit.scores_per_example:.0f} scores")
assert abs(nce.cross_entropy[-1] - full.cross_entropy[-1]) < 0.05

# %%
# The scores normalize themselves
# -------------------------------
# For each context, :math:`\log Z = \log\sum_w e^{s(w)}` should be zero. The
# softmax has no reason to make it so; NCE does, approximately.

print(f"mean |log Z|: NCE {np.abs(nce.log_normalizer).mean():.3f}, "
      f"softmax {np.abs(full.log_normalizer).mean():.3f}")  # fmt: skip
assert np.abs(nce.log_normalizer).mean() < 0.15
assert np.abs(full.log_normalizer).mean() > 5 * np.abs(nce.log_normalizer).mean()

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
axes[0].plot(full.steps, full.cross_entropy, color="#94a3b8", label="softmax")
axes[0].plot(nce.steps, nce.cross_entropy, color="#2563eb", label="NCE, 10 noise words")
axes[0].set(xlabel="step", ylabel="cross-entropy (nats)", title="Bigram model, 150 words")
axes[0].legend()
axes[1].hist(full.log_normalizer, bins=25, color="#94a3b8", label="softmax")
axes[1].hist(nce.log_normalizer, bins=25, color="#2563eb", label="NCE")
axes[1].axvline(0, color="#dc2626", lw=1)
axes[1].set(xlabel="$\\log Z$ of a context", ylabel="contexts", title="Normalization")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train with 1 and with 25 noise words. Which of the two, the cross-entropy
# or the normalization, suffers more from too few?
#
# A worked solution is in :doc:`/exercises/tokens`.
