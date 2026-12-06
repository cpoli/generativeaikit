r"""
Glitch tokens (2024)
====================

In 2023 users found that GPT-2/3 tokens such as ``" SolidGoldMagikarp"``
made the models misbehave. The tokenizer had been trained on data
containing a Reddit username many times, but the model's training data
did not contain it, so its embedding row never received a data gradient.
Sander Land and Max Bartolo (2024) turned this into a detection method: an
unused row is shaped only by weight decay and by the shared softmax
gradient, so after removing the mean :math:`\bar{u}` of the unembedding
rows, unused tokens point the same way. Score each token by

.. math::

   s_i = \cos\big(u_i - \bar{u},\ \bar{r} - \bar{u}\big),

with :math:`\bar{r}` the mean row of tokens known to be unused (such as
reserved ids), and flag the highest scores.

Reproduce the mechanism with a byte-level BPE tokenizer and a bigram model.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.visualizers import plots

tk = generativeaikit.tokens
model_data = generativeaikit.datasets.shakespeare()[:100_000]
tokenizer_data = model_data + " xqzzyvault SolidGoldMagikarp" * 300

# %%
# A tokenizer and a model trained on different data
# -------------------------------------------------
# The injected strings get their own merges, but the model never sees them.
# Longer merges also absorb some intermediate pieces (``" Mag"`` exists
# only inside ``" SolidGoldMagikarp"``), another source of unused tokens.

tok = tk.train_byte_bpe(tokenizer_data, 400)
ids = np.array(tok.encode(model_data))
counts = tk.train_counts(ids, tok.vocab_size)
unused = np.flatnonzero(counts == 0)
reference = unused[unused < 32]  # control bytes: unused by construction
hidden = unused[unused >= 256]
print("unused merges:", [tok.token_bytes(i).decode() for i in hidden])
assert tok.encode(" SolidGoldMagikarp")[-1] in hidden

model = tk.train_bigram_lm(ids, tok.vocab_size, dim=16, steps=300, seed=0)
assert model.losses[-1] < model.losses[0]

# %%
# Detecting them from the weights
# -------------------------------
# The detector sees only the weights and the reference ids; every flagged
# token is truly absent from the model's training data.

report = tk.glitch_report(model, counts, reference, k=20)
truth = unused[unused >= 32]
print("flagged:", [tok.token_bytes(i) for i in report.flagged])
print(f"precision {report.precision(truth):.2f}")
assert report.precision(truth) == 1.0

fig, ax = plt.subplots(figsize=(6, 3.5))
plots.plot_glitch_report(report, ax)
ax.set_title("Unused tokens keep small, decayed embeddings")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Rank tokens by input-embedding norm instead of the unembedding score.
# What precision does that give, and why do rare but seen tokens get in the
# way?
#
# A worked solution is in :doc:`/exercises/tokens`.
