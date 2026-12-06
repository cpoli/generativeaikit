r"""
Top-k sampling (2018)
=====================

Fan, Lewis and Dauphin's hierarchical story generator sampled each word from
only the :math:`k` most likely ones, renormalised:

.. math::

   \tilde p(x) \propto p(x)\,[x \in V^{(k)}], \qquad
   V^{(k)} = \text{the } k \text{ most probable tokens}.

Greedy and beam decoding fall into repetitive loops, and pure sampling
wanders into the long unreliable tail. Top-k sits between them.

Train a character-level TinyGPT on Shakespeare, then compare greedy decoding,
pure sampling and top-k sampling by repetition and by likelihood.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.utils import shakespeare_ids, train_char_gpt
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding
tok, train, val = shakespeare_ids()
model = train_char_gpt(train, tok.vocab_size, 600, seed=0)
lm = dec.GPTLM(model)
prompt = np.asarray(tok.encode("KING HENRY:\n"))
print(f"{model.num_parameters()} parameters")

# %%
# Three decoders
# --------------
# Greedy decoding repeats itself. Pure sampling is varied but often draws
# low-probability characters. Top-k removes them.

steps = 300
runs = {
    "greedy": dec.generate(lm, prompt, steps, temperature=0),
    "pure sampling": dec.generate(lm, prompt, steps, rng=1),
    "top-k (k = 5)": dec.generate(lm, prompt, steps, rng=1, top_k=5),
}
for name, g in runs.items():
    rep = dec.repetition_rate(g.tokens, 4)
    print(f"--- {name}: 4-gram repetition {rep:.2f}, mean log p {g.log_probs.mean():.2f}")
    print(tok.decode(g.tokens[:120]))
rep = {name: dec.repetition_rate(g.tokens, 4) for name, g in runs.items()}
assert rep["greedy"] > rep["top-k (k = 5)"]
assert runs["top-k (k = 5)"].log_probs.mean() > runs["pure sampling"].log_probs.mean()

# %%
# The kept set
# ------------
# ``k`` is fixed whatever the distribution looks like.

probs = np.exp(lm.logits(prompt))
kept = {"top-5": np.isfinite(dec.top_k_filter(np.log(probs), 5))}

ks = np.array([1, 2, 5, 10, 20, 84])
reps = [
    dec.repetition_rate(dec.generate(lm, prompt, steps, rng=2, top_k=int(k)).tokens, 4) for k in ks
]
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_truncation(probs, kept, ax=axes[0])
axes[0].set_xlim(-1, 30)
axes[0].set_title("Next character after the prompt")
plots.plot_curves(ks, {"top-k": np.array(reps)}, "k", "4-gram repetition rate", ax=axes[1])
axes[1].set_xscale("log")
axes[1].set_title("Smaller k repeats more")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Sample 2000 tokens from ``top_k_filter(logits, 3)`` for some logits and use
# :func:`~generativeaikit.decoding.chi_square_test` to show the kept tokens follow the
# renormalised distribution.
#
# A worked solution is in :doc:`/exercises/decoding`.
