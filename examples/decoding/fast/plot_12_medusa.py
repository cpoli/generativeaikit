r"""
Medusa heads (2024)
===================

Cai et al. kept a single model and trained :math:`k` small extra heads on its
last hidden state :math:`h_t`, head :math:`j` predicting the token
:math:`j + 1` steps ahead:

.. math::

   p_j(y \mid h_t) = \operatorname{softmax}\big(W_{\text{out}}\,
   (h_t + \operatorname{SiLU}(W_j h_t))\big)_y .

The top candidates of each head form a small tree of continuations, which the
base model verifies in one pass. With greedy acceptance the output is exactly
greedy decoding.

Train two heads on a frozen Shakespeare TinyGPT.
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
heads = dec.MedusaHeads(model, 2, seed=0)
log = dec.train_medusa(model, heads, train, 300, seed=0)
print(f"{heads.num_parameters()} head parameters, loss {log.losses[0]:.2f} -> {log.losses[-1]:.2f}")
assert log.losses[-20:].mean() < log.losses[:20].mean()

# %%
# Greedy output in fewer calls
# ----------------------------
# Decode 40 characters, which together with the prompt and the two heads fits
# the model's 64-character context. Using more candidates per head, ``top``,
# accepts more tokens per call.

prompt = np.asarray(tok.encode("ANTONY:\nI "))
greedy = dec.generate(dec.GPTLM(model), prompt, 40, temperature=0).tokens
tops = np.array([1, 2, 3])
per_call = []
for top in tops:
    res = dec.medusa_decode(model, heads, prompt, 40, top=int(top))
    assert res.tokens.tolist() == greedy.tolist()
    per_call.append(res.mean_accepted)
    print(f"top {top}: {res.n_calls} calls for 40 tokens, {res.mean_accepted:.2f} per call")
assert per_call[0] > 1.1 and per_call[-1] >= per_call[0]
print(tok.decode(greedy))

res = dec.medusa_decode(model, heads, prompt, 40, top=2)
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(log.losses, color="#2563eb")
axes[0].set(xlabel="step", ylabel="head loss", title="Training the Medusa heads")
plots.plot_accepted(res.accepted - 1, 2, ax=axes[1])
axes[1].set_title("Head tokens accepted per call, top = 2")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Count how many candidate continuations the tree contains for :math:`k` heads
# with ``top`` candidates each, and compare with the tokens accepted per call.
#
# A worked solution is in :doc:`/exercises/decoding`.
