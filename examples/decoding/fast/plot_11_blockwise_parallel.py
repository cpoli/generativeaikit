r"""
Blockwise parallel decoding (2018)
==================================

Stern, Shazeer and Uszkoreit added :math:`k` proposal heads that guess the next
:math:`k` tokens at once. One parallel call of the base model then verifies the
guesses, and the longest prefix that agrees with its greedy choices is kept:

.. math::

   \hat k = \max\{ j \le k : \hat y_{t+i} = \arg\max_y p(y \mid y_{<t+i})
   \text{ for all } i \le j \}.

Each call emits :math:`\hat k + 1` tokens, and the output is exactly greedy
decoding.

The proposals here come from counts: the most frequent token :math:`j` steps
after the last two characters in the training text.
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
prompt = np.asarray(tok.encode("CASSIUS:\n"))
greedy = dec.generate(gpt, prompt, 150, temperature=0).tokens

# %%
# Same output, fewer calls
# ------------------------
# For each :math:`k`, the output equals greedy decoding token for token, and
# the number of base-model calls drops below the 150 greedy calls.

ks = np.array([1, 2, 4, 6])
per_call = []
for k in ks:
    table = dec.fit_lookahead(train, tok.vocab_size, int(k), order=2)
    res = dec.blockwise_parallel_decode(gpt, table, prompt, 150)
    assert res.tokens.tolist() == greedy.tolist()
    per_call.append(res.mean_accepted)
    print(f"k = {k}: {res.n_calls} calls, {res.mean_accepted:.2f} tokens per call")
assert per_call[-1] > 1.3

table = dec.fit_lookahead(train, tok.vocab_size, 4, order=2)
res = dec.blockwise_parallel_decode(gpt, table, prompt, 150)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plots.plot_curves(
    ks, {"count heads": np.array(per_call)}, "proposals k", "tokens per call", ax=axes[0]
)
axes[0].set_title("Blockwise parallel speed-up")
plots.plot_accepted(res.accepted - 1, 4, ax=axes[1])
axes[1].set_title("Proposals accepted per call, k = 4")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Raise the lookahead order to 3 and 4. Does a longer context make the
# count-based proposals agree with the model more often?
#
# A worked solution is in :doc:`/exercises/decoding`.
