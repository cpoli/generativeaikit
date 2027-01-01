r"""
Lookahead decoding (2024)
=========================

Speculative decoding needs a second model. Fu et al. took the guesses from the
model itself. Greedy decoding is the solution of a system of equations,

.. math::

   y_i = \arg\max_y\, p(y \mid x, y_{<i}), \qquad i = 1, \dots, m,

which Jacobi iteration updates at all positions in parallel. Few positions are
right at once, but the iterations leave behind runs of plausible tokens. Stored
in a pool and verified when their first token comes up, these runs let the
decoder jump ahead, and the output is still exactly greedy.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.utils import shakespeare_ids
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding
tok, train, val = shakespeare_ids()
lm = dec.NGramLM.fit(train, tok.vocab_size, order=5)
prompt = np.asarray(tok.encode("ROMEO:\n"))
steps = 120
greedy = dec.generate(lm, prompt, steps, temperature=0).tokens

# %%
# The pool does the work
# ----------------------
# Plain Jacobi iteration (no candidates from the pool) saves few calls. With the
# pool the same text takes far fewer.

jacobi = dec.lookahead_decode(lm, prompt, steps, window=8, ngram=4, candidates=0)
pooled = dec.lookahead_decode(lm, prompt, steps, window=8, ngram=4, candidates=8)
for name, res in (("Jacobi", jacobi), ("lookahead", pooled)):
    assert res.tokens.tolist() == greedy.tolist()
    print(f"{name:>9}: {res.n_calls} calls for {steps} tokens, {res.mean_accepted:.2f} per call")
assert pooled.n_calls < jacobi.n_calls < steps
print(tok.decode(greedy))

# %%
# Window and candidates grow together
# -----------------------------------
# A wider window puts more runs into the pool, good and bad. It helps little if
# only the newest run is checked per call, and more with enough candidates. The
# averages are over 20 prompts from the validation text.

lm6 = dec.NGramLM.fit(train, tok.vocab_size, order=6)
windows = np.array([1, 2, 4, 8, 16])
prompts = [val[300 * i : 300 * i + 12] for i in range(20)]


def mean_accepted(window, checked):
    """Tokens per call, averaged over the prompts."""
    runs = [dec.lookahead_decode(lm6, x, 40, window, 4, checked) for x in prompts]
    return np.mean([r.mean_accepted for r in runs])


per_call = {
    f"up to {c} checked": np.array([mean_accepted(int(w), c) for w in windows]) for c in (1, 4, 64)
}
for name, y in per_call.items():
    print(f"{name:>16}:", np.round(y, 2))
wide = per_call["up to 64 checked"]
assert wide[-1] > wide[0] + 0.05
assert wide[-1] > per_call["up to 1 checked"][-1]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for name, res in (("Jacobi", jacobi), ("lookahead", pooled)):
    axes[0].step(np.arange(1, res.n_calls + 1), np.cumsum(res.accepted), label=name)
axes[0].plot([0, steps], [0, steps], color="0.6", ls="--", label="one at a time")
axes[0].set(xlabel="calls", ylabel="tokens", title="Same text, fewer calls")
axes[0].legend()
plots.plot_curves(windows, per_call, "window", "tokens per call", ax=axes[1])
axes[1].set_title("Wider windows need more candidates")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# How many positions does one call evaluate for a window of 8, runs of 4 and 8
# candidates? Show that plain Jacobi iteration never needs more calls than
# there are tokens.
#
# A worked solution is in :doc:`/exercises/decoding`.
