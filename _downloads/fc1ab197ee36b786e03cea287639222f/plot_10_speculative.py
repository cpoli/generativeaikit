r"""
Speculative sampling (2022/23)
==============================

Leviathan, Kalman and Matias (2022) and Chen et al. (2023) let a cheap draft
model :math:`q` propose :math:`\gamma` tokens, which the target :math:`p` checks
in one parallel call. Draft token :math:`x` is accepted with probability
:math:`\min(1, p(x)/q(x))`. On the first rejection a replacement is drawn from
the residual

.. math::

   p'(x) = \frac{\max(0, p(x) - q(x))}{\sum_y \max(0, p(y) - q(y))},

so that the output follows :math:`p` *exactly*. With per-token acceptance rate
:math:`\alpha`, each target call yields
:math:`(1 - \alpha^{\gamma + 1}) / (1 - \alpha)` tokens on average.

Check exactness by enumeration, then speed up a Shakespeare TinyGPT with an
n-gram draft.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.utils import shakespeare_ids, train_char_gpt
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding

# %%
# Exactly the target distribution
# -------------------------------
# For two random 3-token Markov models, enumerate every draft, acceptance and
# replacement. The distribution over all :math:`3^4` outputs matches the
# target's to rounding error, for every :math:`\gamma`.

target, draft = dec.random_markov_lm(3, seed=0), dec.random_markov_lm(3, seed=1)
prompt = np.array([0])
_, exact = dec.enumerate_sequences(target, prompt, 4)
_, draft_only = dec.enumerate_sequences(draft, prompt, 4)
for gamma in (1, 2, 3):
    spec = dec.speculative_distribution(target, draft, prompt, 4, gamma)
    err = np.max(np.abs(spec - exact))
    print(f"gamma {gamma}: max |spec - target| = {err:.1e}")
    assert np.allclose(spec, exact)
print(f"the draft alone differs by {np.max(np.abs(draft_only - exact)):.2f}")
assert np.max(np.abs(draft_only - exact)) > 0.01

# %%
# A GPT target with an n-gram draft
# ---------------------------------
# The draft is a character trigram model. ``acceptance_rate`` is the fraction
# of all drafted tokens accepted, which falls with :math:`\gamma` because tokens
# after a rejection are never tested. The per-token rate :math:`\alpha`,
# accepted over tested, stays near 0.6, and tokens per target call follow the
# formula toward :math:`1/(1-\alpha)`.

tok, train, val = shakespeare_ids()
gpt = dec.GPTLM(train_char_gpt(train, tok.vocab_size, 600, seed=0))
ngram = dec.NGramLM.fit(train, tok.vocab_size, order=3)
start = np.asarray(tok.encode("BRUTUS:\n"))

gammas = np.array([1, 2, 4, 6])
measured, predicted = [], []
for g in gammas:
    res = dec.speculative_decode(gpt, ngram, start, 200, gamma=int(g), rng=0)
    tested = res.accepted.sum() + np.sum(res.accepted < g)
    alpha = float(res.accepted.sum() / tested)
    measured.append(res.tokens_per_round)
    predicted.append(dec.expected_tokens_per_round(alpha, int(g)))
    print(
        f"gamma {g}: acceptance rate {res.acceptance_rate:.2f}, alpha {alpha:.2f}, "
        f"{measured[-1]:.2f} tokens per call (formula {predicted[-1]:.2f})"
    )
assert all(m > 1.2 for m in measured)
assert np.allclose(measured, predicted, rtol=0.05)
res = dec.speculative_decode(gpt, ngram, start, 200, gamma=4, rng=0)
print(tok.decode(res.tokens[:80]))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
curves = {"measured": np.array(measured), "formula": np.array(predicted)}
plots.plot_curves(gammas, curves, "draft length gamma", "tokens per target call", ax=axes[0])
axes[0].set_title("Speed-up per target call")
plots.plot_accepted(res.accepted, 4, ax=axes[1])
axes[1].set_title("Draft tokens accepted per round, gamma = 4")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that :math:`\min(1, p/q)\,q + \max(0, p - q) = p` token by token, and
# compute the acceptance rate :math:`\sum_x \min(p(x), q(x))` for the
# first step of the two Markov models above.
#
# A worked solution is in :doc:`/exercises/decoding`.
