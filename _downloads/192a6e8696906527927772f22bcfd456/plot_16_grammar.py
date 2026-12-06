r"""
Grammar-constrained generation (2023)
=====================================

Willard and Louf compiled a regular expression to a finite-state machine and
precomputed, for every state :math:`q`, which vocabulary tokens keep the
output inside the language:

.. math::

   \mathcal{V}(q) = \{ v \in \mathcal{V} : \delta^*(q, v) \text{ is defined and
   can still reach an accepting state} \}.

Masking the other logits at each step costs one table lookup, and every
output parses by construction.

Train a TinyGPT briefly on arithmetic problems, then sample with and without
the mask.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit import datasets
from generativeaikit.decoding.utils import train_char_gpt
from generativeaikit.decoding.visualizers import plots

dec = generativeaikit.decoding
data = datasets.arithmetic(2000, 2, seed=0)
vocab = datasets.ARITHMETIC_CHARS
text = "".join(p + a for p, a in zip(data.problems, data.answers, strict=True))
ids = np.array([vocab.index(c) for c in text])
gpt = dec.GPTLM(train_char_gpt(ids, len(vocab), 150, seed=0))
eos = vocab.index(".")

fsm = dec.compile_regex(dec.arithmetic_regex(2), vocab)
index = dec.token_index(fsm, list(vocab))
grammar = dec.grammar_processor(index, eos=eos)

# %%
# Every constrained output parses
# -------------------------------
# Sample 100 problems from a random first digit, stopping at ``.``. Without the
# mask the briefly trained model sometimes breaks the format. With it, every
# output is accepted by the FSM.


def sample(processors):
    rng = np.random.default_rng(0)
    out = []
    for i in range(100):
        prompt = np.array([int(rng.integers(1, 10))])
        gen = dec.generate(gpt, prompt, 12, i, processors=processors, eos=eos)
        s = "".join(vocab[t] for t in np.concatenate([prompt, gen.tokens]))
        out.append(s.removesuffix("."))
    return out


free, constrained = sample(()), sample([grammar])
free_rate = np.mean([fsm.accepts(s) for s in free])
print(f"unconstrained: {free_rate:.0%} parse, e.g. {free[:4]}")
kept_rate = np.mean([fsm.accepts(s) for s in constrained])
print(f"constrained:   {kept_rate:.0%} parse, e.g. {constrained[:4]}")
assert free_rate < 1.0
assert all(fsm.accepts(s) for s in constrained)

ax = plots.plot_token_mask(index, list(vocab))
ax.set_title("Allowed tokens per FSM state")

plt.show()

# %%
# Exercise
# --------
# Write a regular expression for a signed integer with no leading zeros and
# list the tokens allowed in its start state.
#
# A worked solution is in :doc:`/exercises/decoding`.
