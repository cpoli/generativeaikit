r"""
Shannon's guessing game (1951)
==============================

How much information does a letter of English carry? In 1951 nobody could compute it, so
Claude Shannon used people as the language model. A subject sees the text so far and
guesses the next letter until right, and only the *number of guesses* is written down.

An identical twin of the subject could rebuild the text from those numbers, so they carry
the same information. With :math:`q_i` the fraction of letters that took :math:`i` guesses,

.. math::

   \sum_i i\,(q_i - q_{i+1}) \log_2 i \;\le\; H \;\le\; -\sum_i q_i \log_2 q_i .

With 100 letters of context Shannon arrived at 0.6 to 1.3 bits per letter, on an alphabet
of 26 letters and the space. Here a character n-gram model plays the subject, on
Shakespeare with capitals and punctuation, so expect larger numbers.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

ev = generativeaikit.evaluation

# %%
# Playing the game
# ----------------
train = generativeaikit.datasets.shakespeare("train")
val = generativeaikit.datasets.shakespeare("val")[:20_000]
alphabet = "".join(sorted(set(train + val)))
model = ev.fit_char_ngram(train, order=5, vocab=alphabet)

ranks = ev.guess_ranks(model, val)
line = val[:44].replace("\n", "/")
print(line)
print("".join(str(r) if r < 10 else "+" for r in ranks[:44]))
print(f"right at the first guess: {(ranks == 1).mean():.0%}")

# %%
# The numbers are small inside words and large where a new word starts.
#
# The counts lose nothing
# -----------------------
# The same model turns them back into the text.
assert ev.text_from_ranks(model, ranks[:500]) == val[:500]

# %%
# Bounds against context
# ----------------------
# The same model also assigns a probability to every letter, which gives its cross-entropy
# directly: a second upper bound, and the modern way to measure this.
orders = np.arange(1, 8)
lower, upper, cross = [], [], []
for order in orders:
    m = ev.fit_char_ngram(train, int(order), alphabet)
    bounds = ev.guessing_bounds(ev.guess_ranks(m, val), len(alphabet))
    lower.append(bounds.lower)
    upper.append(bounds.upper)
    cross.append(ev.bits_per_character(ev.char_log_probs(m, val)))
    print(f"context {order - 1}: {lower[-1]:.2f} to {upper[-1]:.2f}, cross-entropy {cross[-1]:.2f}")
assert upper[0] - upper[4] > 1.5

# %%
# The gap between the two bounds is wide. The lower one also assumes an ideal guesser, which
# an n-gram model is not, so only the upper curve is a true bound here. At long contexts the
# model's probabilities become unreliable while its *ranking* of the letters stays good, so
# the guess counts give the tighter bound.
assert upper[-1] < cross[-1]

# %%
# An independent check
# --------------------
# For an ideal guesser the entropy must lie between the bounds. Letters drawn independently
# from known probabilities have a known entropy.
p = np.array([0.5, 0.2, 0.15, 0.1, 0.05])
entropy = -(p * np.log2(p)).sum()
draws = np.random.default_rng(0).choice(5, size=200_000, p=p) + 1
known = ev.guessing_bounds(draws, 5)
print(f"{known.lower:.3f} <= {entropy:.3f} <= {known.upper:.3f}")
assert known.lower < entropy and np.isclose(known.upper, entropy, atol=0.01)

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
fractions = ev.guessing_bounds(ranks, len(alphabet)).fractions[:12]
axes[0].bar(np.arange(1, 13), fractions, color="C0")
axes[0].set(xlabel="guesses needed", ylabel="fraction of letters", title="Four letters of context")
axes[1].fill_between(orders - 1, lower, upper, alpha=0.2, color="C0", label="Shannon's bounds")
axes[1].plot(orders - 1, upper, "o-", color="C0", label="from guess counts")
axes[1].plot(orders - 1, cross, "s--", color="C1", label="cross-entropy")
axes[1].set(xlabel="letters of context", ylabel="bits per character", ylim=(0, 5))
axes[1].legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Shuffle the letters of the validation text and play the game again with the order-5 model.
# What happens to the upper bound, and what is the best that any guesser could do?
#
# A worked solution is in :doc:`/exercises/evaluation`.
