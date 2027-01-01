r"""
PPM and Witten-Bell smoothing (1984-1991)
=========================================

A compressor that learns as it reads meets the zero-count problem at every new
symbol. Cleary and Witten's PPM predicts each symbol from the longest context it
has seen; when the symbol is new there, it codes an *escape* and tries a shorter
one. How likely is an escape? Method C says: as likely as new symbols have been
so far. After :math:`n` symbols of :math:`t` distinct kinds,

.. math::

   P(\text{escape}) = \frac{t}{n + t},
   \qquad
   P_{\text{WB}}(w \mid h) = \frac{c(hw) + T(h)\,P_{\text{WB}}(w \mid h')}{c(h) + T(h)}.

Used to mix orders in a language model, the same estimate is Witten-Bell
smoothing.
"""

import bz2
import zlib

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.ngrams.utils import text

ng = generativeaikit.ngrams
play = generativeaikit.datasets.shakespeare("val")
symbols, ids = np.unique(list(play), return_inverse=True)

# %%
# An n-gram model as a compressor
# -------------------------------
# PPM starts knowing only the alphabet and codes 99,000 characters. An
# arithmetic coder would need the sum of these code lengths. The best order
# beats ``zlib`` by a fifth and ``bz2`` by a little.

orders = np.arange(1, 8)
bits = np.array(
    [[ng.ppm_code_lengths(ids, len(symbols), int(n), e).mean() for n in orders] for e in "AC"]
)
raw = play.encode()
usual = {
    "zlib": 8 * len(zlib.compress(raw, 9)) / len(play),
    "bz2": 8 * len(bz2.compress(raw)) / len(play),
}
for n, a, c in zip(orders, *bits, strict=True):
    print(f"order {n}: {a:.3f} bits per character with method A, {c:.3f} with method C")
print(", ".join(f"{name}: {b:.3f}" for name, b in usual.items()))
best = int(bits[1].argmin())
assert orders[best] == 5
assert bits[1, best] < 0.82 * usual["zlib"]
assert bits[1, best] < 0.98 * usual["bz2"]
assert np.all(bits[1, 2:] < bits[0, 2:])

# %%
# Learning while coding
# ---------------------
# Code lengths fall as the counts fill up.

lengths = ng.ppm_code_lengths(ids, len(symbols), 5)
block = 4000
falling = lengths[: len(lengths) // block * block].reshape(-1, block).mean(1)
print(f"first {block} characters: {falling[0]:.2f} bits each, last: {falling[-1]:.2f}")
assert falling[-1] < 0.75 * falling[0]

# %%
# The same estimate on words
# --------------------------
# As a word model, Witten-Bell trails Kneser-Ney and even Katz here. Most word
# contexts were seen once: :math:`T / (c + T) = 1/2` then leaves half of the
# probability on a single word, too much. Letters, with few symbols and many
# repeats, suit it better.

words = text.words(generativeaikit.datasets.shakespeare("train"))
vocab = text.build_vocabulary(words, min_count=2)
train, val = vocab.encode(words), vocab.encode(text.words(play))
V = len(vocab)
pp = {
    name: ng.perplexity(fit(train, V, 2), val)
    for name, fit in (("Witten-Bell", ng.witten_bell), ("Katz", ng.katz), ("KN", ng.kneser_ney))
}
print(", ".join(f"{name} {p:.1f}" for name, p in pp.items()))
assert pp["KN"] < pp["Katz"] < pp["Witten-Bell"] < 1.15 * pp["KN"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(orders, bits[0], ".-", color="0.5", label="PPM, method A (1984)")
axes[0].plot(orders, bits[1], ".-", color="C3", label="PPM, method C (1990)")
for (name, b), ls in zip(usual.items(), ("--", ":"), strict=True):
    axes[0].axhline(b, color="C0", ls=ls, label=name)
axes[0].set_xlabel("order n")
axes[0].set_ylabel("bits per character")
axes[0].set_title("Compressing 99,000 characters")
axes[0].legend(fontsize=8)
axes[1].plot((np.arange(len(falling)) + 0.5) * block / 1000, falling, ".-", color="C3")
axes[1].set_xlabel("thousand characters read")
axes[1].set_ylabel("bits per character")
axes[1].set_title("Order 5 learns as it codes")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Let the order-5 model read the last 100,000 characters of the training plays
# before it codes the validation text. How many bits per character does this
# head start save?
#
# A worked solution is in :doc:`/exercises/ngrams`.
