r"""
Manber and Myers' suffix arrays (1990)
======================================

Udi Manber and Gene Myers introduced the suffix array: the starting
positions of all suffixes of a text, sorted lexicographically. Every
occurrence of a pattern then lies in one contiguous block, found by binary
search in :math:`O(m \log N)`. They built it by prefix doubling: sort by the
first :math:`k` symbols, then use those ranks as keys to sort by the first
:math:`2k`,

.. math::

   \mathrm{rank}_{2k}(i) = \bigl(\mathrm{rank}_k(i),\ \mathrm{rank}_k(i + k)\bigr),

so :math:`\log_2 N` rounds suffice. The structure needs only one integer
per token, which is why it can index trillions of tokens.

Index Shakespeare's 200,000 training words and count arbitrary n-grams.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.ngrams.utils import text

ng = generativeaikit.ngrams
words = text.words(generativeaikit.datasets.shakespeare("train"))
vocab = text.build_vocabulary(words, min_count=2)
train = vocab.encode(words)
V = len(vocab)

# %%
# Build and verify
# ----------------
# Check the order on a random sample of adjacent suffixes, comparing them as
# Python lists.

index = ng.build_suffix_array(train)
pos = index.positions
rng = np.random.default_rng(1990)
for i in rng.integers(1, len(pos), 200):
    a, b = train[pos[i - 1] :], train[pos[i] :]
    assert a[:50].tolist() <= b[:50].tolist()
assert np.array_equal(np.sort(pos), np.arange(len(train)))

# %%
# Counting any n-gram
# -------------------
# The suffix array answers counts for every length at once, with no table of
# n-grams. They agree with the hashed n-gram counts.

phrases = [["my", "lord"], ["i", "do", "not", "know"], ["the", "king"], ["et", "tu"]]
for phrase in phrases:
    pattern = vocab.encode(phrase)[None]
    count = int(ng.count_occurrences(index, pattern)[0])
    table = ng.count_ngrams(train, len(phrase), V).tables[-1]
    assert count == int(ng.lookup(table, ng.encode_ngrams(pattern, V))[0])
    print(f"{' '.join(phrase)!r}: {count}")

# %%
# Repeats
# -------
# The longest-common-prefix array of adjacent suffixes shows how long the
# repeated passages are; its maximum is the longest repeated passage.

lcp = ng.lcp_array(index)
start = int(pos[np.argmax(lcp)])
print(
    f"longest repeat, {np.max(lcp)} words:",
    " ".join(vocab.decode(train[start : start + 15].tolist())),
    "...",
)
assert np.max(lcp) > 10

fig, ax = plt.subplots(figsize=(6, 3.5))
values, counts = np.unique(lcp, return_counts=True)
ax.bar(values, counts, color="#2563eb")
ax.set_yscale("log")
ax.set_xlabel("common prefix with the previous suffix (words)")
ax.set_ylabel("suffixes")
ax.set_title("LCP array of Shakespeare's words")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The number of distinct n-grams of a text can be read off the LCP array: a
# suffix contributes an n-gram not seen before for every length beyond its
# LCP. Count the distinct 1- to 4-grams this way and check them against
# ``count_ngrams``.
#
# A worked solution is in :doc:`/exercises/ngrams`.
