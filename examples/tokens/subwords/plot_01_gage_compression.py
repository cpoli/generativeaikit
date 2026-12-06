r"""
Gage's byte pair encoding (1994)
================================

Philip Gage proposed byte pair encoding as a small, fast compressor: find the
most frequent pair of adjacent bytes, replace every occurrence with a byte
that does not occur in the data, record the substitution in a table, and
repeat until no byte is free or no pair repeats. Decompression undoes the
table in reverse order. Two decades later the same greedy loop, run on
characters instead of free bytes, became the subword tokenizer of most
language models.

Compress 30 kB of Shakespeare and watch which pairs are merged first.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.visualizers import plots

tk = generativeaikit.tokens
text = generativeaikit.datasets.shakespeare()[:30_000].encode()

# %%
# Compress and decompress
# -----------------------
# Each replacement byte is absent from the data at the moment it is chosen
# (a byte whose every occurrence was merged away becomes free again), so the
# table can be undone in reverse order without ambiguity.

c = tk.bpe_compress(text)
assert tk.bpe_decompress(c) == text
print(f"{len(text)} bytes -> {len(c.data)} bytes + {3 * len(c.table)} table bytes")
print(f"ratio {c.ratio:.3f} with {len(c.table)} replacements")


def expand(k: int) -> bytes:
    """The bytes that the code of replacement ``k`` stands for."""
    out = bytes(c.table[k][1:])
    for code, left, right in reversed(c.table[:k]):
        out = out.replace(bytes([code]), bytes([left, right]))
    return out


first = [expand(k).decode() for k in range(12)]
last = [expand(k).decode() for k in range(len(c.table) - 6, len(c.table))]
print("first merges:", first)
print("last merges: ", last)
assert "e " in first and max(len(s) for s in last) > 3

# %%
# Compression against the number of rounds
# ----------------------------------------
# Each round saves ``n - 3`` bytes for a pair seen ``n`` times, so the gains
# shrink as the frequent pairs are used up.

rounds = [1, 2, 4, 8, 16, 32, 64, 128, len(c.table)]
ratios = [tk.bpe_compress(text, max_rounds=r).ratio for r in rounds]
assert np.all(np.diff(ratios) <= 0)

fig, ax = plt.subplots(figsize=(6, 3.5))
plots.plot_curves(rounds, {"Gage BPE": ratios}, "replacement rounds", "compressed / original", ax)
ax.set_xscale("log")
ax.set_title("Byte pair compression of Shakespeare")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Gage's code works on blocks of a few kilobytes, so each block gets its own
# table. Compress the text in 2 kB blocks and compare the total ratio with
# the single-block one. Which effect wins: more free bytes per block, or the
# cost of repeating the table?
#
# A worked solution is in :doc:`/exercises/tokens`.
