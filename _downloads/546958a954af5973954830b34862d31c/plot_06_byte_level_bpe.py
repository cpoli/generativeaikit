r"""
Byte-level BPE (2019)
=====================

GPT-2 needed one tokenizer for all of the web: any script, emoji or binary
junk, without ``<unk>``. Alec Radford and colleagues ran BPE over UTF-8
bytes instead of characters. The base vocabulary is the 256 byte values, so

.. math::

   \text{every string } s \text{ encodes, and } \operatorname{decode}(\operatorname{encode}(s)) = s,

while merges recover the compression of character BPE on frequent text. A
regular expression first splits text into words, numbers and punctuation so
that merges never cross those boundaries.

Train byte-level BPE on Shakespeare and feed it text it has never seen.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.visualizers import plots

tk = generativeaikit.tokens
train = generativeaikit.datasets.shakespeare()[:200_000]
val = generativeaikit.datasets.shakespeare("val")[:20_000]
strange = "Ἐν ἀρχῇ ἦν ὁ λόγος — naïve café, 東京 🎭"

# %%
# No unknown tokens
# -----------------
# Character BPE maps unseen characters to ``<unk>``; byte BPE falls back to
# single bytes.

byte_bpe = tk.train_byte_bpe(train, 1000)
char_bpe = tk.train_bpe(train, 1000)
assert tk.round_trips(byte_bpe, strange) and not tk.round_trips(char_bpe, strange)
print("char BPE:", char_bpe.decode(char_bpe.encode(strange)))
print("byte BPE:", byte_bpe.decode(byte_bpe.encode(strange)))
pieces = [
    byte_bpe.token_bytes(i).decode("utf-8", "replace") for i in byte_bpe.encode("To be, or not 🎭")
]
print(pieces)

fig, ax = plt.subplots(figsize=(8, 1.6))
plots.plot_segmentation(pieces, ax)
ax.set_title("Byte-level BPE; the emoji splits into byte pieces (shown as �)")
fig.tight_layout()

# %%
# Compression comes back with merges
# ----------------------------------
# With no merges every byte is a token; a thousand merges bring English back
# to several bytes per token.

merges = [0, 100, 300, 1000, 3000]
bpt = [tk.bytes_per_token(tk.train_byte_bpe(train, m), val) for m in merges]
assert bpt[0] == 1.0 and np.all(np.diff(bpt) > 0)

fig, ax = plt.subplots(figsize=(6, 3.5))
plots.plot_curves(merges, {"byte-level BPE": bpt}, "merges", "UTF-8 bytes per token", ax)
ax.set_title("Compression of validation Shakespeare")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Count how many tokens the Greek line takes against an English line of the
# same byte length. What does that imply for the cost of a model trained
# mostly on English when it is used in other languages?
#
# A worked solution is in :doc:`/exercises/tokens`.
