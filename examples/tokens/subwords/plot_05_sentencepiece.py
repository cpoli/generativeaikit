r"""
SentencePiece (2018)
====================

Taku Kudo and John Richardson made tokenization language independent by
dropping the word splitter. SentencePiece treats the input as a raw stream
of characters, turns each space into the visible meta symbol ``▁`` (U+2581)
attached to the following word, and trains BPE or a unigram model on that
stream. Decoding is then a lossless string operation,

.. math::

   \operatorname{decode}(x_1, \dots, x_m) = x_1 x_2 \cdots x_m \text{ with } ▁ \mapsto \text{space},

so the same tokenizer works for languages without spaces, and the
detokenizer needs no language-specific rules.

Train both SentencePiece models on raw Shakespeare.
"""

# %%
import matplotlib.pyplot as plt

import generativeaikit
from generativeaikit.tokens.visualizers import plots

tk = generativeaikit.tokens
train = generativeaikit.datasets.shakespeare()[:100_000]
val = generativeaikit.datasets.shakespeare("val")[:10_000]
line = "  Now is the winter of our discontent\n"

# %%
# Spaces live inside the pieces
# -----------------------------
# A whitespace pre-tokenizer spends a token on every space; here the space
# rides along with the next word.

sp_uni = tk.train_sentencepiece(train, 800, model="unigram")
sp_bpe = tk.train_sentencepiece(train, 800, model="bpe")
ws_bpe = tk.train_bpe(train, 800 - tk.train_bpe(train, 0).n_base)
print(sp_uni.tokens(line))
print(sp_bpe.tokens(line))
assert all(tk.round_trips(t, line) for t in (sp_uni, sp_bpe))
assert any(p.startswith("▁") and len(p) > 1 for p in sp_uni.tokens(line))

fig, axes = plt.subplots(3, 1, figsize=(8, 3.6))
for ax, (name, tok) in zip(
    axes,
    [("whitespace BPE", ws_bpe), ("SentencePiece BPE", sp_bpe), ("SentencePiece unigram", sp_uni)],
    strict=True,
):
    plots.plot_segmentation([p.removesuffix("</w>") for p in tok.tokens(line)], ax)
    ax.set_title(name, fontsize=9)
fig.tight_layout()

# %%
# Fewer tokens at the same size
# -----------------------------

counts = {
    name: len(t.encode(val))
    for name, t in [("whitespace BPE", ws_bpe), ("SP BPE", sp_bpe), ("SP unigram", sp_uni)]
}
print(counts)
assert counts["SP BPE"] < counts["whitespace BPE"]

fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar(list(counts), list(counts.values()), color=["#94a3b8", "#2563eb", "#2563eb"])
ax.set_ylabel(f"tokens for {len(val)} characters")
ax.set_title("Vocabulary of 800 pieces")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Write a ``detokenize`` for the whitespace BPE tokens that reproduces the
# text from the token strings alone (not the ids). Which rules does it need
# that SentencePiece's ``▁`` replacement does not?
#
# A worked solution is in :doc:`/exercises/tokens`.
