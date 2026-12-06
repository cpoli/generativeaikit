r"""
ByT5: token-free byte models (2022)
===================================

Linting Xue and colleagues asked whether a tokenizer is needed at all.
ByT5 feeds raw UTF-8 bytes to a standard Transformer, with a vocabulary of
256 bytes plus three specials. The price is length: a sequence is
:math:`L_{\text{bytes}}` long instead of

.. math::

   L_{\text{tokens}} = L_{\text{bytes}} / \bar{b},

where :math:`\bar{b}` is the mean number of bytes per subword token (about 4
for English BPE). The gain is robustness: a typo changes one byte, while a
subword tokenizer may re-segment the whole word. ByT5 was markedly better on
noisy text and on spelling-sensitive tasks.

Measure both sides on Shakespeare with simulated typos.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.utils.text import word_tokens
from generativeaikit.tokens.visualizers import plots

tk = generativeaikit.tokens
rng = np.random.default_rng(0)
train = generativeaikit.datasets.shakespeare()[:200_000]
val = generativeaikit.datasets.shakespeare("val")[:20_000]
byt5 = tk.ByteTokenizer()
bpe = tk.train_byte_bpe(train, 2000)

# %%
# The cost: longer sequences
# --------------------------

ratio = tk.bytes_per_token(bpe, val)
print(f"byte BPE: {ratio:.2f} bytes per token; ByT5: {tk.bytes_per_token(byt5, val):.2f}")
assert tk.round_trips(byt5, val) and ratio > 2

# %%
# The gain: typos stay local
# --------------------------
# Replace one letter of a word and count how many tokens of the edited text
# differ from the original's.

words = [w for w in dict.fromkeys(word_tokens(val)) if len(w) >= 6][:200]


def typo(w: str) -> str:
    i = int(rng.integers(len(w)))
    return w[:i] + ("x" if w[i] != "x" else "q") + w[i + 1 :]


edits = [(w, typo(w)) for w in words]
spread = {
    name: np.array([tk.changed_tokens(t, w, e) for w, e in edits])
    for name, t in [("ByT5", byt5), ("byte BPE", bpe)]
}
print({k: float(v.mean()) for k, v in spread.items()})
assert np.all(spread["ByT5"] == 1) and spread["byte BPE"].mean() > 1.5

w, e = edits[0]
fig, axes = plt.subplots(2, 1, figsize=(8, 2.4))
for ax, s in zip(axes, [w, e], strict=True):
    plots.plot_segmentation([bpe.token_bytes(i).decode() for i in bpe.encode(s)], ax)
axes[0].set_title(f"byte BPE before and after one typo ({w} -> {e})", fontsize=9)
fig.tight_layout()

fig, ax = plt.subplots(figsize=(6, 3.5))
bins = np.arange(0.5, 8.5)
for name, v in spread.items():
    ax.hist(v, bins=bins, alpha=0.6, label=name)
ax.set_xlabel("tokens changed by a one-letter typo")
ax.set_ylabel("words")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# ByT5 compensated for length with a deep encoder and a shallow decoder.
# Assuming self-attention costs :math:`O(L^2)`, how much more attention
# compute does ByT5 spend than a BPE model on the validation text, and how
# much does a 4-byte local window reduce it?
#
# A worked solution is in :doc:`/exercises/tokens`.
