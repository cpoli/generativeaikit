r"""
Aligning word vectors across languages (2013)
=============================================

Tomas Mikolov, Quoc Le and Ilya Sutskever noticed that vectors trained
separately on two languages have similar shapes, so a linear map fitted on a
small dictionary translates words it has never seen. Restricting the map to
rotations (Xing et al. 2015) gives a closed form, the orthogonal Procrustes
solution

.. math::

   W = \arg\min_{W^\top W = I} \lVert XW - Y \rVert_F = UV^\top,
   \qquad U\Sigma V^\top = X^\top Y,

and CSLS (Conneau et al. 2018) corrects for *hubs*, words that are near
everything.

Cut Shakespeare into two halves and pretend they are different languages.
The vectors are trained separately, and the right translation of a word is
the same word, which the method is never told.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tokens.utils.text import word_tokens

tk = generativeaikit.tokens
words = word_tokens(generativeaikit.datasets.shakespeare().lower())
chunks = [words[i : i + 500] for i in range(0, len(words), 500)]
halves = [[w for c in chunks[k::2] for w in c] for k in (0, 1)]

# %%
# Two separate sets of vectors
# ----------------------------

vocabs = [tk.build_vocab(h, max_size=200) for h in halves]
source, target = (
    tk.sppmi_embeddings(h, v, dim=20, window=2, negatives=1)
    for h, v in zip(halves, vocabs, strict=True)
)
common = [w for w in source.words if w in set(target.words)]
pairs = [(w, w) for w in np.random.default_rng(0).permutation(common)]
train, test = pairs[: len(pairs) // 2], pairs[len(pairs) // 2 :]
print(f"{len(train)} dictionary pairs, {len(test)} held out, {len(target.words)} candidates")

# %%
# Translate the held-out words
# ----------------------------

W = tk.fit_translation(source, target, train)
assert np.allclose(W @ W.T, np.eye(20), rtol=1e-6, atol=1e-10)
ks = [1, 2, 3, 5, 10]
maps = {"no map": (np.eye(20), 0), "rotation, cosine": (W, 0), "rotation, CSLS": (W, 10)}
precision = {
    name: [tk.translation_precision(source, target, M, test, k, k_csls=c) for k in ks]
    for name, (M, c) in maps.items()
}
chance = [k / len(target.words) for k in ks]
for name, values in precision.items():
    print(f"{name:17s}", "  ".join(f"P@{k} {v:.2f}" for k, v in zip(ks, values, strict=True)))
assert precision["rotation, CSLS"][3] > 0.6
assert precision["no map"][3] < 0.2
for w, _ in test[:5]:
    print(w, "->", [t for t, _ in tk.translate(source, target, W, w, 3)])

fig, ax = plt.subplots(figsize=(6, 3.8))
for (name, values), colour in zip(
    precision.items(), ("#dc2626", "#94a3b8", "#2563eb"), strict=True
):
    ax.plot(ks, values, "o-", color=colour, label=name)
ax.plot(ks, chance, "k:", label="chance")
ax.set(xlabel="k", ylabel="precision@k", title="Held-out words translated", ylim=(0, 1))
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# How many dictionary pairs does the rotation need? Compare it with the
# unconstrained least-squares map for 20, 40 and 90 pairs.
#
# A worked solution is in :doc:`/exercises/tokens`.
