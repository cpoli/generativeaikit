r"""
ELMo: contextual word vectors (2018)
====================================

One vector per word cannot tell a river bank from a savings bank. Matthew
Peters and colleagues read the sentence with two LSTM language models, one in
each direction, and used their states as the word's vector, mixed over the
layers with weights that each task learns,

.. math::

   \mathrm{ELMo}_t = \gamma \sum_j s_j\,
   [\overrightarrow{h}_{t,j};\, \overleftarrow{h}_{t,j}].

Train a small bidirectional language model on unlabelled sentences about
*bank*, then ask a linear classifier for the meaning.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

tk = generativeaikit.tokens

# %%
# Sentences about two kinds of bank
# ---------------------------------
# In the unlabelled training text, both sides of *bank* carry a clue. In the
# test sentences only one side does, chosen at random.

cues = [["loan", "cash", "teller", "deposit"], ["river", "water", "reeds", "fishing"]]
fillers = ["the", "a", "near", "by", "with", "old"]
words = ["bank", *cues[0], *cues[1], *fillers]
rng = np.random.default_rng(0)


def sentence(sense, left, right):
    """Seven word ids with *bank* in the middle and a clue on the chosen sides."""
    f = rng.choice(fillers, 4)
    a, b = (rng.choice(cues[sense] if on else fillers) for on in (left, right))
    return [words.index(w) for w in (f[0], a, f[1], "bank", f[2], b, f[3])]


def labelled(n):
    """Sentences with one clue, their senses, and the side of the clue."""
    sense, side = np.arange(n) % 2, rng.integers(2, size=n)
    ids = [sentence(k, s == 0, s == 1) for k, s in zip(sense, side, strict=True)]
    return np.array(ids), sense, side


text = np.array([sentence(i % 2, True, True) for i in range(1000)])
lm, losses = tk.train_bilm(text, len(words), dim=16, steps=300)
print(" ".join(words[i] for i in text[0]), "| loss", losses[0].round(2), "->", losses[-1].round(2))

# %%
# What each vector knows
# ----------------------

train, y_train, _ = labelled(200)
test, y_test, side = labelled(400)
A, B = lm.layers(train)[:, :, 3], lm.layers(test)[:, :, 3]
views = {
    "static": (A[0], B[0]),
    "forward": (A[1][:, :16], B[1][:, :16]),
    "backward": (A[1][:, 16:], B[1][:, 16:]),
    "both": (A[1], B[1]),
}


def probe(X, Z):
    """Least-squares classifier fitted on X, correctness on Z."""
    X, Z = (np.column_stack([M, np.ones(len(M))]) for M in (X, Z))
    w = np.linalg.lstsq(X, 2.0 * y_train - 1, rcond=None)[0]
    return (Z @ w > 0) == y_test


acc = {}
for name, (X, Z) in views.items():
    hit = probe(X, Z)
    acc[name] = [hit[side == s].mean() for s in (0, 1)] + [hit.mean()]
    print(
        f"{name:9s} clue left {acc[name][0]:.2f}, right {acc[name][1]:.2f}, all {acc[name][2]:.2f}"
    )
assert acc["static"][2] < 0.6
assert acc["forward"][0] > 0.95 and acc["forward"][1] < 0.65
assert acc["backward"][1] > 0.95 and acc["backward"][0] < 0.65
assert acc["both"][2] > 0.95

fig, ax = plt.subplots(figsize=(6.5, 3.6))
x = np.arange(4)
ax.bar(x - 0.2, [a[0] for a in acc.values()], 0.38, color="#2563eb", label="clue on the left")
ax.bar(x + 0.2, [a[1] for a in acc.values()], 0.38, color="#94a3b8", label="clue on the right")
ax.axhline(0.5, color="#dc2626", lw=1, ls="--", label="chance")
ax.set_xticks(x, list(acc))
ax.set(ylabel="accuracy", ylim=(0, 1.35), title="Which bank? Classified from its vector")
ax.legend(ncols=3, fontsize=8)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Mix the two layers with :func:`~generativeaikit.tokens.scalar_mix`. What do
# the weights (4, 0), (0, 0) and (0, 4) do to the probe?
#
# A worked solution is in :doc:`/exercises/tokens`.
