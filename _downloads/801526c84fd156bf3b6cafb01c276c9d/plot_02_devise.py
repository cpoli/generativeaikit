r"""
2013 -- DeViSE: images in a word-embedding space
================================================

DeViSE (Frome et al., 2013) maps an image into a *fixed* embedding space of label words
and ranks labels with a hinge loss. Because a label is a vector, not an output unit, the
model can name a (colour, shape) label it never saw in training: its vector is built from
words it did see. A softmax classifier can only name the classes it was trained on.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets as ds
from generativeaikit import neural as nn
from generativeaikit.multimodal import HELD_OUT, DeViSE, devise_loss, image_text, label_vectors
from generativeaikit.multimodal.visualizers.plots import plot_curves

data = image_text(1500, seed=0)
test = image_text(500, seed=1)
# Stand-in "word2vec": a fixed random unit vector per colour and shape word.
rng = np.random.default_rng(0)
words = rng.normal(size=(10, 16))
labels = label_vectors(words / np.linalg.norm(words, axis=1, keepdims=True))

idx = np.flatnonzero(data.train)
model = DeViSE(192, 64, 16, seed=0)
opt = nn.Adam(model.parameters(), lr=3e-3)


def loss_fn(m, b):
    return devise_loss(m(data.pixels[b]), labels, data.combination[b], margin=0.2)


r = nn.train(model, lambda g: g.choice(idx, 64), loss_fn, opt, 600, seed=0, log_every=600)

# Zero-shot protocol of the paper: images of unseen labels ranked among the unseen labels.
new = np.array([ds.COLOURS.index(c) * 4 + ds.SHAPES.index(s) for c, s in HELD_OUT])
S = model.scores(test.pixels, labels)
seen = float((S.argmax(axis=1) == test.combination)[test.train].mean())
h = ~test.train
unseen = float((new[S[h][:, new].argmax(axis=1)] == test.combination[h]).mean())
mixed = float((S[h].argmax(axis=1) == test.combination[h]).mean())
print(f"seen labels: {seen:.2f}; zero-shot among the 4 new labels: {unseen:.2f} (chance 0.25)")
print(f"new images ranked among all 24 labels: {mixed:.2f}; trained labels pull them away")
assert seen > 0.8 and unseen > 0.75

fig, ax = plt.subplots(figsize=(5, 3.5))
plot_curves({"hinge rank loss": r.losses}, smooth=20, ax=ax)
ax.set_title(f"zero-shot accuracy on held-out combinations: {unseen:.2f}")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Replace the random word vectors by one-hot vectors (``np.eye(10)``). Does zero-shot
# accuracy change? See :doc:`/exercises/multimodal`.
