r"""
2021 -- CLIP: contrastive image-text pretraining
================================================

CLIP (Radford et al., 2021) trains an image encoder and a text encoder so that, in a
batch of :math:`B` pairs, each image's most similar caption is its own: a symmetric
softmax cross-entropy over the :math:`B \times B` cosine similarity matrix. Retrieval is
then a nearest-neighbour search, and it carries over to (colour, shape) combinations
that were never paired in training.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.multimodal import (
    DualEncoder,
    image_text,
    normalize,
    retrieval_accuracy,
    train_dual_encoder,
)
from generativeaikit.multimodal.visualizers.plots import plot_curves, plot_similarity

data = image_text(1500, seed=0)
test = image_text(600, seed=1)
model = DualEncoder(192, 16, hidden=64, scale=10.0, seed=0)
before = retrieval_accuracy(model, test, ~test.train)
r = train_dual_encoder(model, data, "clip", steps=600, batch=32, lr=3e-3, seed=0)
seen = retrieval_accuracy(model, test, test.train)
held = retrieval_accuracy(model, test, ~test.train)
print(f"caption retrieval (24 candidates): seen {seen:.2f}, held-out {held:.2f}")
assert held > 0.5 and held > before + 0.3

first = np.unique(test.combination, return_index=True)[1][:8]
img = normalize(model.embed_images(test.pixels[first])).data
txt = normalize(model.embed_texts(test.tokens[first])).data
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
names = [" ".join(test.captions[i].split()[2:4]) for i in first]
plot_similarity(img @ txt.T, rows=names, cols=names, ax=ax1)
ax1.set_title("cosine similarity")
plot_curves({"CLIP loss": r.losses}, smooth=20, ax=ax2)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Train with ``batch=4``. Why does a contrastive loss want large batches?
# See :doc:`/exercises/multimodal`.
