r"""
2003 -- Words and pictures as translation (Barnard et al.)
==========================================================

An image is a "sentence" of region tokens (*blobs*, k-means clusters of patch colour and
fill) and its caption is a sentence in another language. IBM Model 1's EM learns a
translation table :math:`t(w \mid b)` from image-caption pairs with no region-level
labels, and annotating a new image means summing the table rows of its blobs.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets as ds
from generativeaikit.multimodal import (
    CAPTION_WORDS,
    annotate,
    content_words,
    ibm_model1,
    image_text,
    segment_blobs,
    word_counts,
)
from generativeaikit.multimodal.visualizers.plots import plot_curves, plot_similarity

train, test = image_text(600, seed=0), image_text(300, seed=1)
# Blobs are clustered without captions, over every image; EM sees only training captions.
b = segment_blobs(np.concatenate([train.images, test.images]), k=12, seed=0)
bags = b.bags
lex = ibm_model1(bags[:600], word_counts(train), iterations=25)

colour = annotate(lex, bags[600:], "colour")
acc = float((colour == test.colour).mean())
print(f"colour named correctly on new images: {acc:.2f} (chance {1 / 6:.2f})")
assert acc > 0.8
assert np.all(np.diff(lex.log_likelihood) > -1e-9)  # EM never lowers the likelihood

words = content_words("colour")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5))
plot_similarity(
    lex.table[:-1][:, words],
    rows=[f"blob {i}" for i in range(12)],
    cols=[CAPTION_WORDS[w] for w in words],
    ax=ax1,
)
ax1.set_xlabel("colour word")
ax1.set_ylabel("blob")
ax1.set_title("translation table t(word | blob)")
plot_curves({"EM": lex.log_likelihood}, ylabel="log-likelihood", ax=ax2)
ax2.set_xlabel("iteration")
fig.tight_layout()
assert len(ds.COLOURS) == len(words)
plt.show()

# %%
# Exercise
# --------
# Annotate the shape word instead of the colour, and explain why it is harder for a
# bag of 2x2 colour-and-fill blobs. See :doc:`/exercises/multimodal`.
