r"""
2015 -- Show and Tell: an image vector starts the language model
================================================================

Vinyals et al. (2015) encode the image once with a CNN, feed that vector to an LSTM as
its first input, then train the LSTM to maximise :math:`\sum_t \log p(S_t \mid I, S_{<t})`
over the caption words. Here a linear image encoder stands in for the CNN; the
captions follow a fixed grammar, so each generated caption is scored attribute by
attribute.
"""

# %%
import matplotlib.pyplot as plt

from generativeaikit.multimodal import ShowAndTell, attribute_scores, image_text, train_captioner
from generativeaikit.multimodal.visualizers.plots import plot_attribute_scores, plot_image_grid

data = image_text(2000, seed=0)
test = image_text(300, seed=1)
model = ShowAndTell(192, embed=16, hidden=32, seed=0)
untrained = attribute_scores(model.caption(test.images), test)
r = train_captioner(model, data, steps=1500, batch=32, lr=1e-2, seed=0)
captions = model.caption(test.images)
scores = attribute_scores(captions, test)
print(f"{model.num_parameters()} parameters; final loss {r.losses[-1]:.3f}")
print(f"untrained exact {untrained.exact:.2f}; trained {scores}")
for want, got in zip(test.captions[:4], captions[:4], strict=True):
    print(f"  true: {want:38s} generated: {got}")
assert scores.colour > 0.9 and scores.shape > 0.9 and scores.exact > 0.6

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
plot_image_grid(test.images[:8], cols=4, titles=[c.split()[3] for c in captions[:8]], ax=ax1)
plot_attribute_scores({"untrained": untrained, "Show and Tell": scores}, ax=ax2)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Feed the image vector at every step instead of only the first. Does position improve?
# See :doc:`/exercises/multimodal`.
