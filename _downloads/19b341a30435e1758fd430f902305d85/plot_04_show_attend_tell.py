r"""
2015 -- Show, Attend and Tell: attention over image regions
===========================================================

Xu et al. (2015) keep a grid of region vectors :math:`a_i` instead of one image vector.
Before each word the LSTM scores every region, :math:`e_{ti} = w^\top \tanh(W_a a_i +
W_h h_{t-1})`, and reads the context :math:`z_t = \sum_i \alpha_{ti} a_i` with
:math:`\alpha_t = \mathrm{softmax}(e_t)`. The weights show where the model looks: when
it is about to name the colour, almost all of them sit on the shape.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.multimodal import (
    CAPTION_WORDS,
    ShowAttendTell,
    attribute_scores,
    image_text,
    train_captioner,
)
from generativeaikit.multimodal.visualizers.plots import plot_image_grid

data = image_text(2000, seed=0)
test = image_text(300, seed=1)
model = ShowAttendTell(patch=2, annot=16, embed=16, hidden=32, seed=0)
r = train_captioner(model, data, steps=2000, batch=32, lr=1e-2, seed=0)
scores = attribute_scores(model.caption(test.images), test)
print(f"{model.num_parameters()} parameters; {scores}")
assert scores.shape > 0.9 and scores.colour > 0.9

model(test.images, test.tokens[:, :-1])  # teacher-forced pass records the weights
alphas = model.alphas  # (n, steps, 16 regions)
cells = test.images.max(axis=-1).reshape(300, 4, 2, 4, 2).max(axis=(2, 4)).reshape(300, 16)
foreground = cells > 0.1
on_shape = (alphas * foreground[:, None]).sum(axis=2).mean(axis=0)
words = [CAPTION_WORDS[i] for i in test.tokens[0, 1:]]
for word, mass in zip(words, on_shape, strict=True):
    print(f"  attention on the shape when predicting {word!r:9s}: {mass:.2f}")
print(f"uniform attention would put {foreground.mean():.2f} there")
assert on_shape[2] > 0.9 > foreground.mean() + 0.2  # step 2 predicts the colour

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
plot_image_grid(test.images[:4], cols=4, ax=ax1)
ax1.set_title("images")
maps = alphas[:4, 2].reshape(4, 4, 4)
plot_image_grid(
    np.kron(maps / maps.max(axis=(1, 2), keepdims=True), np.ones((2, 2))), cols=4, ax=ax2
)
ax2.set_title("attention before the colour word")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Use ``patch=4`` (four regions). How do the scores and the attention maps change?
# See :doc:`/exercises/multimodal`.
