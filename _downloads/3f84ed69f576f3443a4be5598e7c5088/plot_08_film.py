r"""
2017 -- FiLM: feature-wise linear modulation
============================================

FiLM (Perez et al., 2017) lets a question steer a vision network by scaling and
shifting every feature map: a question encoder predicts :math:`(\gamma, \beta)` per
layer and channel, and the layer computes

.. math::

   \mathrm{FiLM}(F_c) = \gamma_c F_c + \beta_c.

Here a GRU reads yes/no questions about the shapes ("red?", "top left?") and FiLM
modulates a two-layer CNN. It is compared with joining the question to the pooled image
features only at the end, and with a question-blind network.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.multimodal import (
    CONDITIONINGS,
    FiLMNet,
    image_text,
    make_questions,
    train_vqa,
    vqa_accuracy,
)
from generativeaikit.multimodal.visualizers.plots import plot_curves

data, test = image_text(1500, seed=0), image_text(300, seed=1)
qs, qt = make_questions(data, per_image=2, seed=0), make_questions(test, per_image=2, seed=1)
acc, curves = {}, {}
for c in CONDITIONINGS:
    model = FiLMNet(channels=16, hidden=16, conditioning=c, seed=0)
    curves[c] = train_vqa(model, data, qs, steps=800, batch=32, lr=5e-3, seed=0).losses
    acc[c] = vqa_accuracy(model, test, qt)
    print(
        f"{c:7s} {model.num_parameters()} parameters; accuracy {acc[c][0]:.2f} "
        "(shape, colour, size, position: " + ", ".join(f"{a:.2f}" for a in acc[c][1:]) + ")"
    )
assert acc["film"][0] > 0.85 > acc["concat"][0] > 0.6 > acc["none"][0]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))
kinds = ["shape", "colour", "size", "position"]
w = 0.27
for i, c in enumerate(CONDITIONINGS):
    ax1.bar(np.arange(4) + (i - 1) * w, acc[c][1:], w, label=c)
ax1.set_xticks(range(4), kinds)
ax1.set_ylabel("yes/no accuracy")
ax1.legend()
plot_curves(curves, smooth=25, ax=ax2)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Modulate only the last conv layer. Which question kinds suffer?
# See :doc:`/exercises/multimodal`.
