r"""
Linear classifier probes (Alain and Bengio, 2016)
=================================================

A probe asks what a layer makes *linearly* available. Freeze the network, read the
activations :math:`h_\ell(x)` at layer :math:`\ell` and fit a softmax regression to a
property :math:`y` of the input:

.. math::

   p(y \mid x) = \operatorname{softmax}\bigl(W h_\ell(x) + b\bigr).

High held-out accuracy says the property can be read off with one linear map. It
does not say the network *uses* it: that needs an intervention (see the steering and
patching examples).

The network is the bundled shape classifier, a ReLU MLP :math:`192 \to 32 \to 4`
trained only on the shape of 8x8 images. Two properties are probed at the pixels and
at the hidden layer: the shape it was trained on and the colour it was not.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.interpretability import probe_accuracy, shape_images, train_probe
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.utils.models import mlp_hidden
from generativeaikit.interpretability.visualizers import plot_bars

model = unpack(checkpoint("image"), "model")
x, shape, colour = shape_images(1200, seed=11)
hidden = mlp_hidden(model, x, 1)
train, test = slice(0, 800), slice(800, None)
print("hidden", hidden.shape, f"fraction active {np.mean(hidden > 0):.2f}")

# %%
# Four probes
# -----------
# Each probe is fit on 800 images and scored on 400 others.

accuracy = {}
for layer, features in [("pixels", x), ("hidden", hidden)]:
    for name, labels, k in [("shape", shape, 4), ("colour", colour, 6)]:
        probe = train_probe(features[train], labels[train], k, steps=300, lr=0.1)
        accuracy[f"{name} @ {layer}"] = probe_accuracy(probe, features[test], labels[test])
print({k: round(v, 3) for k, v in accuracy.items()})

# %%
# Colour is linear in the pixels (a pixel's RGB *is* its colour), shape is not: a
# circle and a square differ in which pixels are on, not in any one linear
# direction. Training on shape reverses this. The hidden layer makes the shape
# perfectly linear and keeps the colour only partly, because nothing asked it to.

assert accuracy["colour @ pixels"] > accuracy["shape @ pixels"]
assert accuracy["shape @ hidden"] > accuracy["shape @ pixels"]
assert accuracy["shape @ hidden"] > 0.99
assert accuracy["colour @ hidden"] < accuracy["colour @ pixels"]

# %%
# Control: shuffled labels
# ------------------------
# A probe that is too expressive can fit anything. Hewitt and Liang (2019) suggest a
# control task: the same probe on labels unrelated to the input should stay at
# chance (one in four for shape).

rng = np.random.default_rng(0)
shuffled = rng.permutation(shape)
probe = train_probe(hidden[train], shuffled[train], 4, steps=300, lr=0.1)
control = probe_accuracy(probe, hidden[test], shuffled[test])
print(f"control accuracy {control:.3f}")
assert control < 0.4

fig, ax = plt.subplots(figsize=(7, 3.5))
plot_bars(np.array([*accuracy.values(), control]), [*accuracy, "control"], ax)
ax.set_ylabel("held-out accuracy")
ax.set_ylim(0, 1.05)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Probe the logits (layer 2, ``model(x)`` itself) for colour. Is colour more or less
# linearly available there than at the hidden layer, and why?
#
# A worked solution is in :doc:`/exercises/interpretability`.
