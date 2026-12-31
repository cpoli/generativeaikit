r"""
Sanity checks for saliency maps (Adebayo et al., 2018)
======================================================

A map can look convincing and say nothing about the model. Adebayo and colleagues proposed a
test: replace the trained weights by random ones, layer by layer from the output down. An
explanation of what the network *learned* must change. They measured the rank correlation

.. math::

   \rho\bigl(|M(x; \theta)|, |M(x; \theta_{\mathrm{random}})|\bigr)

between the maps before and after, and found that some popular methods hardly react.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    deconvnet,
    input_gradient,
    integrated_gradients,
    randomize_top_layers,
    rank_correlation,
    shape_images,
)
from generativeaikit.interpretability.visualizers import plot_curves

x_train, y_train, _ = shape_images(2000, seed=0)
model = nn.MLP([192, 64, 64, 64, 4], activation="relu", rng=0)
opt = nn.AdamW(list(model.parameters()), lr=5e-3)
rng = np.random.default_rng(0)
for _ in range(400):
    i = rng.integers(0, len(x_train), 64)
    loss = nn.cross_entropy(model(nn.Tensor(x_train[i])), y_train[i])
    opt.zero_grad()
    loss.backward()
    opt.step()

x, y, _ = shape_images(100, seed=1)
with nn.no_grad():
    accuracy = (model(nn.Tensor(x)).data.argmax(axis=1) == y).mean()
print(f"test accuracy {accuracy:.2f}")
assert accuracy > 0.9

# %%
# Randomizing from the top
# ------------------------
# Each curve is the mean over 100 images and three shuffles. The plain gradient forgets the
# trained map layer by layer. Guided backpropagation reacts more slowly. Gradient times
# input and integrated gradients barely move, even when every weight is random.


def guided(net: nn.MLP, images: np.ndarray, target: np.ndarray) -> np.ndarray:
    return deconvnet(net, images, target, rule="guided")


methods = {
    "gradient": input_gradient,
    "guided backpropagation": guided,
    "gradient x input": lambda n, a, t: a * input_gradient(n, a, t),
    "integrated gradients": lambda n, a, t: integrated_gradients(n, a, t, steps=16),
}
depth = np.arange(5)
curves = {}
for name, method in methods.items():
    original = np.abs(method(model, x, y))
    curves[name] = np.array(
        [
            np.mean(
                [
                    rank_correlation(
                        original, np.abs(method(randomize_top_layers(model, int(n), s), x, y))
                    ).mean()
                    for s in range(3)
                ]
            )
            for n in depth
        ]
    )
    print(f"{name:24s}", curves[name].round(2))
assert abs(curves["gradient"][-1]) < 0.15
assert curves["guided backpropagation"][1] > curves["gradient"][1]
assert min(curves["gradient x input"][-1], curves["integrated gradients"][-1]) > 0.9

# %%
# Why some maps pass unchanged
# ----------------------------
# About four fifths of each image is black, and a map multiplied by the input is zero there
# whatever the weights. On the inked entries alone, gradient times input keeps nothing
# of the original once all weights are random. The high score came from the image, not from
# the network, and a viewer sees the shape either way.

shuffled = randomize_top_layers(model, 4)
before = np.abs(x * input_gradient(model, x, y))
after = np.abs(x * input_gradient(shuffled, x, y))
on_ink = np.mean(
    [
        rank_correlation(a[None, i], b[None, i])[0]
        for a, b, i in zip(before, after, x > 0, strict=True)
    ]
)
print(f"gradient x input, all weights random, inked entries only: {on_ink:.2f}")
assert abs(on_ink) < 0.25

fig = plt.figure(figsize=(10, 4.4), layout="constrained")
left, right = fig.subfigures(1, 2, width_ratios=[1.2, 1])
ax = plot_curves(
    depth, curves, ax=left.subplots(), xlabel="layers randomized", ylabel="rank correlation"
)
ax.set_xticks(depth)
ax.lines[-1].set_linestyle("--")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncols=2, fontsize=8)
grid = right.subplots(2, 2)
for row, name in zip(grid, ("gradient", "gradient x input"), strict=True):
    for ax, net, title in zip(row, (model, shuffled), ("trained", "random"), strict=True):
        ax.imshow(np.abs(methods[name](net, x[:1], y[:1])).reshape(8, 8, 3).sum(axis=2))
        ax.set(title=f"{name}, {title}", xticks=[], yticks=[])
        ax.title.set_fontsize(9)

plt.show()

# %%
# Exercise
# --------
# Run the test on :func:`~generativeaikit.interpretability.lrp` with the ``"zplus"`` rule,
# on the inked entries only. Randomize the output layer, then every layer.
#
# A worked solution is in :doc:`/exercises/interpretability`.
