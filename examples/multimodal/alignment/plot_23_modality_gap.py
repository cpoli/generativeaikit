r"""
2022 -- Modality gap: images and texts stay apart
=================================================

CLIP is said to put images and texts in one space. Liang et al. (2022) looked: the two
occupy separate regions. They traced it to two causes. Each randomly initialized encoder
maps everything into a narrow cone, and two encoders give two cones; then a contrastive
loss with a low temperature has little reason to bring the cones together.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.multimodal import (
    DualEncoder,
    cone_cosine,
    image_text,
    matching_accuracy,
    modality_gap,
    normalize,
    shift_along_gap,
    train_dual_encoder,
)

data, test = image_text(3000, seed=0), image_text(400, seed=1)
group = np.unique(test.tokens, axis=0, return_inverse=True)[1].ravel()


def embed(model):
    x = normalize(model.embed_images(test.pixels)).data
    return x, normalize(model.embed_texts(test.tokens)).data


results = {}
for temperature in (0.2, 0.01):
    model = DualEncoder(192, 32, scale=1 / temperature, seed=0)
    start = embed(model)
    train_dual_encoder(model, data, "clip", steps=400, seed=0)
    results[temperature] = embed(model)
    x, y = results[temperature]
    print(
        f"temperature {temperature}: gap {modality_gap(*start):.2f} -> {modality_gap(x, y):.2f}, "
        f"right caption {matching_accuracy(x, y, group):.2f}"
    )
print(
    f"cosine within the untrained cones: {cone_cosine(start[0]):.2f}, {cone_cosine(start[1]):.2f}"
)
assert modality_gap(*start) > 0.6
assert modality_gap(*results[0.2]) < 0.2 and modality_gap(*results[0.01]) > 0.4

amounts = np.linspace(-1, 1.5, 11)
x, y = results[0.01]
moved = [matching_accuracy(*shift_along_gap(x, y, float(a)), group) for a in amounts]
print("accuracy after moving the two clouds:", np.round(moved, 2))
assert max(moved) - min(moved) > 0.1

fig, axes = plt.subplots(1, 4, figsize=(14, 3.6))
panels = {"untrained": start, "trained, T = 0.2": results[0.2], "trained, T = 0.01": (x, y)}
for ax, (title, (a, b)) in zip(axes, panels.items(), strict=False):
    both = np.concatenate([a, b])
    centred = both - both.mean(axis=0)
    flat = centred @ np.linalg.svd(centred, full_matrices=False)[2][:2].T
    ax.scatter(*flat[:400].T, s=6, label="images")
    ax.scatter(*flat[400:].T, s=6, label="captions")
    ax.set_title(f"{title}\ngap {modality_gap(a, b):.2f}")
    ax.set_aspect("equal", "datalim")
axes[0].legend(fontsize=8, loc="lower center")
axes[3].plot(amounts, moved, "o-")
axes[3].axvline(0, color="0.5", ls=":")
axes[3].set_xlabel("share of the gap closed")
axes[3].set_ylabel("right caption found")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Is the gap a property of the two modalities? Embed the same images with two untrained
# encoders.
# See :doc:`/exercises/multimodal`.
