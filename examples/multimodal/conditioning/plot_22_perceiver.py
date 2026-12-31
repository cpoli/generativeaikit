r"""
2021 -- Perceiver: one small set of latents reads any input
===========================================================

A Transformer over pixels compares every pixel with every other. The Perceiver (Jaegle et
al., 2021) lets a few latent vectors read the input by cross-attention and does its
thinking among the latents, so the cost grows linearly with the input. Nothing in it is
specific to images: pixels and sound frames are elements of one array, each tagged with its
position and modality. Here the class is a (shape, tone) pair, so neither input is enough.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets as ds
from generativeaikit import neural as nn
from generativeaikit.multimodal import (
    Perceiver,
    attention_pairs,
    audio_elements,
    image_elements,
    image_text,
    perceiver_accuracy,
    train_perceiver,
)


def pairs(n, seed):
    images = image_text(n, seed=seed)
    tone = np.random.default_rng(seed + 100).integers(0, 4, n)
    freqs = np.array([500.0, 900.0, 1300.0, 1700.0])[tone]
    waves = ds.tones(freqs, seconds=0.1, noise=0.3, seed=seed + 200).waves
    return image_elements(images.images), audio_elements(waves), 4 * images.shape + tone


image, sound, label = pairs(3000, 0)
test_image, test_sound, test_label = pairs(600, 1)
inputs = {
    "image": (image, test_image),
    "sound": (sound, test_sound),
    "both": (np.concatenate([image, sound], 1), np.concatenate([test_image, test_sound], 1)),
}
accuracy = {}
for name, (train, test) in inputs.items():
    model = Perceiver(16, seed=0)
    train_perceiver(model, train, label, steps=400, seed=0)
    accuracy[name] = perceiver_accuracy(model, test, test_label)
    print(f"{name:6s} {train.shape[1]:3d} elements, accuracy {accuracy[name]:.2f}")
assert accuracy["both"] > 0.75 and max(accuracy["image"], accuracy["sound"]) < 0.4

order = np.random.default_rng(0).permutation(test.shape[1])
with nn.no_grad():
    change = np.abs(model(test[:, order]).data - model(test).data).max()
    model(test[:200])
print(f"shuffling the elements changes the output by at most {change:.0e}")
assert change < 1e-10
full, latent = attention_pairs(224 * 224), attention_pairs(224 * 224, 512)
print(f"224 x 224 pixels, 4 layers: {full:.1e} pairs, with 512 latents {latent:.1e}")
assert full > 90 * latent

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
ax1.bar(list(accuracy), list(accuracy.values()), color="tab:blue")
ax1.axhline(1 / 16, color="0.5", ls="--", label="chance")
ax1.set_ylabel("accuracy, 16 classes")
ax1.set_ylim(0, 1)
ax1.legend()
m = np.logspace(2, 5, 50).astype(int)
ax2.loglog(m, [attention_pairs(int(k)) for k in m], label="Transformer")
ax2.loglog(m, [attention_pairs(int(k), 512) for k in m], label="Perceiver, 512 latents")
ax2.axvline(224 * 224, color="0.5", ls=":")
ax2.text(224 * 210, 3e5, "224 x 224 pixels", rotation=90, ha="right", color="0.4")
ax2.set_xlabel("input elements")
ax2.set_ylabel("attention pairs, 4 layers")
ax2.legend()
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# How many latents does the task need? Try 1, 2 and 16.
# See :doc:`/exercises/multimodal`.
