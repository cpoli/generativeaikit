r"""
2020 -- wav2vec 2.0: learning speech from unlabelled audio
==========================================================

Recordings are plentiful and transcripts are not. wav2vec 2.0 (Baevski et al., 2020) hides
stretches of the sound and asks a Transformer to pick, for each hidden frame, its true
quantized content among distractors from the same utterance. Afterwards the network is
frozen here, and a linear readout of the symbols is fitted on a few labelled utterances.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.multimodal import (
    Wav2Vec,
    pretrain_wav2vec,
    readout_error,
    tone_speech,
)
from generativeaikit.multimodal.visualizers.plots import plot_curves

unlabelled = tone_speech(2000, noise=0.6, seed=10)
labelled = tone_speech(300, noise=0.6, seed=20)
test = tone_speech(300, noise=0.6, seed=1)

pretrained, untrained = Wav2Vec(seed=0), Wav2Vec(seed=0)
run = pretrain_wav2vec(pretrained, unlabelled.features, steps=600, seed=0)

sizes = (10, 30, 100, 300)
errors = {"pre-trained": [], "untrained network": [], "raw spectrum": []}
for n in sizes:
    few = type(labelled)(
        labelled.waves[:n], labelled.features[:n], labelled.labels[:n], labelled.alignment[:n]
    )
    for name, model in zip(errors, (pretrained, untrained, None), strict=True):
        errors[name].append(readout_error(model, few, test))
for name, e in errors.items():
    print(f"{name:18s} wrong frames with {sizes} utterances: {np.round(e, 2)}")
assert errors["pre-trained"][0] < min(errors["untrained network"][0], errors["raw spectrum"][0])
assert errors["pre-trained"][0] < errors["raw spectrum"][-1]

# The codebook was learned without labels. Which symbols does each entry stand for?
with nn.no_grad():
    codes = np.argmax(pretrained.quantize(pretrained.encode(test.features))[1].data, axis=-1)
table = np.zeros((codes.max() + 1, 6))
np.add.at(table, (codes.ravel(), test.alignment.ravel()), 1)
purity = float(table.max(axis=1).sum() / table.sum())
always = float(table.sum(axis=0).max() / table.sum())
print(f"frames that match the main symbol of their code: {purity:.2f}, one code: {always:.2f}")
assert purity > always + 0.15

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12, 4))
plot_curves({"pre-training": run.losses}, smooth=20, ax=ax1)
for name, e in errors.items():
    ax2.semilogx(sizes, e, "o-", label=name)
ax2.set_xticks(sizes, [str(n) for n in sizes])
ax2.minorticks_off()
ax2.set_xlabel("labelled utterances")
ax2.set_ylabel("frame error rate")
ax2.set_ylim(0, None)
ax2.legend(fontsize=8)
used = table[table.sum(axis=1) > 0]
share = used / used.sum(axis=1, keepdims=True)
order = np.lexsort((-share.max(axis=1), share.argmax(axis=1)))
ax3.imshow(share[order], aspect="auto", cmap="Blues", vmin=0, vmax=1)
ax3.set_xticks(range(6), ["silence", "1", "2", "3", "4", "5"])
ax3.set_xlabel("true symbol")
ax3.set_ylabel("learned code")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# The untrained network sees the same frames. Is a wider window of raw spectrum a fairer
# baseline?
# See :doc:`/exercises/multimodal`.
