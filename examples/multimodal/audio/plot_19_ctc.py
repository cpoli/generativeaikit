r"""
2006 -- CTC: speech recognition without aligned labels
======================================================

A recording comes with a transcript, not with the time of each sound. Connectionist temporal
classification (Graves et al., 2006) adds a *blank* symbol and lets the network write one
symbol per frame; merging repeats and dropping blanks gives the transcript. The loss sums
the probability of every frame-by-frame path that collapses to the right one, so no
alignment is needed.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.multimodal import (
    CTCNet,
    ctc_posterior,
    label_error_rate,
    tone_speech,
    train_ctc,
    transcribe,
    uniform_alignment,
)

data, test = tone_speech(600, seed=0), tone_speech(200, seed=1)
targets = {
    "CTC, transcript only": None,
    "guessed timing": uniform_alignment(data.labels, 40),
    "true timing": data.alignment,
}
models, errors = {}, {}
for name, alignment in targets.items():
    models[name] = CTCNet(seed=0)
    train_ctc(models[name], data, alignment, steps=300, seed=0)
    errors[name] = label_error_rate(transcribe(models[name], test.features), test.labels)
    print(f"{name:22s} label error rate {errors[name]:.3f}")
assert errors["CTC, transcript only"] < 0.05
assert errors["true timing"] > 0.08 and errors["guessed timing"] > 1

ctc = models["CTC, transcript only"]
with nn.no_grad():
    logits = ctc(test.features)
blank = float(np.mean(np.argmax(logits.data, axis=-1) == 0))
print(f"blank on {blank:.0%} of the frames; {np.mean(test.alignment == 0):.0%} are silent")

twice = (test.labels[:, 1:] == test.labels[:, :-1]) & (test.labels[:, 1:] > 0)
i = int(np.flatnonzero(twice.any(axis=1))[0])
before = ctc_posterior(CTCNet(seed=0)(test.features).data, test.labels)[i]
after = nn.softmax(logits).data[i]
print("transcript:", test.labels[i][test.labels[i] > 0], "read:", transcribe(ctc, test.features)[i])

fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
axes[0].imshow(test.features[i].T, origin="lower", aspect="auto", cmap="magma")
axes[0].set_ylabel("frequency bin")
axes[0].set_title("sound")
for ax, p, title in (
    (axes[1], before, "untrained network, given the transcript"),
    (axes[2], after, "trained network, from the sound alone"),
):
    ax.plot(p[:, 0], color="0.7", label="blank")
    for k in range(1, 6):
        ax.plot(p[:, k], label=f"symbol {k}")
    ax.set_ylabel("probability")
    ax.set_title(title)
axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
axes[2].set_xlabel("frame (10 ms)")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# The network trained on the true timing makes more errors than CTC. Which ones, and why?
# See :doc:`/exercises/multimodal`.
