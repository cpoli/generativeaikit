r"""
Control tasks for probes (Hewitt and Liang, 2019)
=================================================

A probe reads a property off a hidden state with high accuracy. Did the model represent the
property, or did the probe learn it? Hewitt and Liang gave every word type a random label
and trained the same probe on that. Only memorizing words can solve this *control task*, so

.. math::

   \text{selectivity} = \text{accuracy on the property} - \text{accuracy on the control}

says how much of a probe's success is owed to the representation.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    probe_selectivity,
    residual_streams,
    train_word_model,
    word_corpus,
)

# %%
# A language with hidden word classes
# -----------------------------------
# Each of 200 words belongs to one of four classes, and the class of a word mostly decides
# the class of the next. A small transformer trained on next-word prediction never sees the
# classes. We probe its activations before and after its only layer.

model = train_word_model()
train, classes = word_corpus(300, 11)
test, _ = word_corpus(200, 12)
with nn.no_grad():
    streams, test_streams = residual_streams(model, train), residual_streams(model, test)
width = streams.shape[-1]

# %%
# Every probe is perfect, but not equally believable
# --------------------------------------------------
# All probes read the class without error. On the embeddings, a probe with 64 hidden units
# also learns the random labels, so its perfect score proves nothing. The linear probe cannot,
# which makes its score evidence. After the transformer layer the state holds more of the
# context and less of the exact word, and even the large probe memorizes much less.

hidden = [0, 8, 64]
results = {}
for layer in (0, 1):
    for h in hidden:
        r = probe_selectivity(
            streams[layer].reshape(-1, width),
            train.ravel(),
            test_streams[layer].reshape(-1, width),
            test.ravel(),
            classes,
            hidden=h,
        )
        results[layer, h] = r
        print(
            f"layer {layer}, {h:2d} hidden units: property {r.task:.2f}, "
            f"control {r.control:.2f}, selectivity {r.selectivity:.2f}"
        )
assert min(r.task for r in results.values()) > 0.95
assert results[0, 0].selectivity > 0.35
assert results[0, 64].selectivity < 0.1
assert results[1, 64].selectivity > 0.35

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
position = np.arange(len(hidden))
for ax, layer in zip(axes, (0, 1), strict=True):
    ax.bar(position - 0.2, [results[layer, h].task for h in hidden], 0.4, label="word class")
    ax.bar(position + 0.2, [results[layer, h].control for h in hidden], 0.4, label="control")
    ax.axhline(0.25, color="grey", ls="--", label="chance")
    ax.set_xticks(position, ["linear", "8 hidden", "64 hidden"])
    ax.set_title(["embeddings", "after the layer"][layer])
axes[0].set_ylabel("probe accuracy")
axes[0].set_ylim(0, 1.25)
axes[1].legend(loc="upper center", ncols=3, fontsize=9)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Train the probes on 70% of the words and test them on the others. What happens to the
# control task, and to the word classes?
#
# A worked solution is in :doc:`/exercises/interpretability`.
