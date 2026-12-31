r"""
2023 -- Object hallucination: polling a model about things that are not there
=============================================================================

Vision-language models describe forks beside plates where there is no fork. Rohrbach et al.
(2018) measured it in captions; POPE (Li et al., 2023) made it a poll of yes/no questions,
"is there a fork in the image?", half of them about absent objects. The absent objects are
drawn at random, by popularity, or adversarially: those that usually accompany what the
image does show. Here the images are noisy icons, and plates nearly always come with forks.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.multimodal import (
    ObjectPoller,
    object_scenes,
    poll_scores,
    pope_questions,
    train_poller,
)
from generativeaikit.multimodal.systems.hallucination import OBJECTS

test = object_scenes(2000, together=0.95, seed=1)
polls = {s: pope_questions(test, s, per_image=1) for s in ("random", "popular", "adversarial")}
rates, invented = {}, {}
for name, together in (("companions usually together", 0.95), ("companions independent", 0.5)):
    model = ObjectPoller(seed=0)
    train_poller(model, object_scenes(8000, together=together, seed=0), steps=800, seed=0)
    with nn.no_grad():
        yes = model(test.images).data > 0
    scores = [poll_scores(yes[i, o], answer) for i, o, answer in polls.values()]
    rates[name] = [s.hallucination_rate for s in scores]
    print(name, "| accuracy", [round(s.accuracy, 3) for s in scores], end=" ")
    print("| hallucinated", np.round(rates[name], 3))
    # an absent object whose companion is there, against one whose companion is absent too
    here, absent = test.present[:, 0::2], ~test.present[:, 1::2]
    said = yes[:, 1::2]
    invented[name] = [said[absent & here].mean(), said[absent & ~here].mean()]
    print(f"  absent object, companion there: {invented[name][0]:.2f}", end=", ")
    print(f"companion absent too: {invented[name][1]:.2f}")
habit, fair = rates.values()
assert habit[2] > 1.5 * habit[0]
a, b = invented.values()
assert a[0] > 5 * a[1] and abs(b[0] - b[1]) < 0.05

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13, 4))
i = int(np.flatnonzero(test.present[:, 0] & ~test.present[:, 1])[0])
ax1.imshow(np.clip(test.images[i], 0, 1))
ax1.set_title("shows: " + ", ".join(OBJECTS[o] for o in np.flatnonzero(test.present[i])))
ax1.axis("off")
for j, name in enumerate(rates):
    ax2.bar(np.arange(3) + 0.4 * j - 0.2, rates[name], 0.38, label=name)
    ax3.bar(np.arange(2) + 0.4 * j - 0.2, invented[name], 0.38, label=name)
ax2.set_xticks(range(3), list(polls))
ax2.set_ylabel("absent objects said to be there")
ax2.set_xlabel("choice of the absent object")
ax2.set_ylim(0, 0.17)
ax2.legend(fontsize=8, title="training images")
ax3.set_xticks(range(2), ["companion there", "companion absent"])
ax3.set_ylabel("absent objects said to be there")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# A model that answers "yes" to everything: what are its recall, accuracy and F1?
# See :doc:`/exercises/multimodal`.
