r"""
2015 -- Visual question answering: does the model look at the image?
====================================================================

Antol et al. (2015) proposed free-form questions about images as a test of understanding.
The first strong results were partly an illusion: most bananas are yellow, so a model can
answer "what colour is the banana?" from the question alone. Goyal et al. (2017) balanced
the data to remove that shortcut. Here every shape has a favourite colour, size and
position, and the same models are graded where the habit holds, is absent, or has changed.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.multimodal import (
    VQANet,
    ask_open_questions,
    image_text,
    open_vqa_accuracy,
    question_text,
    train_open_vqa,
)
from generativeaikit.multimodal.systems.vqa import ANSWERS

rng = np.random.default_rng(0)
data, test = image_text(6000, seed=0), image_text(3000, seed=1)
x = data.pixels + 0.6 * rng.normal(size=data.pixels.shape)
tx = test.pixels + 0.6 * rng.normal(size=test.pixels.shape)

exams = {
    "same habits": ask_open_questions(test, 2000, bias=0.8, seed=5),
    "balanced": ask_open_questions(test, 2000, bias=0.0, seed=5),
    "new habits": ask_open_questions(test, 2000, bias=0.8, shift=1, seed=5),
}
habits = ask_open_questions(data, 8000, bias=0.8, seed=1)
balanced = ask_open_questions(data, 8000, bias=0.0, seed=1)
for i in range(3):
    print(question_text(habits, i), ANSWERS[habits.answer[i]])

runs = {
    "question only": (habits, False),
    "question and image": (habits, True),
    "same, balanced training": (balanced, True),
}
scores = {}
for name, (questions, look) in runs.items():
    model = VQANet(look=look, seed=0)
    train_open_vqa(model, x, questions, steps=800, seed=0)
    scores[name] = [open_vqa_accuracy(model, tx, q) for q in exams.values()]
    print(f"{name:24s}", dict(zip(exams, np.round(scores[name], 2), strict=True)))
blind, looks, fair = scores.values()
assert blind[0] > 0.8 and blind[2] < 0.15
assert looks[0] - looks[2] > 0.1
assert abs(fair[0] - fair[2]) < 0.05

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
for j, (name, s) in enumerate(scores.items()):
    ax1.bar(np.arange(3) + 0.27 * (j - 1), s, 0.25, label=name)
ax1.set_xticks(range(3), list(exams))
ax1.set_ylabel("accuracy")
ax1.set_ylim(0, 1.3)
ax1.legend(fontsize=8)
i = int(habits.index[0])
ax2.imshow(np.clip(x[i].reshape(8, 8, 3), 0, 1))
ax2.set_title(f"{question_text(habits, 0)} {ANSWERS[habits.answer[0]]}")
ax2.axis("off")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Remove the pixel noise. Does the model that sees the image still lean on habits?
# See :doc:`/exercises/multimodal`.
