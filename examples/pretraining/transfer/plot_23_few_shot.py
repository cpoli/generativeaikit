r"""
GPT-3: few-shot learning grows with size (Brown et al., 2020)
=============================================================

GPT-1 was fine-tuned for every task. GPT-3, with 175 billion parameters, was given
the task in its input: a few solved examples :math:`(x_i, y_i)`, then a query.
Nothing is trained; the answer is the most likely continuation,

.. math:: \hat y = \arg\max_y\; p_\theta(y \mid x_1, y_1, \dots, x_k, y_k, x).

Across eight model sizes, accuracy rose with the number of examples :math:`k`, and
it rose faster for the larger models.

A small version: a document applies one of 16 hidden rules to several different
symbols. Each example narrows down which rule it is, and the best possible reader
sets a ceiling. Pretrain models of four sizes on such documents with the plain
next-token loss, then count correct answers after 0 to 5 examples.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt

SYMBOLS, SHOTS, STEPS = 8, 5, 1000

tasks = pt.task_family(16, SYMBOLS, seed=0)
test = pt.few_shot_documents(4000, SHOTS, tasks, seed=99)
print("x1 y1 x2 y2 ...:", test.ids[0])

# %%
# Pretrain four sizes
# -------------------

accuracy = {}
for width in (4, 8, 16, 32):
    model = pt.TinyTransformer(2 * SYMBOLS, width, 2, 2 if width < 16 else 4, 12, seed=0)
    size = sum(p.data.size for p in model.parameters())
    lr = 1e-2 if width < 16 else 5e-3
    opt, rng = nn.AdamW(model.parameters(), lr=lr), np.random.default_rng(0)
    for step in range(STEPS):
        opt.lr = lr * min(1, (step + 1) / 20) * (1 + np.cos(np.pi * step / STEPS)) / 2
        opt.zero_grad()
        ids = pt.few_shot_documents(64, SHOTS, tasks, rng).ids
        pt.objective_loss(model, pt.causal_lm(ids)).backward()
        opt.step()
    accuracy[size] = pt.few_shot_accuracy(model, test)
    print(f"{size:6,d} parameters:", accuracy[size].round(2))
ceiling = pt.few_shot_ceiling(test, tasks)
print("   best reader  :", ceiling.round(2))

# Without examples all sizes are equal. With five, every larger model is better.
five = [a[-1] for a in accuracy.values()]
assert all(a < b for a, b in zip(five[:-1], five[1:], strict=True))
assert five[-1] > accuracy[max(accuracy)][0] + 0.3
assert ceiling[-1] > 0.95

fig, ax = plt.subplots(figsize=(6.5, 3.8))
colors = plt.cm.Blues(np.linspace(0.35, 1, len(accuracy)))
for (size, a), color in zip(accuracy.items(), colors, strict=True):
    ax.plot(a, "o-", color=color, label=f"{size:,} parameters")
ax.plot(ceiling, "k--", label="best possible reader")
ax.axhline(1 / SYMBOLS, color="0.5", ls=":", lw=1, label="guessing")
ax.set(xlabel="solved examples in the input", ylabel="accuracy", ylim=(0, 1.03))
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Is the model learning a new task, or recognizing an old one? Test the best
# possible reader of these 16 rules on documents drawn from 16 *other* rules.
# What does that say about a model pretrained on this family?
#
# A worked solution is in :doc:`/exercises/pretraining`.
