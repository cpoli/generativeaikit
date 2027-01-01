r"""
Query-key normalization (Henry et al., 2020; Dehghani et al., 2023)
===================================================================

Nothing bounds a dot product :math:`q^\top k`: when training pushes the norms up, softmax
saturates and its gradient vanishes. Henry et al. normalized both vectors and learned one
scale,

.. math::

   \operatorname{softmax}\bigl(g\, \hat q\, \hat k^\top\bigr), \qquad
   \hat q = \frac{q}{\lVert q \rVert}, \quad \hat k = \frac{k}{\lVert k \rVert},

so that no logit exceeds :math:`g`. Dehghani et al. needed the same step (as a layer norm
on queries and keys) to reach a vision transformer of 22 billion parameters: without it
the loss diverged already at 8 billion. It is now common in large models.

Here the same 2-layer model learns the copy task at a normal and at ten times the normal
learning rate.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.attention import (
    QKNormAttention,
    SelfAttention,
    TransformerLM,
    fit_task,
    task_accuracy,
    task_batch,
)

# %%
# Logits and accuracy at two learning rates
# -----------------------------------------
# The largest logit is measured over both layers on held-out sequences, two seeds each.
tokens, mask = task_batch("copy", 300, 8, seed=99)


def largest_logit(model):
    largest = 0.0
    with nn.no_grad():
        h = model.embed(tokens)
        for block in model.blocks:
            q, k, _ = block.attn.project(block.ln1(h), None)
            scores = q.data @ k.data.swapaxes(-1, -2) / np.sqrt(block.attn.head_dim)
            largest = max(largest, float(np.abs(scores).max()))
            h = block(h)
    return largest


rates = (3e-3, 3e-2)
logit, accuracy = {}, {}
for name, attention in (("standard", SelfAttention), ("QK-norm", QKNormAttention)):
    for lr in rates:
        runs = []
        for seed in (0, 1):
            model = TransformerLM(18, 32, 2, 4, 64, seed, attention=attention)
            fit_task(model, "copy", 8, steps=400, seed=seed, lr=lr)
            runs.append((largest_logit(model), task_accuracy(model, tokens, mask)))
        logit[name, lr], accuracy[name, lr] = np.mean(runs, axis=0)
        print(
            f"{name:9s} lr {lr}: largest logit {logit[name, lr]:7.1f}, "
            f"accuracy {accuracy[name, lr]:.2f}"
        )
assert accuracy["standard", 3e-3] > 0.98
assert accuracy["QK-norm", 3e-2] > 0.98
assert accuracy["standard", 3e-2] < 0.9
assert logit["standard", 3e-2] > 50 * logit["QK-norm", 3e-2]

# %%
# At the normal rate both models learn. At ten times that rate the standard logits run
# into the hundreds or thousands and the model stops learning, while the normalized ones
# stay near the learned scale :math:`g`.
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
where = np.arange(2)
for shift, name in ((-0.2, "standard"), (0.2, "QK-norm")):
    axes[0].bar(where + shift, [logit[name, lr] for lr in rates], 0.38, label=name)
    axes[1].bar(where + shift, [accuracy[name, lr] for lr in rates], 0.38, label=name)
axes[0].set_yscale("log")
axes[0].set_ylabel("largest attention logit")
axes[0].legend(frameon=False, loc="upper left")
axes[1].set_ylabel("copy accuracy")
axes[1].set_ylim(0, 1.05)
for ax in axes:
    ax.set_xticks(where, [f"learning rate {lr}" for lr in rates])
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# With :math:`n` keys and scale :math:`g`, what is the largest weight a normalized query
# can give one key? See :doc:`/exercises/attention`.
