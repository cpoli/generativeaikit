r"""
DistilBERT (2019)
=================

Sanh et al. distilled a pretrained language model once, before any task was known, so that the
small model could be fine-tuned like the large one. The student is the teacher with half the
layers, and *starts from the teacher's own weights*: every second layer, the embeddings and the
output layer. It then trains on

.. math::

   \mathcal L = \alpha\,T^2\,\mathrm{KL}(p_T \,\|\, q_T) + (1 - \alpha)\,\mathrm{CE}(y, q_1)
   \;+\; \text{a term aligning the hidden states.}

They report a model 40% smaller and 60% faster that keeps 97% of BERT's language understanding.
Do the same to the two-layer TinyGPT, without the hidden-state term, and separate the two
ingredients: the inherited weights and the teacher's soft targets.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn
from generativeaikit.efficiency.visualizers import plots

teacher = ef.load_gpt()
train, val = ef.corpus("train"), ef.corpus("val")
c = teacher.config
base = ef.perplexity(teacher, val)

starts = {
    "first layer": lambda: ef.keep_layers(teacher, [0]),
    "second layer": lambda: ef.keep_layers(teacher, [1]),
    "random": lambda: nn.TinyGPT(c.vocab, c.d_model, 1, c.n_heads, c.context, seed=0),
}
size = starts["first layer"]().num_parameters()
print(f"teacher {teacher.num_parameters()}, student {size} parameters")
assert 0.40 < 1 - size / teacher.num_parameters() < 0.45

# %%
# Train each student with and without the teacher
# -----------------------------------------------
# The steps, batches and learning rates are the same for all.

CHECK = 75


def distil(student: nn.TinyGPT, alpha: float, steps: int = 300) -> list[float]:
    """Perplexity at the start and every ``CHECK`` steps."""
    opt = nn.AdamW(student.parameters(), lr=3e-3, weight_decay=0.0)
    rng = np.random.default_rng(0)
    curve = [ef.perplexity(student, val)]
    for k in range(steps):
        opt.lr = 1.5e-3 * (1 + np.cos(np.pi * k / steps))
        i = rng.integers(0, train.size - c.context - 1, 32)[:, None] + np.arange(c.context)
        opt.zero_grad()
        z, y = student(train[i]).reshape(-1, c.vocab), train[i + 1].reshape(-1)
        if alpha:
            with nn.no_grad():
                target = teacher(train[i]).data.reshape(-1, c.vocab)
            loss = ef.distillation_loss(z, target, temperature=2.0, alpha=alpha, targets=y)
        else:
            loss = nn.cross_entropy(z, y)
        loss.backward()
        opt.step()
        if (k + 1) % CHECK == 0:
            curve.append(ef.perplexity(student, val))
    return curve


soft = {name: distil(make(), alpha=0.5) for name, make in starts.items()}
hard = {name: distil(make(), alpha=0.0) for name, make in starts.items()}
for name in starts:
    print(
        f"{name:12s} start {soft[name][0]:6.1f}, with the teacher {soft[name][-1]:5.2f},"
        f" without {hard[name][-1]:5.2f} (teacher {base:.2f})"
    )
assert soft["first layer"][-1] < 1.2 * base
assert soft["first layer"][-1] < soft["second layer"][-1] < soft["random"][-1]

# %%
# Which ingredient matters
# ------------------------
# Here it is mostly the inheritance. The first layer alone is already a fair language model,
# and after training it stays ahead of a student that started from random weights. The teacher's
# soft targets change much less. This teacher is small and the training text is the one it saw;
# DistilBERT's students had far more to learn from a far better teacher.

inherit = hard["random"][-1] - hard["first layer"][-1]
targets = hard["first layer"][-1] - soft["first layer"][-1]
print(f"gain from inheriting {inherit:.2f}, from soft targets {targets:.2f}")
assert inherit > 3 * abs(targets)

# %%
# An independent check
# --------------------
# Before training, the student that keeps the first layer must compute exactly the teacher's
# forward pass with the second block skipped.

x = val[None, :32]
skip = ef.copy_model(teacher)
skip.blocks[1].attn.proj.weight.data[...] = 0  # a residual block that adds nothing
skip.blocks[1].attn.proj.bias.data[...] = 0
skip.blocks[1].mlp.layers[-1].weight.data[...] = 0
skip.blocks[1].mlp.layers[-1].bias.data[...] = 0
assert np.allclose(starts["first layer"]()(x).data, skip(x).data, rtol=1e-6, atol=1e-9)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
steps = CHECK * np.arange(len(soft["random"]))
plots.plot_sweep(steps, soft, baseline=base, xlabel="training steps", log=True, ax=ax1)
ax1.set_title("One-layer students, by initial weights")
pos = np.arange(len(starts))
ax2.bar(pos - 0.2, [hard[n][-1] for n in starts], 0.4, label="corpus only")
ax2.bar(pos + 0.2, [soft[n][-1] for n in starts], 0.4, label="with the teacher")
ax2.axhline(base, color="0.5", linestyle="--", label="teacher")
ax2.set_xticks(pos, list(starts))
ax2.set_ylabel("perplexity after training")
ax2.set_ylim(0, 1.35 * hard["random"][-1])
ax2.legend(loc="upper left", ncols=3, fontsize="small")
ax2.set_title("What the teacher's targets add")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# BERT-base has 12 layers of width 768 (hidden layer 3072), a vocabulary of 30522 and 512
# positions. Halving the layers removes half of the layers' parameters. Why is the model only
# 40% smaller?
#
# A worked solution is in :doc:`/exercises/efficiency`.
