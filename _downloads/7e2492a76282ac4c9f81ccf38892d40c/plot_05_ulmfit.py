r"""
Discriminative fine-tuning and slanted triangular rates (ULMFiT, 2018)
======================================================================

Howard and Ruder found that fine-tuning a pretrained language model on a
small labelled set often wiped out what pretraining had taught it
(*catastrophic forgetting*). ULMFiT has two fixes. *Discriminative
fine-tuning* gives each layer its own learning rate, smaller towards the
input, :math:`\eta^{l-1} = \eta^l / 2.6`. The *slanted triangular* schedule
rises linearly for the first 10% of steps and then decays linearly,

.. math::

   \eta_t = \eta_{\max}\,\frac{1 + p\,(\text{ratio} - 1)}{\text{ratio}}, \qquad
   p = \begin{cases} t / \text{cut} & t < \text{cut} \\
   1 - \frac{t - \text{cut}}{\text{cut}\,(1/\text{cut\_frac} - 1)} & \text{otherwise.}
   \end{cases}

Fine-tune one pretrained model on 64 labels at three peak learning rates,
plainly and with both fixes, and measure the trunk's language-model loss on
held-out text afterwards: how much of the pretraining survived.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows

T, D, LAYERS, HEADS, STEPS = 32, 32, 2, 4, 200

# %%
# Pretrain once and keep the weights
# ----------------------------------

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
lm = pt.TinyTransformer(tok.vocab_size, D, LAYERS, HEADS, T, seed=0)
opt = nn.AdamW(lm.parameters(), lr=3e-3)
rng = np.random.default_rng(0)
for _ in range(1200):
    opt.zero_grad()
    pt.objective_loss(lm, pt.causal_lm(windows(ids, T + 1, 16, rng))).backward()
    opt.step()
pretrained = lm.state_dict()

train = pt.corruption_task(ids, tok.vocab_size, 64, T, rate=0.25, seed=1)
test = pt.corruption_task(val, tok.vocab_size, 512, T, rate=0.25, seed=2)
held_out = pt.causal_lm(windows(val, T + 1, 256, np.random.default_rng(3)))


def lm_loss(trunk):
    with nn.no_grad():
        return pt.objective_loss(trunk, held_out).item()


before = lm_loss(lm)
print(f"held-out LM loss after pretraining: {before:.3f}")

# %%
# The schedule and the per-layer rates
# ------------------------------------
# :func:`~generativeaikit.pretraining.systems.finetune.discriminative_optimizer` groups the head
# (with the final norm), each block from the top down, and the embeddings.

probe = pt.discriminative_optimizer(pt.Classifier(lm, seed=0), 1e-2)
print("per-group learning rates:", [f"{o.lr:.2e}" for o in probe.optimizers])
rates = [pt.slanted_triangular(s, 1e-2, STEPS) for s in range(STEPS)]
assert int(np.argmax(rates)) == STEPS // 10


def finetune(lr, ulmfit):
    trunk = pt.TinyTransformer(tok.vocab_size, D, LAYERS, HEADS, T, seed=0)
    trunk.load_state_dict({k: v.copy() for k, v in pretrained.items()})
    model = pt.Classifier(trunk, seed=0)
    opt = pt.discriminative_optimizer(model, lr) if ulmfit else nn.AdamW(model.parameters(), lr)
    rng = np.random.default_rng(0)
    for step in range(STEPS):
        if ulmfit:
            opt.lr = pt.slanted_triangular(step, lr, STEPS)
        i = rng.integers(0, len(train.labels), 16)
        opt.zero_grad()
        pt.classification_loss(model, train.ids[i], train.labels[i]).backward()
        opt.step()
    with nn.no_grad():
        accuracy = float(np.mean(model(test.ids).data.argmax(-1) == test.labels))
    return accuracy, lm_loss(trunk)


# %%
# Sweep the peak learning rate
# ----------------------------

lrs = [1e-3, 3e-3, 1e-2]
results = {
    name: np.array([finetune(lr, name == "ULMFiT") for lr in lrs]) for name in ("plain", "ULMFiT")
}
for name, r in results.items():
    print(name, "accuracy", r[:, 0].round(3), "LM loss", r[:, 1].round(2))
assert np.all(results["ULMFiT"][:, 1] < results["plain"][:, 1])
assert results["ULMFiT"][-1, 0] > results["plain"][-1, 0]

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for name, r in results.items():
    axes[0].plot(lrs, r[:, 0], "o-", label=name)
    axes[1].plot(lrs, r[:, 1], "o-", label=name)
axes[1].axhline(before, color="gray", ls=":", label="before fine-tuning")
for ax, label in zip(axes, ("test accuracy", "held-out LM loss"), strict=True):
    ax.set_xscale("log")
    ax.set_xlabel("peak learning rate")
    ax.set_ylabel(label)
    ax.legend()
axes[1].set_title("forgetting")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Separate the two fixes: run discriminative rates with a constant schedule,
# and the slanted triangular schedule with one rate for every layer. Which
# one protects the language model more?
#
# A worked solution is in :doc:`/exercises/pretraining`.
