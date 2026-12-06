r"""
Generative pretraining and zero-shot behaviour (GPT, 2018)
==========================================================

Radford et al. pretrained a Transformer decoder as a language model and
fine-tuned it with one new linear layer. They also tracked *zero-shot*
heuristics during pretraining: tasks solved with the language model alone,
with no labels at all. The heuristics improved steadily with pretraining,
evidence that the generative objective was learning what the tasks need.

Here the zero-shot heuristic is the model's own surprise. A window whose mean
next-token loss

.. math::

   \bar\ell(x) = -\frac{1}{T}\sum_t \log p_\theta(x_t \mid x_{<t})

is above the median is called corrupted. Track it, and a short fine-tune,
across pretraining.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows

T, D, LAYERS, HEADS = 32, 32, 2, 4

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
train = pt.corruption_task(ids, tok.vocab_size, 64, T, rate=0.25, seed=1)
test = pt.corruption_task(val, tok.vocab_size, 512, T, rate=0.25, seed=2)


def zero_shot(model):
    """Label the windows with the highest LM loss as corrupted; no labels used."""
    with nn.no_grad():
        surprise = pt.token_losses(model, test.ids).data.mean(axis=1)
    return float(np.mean((surprise > np.median(surprise)) == (test.labels == 1)))


def finetune(state, steps=100):
    trunk = pt.TinyTransformer(tok.vocab_size, D, LAYERS, HEADS, T, seed=0)
    trunk.load_state_dict({k: v.copy() for k, v in state.items()})
    model = pt.Classifier(trunk, seed=0)
    opt = nn.AdamW(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(0)
    for _ in range(steps):
        i = rng.integers(0, len(train.labels), 16)
        opt.zero_grad()
        pt.classification_loss(model, train.ids[i], train.labels[i]).backward()
        opt.step()
    with nn.no_grad():
        return float(np.mean(model(test.ids).data.argmax(-1) == test.labels))


# %%
# Pretrain and measure along the way
# ----------------------------------

lm = pt.TinyTransformer(tok.vocab_size, D, LAYERS, HEADS, T, seed=0)
opt = nn.AdamW(lm.parameters(), lr=3e-3)
rng = np.random.default_rng(0)
checkpoints = [0, 100, 300, 600, 1200]
shots, tuned = [], []
for step in range(checkpoints[-1] + 1):
    if step in checkpoints:
        shots.append(zero_shot(lm))
        tuned.append(finetune(lm.state_dict()))
        print(f"step {step:4d}: zero-shot {shots[-1]:.3f}, fine-tuned {tuned[-1]:.3f}")
    opt.zero_grad()
    pt.objective_loss(lm, pt.causal_lm(windows(ids, T + 1, 16, rng))).backward()
    opt.step()

assert abs(shots[0] - 0.5) < 0.1  # an untrained model guesses
assert shots[-1] > 0.8 and shots[-1] > shots[1]
assert tuned[-1] > tuned[0] + 0.05

fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(checkpoints, shots, "o-", label="zero-shot (LM loss threshold)")
ax.plot(checkpoints, tuned, "s-", label="fine-tuned, 100 steps")
ax.axhline(0.5, color="gray", ls=":")
ax.set_xlabel("pretraining step")
ax.set_ylabel("test accuracy")
ax.legend()
ax.set_title("What pretraining buys before and after fine-tuning")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# GPT fine-tunes on :math:`L_2 + \lambda L_1`, with the language-model loss
# :math:`L_1` as an auxiliary term (``lm_weight`` of
# :func:`~generativeaikit.pretraining.systems.finetune.classification_loss`). Here half of the
# windows are corrupted text. What happens to the held-out LM loss with
# ``lm_weight=0.5``, and why is this task a poor fit for the auxiliary loss?
#
# A worked solution is in :doc:`/exercises/pretraining`.
