r"""
Pretrain, then fine-tune (Dai and Le, 2015)
===========================================

Dai and Le trained a recurrent network as a language model on unlabelled text,
then used its weights to start a supervised classifier. The pretrained start
beat random initialization on every task they tried, most of all when labels
were few. The pretraining loss is ordinary next-token cross-entropy,

.. math::

   \mathcal{L}_{\text{LM}}(\theta) = -\sum_t \log p_\theta(x_t \mid x_{<t}),

and the fine-tuning loss is cross-entropy on the labels, from the pretrained
:math:`\theta` instead of a random one.

The labelled task here is telling real Shakespeare from windows with a quarter
of their characters replaced at random. A language model has already learned
what real text looks like, so it should need fewer labels.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows
from generativeaikit.pretraining.visualizers import plot_curves

T, D, LAYERS, HEADS = 32, 32, 2, 4

# %%
# Pretraining
# -----------
# 1,200 steps of a causal language model on the Shakespeare training split.

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
lm = pt.TinyTransformer(tok.vocab_size, D, LAYERS, HEADS, T, seed=0)
opt = nn.AdamW(lm.parameters(), lr=3e-3)
rng = np.random.default_rng(0)
for _ in range(1200):
    opt.zero_grad()
    loss = pt.objective_loss(lm, pt.causal_lm(windows(ids, T + 1, 16, rng)))
    loss.backward()
    opt.step()
print(f"{lm.num_parameters()} parameters, final LM loss {loss.item():.3f}")
assert loss.item() < 2.4

# %%
# A small labelled task
# ---------------------
# 64 labelled training windows and 512 test windows from the held-out split.

train = pt.corruption_task(ids, tok.vocab_size, 64, T, rate=0.25, seed=1)
test = pt.corruption_task(val, tok.vocab_size, 512, T, rate=0.25, seed=2)


def finetune(trunk, steps=200, every=20):
    """Fine-tune a new head and the whole trunk; return test accuracy over time."""
    model = pt.Classifier(trunk, seed=0)
    opt = nn.AdamW(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(0)
    accuracy = []
    for step in range(steps + 1):
        if step % every == 0:
            with nn.no_grad():
                accuracy.append(np.mean(model(test.ids).data.argmax(-1) == test.labels))
        if step == steps:
            break
        i = rng.integers(0, len(train.labels), 16)
        opt.zero_grad()
        pt.classification_loss(model, train.ids[i], train.labels[i]).backward()
        opt.step()
    return np.array(accuracy)


# %%
# Frozen features first: a linear probe on the mean-pooled hidden states.

scratch = pt.TinyTransformer(tok.vocab_size, D, LAYERS, HEADS, T, seed=0)
probes = {}
for name, model in [("pretrained", lm), ("random", scratch)]:
    probes[name] = pt.linear_probe(
        pt.pooled_features(model, train.ids),
        train.labels,
        pt.pooled_features(model, test.ids),
        test.labels,
        ridge=1.0,
    ).test_accuracy
print("linear probe accuracy:", {k: round(v, 3) for k, v in probes.items()})
assert probes["pretrained"] > probes["random"] + 0.08

# %%
# Then full fine-tuning from each start, on the same 64 labels.

curves = {"pretrained": finetune(lm), "random init": finetune(scratch)}
print({k: round(float(v[-1]), 3) for k, v in curves.items()})
assert curves["pretrained"][-1] > curves["random init"][-1] + 0.04

fig, ax = plt.subplots(figsize=(6, 3.6))
plot_curves(curves, ax=ax, ylabel="test accuracy")
ax.set_xlabel("fine-tuning step / 20")
ax.set_title("64 labels: pretrained start vs random start")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Repeat with 512 labelled windows instead of 64. Does the gap between the two
# starts grow or shrink, and why?
#
# A worked solution is in :doc:`/exercises/pretraining`.
