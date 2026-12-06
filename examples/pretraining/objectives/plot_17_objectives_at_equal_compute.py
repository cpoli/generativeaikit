r"""
Six pretraining objectives at equal compute
===========================================

The objectives in this gallery differ only in the collator, the function that
turns a window of text into inputs and targets, and in the loss read off the
output. Causal LM predicts every next token; masked LM (BERT) the 15% hidden
ones; span corruption (T5) the dropped spans behind sentinels; fill-in-the-middle
a moved middle; multi-token prediction four tokens ahead; ELECTRA asks which
tokens a small generator replaced. Each fits the same template,

.. math::

   \theta^\star = \arg\min_\theta\;
   \mathbb{E}_{x \sim \text{text}}\; \ell\bigl(f_\theta(\operatorname{collate}(x)_\text{in}),\;
   \operatorname{collate}(x)_\text{target}\bigr).

Train the same small Transformer with each objective for the same number of
steps on the same batches of Shakespeare, then freeze it and fit a linear probe
on its mean-pooled features: is a window real text, or has a quarter of its
characters been replaced at random?
"""

# %%
import time

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows

T, STEPS, BATCH = 32, 600, 16

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
specials = pt.special_tokens(tok.vocab_size)
train = pt.corruption_task(ids, tok.vocab_size, 64, T, rate=0.25, seed=1)
test = pt.corruption_task(val, tok.vocab_size, 512, T, rate=0.25, seed=2)


def model(**kwargs):
    # A context of 48 leaves room for the sentinels and FIM markers.
    return pt.TinyTransformer(specials.size, 32, 2, 4, 48, seed=0, **kwargs)


def probe(m):
    feats = [pt.pooled_features(m, task.ids) for task in (train, test)]
    return pt.linear_probe(feats[0], train.labels, feats[1], test.labels, ridge=1.0).test_accuracy


def mtp_loss(m, w, rng):
    losses = pt.multi_token_loss(m, pt.multi_token_targets(w, 4))
    total = losses[0]
    for loss in losses[1:]:
        total = total + loss
    return total


# objective: (model, window length, loss of the model on a batch of windows)
objectives = {
    "causal LM": (model(), T + 1, lambda m, w, rng: pt.objective_loss(m, pt.causal_lm(w))),
    "masked LM": (
        model(causal=False),
        T,
        lambda m, w, rng: pt.objective_loss(m, pt.mask_tokens(w, specials, seed=rng)),
    ),
    "span corruption": (
        model(),
        T,
        lambda m, w, rng: pt.objective_loss(m, pt.span_corruption(w, specials, seed=rng)),
    ),
    "fill in the middle": (
        model(),
        T + 1,
        lambda m, w, rng: pt.objective_loss(m, pt.fill_in_the_middle(w, specials, seed=rng)),
    ),
    "4-token prediction": (model(n_future=4), T + 4, mtp_loss),
}

# %%
# Train each objective on the same batches
# ----------------------------------------

accuracy, seconds = {"random init": probe(model())}, {}
for name, (m, length, loss_fn) in objectives.items():
    opt = nn.AdamW(m.parameters(), lr=3e-3)
    rng = np.random.default_rng(0)
    start = time.perf_counter()
    for _ in range(STEPS):
        opt.zero_grad()
        loss_fn(m, windows(ids, length, BATCH, rng), rng).backward()
        opt.step()
    seconds[name] = time.perf_counter() - start
    accuracy[name] = probe(m)

# ELECTRA also trains its small generator, so it costs a little more per step.
generator = pt.TinyTransformer(specials.size, 16, 1, 2, 48, causal=False, seed=1)
discriminator = model(causal=False, out=1)
opt = nn.AdamW(generator.parameters() + discriminator.parameters(), lr=3e-3)
rng = np.random.default_rng(0)
start = time.perf_counter()
for _ in range(STEPS):
    opt.zero_grad()
    pt.electra_loss(
        generator, discriminator, windows(ids, T, BATCH, rng), specials, seed=rng
    ).total.backward()
    opt.step()
seconds["ELECTRA"] = time.perf_counter() - start
accuracy["ELECTRA"] = probe(discriminator)

for name, acc in accuracy.items():
    cost = f"{seconds[name]:5.1f} s" if name in seconds else ""
    print(f"{name:20s} probe accuracy {acc:.3f}  {cost}")
# Every objective teaches features that a random network does not have. The
# order among them is not stable at this size: at 400 steps masked LM led and
# fill-in-the-middle was second, here causal LM leads.
assert all(
    acc > accuracy["random init"] + 0.03 for name, acc in accuracy.items() if name in seconds
)

fig, ax = plt.subplots(figsize=(6.5, 3.4))
names = list(accuracy)
ax.barh(names, [accuracy[n] for n in names], color=["gray"] + ["C0"] * (len(names) - 1))
ax.axvline(0.5, color="gray", ls=":")
ax.set_xlim(0.45, 1.0)
ax.invert_yaxis()
ax.set_xlabel("linear-probe accuracy, real vs corrupted text")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The ranking is for one seed, one probe task and one budget. Rerun with three
# model seeds and report each objective's mean and spread: which gaps are larger
# than the spread?
#
# A worked solution is in :doc:`/exercises/pretraining`.
