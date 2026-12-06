r"""
Replaced-token detection (ELECTRA, 2020)
========================================

A masked language model learns from only the 15% of positions it masks.
Clark et al. trained a small MLM *generator* to fill the masks with samples,
and a *discriminator* to say, at every position, whether the token is the
original one:

.. math::

   \mathcal{L} = \mathcal{L}_\text{MLM}(\theta_G)
   + \lambda \sum_t \mathrm{BCE}\bigl(D(\tilde x)_t,\ [\tilde x_t \ne x_t]\bigr),
   \qquad \lambda = 50.

The discriminator gets a signal from every token, and it is the model kept
for fine-tuning. The generator must stay weak: if its samples are too good,
the discriminator has nothing to detect (the paper's best generators were a
quarter to a half of the discriminator's size).

Pretrain an MLM encoder and two ELECTRA discriminators of the same size, one
with a tiny generator and one with a generator half its width, then probe
them on telling real text from text with a quarter of its characters
replaced. That downstream task is close to ELECTRA's own objective, so it
flatters ELECTRA; the paper's evidence is on GLUE.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows

T, STEPS = 32, 600

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
specials = pt.special_tokens(tok.vocab_size)
train = pt.corruption_task(ids, tok.vocab_size, 64, T, rate=0.25, seed=1)
test = pt.corruption_task(val, tok.vocab_size, 512, T, rate=0.25, seed=2)


def encoder(out=None):
    return pt.TinyTransformer(specials.size, 32, 2, 4, T, causal=False, out=out, seed=0)


def probe(model):
    feats = [pt.pooled_features(model, task.ids) for task in (train, test)]
    return pt.linear_probe(feats[0], train.labels, feats[1], test.labels, ridge=1.0).test_accuracy


# %%
# Masked LM
# ---------

mlm = encoder()
opt = nn.AdamW(mlm.parameters(), lr=3e-3)
rng = np.random.default_rng(0)
for _ in range(STEPS):
    opt.zero_grad()
    pt.objective_loss(mlm, pt.mask_tokens(windows(ids, T, 16, rng), specials, seed=rng)).backward()
    opt.step()

# %%
# ELECTRA with a tiny and a larger generator
# ------------------------------------------


def electra(width, heads):
    generator = pt.TinyTransformer(specials.size, width, 1, heads, T, causal=False, seed=1)
    discriminator = encoder(out=1)
    opt = nn.AdamW(generator.parameters() + discriminator.parameters(), lr=3e-3)
    rng = np.random.default_rng(0)
    for _ in range(STEPS):
        opt.zero_grad()
        out = pt.electra_loss(
            generator, discriminator, windows(ids, T, 16, rng), specials, seed=rng
        )
        out.total.backward()
        opt.step()
    print(
        f"generator width {width:2d}: generator MLM loss {out.mlm:.2f}, "
        f"{out.replaced:.1%} of tokens replaced"
    )
    return discriminator


accuracy = {
    "random init": probe(encoder()),
    "MLM": probe(mlm),
    "ELECTRA, generator d=4": probe(electra(4, 1)),
    "ELECTRA, generator d=16": probe(electra(16, 2)),
}
for name, acc in accuracy.items():
    print(f"{name:24s} probe accuracy {acc:.3f}")
assert accuracy["MLM"] > accuracy["random init"] + 0.05
assert accuracy["ELECTRA, generator d=4"] > accuracy["MLM"] + 0.05
# A generator that is too good leaves the discriminator little to learn from.
assert accuracy["ELECTRA, generator d=16"] < accuracy["ELECTRA, generator d=4"] - 0.1

fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.barh(list(accuracy), list(accuracy.values()), color=["gray", "C0", "C2", "C1"])
ax.axvline(0.5, color="gray", ls=":")
ax.set_xlim(0.4, 1.0)
ax.set_xlabel("linear-probe accuracy, real vs corrupted text")
ax.invert_yaxis()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Replace the generator with uniform random tokens (no generator at all). Is
# the discriminator's probe accuracy higher or lower, and does that say
# anything about GLUE-style tasks?
#
# A worked solution is in :doc:`/exercises/pretraining`.
