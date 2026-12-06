r"""
Fill-in-the-middle (Bavarian et al., 2022)
==========================================

A left-to-right model cannot fill a gap: it never sees what comes after.
Bavarian et al. kept the causal LM and only rearranged the data. Cut a
document into prefix, middle and suffix, move the middle to the end, and mark
the parts with three new tokens (the PSM order):

.. math::

   (p, m, s) \;\mapsto\;
   \texttt{[PRE]}\; p \;\texttt{[SUF]}\; s \;\texttt{[MID]}\; m.

Trained on a mix of transformed and ordinary documents, the model learns to
infill from the prefix *and* the suffix. The paper's headline was that this
is "for free": the left-to-right loss barely changes.

Train a causal LM on plain text and another on half-FIM text for the same
steps, then compare (a) the left-to-right held-out loss and (b) the loss on
middle tokens: given the prefix only, against given prefix and suffix.

At this scale the FIM model learns the format (it infills PSM rows far
better than the plain model) at a small left-to-right cost, but it does not
yet *use* the suffix well enough to beat reading the prefix alone. The
paper's gains from the suffix came with models of hundreds of millions of
parameters.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows

L, STEPS = 33, 800

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
specials = pt.special_tokens(tok.vocab_size)
val_windows = windows(val, L, 256, np.random.default_rng(3))

# %%
# The transformation
# ------------------

psm = pt.fill_in_the_middle(val_windows, specials, rate=1.0, seed=3)
seq = np.concatenate([psm.inputs, psm.targets[:, -1:]], axis=1)
names = {specials.prefix: "[PRE]", specials.suffix: "[SUF]", specials.middle: "[MID]"}
shown = [names.get(i) or tok.decode(np.array([i])) for i in seq[0]]
print("one PSM row:", repr("".join(shown)))

# Where each row's middle came from in the original document.
suf = np.argmax(seq == specials.suffix, axis=1)
mid = np.argmax(seq == specials.middle, axis=1)
start, length = suf - 1, L - mid - 1


def train(rate):
    model = pt.TinyTransformer(specials.size, 32, 2, 4, L - 1, seed=0)
    opt = nn.AdamW(model.parameters(), lr=3e-3)
    rng = np.random.default_rng(0)
    for _ in range(STEPS):
        opt.zero_grad()
        batch = pt.fill_in_the_middle(windows(ids, L, 16, rng), specials, rate=rate, seed=rng)
        pt.objective_loss(model, batch).backward()
        opt.step()
    return model


models = {"plain causal LM": train(0.0), "FIM, rate 0.5": train(0.5)}

# %%
# Left to right, and in the middle
# --------------------------------

t = np.arange(L - 1)[None]
# Loss index j predicts token j + 1. Score the same middle tokens both ways; a
# token at the very start of the document has no left-to-right loss, so skip it.
in_middle_doc = (t + 1 >= np.maximum(start, 1)[:, None]) & (t + 1 < (start + length)[:, None])
in_middle_psm = (t >= mid[:, None]) & ~((t == mid[:, None]) & (start == 0)[:, None])
assert in_middle_doc.sum() == in_middle_psm.sum()
results = {}
for name, model in models.items():
    with nn.no_grad():
        plain = pt.token_losses(model, val_windows).data
        prefix_only = plain[in_middle_doc].mean()
        both_sides = pt.token_losses(model, seq).data[in_middle_psm].mean()
    results[name] = plain.mean(), prefix_only, both_sides
    print(
        f"{name:16s} left-to-right {plain.mean():.3f}, middle from prefix {prefix_only:.3f}, "
        f"middle from prefix and suffix {both_sides:.3f}"
    )
causal, fim = results.values()
# Nearly free: the left-to-right loss rises only a little...
assert fim[0] < causal[0] + 0.15
# ...and only the FIM model can read a PSM row.
assert fim[2] < causal[2] - 0.1

fig, ax = plt.subplots(figsize=(6.5, 3.4))
labels = ["left-to-right", "middle, prefix only", "middle, prefix + suffix"]
for k, (name, values) in enumerate(results.items()):
    ax.bar(np.arange(3) + 0.38 * (k - 0.5), values, 0.38, label=name)
ax.set_xticks(np.arange(3), labels)
ax.set_ylabel("held-out loss per token")
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The paper also trains the SPM order, ``[SUF] s [PRE] p [MID] m``. Write that
# transformation and check whether a model trained on PSM can infill SPM rows.
# Then train both models for 4x the steps: does prefix + suffix overtake prefix
# only?
#
# A worked solution is in :doc:`/exercises/pretraining`.
