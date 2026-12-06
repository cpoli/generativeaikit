r"""
Span corruption (T5, 2019)
==========================

Raffel et al. compared pretraining objectives in one text-to-text framework
and settled on *span corruption*: drop about 15% of the tokens in contiguous
spans, replace each span with one sentinel, and train the model to output the
sentinels followed by what they hide::

   input:   Thank you <X> me to your party <Y> week.
   target:  <X> for inviting <Y> last <Z>

Because a span costs one sentinel instead of one token per position, the
inputs and targets are shorter than with i.i.d. masking; with a mean span of
3 the paper found the same downstream quality for less compute. Here a
decoder-only model reads ``input + target`` as a prefix LM and is scored on the
target part only. For a window of :math:`L` tokens with :math:`n` spans the input
has

.. math::

   L + 2n - 1 \text{ tokens.}

Compare mean span lengths of 1, 3 and 8: row length and held-out loss on the
hidden tokens.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows
from generativeaikit.pretraining.visualizers import plot_objective

T, STEPS, RATE = 32, 600, 0.15
SPANS = (1, 3, 8)

tok, ids = shakespeare_ids("train")
_, val = shakespeare_ids("val")
specials = pt.special_tokens(tok.vocab_size)
val_windows = windows(val, T, 256, np.random.default_rng(3))

# %%
# The collator
# ------------

batch = pt.span_corruption(windows(ids, T, 4, np.random.default_rng(0)), specials, seed=0)
row = batch.inputs[0].tolist() + [int(batch.targets[0, -1])]
shown = [tok.decode(np.array([i])) if i < tok.vocab_size else f"<{i}>" for i in row]
print("one row:", repr("".join(shown)))
plot_objective(batch)
plt.show()

lengths = {}
for span in SPANS:
    b = pt.span_corruption(val_windows[:1], specials, RATE, mean_span=span, seed=0)
    noise, n_spans = round(RATE * T), max(1, round(round(RATE * T) / span))
    lengths[span] = b.inputs.shape[1]
    assert lengths[span] == T + 2 * n_spans - 1
    print(
        f"mean span {span}: {n_spans} span(s) hiding {noise} tokens, "
        f"input of {lengths[span]} tokens"
    )
assert lengths[1] > lengths[3] > lengths[8]

# %%
# Train one model per span length
# -------------------------------


def train(span):
    model = pt.TinyTransformer(specials.size, 32, 2, 4, T + 16, seed=0)
    opt = nn.AdamW(model.parameters(), lr=3e-3)
    rng = np.random.default_rng(0)
    for _ in range(STEPS):
        opt.zero_grad()
        b = pt.span_corruption(windows(ids, T, 16, rng), specials, RATE, mean_span=span, seed=rng)
        pt.objective_loss(model, b).backward()
        opt.step()
    held_out = pt.span_corruption(val_windows, specials, RATE, mean_span=span, seed=3)
    with nn.no_grad():
        return pt.objective_loss(model, held_out).item()


held = {span: train(span) for span in SPANS}
for span, loss in held.items():
    print(f"mean span {span}: held-out loss on the target {loss:.3f}")
# A longer gap is harder to fill: less context, and more to guess in a row.
assert held[1] < held[8]

fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
axes[0].bar([str(s) for s in SPANS], [lengths[s] for s in SPANS], color="C0")
axes[0].axhline(T, color="gray", ls=":", label="the original window")
axes[0].set_xlabel("mean span length")
axes[0].set_ylabel("model input length")
axes[0].legend(fontsize=8)
axes[1].bar([str(s) for s in SPANS], [held[s] for s in SPANS], color="C1")
axes[1].set_xlabel("mean span length")
axes[1].set_ylabel("held-out target loss")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The loss here is per target token, and a span of 8 has fewer sentinels to
# predict, which are easy. Recompute the held-out loss on the hidden text tokens
# alone, ignoring the sentinels. Does the ordering change?
#
# A worked solution is in :doc:`/exercises/pretraining`.
