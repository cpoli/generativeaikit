r"""
GLU variants in the feed-forward layer (Shazeer, 2020)
======================================================

The transformer's feed-forward layer is :math:`\max(0, xW_1)W_2`. Shazeer replaces the
first projection with a gated linear unit (Dauphin et al. 2017), the product of two
projections, one passed through an activation :math:`\sigma`:

.. math::

   \operatorname{FFN}_{\mathrm{GLU}}(x) = \bigl(\sigma(xW) \odot xV\bigr)W_2 .

Sigmoid gives GLU, GELU gives GEGLU, Swish gives SwiGLU, ReLU gives ReGLU and the
identity gives the bilinear layer. Three matrices instead of two, so the hidden width
drops from :math:`4d` to :math:`\tfrac{8}{3}d` to keep the parameter count. In the paper
GEGLU and SwiGLU had the lowest perplexity; SwiGLU is now the default in open models.

Here 2-layer character models (about 25k parameters) train on Shakespeare for 800 steps.
The gated layers have slightly fewer parameters, yet reach a lower held-out loss.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit.attention import TransformerLM
from generativeaikit.attention.visualizers import plot_bars, plot_curves

# %%
# Equal parameters
# ----------------
# A gated layer has three :math:`d \times h` matrices and no bias, an ungated one two
# matrices and biases: :math:`3 \cdot 32 \cdot 85 = 8160` against
# :math:`2 \cdot 32 \cdot 128 + 128 + 32 = 8352` per layer.
train, val = datasets.shakespeare("train"), datasets.shakespeare("val")
tok = datasets.CharTokenizer.from_text(train + val)
ids = np.asarray(tok.encode(train[:200_000]))
held_out = next(datasets.batches(np.asarray(tok.encode(val[:20_000])), 32, 256, seed=7))
kinds = ("relu", "gelu", "geglu", "swiglu")
models = {k: TransformerLM(tok.vocab_size, 32, 2, 4, 64, seed=0, mlp=k) for k in kinds}
sizes = {k: lm.non_embedding_parameters() for k, lm in models.items()}
print("non-embedding parameters:", sizes)
assert sizes["relu"] - sizes["geglu"] == 2 * (8352 - 8160)

# %%
# Training
# --------
losses, val_loss = {}, {}
for kind, lm in models.items():
    losses[kind] = nn.train(
        lm,
        datasets.batches(ids, 32, 32, seed=0),
        lambda m, b: m.loss(b.x, b.y),
        nn.Adam(lm.parameters(), lr=3e-3),
        steps=800,
        seed=0,
        log_every=10**9,
    ).losses
    with nn.no_grad():
        val_loss[kind] = lm.loss(held_out.x, held_out.y).item()
print("held-out loss:", {k: round(v, 3) for k, v in val_loss.items()})
assert min(val_loss["geglu"], val_loss["swiglu"]) < min(val_loss["relu"], val_loss["gelu"])
assert val_loss["geglu"] + val_loss["swiglu"] < val_loss["relu"] + val_loss["gelu"]

window = 50
smooth = {k: np.convolve(v, np.ones(window) / window, "valid") for k, v in losses.items()}
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plot_curves(smooth, axes[0], xlabel="step", ylabel="training loss", title="50-step mean")
axes[0].set_ylim(1.9, 2.6)
plot_bars(val_loss, axes[1], ylabel="held-out loss", title="after 800 steps")
axes[1].set_ylim(2.2, 2.3)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Show that a gated layer of width :math:`\tfrac{8}{3}d` and an ungated one of width
# :math:`4d` have the same number of weights. See :doc:`/exercises/attention`.
