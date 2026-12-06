r"""
BitNet b1.58 (2024) [check]
===========================

Ma et al. trained transformers whose every linear weight is :math:`-1`, :math:`0`
or :math:`+1` times one per-tensor scale -- :math:`\log_2 3 \approx 1.58` bits --
with 8-bit absmax activations. The forward pass uses the ternary weights; the
backward pass treats rounding as the identity (the *straight-through
estimator*) and updates a latent float copy :math:`W`:

.. math::

   \widetilde W = \operatorname{RoundClip}\!\Big(\frac{W}{\gamma + \epsilon}, -1, 1\Big),
   \quad \gamma = \frac{1}{nm}\sum_{ij} |W_{ij}|, \qquad
   \frac{\partial L}{\partial W} := \frac{\partial L}{\partial (\gamma \widetilde W)} .

The claim is about *training*: rounding a float model to ternary after the
fact destroys it, while training through the quantizer recovers. Test both on
the bundled TinyGPT, and train a ternary model from scratch beside a float one.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn
from generativeaikit.efficiency.visualizers import plots

gpt = ef.load_gpt()
val = ef.corpus("val")
train = ef.corpus("train")
base = ef.perplexity(gpt, val)

# %%
# Post-training ternary against quantization-aware training
# ---------------------------------------------------------

ternary = ef.bitnet(gpt)
post = ef.perplexity(ternary, val)
qat = ef.train_lm(ternary, train, steps=300, batch=16, lr=3e-3, seed=0)
tuned = ef.perplexity(ternary, val)
print(f"float {base:.2f}, ternary after training {post:.2f}, after 300 STE steps {tuned:.2f}")
assert post > 4 * base and tuned < 1.3 * base

# %%
# From scratch, ternary against float
# -----------------------------------
# The same 600 steps from the same random initialization.

runs = {}
for name in ["float", "ternary"]:
    model = nn.TinyGPT.from_config(nn.TINY_25K, seed=0)
    model = model if name == "float" else ef.bitnet(model)
    runs[name] = ef.train_lm(model, train, steps=600, batch=16, lr=3e-3, seed=0)
    print(f"{name:8s} from scratch: perplexity {ef.perplexity(model, val):.2f}")
weights = ternary.blocks[0].mlp.layers[0].ternary()
share = {v: float(np.mean(weights.q == v)) for v in (-1, 0, 1)}
print("ternary value shares:", {k: round(v, 3) for k, v in share.items()})
assert set(np.unique(weights.q)) == {-1, 0, 1}

# %%
# An independent check
# --------------------
# The straight-through gradient of a BitLinear is the gradient a float layer
# would receive *at the quantized weights and activations*: for
# :math:`y = \tilde x \widetilde W` and loss :math:`\sum y \odot g`, it is
# :math:`\tilde x^\top g`, computed here by hand.

layer = ef.BitLinear(6, 3, rng=1)
x = np.random.default_rng(2).normal(size=(5, 6))
g = np.random.default_rng(3).normal(size=(5, 3))
y = layer(nn.Tensor(x))
(y * nn.Tensor(g)).sum().backward()
xq = ef.absmax_quantize(x, 8, axis=-1).dequantize()
assert np.allclose(y.data, xq @ layer.ternary().dequantize(), atol=1e-12)
assert np.allclose(layer.weight.grad, xq.T @ g, atol=1e-12)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_curves(
    {
        "STE from the checkpoint": qat.losses,
        **{f"{k} from scratch": v.losses for k, v in runs.items()},
    },
    smooth=25,
    ax=ax1,
)
ax1.set_title("Training loss")
plots.plot_bars(
    {"float": base, "ternary, post-training": post, "ternary, STE": tuned},
    ylabel="perplexity",
    highlight="ternary, STE",
    ax=ax2,
)
ax2.set_yscale("log")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The paper's scale :math:`\gamma` is the mean absolute weight. Replace it with
# the mean of the *largest* 10% and retrain for 300 steps: how do the share of
# zeros and the perplexity change?
#
# A worked solution is in :doc:`/exercises/efficiency`.
