r"""
SmoothQuant (2022)
==================

Int8 hardware wants one scale for a whole activation tensor, and a few outlier features make
that scale useless for all the others. The weights that multiply them have no such problem.
Xiao et al. moved part of the difficulty from the activations to the weights: with a diagonal
:math:`S`,

.. math::

   X W = (X S^{-1})(S W), \qquad
   s_j = \frac{\max|X_{:,j}|^{\alpha}}{\max|W_{j,:}|^{1 - \alpha}} ,

the product is the same and both factors are easy to quantize. :math:`S^{-1}` is folded into
the preceding LayerNorm, so nothing is added at inference, and LLM.int8()'s floating-point
branch is not needed.

Plant outliers in the bundled TinyGPT as in
:doc:`/api/gallery/efficiency/quantization/plot_13_llm_int8` and quantize the layers that
read them, with one activation scale per tensor.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn
from generativeaikit.efficiency.visualizers import plots

gpt = ef.load_gpt()
val = ef.corpus("val")
calib = ef.corpus("train")[: 8 * 32].reshape(8, 32)
base = ef.perplexity(gpt, val)
layers = [f"blocks.{i}.{name}" for i in range(2) for name in ("attn.qkv", "mlp.layers.0")]


class QuantizedLinear(nn.Module):
    """Inference-only Linear whose product runs through ``ef.quantized_matmul``."""

    def __init__(self, base: nn.Linear, bits: int, scales: np.ndarray | None) -> None:
        super().__init__()
        self.base, self.bits, self.scales = base, bits, scales

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        W = self.base.weight.data
        out = ef.quantized_matmul(x.data.reshape(-1, W.shape[0]), W, self.bits, self.scales)
        return nn.Tensor(out.reshape(*x.shape[:-1], W.shape[1]) + self.base.bias.data)


def quantize(model: nn.Module, bits: int, alpha: float | None) -> nn.Module:
    """Quantize ``layers``; ``alpha=None`` leaves out the smoothing."""
    work = ef.copy_model(model)
    inputs = ef.record_inputs(work, layers, lambda: work(calib))
    for name, layer in ef.linear_layers(model):
        if name in layers:
            x_max = np.abs(inputs[name]).reshape(-1, layer.weight.shape[0]).max(axis=0)
            s = None if alpha is None else ef.smooth_scales(x_max, layer.weight.data, alpha)
            ef.set_submodule(work, name, QuantizedLinear(layer, bits, s))
    return work


def plant_outliers(model: nn.Module, features: list[int], c: float) -> nn.Module:
    """Scale ``features`` of each pre-attention and pre-MLP LayerNorm by ``c``."""
    work = ef.copy_model(model)
    for block in work.blocks:
        for ln, nxt in [(block.ln1, block.attn.qkv), (block.ln2, block.mlp.layers[0])]:
            ln.gain.data[features] *= c
            ln.bias.data[features] *= c
            nxt.weight.data[features] /= c
    return work


# %%
# Int8 against outlier size
# -------------------------

outliers = [1, 3, 10, 30, 100]
curves: dict[str, list[float]] = {"int8": [], "int8 + SmoothQuant": []}
for c in outliers:
    model = plant_outliers(gpt, [3, 17], c)
    curves["int8"].append(ef.perplexity(quantize(model, 8, None), val))
    curves["int8 + SmoothQuant"].append(ef.perplexity(quantize(model, 8, 0.5), val))
    print(
        f"outlier x{c:<3d}  int8 {curves['int8'][-1]:6.2f}"
        f", smoothed {curves['int8 + SmoothQuant'][-1]:.2f}"
    )
assert curves["int8"][-1] > 5 * base
assert max(curves["int8 + SmoothQuant"]) < 1.01 * base

# %%
# How much to move
# ----------------
# At :math:`\alpha = 1` the activations become uniform and the weights carry the whole
# spread; at :math:`\alpha = 0` it is the reverse. With 8 bits either works here, so use 4
# bits to see the trade-off. The paper found 0.5 to be a good balance for OPT and BLOOM.

alphas = np.linspace(0, 1, 11)
model = plant_outliers(gpt, [3, 17], 30)
sweep = [ef.perplexity(quantize(model, 4, a), val) for a in alphas]
for a, p in zip(alphas, sweep, strict=True):
    print(f"alpha {a:.1f}: 4-bit perplexity {p:.2f}")
best = alphas[int(np.argmin(sweep))]
assert 0.3 < best < 0.8  # an interior optimum
assert min(sweep) < 0.9 * min(sweep[0], sweep[-1])

# %%
# An independent check
# --------------------
# Smoothing planted outliers undoes them: with :math:`\alpha = 0.5`, multiplying a feature by
# :math:`c` and dividing its weights by :math:`c` multiplies :math:`s` by :math:`c`, so the
# quantized product does not depend on :math:`c`. Without rounding, no :math:`s` matters.

flat = curves["int8 + SmoothQuant"]
assert np.allclose(flat, flat[0], rtol=1e-3)
rng = np.random.default_rng(0)
x, W = rng.normal(size=(20, 6)) * [1, 1, 50, 1, 1, 1], rng.normal(size=(6, 3))
s = ef.smooth_scales(np.abs(x).max(axis=0), W)
assert np.allclose((x / s) @ (W * s[:, None]), x @ W)
ranges = np.abs(x / s).max(axis=0), np.abs(W * s[:, None]).max(axis=1)
assert np.allclose(*ranges)  # at 0.5 each feature and its weights share one range

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_sweep(outliers, curves, baseline=base, xlabel="outlier size c", log=True, ax=ax1)
ax1.set_xscale("log")
ax1.set_title("One int8 scale per activation tensor")
plots.plot_sweep(alphas, {"4 bits, c = 30": sweep}, xlabel=r"smoothing $\alpha$", ax=ax2)
ax2.set_title("Sharing the difficulty between inputs and weights")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that :math:`\alpha = 1/2` minimizes :math:`\max(\max|X_{:,j}|/s_j,\; s_j \max|W_{j,:}|)`
# for each feature :math:`j`. What is the minimum?
#
# A worked solution is in :doc:`/exercises/efficiency`.
