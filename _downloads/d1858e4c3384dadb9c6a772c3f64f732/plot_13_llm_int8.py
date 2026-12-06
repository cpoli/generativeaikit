r"""
LLM.int8() (2022)
=================

Dettmers et al. found that transformers past about 6.7B parameters grow a few
*outlier features*: hidden dimensions whose values reach 20 or more in nearly
every layer. One absmax scale per token row is then set by the outlier, and
every ordinary value rounds to zero. LLM.int8() splits the product by feature:

.. math::

   XW = \underbrace{X_{:,O}\, W_{O,:}}_{\text{float16}}
   + \operatorname{diag}(s_x)\,\big(Q(X_{:,\bar O})\, Q(W_{\bar O,:})\big)\operatorname{diag}(s_w),
   \qquad O = \{k : \max_i |x_{ik}| \ge 6\},

with one int8 scale per row of :math:`X` and per column of :math:`W`
(*vector-wise* quantization).

A 25k-parameter model has no emergent outliers, so plant some: multiply two
LayerNorm features by :math:`c` and divide the matching rows of the next
weight by :math:`c`. The float model is unchanged; its int8 version is not.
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


class Int8Linear(nn.Module):
    """Inference-only Linear whose product runs through ``ef.llm_int8_matmul``."""

    def __init__(self, base: nn.Linear, threshold: float) -> None:
        super().__init__()
        self.base, self.threshold = base, threshold

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        W = self.base.weight.data
        out = ef.llm_int8_matmul(x.data.reshape(-1, W.shape[0]), W, self.threshold).out
        return nn.Tensor(out.reshape(*x.shape[:-1], W.shape[1]) + self.base.bias.data)


def int8(model: nn.Module, threshold: float) -> nn.Module:
    work = ef.copy_model(model)
    for name, layer in ef.linear_layers(work):
        ef.set_submodule(work, name, Int8Linear(layer, threshold))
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
# Perplexity against outlier size
# -------------------------------
# ``threshold = inf`` is plain vector-wise int8; 6 is the paper's split.

sizes = [1, 5, 10, 20, 40, 80]
curves: dict[str, list[float]] = {"float": [], "vector-wise int8": [], "LLM.int8()": []}
for c in sizes:
    model = plant_outliers(gpt, [3, 17], c)
    curves["float"].append(ef.perplexity(model, val))
    curves["vector-wise int8"].append(ef.perplexity(int8(model, np.inf), val))
    curves["LLM.int8()"].append(ef.perplexity(int8(model, 6.0), val))
for i, c in enumerate(sizes):
    print(f"outlier x{c:<3d}" + "".join(f"  {k} {v[i]:6.2f}" for k, v in curves.items()))
assert np.allclose(curves["float"], base)  # planting outliers preserves the function
assert curves["vector-wise int8"][-1] > 1.2 * base
assert max(curves["LLM.int8()"]) < 1.005 * base

# %%
# An independent check
# --------------------
# The decomposition is exact bookkeeping: with every feature counted as an
# outlier the product is the float product, and in general the result equals
# the float outlier part plus vector-wise int8 on the remaining columns,
# recomputed here with ``ef.absmax_quantize`` directly.

model = plant_outliers(gpt, [3, 17], 40)
x = ef.record_inputs(model, ["blocks.0.attn.qkv"], lambda: model(calib))["blocks.0.attn.qkv"]
x = x.reshape(-1, 32)
W = model.blocks[0].attn.qkv.weight.data
assert np.allclose(ef.llm_int8_matmul(x, W, threshold=1e-9).out, x @ W, atol=1e-12)
r = ef.llm_int8_matmul(x, W)
print("outlier features found:", r.outliers.tolist())
assert r.outliers.tolist() == [3, 17]
rest = np.setdiff1d(np.arange(32), r.outliers)
qa, qw = ef.absmax_quantize(x[:, rest], 8, axis=1), ef.absmax_quantize(W[rest], 8, axis=0)
manual = x[:, r.outliers] @ W[r.outliers] + qa.dequantize() @ qw.dequantize()
assert np.allclose(r.out, manual, atol=1e-10)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_matrix(np.abs(x[:48]), title="|inputs of blocks.0.attn.qkv|, outliers x40", ax=ax1)
ax1.set_xlabel("feature")
ax1.set_ylabel("token")
plots.plot_sweep(sizes, curves, baseline=base, xlabel="outlier size c", log=True, ax=ax2)
ax2.set_xscale("log")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Count the fraction of the multiply-adds that run in floating point for
# ``c = 40``, and sweep the threshold from 1 to 40. Where does the perplexity
# start to rise, and what fraction of features is then kept in float?
#
# A worked solution is in :doc:`/exercises/efficiency`.
