r"""
Integer-only inference (2018)
=============================

Jacob et al. mapped every real tensor to integers by an affine map with a
real *scale* :math:`S` and an integer *zero point* :math:`Z`, chosen so that real
zero is exactly representable:

.. math::

   r = S\,(q - Z), \qquad
   q_3 = Z_3 + M \sum_k (q_{1,k} - Z_1)(q_{2,k} - Z_2), \qquad M = \frac{S_1 S_2}{S_3} .

The accumulation runs in ``int32`` and the one real multiplier :math:`M` is a
31-bit fixed-point mantissa and a right shift, so no float touches the codes.
Symmetric *absmax* quantization is the special case :math:`Z = 0`.

Round the weights of the bundled TinyGPT to 2-8 bits on four grids, then check
the integer matrix product against float arithmetic.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit.efficiency.visualizers import plots

gpt = ef.load_gpt()
val = ef.corpus("val")
calib = ef.corpus("train")[: 64 * 32].reshape(64, 32)
base = ef.perplexity(gpt, val)

grids = {
    "absmax, per tensor": lambda W, b: ef.absmax_quantize(W, b),
    "absmax, per channel": lambda W, b: ef.absmax_quantize(W, b, axis=0),
    "zero point, per tensor": lambda W, b: ef.zeropoint_quantize(W, b),
    "zero point, per channel": lambda W, b: ef.zeropoint_quantize(W, b, axis=0),
}
bits = [2, 3, 4, 6, 8]
curves: dict[str, list[float]] = {name: [] for name in grids}
for b in bits:
    for name, grid in grids.items():

        def rounded(W: np.ndarray, X: np.ndarray, g=grid, b=b) -> ef.CompressedLayer:
            W_hat = g(W, b).dequantize()
            return ef.CompressedLayer(weight=W_hat, error=ef.layer_error(W, W_hat, X))

        m = ef.compress_model(gpt, rounded, calib, sequential=False)
        curves[name].append(ef.perplexity(m.model, val))
print(f"float64 perplexity {base:.2f}")
for name, c in curves.items():
    print(f"{name:24s}" + "".join(f"{b}b {p:7.2f}  " for b, p in zip(bits, c, strict=True)))
assert all(abs(c[-1] - base) < 0.02 * base for c in curves.values())  # 8 bits: under 2%
assert curves["zero point, per channel"][1] < curves["absmax, per tensor"][1]

# %%
# An independent check
# --------------------
# Run a real layer's product through ``uint8`` codes, ``int32`` accumulation and
# the fixed-point rescale. Recompute the same output by floating-point division
# of the accumulator: the two grids agree to one step everywhere, and the
# dequantized product is close to the float product.

x = ef.record_inputs(gpt, ["blocks.0.mlp.layers.0"], lambda: gpt(calib[:4]))[
    "blocks.0.mlp.layers.0"
].reshape(-1, 32)
W = gpt.blocks[0].mlp.layers[0].weight.data
r = ef.integer_matmul(x, W, bits=8)
a, w = ef.zeropoint_quantize(x, 8), ef.zeropoint_quantize(W, 8)
exact = np.clip(np.round(r.zero + a.scale * w.scale / r.scale * r.accumulator), 0, 255)
print(
    f"multiplier {r.multiplier} * 2^-{r.shift}, max step difference {np.abs(r.q - exact).max():.0f}"
)
assert r.accumulator.dtype == np.int32 and 2**30 <= r.multiplier < 2**31
assert np.abs(r.q - exact).max() <= 1
rel = np.abs(r.dequantize() - x @ W).max() / np.abs(x @ W).max()
print(f"relative error of the 8-bit product {rel:.4f}")
assert rel < 0.02

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_sweep(bits, curves, baseline=base, xlabel="bits", log=True, ax=ax1)
ax1.set_title("Round-to-nearest weights, TinyGPT")
q = ef.zeropoint_quantize(W, 3)
plots.plot_histogram(W.ravel(), levels=np.unique(q.dequantize()), ax=ax2)
ax2.set_title("A 3-bit zero-point grid: 8 levels")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The paper also quantizes the *activations*. Quantize the inputs of every
# linear layer to 8 bits (per tensor) as well as the weights. How much
# perplexity does it cost, and which layer suffers most?
#
# A worked solution is in :doc:`/exercises/efficiency`.
