r"""
GPTQ (2022)
===========

Frantar, Ashkboos, Hoefler and Alistarh quantized GPT-scale weights to 3-4 bits
in one shot. Like Optimal Brain Surgeon, each rounding error is compensated by
the weights not yet quantized; unlike OBS, the order is fixed, so one Cholesky
factor :math:`U` of :math:`H^{-1} = (2X^\top X + \lambda I)^{-1}` serves every
output and every step:

.. math::

   e = \frac{w_i - \operatorname{round}(w_i)}{U_{ii}}, \qquad
   W_{i+1:,\,:} \leftarrow W_{i+1:,\,:} - U_{i,\,i+1:}^\top\, e .

The objective is the calibration error :math:`\|XW - X\hat W\|_F^2` of each
layer, the same as round to nearest (RTN) on the same per-channel grid.

Compare them on the bundled TinyGPT.
"""

# %%
import time

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit.efficiency.visualizers import plots

gpt = ef.load_gpt()
val = ef.corpus("val")
calib = ef.corpus("train")[: 64 * 32].reshape(64, 32)
base = ef.perplexity(gpt, val)

bits = [2, 3, 4, 5]
curves: dict[str, list[float]] = {"RTN": [], "GPTQ": []}
errors: dict[str, list[float]] = {"RTN": [], "GPTQ": []}
for b in bits:
    for name, quant in [("RTN", ef.rtn_quantize), ("GPTQ", ef.gptq_quantize)]:
        start = time.perf_counter()
        m = ef.compress_model(gpt, lambda W, X, f=quant, b=b: f(W, X, b), calib)
        seconds = time.perf_counter() - start
        curves[name].append(ef.perplexity(m.model, val))
        errors[name].append(sum(m.errors.values()))
    print(
        f"{b} bits  RTN {curves['RTN'][-1]:6.2f}  GPTQ {curves['GPTQ'][-1]:6.2f}  "
        f"(GPTQ pass {seconds:.2f} s)"
    )
print(f"float64 {base:.2f}")
assert all(g < r for g, r in zip(curves["GPTQ"], curves["RTN"], strict=True))
assert all(g < r for g, r in zip(errors["GPTQ"], errors["RTN"], strict=True))
assert curves["GPTQ"][1] < 1.25 * base  # 3 bits within 25% of float

# %%
# An independent check
# --------------------
# With orthogonal input features :math:`H` is diagonal, so :math:`H^{-1}` has no
# off-diagonal entries to carry an error forward, and GPTQ must equal RTN.
# With correlated features it must beat RTN on the layer objective.

rng = np.random.default_rng(0)
W = rng.normal(size=(16, 6))
X = np.diag(rng.uniform(0.5, 2.0, 16))
assert np.allclose(ef.gptq_quantize(W, X, 3, damp=0.0).weight, ef.rtn_quantize(W, X, 3).weight)
X = rng.normal(size=(500, 16)) @ rng.normal(size=(16, 16))
g, r = ef.gptq_quantize(W, X, 3), ef.rtn_quantize(W, X, 3)
print(f"correlated inputs: GPTQ error {g.error:.1f}, RTN error {r.error:.1f}")
assert g.error < r.error and abs(g.error - ef.layer_error(W, g.weight, X)) < 1e-8 * g.error

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_sweep(bits, curves, baseline=base, xlabel="bits", log=True, ax=ax1)
ax1.set_title("Perplexity, TinyGPT")
plots.plot_sweep(bits, errors, xlabel="bits", ylabel="summed layer error", log=True, ax=ax2)
ax2.set_title("The objective both methods minimize")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# GPTQ's "act-order" heuristic quantizes the rows with the largest
# :math:`H_{ii}` first. Permute the rows of each layer by decreasing diagonal,
# quantize, and permute back. Does 2-bit perplexity improve?
#
# A worked solution is in :doc:`/exercises/efficiency`.
