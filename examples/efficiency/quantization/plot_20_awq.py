r"""
Activation-aware weight quantization (2023)
===========================================

Lin et al. observed that the weights of about 1% of the input channels -- those
with large *activations* -- carry most of a layer's output. Rather than keep
them in float, AWQ scales those channels up before rounding and divides the
activations by the same factor, which leaves the float product unchanged:

.. math::

   Y = XW = \big(X \operatorname{diag}(s)^{-1}\big)\big(\operatorname{diag}(s) W\big)
   \approx \big(X \operatorname{diag}(s)^{-1}\big)\, Q\big(\operatorname{diag}(s) W\big),
   \qquad s = \overline{|X|}^{\,\alpha} ,

with :math:`\alpha \in [0, 1]` chosen by a grid search on the calibration error.
:math:`\alpha = 0` is round to nearest (RTN), so on the layer objective AWQ can
never lose; on the whole model it usually wins too.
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

bits = [2, 3, 4, 5]
curves: dict[str, list[float]] = {"RTN": [], "AWQ": [], "GPTQ": []}
methods = {
    "RTN": lambda W, X, b: ef.rtn_quantize(W, X, b),
    "AWQ": lambda W, X, b: ef.awq_quantize(W, X, b),
    "GPTQ": lambda W, X, b: ef.gptq_quantize(W, X, b),
}
for b in bits:
    for name, quant in methods.items():
        m = ef.compress_model(gpt, lambda W, X, f=quant, b=b: f(W, X, b), calib)
        curves[name].append(ef.perplexity(m.model, val))
    print(f"{b} bits  " + "  ".join(f"{k} {v[-1]:6.2f}" for k, v in curves.items()))
assert all(a < r for a, r in zip(curves["AWQ"], curves["RTN"], strict=True))

# %%
# Small gains at this scale
# -------------------------
# AWQ wins by little here: a 25k-parameter model trained in float64 has no
# strongly salient channels for the scales to protect, so the grid search often
# lands near :math:`\alpha = 0`. GPTQ, which reshapes all the weights rather than
# rescaling channels, gains far more. The paper's advantage over GPTQ is speed
# (no Hessian) and robustness to the calibration set, not the error at 25k.

print(
    f"2 bits: AWQ gains {curves['RTN'][0] - curves['AWQ'][0]:.2f}, "
    f"GPTQ {curves['RTN'][0] - curves['GPTQ'][0]:.2f} perplexity over RTN"
)

# %%
# An independent check
# --------------------
# Per layer, AWQ's error is never above RTN's, because :math:`\alpha = 0` is on
# the grid and reproduces RTN exactly. The scales are normalized to geometric
# mean 1 and grow with the channel's mean activation.

x = ef.record_inputs(gpt, ["blocks.1.mlp.layers.1"], lambda: gpt(calib))["blocks.1.mlp.layers.1"]
x = x.reshape(-1, x.shape[-1])
W = gpt.blocks[1].mlp.layers[1].weight.data
for b in bits:
    r = ef.awq_quantize(W, x, b)
    rtn = ef.rtn_quantize(W, x, b).error
    assert abs(r.errors[0] - rtn) < 1e-10 * rtn and r.error <= rtn
    print(f"{b} bits: alpha {r.alpha:.2f}, error {r.error:.1f} against RTN {rtn:.1f}")
assert abs(np.mean(np.log(r.scales))) < 1e-10
order = np.argsort(np.mean(np.abs(x), axis=0))
assert np.all(np.diff(r.scales[order]) >= -1e-12)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_sweep(bits, curves, baseline=base, xlabel="bits", log=True, ax=ax1)
ax1.set_title("TinyGPT perplexity")
r = ef.awq_quantize(W, x, 3)
plots.plot_sweep(
    list(r.alphas), {"layer error": list(r.errors)}, xlabel="alpha", ylabel="error", ax=ax2
)
ax2.axvline(r.alpha, color="k", ls=":")
ax2.set_title("Grid search for blocks.1.mlp.layers.1, 3 bits")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Fix :math:`\alpha` by searching on the *model's* calibration loss instead of
# each layer's error: try 0, 0.25, 0.5 and 0.75 for every layer together at 2
# bits. Does any shared value beat RTN?
#
# A worked solution is in :doc:`/exercises/efficiency`.
