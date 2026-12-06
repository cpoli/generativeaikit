r"""
QLoRA and NormalFloat4 (2023)
=============================

Dettmers et al. stored the frozen base weights of a LoRA model in 4 bits.
Pretrained weights are close to normal, so instead of 16 evenly spaced levels
NF4 puts one level at each of 16 equal-mass quantiles of :math:`\mathcal N(0, 1)`,
rescaled to :math:`[-1, 1]` and applied blockwise after dividing by the block's
absmax:

.. math::

   q_i = \frac{\Phi^{-1}(p_i)}{\Phi^{-1}(p_{15})}, \quad
   p_i \text{ evenly spaced in } [1 - \delta, \delta], \qquad
   \hat w = s\, q_{\arg\min_i |w / s - q_i|}, \quad s = \max_\text{block} |w| .

Gradients flow through the dequantized weights into the 16-bit adapters only.
Compare NF4 with plain int4 on the TinyGPT weights, then fine-tune with QLoRA on
the upper-case task of the LoRA example.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import efficiency as ef
from generativeaikit.efficiency.visualizers import plots

nf4 = ef.nf4_levels()
int4 = np.linspace(-1.0, 1.0, 15)  # symmetric absmax int4: codes -7..7
gpt = ef.load_gpt()
errors: dict[str, list[float]] = {"int4": [], "NF4": []}
names = [n for n, _ in ef.linear_layers(gpt)]
for name in names:
    W = ef.get_submodule(gpt, name).weight.data
    for label, levels in [("int4", int4), ("NF4", nf4)]:
        rec = ef.quantize_to_levels(W, levels, block=64).dequantize()
        errors[label].append(float(np.mean((rec - W) ** 2) / np.mean(W**2)))
for i, name in enumerate(names):
    print(f"{name:22s} int4 {errors['int4'][i]:.4f}  NF4 {errors['NF4'][i]:.4f}")
assert np.mean(errors["NF4"]) < np.mean(errors["int4"])

# %%
# QLoRA fine-tuning
# -----------------
# The same 300-step, rank-8 run as in the LoRA example, once on the float base
# and once on the NF4 base.

tok = ef.tokenizer()
known = set(tok.chars)
text = "".join(c for c in datasets.shakespeare("val").upper() if c in known)
ids = tok.encode(text)
cut = int(0.8 * len(ids))
train, test = ids[:cut], ids[cut:]
quantized = ef.copy_model(gpt)
for _, layer in ef.linear_layers(quantized):
    layer.weight.data = ef.nf4_quantize(layer.weight.data).dequantize()
results = {"base": ef.perplexity(gpt, test), "NF4 base": ef.perplexity(quantized, test)}
runs = {}
for label, quant in [("LoRA", None), ("QLoRA", "nf4")]:
    model = ef.apply_lora(gpt, rank=8, quantize=quant)
    params = ef.trainable_parameters(model)
    runs[label] = ef.train_lm(model, train, steps=300, batch=16, lr=1e-2, seed=0, params=params)
    results[label] = ef.perplexity(model, test)
for k, v in results.items():
    print(f"{k:9s} perplexity {v:.2f}")
assert results["QLoRA"] < 1.05 * results["LoRA"]  # 4-bit base costs almost nothing
assert results["QLoRA"] < 0.2 * results["NF4 base"]

# %%
# An independent check
# --------------------
# On Gaussian samples the NF4 codes are used more evenly than the int4 codes
# (higher entropy, closer to the 4 bits paid for); and blockwise rounding never
# moves a value by more than half the widest gap times the block's absmax.

rng = np.random.default_rng(0)
x = rng.normal(size=64 * 2000)
for label, levels in [("NF4", nf4), ("int4", int4)]:
    q = ef.quantize_to_levels(x, levels, block=64)
    share = np.bincount(q.q.ravel(), minlength=levels.size) / x.size
    print(f"{label}: smallest bin share {share.min():.4f}, largest {share.max():.4f}")
    absmax = np.abs(x.reshape(-1, 64)).max(axis=1, keepdims=True)
    bound = 0.5 * np.max(np.diff(levels)) * absmax
    assert np.all(np.abs(q.dequantize().reshape(-1, 64) - x.reshape(-1, 64)) <= bound + 1e-12)
    if label == "NF4":
        nf4_share = share
    else:
        int4_share = share
assert nf4_share.max() / nf4_share.min() < int4_share.max() / int4_share.min()
entropy = {k: -np.sum(v * np.log2(v)) for k, v in [("NF4", nf4_share), ("int4", int4_share)]}
print(f"code entropy: NF4 {entropy['NF4']:.3f} bits, int4 {entropy['int4']:.3f} bits")
assert entropy["NF4"] > entropy["int4"]  # NF4 uses its 4 bits more fully

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
W0 = ef.get_submodule(gpt, names[0]).weight.data.reshape(-1, 64)
plots.plot_histogram(W0 / np.abs(W0).max(axis=1, keepdims=True), levels=nf4, ax=ax1)
ax1.set_title(f"{names[0]} / block absmax, with the NF4 levels")
plots.plot_curves({k: v.losses for k, v in runs.items()}, smooth=20, ax=ax2)
ax2.set_title("Rank-8 fine-tuning: float base vs NF4 base")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Quantize the base with ``quantize_to_levels`` at block sizes 16, 64 and 256.
# How does the relative weight error grow with the block size, and how many
# bits per weight does each block size cost once the float scales are counted?
#
# A worked solution is in :doc:`/exercises/efficiency`.
