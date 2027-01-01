r"""
QuIP and QuaRot: rotate, then quantize (2023)
=============================================

An absmax grid spends its codes on the largest entry, so the error depends on the
*incoherence* of what it rounds,

.. math::

   \mu(A) = \frac{\max_{ij}|A_{ij}|}{\lVert A \rVert_F / \sqrt{mn}} \ge 1 .

Chee et al. (QuIP) multiplied the weights by random orthogonal matrices, which spread every
outlier over all the coordinates, and proved error bounds for the rounding that follows.
QuaRot (2024) used randomized Hadamard rotations, :math:`U = \operatorname{diag}(\pm 1) H`,
for the weights, the activations and the KV cache at once:

.. math::

   x W = (x U)(U^\top W), \qquad U^\top U = I .

Unlike SmoothQuant's scales, :math:`U` needs no calibration data. Plant outliers in the
bundled TinyGPT as in :doc:`/api/gallery/efficiency/quantization/plot_13_llm_int8` and
quantize the layers that read them, with one activation scale per token.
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
U = ef.random_rotation(32, seed=0)


class QuantizedLinear(nn.Module):
    """Inference-only Linear whose product runs through ``ef.quantized_matmul``."""

    def __init__(self, base: nn.Linear, bits: int, **change: np.ndarray) -> None:
        super().__init__()
        self.base, self.bits, self.change = base, bits, change

    def forward(self, x: nn.Tensor) -> nn.Tensor:
        W = self.base.weight.data
        flat = x.data.reshape(-1, W.shape[0])
        out = ef.quantized_matmul(flat, W, self.bits, per_token=True, **self.change)
        return nn.Tensor(out.reshape(*x.shape[:-1], W.shape[1]) + self.base.bias.data)


model = ef.copy_model(gpt)
for block in model.blocks:  # two features ten times larger, their weights ten times smaller
    for ln, nxt in [(block.ln1, block.attn.qkv), (block.ln2, block.mlp.layers[0])]:
        ln.gain.data[[3, 17]] *= 10
        ln.bias.data[[3, 17]] *= 10
        nxt.weight.data[[3, 17]] /= 10
assert np.isclose(ef.perplexity(model, val), base)
inputs = {
    name: x.reshape(-1, 32)
    for name, x in ef.record_inputs(model, layers, lambda: model(calib)).items()
}


def quantize(method: str, bits: int) -> nn.Module:
    work = ef.copy_model(model)
    for name, layer in ef.linear_layers(model):
        if name not in layers:
            continue
        change = {}
        if method == "rotated":
            change["rotation"] = U
        elif method == "SmoothQuant":
            x_max = np.abs(inputs[name]).max(axis=0)
            change["scales"] = ef.smooth_scales(x_max, layer.weight.data)
        ef.set_submodule(work, name, QuantizedLinear(layer, bits, **change))
    return work


# %%
# Incoherence of the activations
# ------------------------------

x = inputs["blocks.0.attn.qkv"]
mu = np.array([[ef.incoherence(row), ef.incoherence(row @ U)] for row in x])
print(f"mean incoherence of a token: {mu[:, 0].mean():.2f} -> {mu[:, 1].mean():.2f} rotated")
assert mu[:, 1].mean() < 0.7 * mu[:, 0].mean()

# %%
# Perplexity against bits
# -----------------------

bits = [4, 5, 6, 8]
curves = {
    m: [ef.perplexity(quantize(m, b), val) for b in bits]
    for m in ("plain", "rotated", "SmoothQuant")
}
for m, v in curves.items():
    print(f"{m:12s}" + "".join(f"  {b} bits {p:6.2f}" for b, p in zip(bits, v, strict=True)))
plain, rotated, smooth = (np.array(v) for v in curves.values())
assert np.all(rotated < plain)
assert rotated[0] < 0.6 * plain[0] and rotated[-1] < 1.01 * base
assert np.all(smooth[:3] < rotated[:3])

# %%
# SmoothQuant wins here because this test suits it: the planted outliers sit in two fixed
# features that the calibration data shows, and its scales remove exactly the factor that was
# planted. The rotation knows nothing of them and still recovers most of the loss. It is also
# the one that helps when an outlier moves from feature to feature, as the check shows.
#
# An independent check
# --------------------
# Put the outlier of every token in a different feature. All the features then have the same
# range, so smoothing has nothing to balance, while the rotation works as before. Without
# rounding, a rotation changes nothing.

rng = np.random.default_rng(0)
tokens, W = rng.normal(size=(256, 32)), rng.normal(size=(32, 16))
tokens[np.arange(256), np.arange(256) % 32] *= 30
exact = tokens @ W
assert np.allclose((tokens @ U) @ (U.T @ W), exact)
s = ef.smooth_scales(np.abs(tokens).max(axis=0), W)
moving = {
    "plain": ef.quantized_matmul(tokens, W, 4, per_token=True),
    "SmoothQuant": ef.quantized_matmul(tokens, W, 4, scales=s, per_token=True),
    "rotated": ef.quantized_matmul(tokens, W, 4, rotation=U, per_token=True),
}
error = {k: float(np.linalg.norm(v - exact) / np.linalg.norm(exact)) for k, v in moving.items()}
print("relative error, moving outliers: " + ", ".join(f"{k} {e:.3f}" for k, e in error.items()))
assert error["SmoothQuant"] > 0.9 * error["plain"]
assert error["rotated"] < 0.75 * error["plain"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
both = np.concatenate([np.abs(x[:40]), np.abs(x[:40] @ U)], axis=1)
plots.plot_matrix(both, title="|activations|, before and after the rotation", ax=ax1)
ax1.axvline(31.5, color="white", linewidth=2)
ax1.set_xlabel("feature (left: original, right: rotated)")
ax1.set_ylabel("token")
plots.plot_sweep(bits, curves, baseline=base, log=True, ax=ax2)
ax2.set_title("Weights and activations quantized, outliers x10")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Take a Gaussian vector of :math:`n` entries and add 100 to one of them. By what factor does
# a random Hadamard rotation lower its incoherence for :math:`n = 16, 256` and 4096, and how
# many bits is that worth on an absmax grid?
#
# A worked solution is in :doc:`/exercises/efficiency`.
