r"""
KIVI: a 2-bit KV cache (2024)
=============================

With long contexts and large batches, the cached keys and values outgrow the weights. Liu et al.
looked at their distributions. A few *channels* (coordinates) of the keys are large for every
token, as in the activations; the values show no such pattern. So KIVI rounds the keys with one
grid per channel and the values with one grid per token:

.. math::

   \hat x = z + s \left\lfloor \frac{x - z}{s} \right\rceil, \qquad
   z = \min x, \quad s = \frac{\max x - \min x}{2^b - 1} .

A grid per channel needs several tokens, so the newest ones wait in full precision (the
*residual*) until a group is complete. Nothing is trained or calibrated. Measure the perplexity
of the TinyGPT when it reads its own past through such a cache.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn
from generativeaikit.efficiency.visualizers import plots

model, val = ef.load_gpt(), ef.corpus("val")
T = model.config.context
start = np.random.default_rng(0).integers(0, val.size - T - 1, 256)[:, None] + np.arange(T)
x, y = val[start], val[start + 1]


def perplexity(make_cache) -> float:
    """Perplexity of the second half of the windows, read one token at a time."""
    cache = [make_cache() for _ in model.blocks]
    with nn.no_grad():
        lp = [nn.log_softmax(model(x[:, t : t + 1], cache)).data[:, 0] for t in range(T)]
    chosen = np.take_along_axis(np.stack(lp, axis=1), y[..., None], -1)
    return float(np.exp(-chosen[:, T // 2 :].mean()))


full = perplexity(nn.KVCache)
print(f"full precision: perplexity {full:.3f}")

# %%
# Which grid for which tensor
# ---------------------------
# Two bits, groups of 8 tokens and no residual, so that the grids are all that differs.

grids = {}
for keys in ("channel", "token"):
    for values in ("channel", "token"):
        name = f"keys per {keys}\nvalues per {values}"
        grids[name] = perplexity(lambda k=keys, v=values: ef.QuantizedKVCache(2, 8, 0, k, v))
        print(f"{name.replace(chr(10), ', '):38s} perplexity {grids[name]:.2f}")
cc, ct, tc, tt = grids.values()
assert max(cc, ct) - full < 0.5 * (min(tc, tt) - full)

# %%
# The keys need a grid per channel, as in the paper. For the values the choice matters little, and
# in this small model a grid per token is slightly worse. It has another advantage: a value can be
# rounded as soon as it arrives.
#
# Bits and residual
# -----------------

bits = [1, 2, 3, 4]
curves = {
    f"residual {r}": [perplexity(lambda b=b, r=r: ef.QuantizedKVCache(b, 8, r)) for b in bits]
    for r in (0, 4, 8)
}
for name, curve in curves.items():
    print(f"{name}: " + ", ".join(f"{b} bits {p:.2f}" for b, p in zip(bits, curve, strict=True)))
assert curves["residual 8"][1] < 1.01 * full
assert curves["residual 0"][0] > curves["residual 4"][0] > curves["residual 8"][0]

# %%
# An independent check
# --------------------
# Look at the tensors directly: compare how far the channels' means lie apart with how much one
# channel varies between tokens. The ratio is larger for the keys, though mild in so small a
# model. And each rounded number must be the nearest of the four levels of its grid.

cache = model.new_cache()
with nn.no_grad():
    model(x, cache)
spread = {}
for name, tensor in (("keys", cache[0].k.data), ("values", cache[0].v.data)):
    channel = tensor.transpose(0, 2, 1, 3).reshape(-1, model.config.d_model)
    spread[name] = float(channel.mean(axis=0).std() / channel.std(axis=0).mean())
    print(f"{name}: spread between channels / within a channel = {spread[name]:.2f}")
assert spread["keys"] > spread["values"]

k = cache[0].k.data[:, :, :8]
rounded = ef.minmax_quantize(k, bits=2, axis=-2)
step = np.ptp(k, axis=-2, keepdims=True) / 3
levels = k.min(axis=-2, keepdims=True)[..., None] + step[..., None] * np.arange(4)
nearest = np.abs(levels - k[..., None]).min(axis=-1)
assert np.allclose(np.abs(rounded - k), nearest, rtol=1e-6, atol=1e-12)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_bars(grids, baseline=full, ylabel="perplexity", ax=ax1)
ax1.tick_params(axis="x", labelsize=8)
ax1.set_title("2 bits, no residual (dashed: full precision)")
plots.plot_sweep(bits, curves, baseline=full, xlabel="bits per cached number", ax=ax2)
ax2.set_xticks(bits)
ax2.set_title("Keys per channel, values per token")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Llama 2 7B has 32 layers of width 4096. How much memory does the cache of one sequence of 4096
# tokens take in 16-bit numbers? And with KIVI's 2 bits, where each group of 64 numbers also stores
# a 16-bit minimum and step?
#
# A worked solution is in :doc:`/exercises/efficiency`.
