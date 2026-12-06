r"""
Deep compression (2015)
=======================

Han, Mao and Dally chained three steps: prune small weights, share the
survivors through a :math:`k`-means codebook of :math:`2^b` centroids, and
Huffman-code the indices. Storage per layer, with :math:`n` surviving weights
and code lengths :math:`\ell_c` for counts :math:`n_c`:

.. math::

   \text{bits} \approx \sum_c n_c \ell_c + 32 \cdot 2^b + \text{(sparse index cost)},
   \qquad \sum_c 2^{-\ell_c} = 1 .

Apply all three to the bundled TinyGPT and count the bits. The index cost is
left out here (the paper codes relative positions in 4 or 5 bits).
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
sparsity = 0.5


def prune_and_share(W: np.ndarray, X: np.ndarray, bits: int) -> ef.CompressedLayer:
    keep = ef.magnitude_mask(W, sparsity)
    shared = ef.kmeans_share(W, bits, mask=keep).weight()
    return ef.CompressedLayer(weight=shared, error=ef.layer_error(W, shared, X))


magnitude = ef.compress_model(gpt, lambda W, X: ef.magnitude_prune(W, X, sparsity), calib)
pruned = ef.perplexity(magnitude.model, val)
results = {}
for bits in [2, 3, 4, 5]:
    m = ef.compress_model(gpt, lambda W, X, b=bits: prune_and_share(W, X, b), calib)
    total = huff = 0
    for _, layer in ef.linear_layers(gpt):
        W = layer.weight.data
        shared = ef.kmeans_share(W, bits, mask=ef.magnitude_mask(W, sparsity))
        counts = np.bincount(shared.codes[shared.codes >= 0], minlength=2**bits)
        huff += int(np.sum(counts * ef.huffman_lengths(counts))) + 32 * 2**bits
        total += W.size * 32
    results[bits] = (ef.perplexity(m.model, val), total / huff)
    print(
        f"{bits}-bit codebook: perplexity {results[bits][0]:.2f}, "
        f"weights {results[bits][1]:.1f}x smaller than float32"
    )
print(f"uncompressed {base:.2f}, pruned only {pruned:.2f}")
assert results[5][0] < 1.05 * pruned  # 32 shared values lose almost nothing
assert results[2][1] > 15

# %%
# An independent check
# --------------------
# A Huffman code is complete (Kraft equality) and its mean length lies within
# one bit of the entropy of the code counts.

W = gpt.blocks[0].mlp.layers[0].weight.data
shared = ef.kmeans_share(W, 4, mask=ef.magnitude_mask(W, sparsity))
counts = np.bincount(shared.codes[shared.codes >= 0], minlength=16)
lengths = ef.huffman_lengths(counts)
p = counts[counts > 0] / counts.sum()
entropy = -np.sum(p * np.log2(p))
mean = np.sum(counts * lengths) / counts.sum()
print(f"entropy {entropy:.3f} bits, Huffman mean {mean:.3f} bits")
assert abs(np.sum(2.0 ** -lengths[counts > 0]) - 1) < 1e-10
assert entropy <= mean < entropy + 1

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_histogram(W.ravel(), levels=shared.codebook, ax=ax1)
ax1.set_title("Weights and the 16 shared values")
plots.plot_bars(
    {f"{b}-bit": v[0] for b, v in results.items()}, baseline=base, ylabel="perplexity", ax=ax2
)
ax2.set_title(f"Pruned to {sparsity:.0%}, then shared")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The paper retrains the shared centroids with the summed gradients of their
# weights. Implement one round of that on the 4-bit model: how far does the
# perplexity move?
#
# A worked solution is in :doc:`/exercises/efficiency`.
