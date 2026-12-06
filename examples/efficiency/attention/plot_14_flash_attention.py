r"""
FlashAttention (2022)
=====================

Standard attention writes the :math:`N \times N` scores to slow memory, reads
them back for the softmax and again for the product with :math:`V`. Dao et al.
tile :math:`Q, K, V` into blocks that fit in on-chip SRAM of :math:`M` elements
and fold each key block into running statistics with the online softmax, so
:math:`S` and :math:`P` are never stored:

.. math::

   m_i^\text{new} = \max\big(m_i, \operatorname{rowmax} S_{ij}\big), \quad
   \ell_i^\text{new} = e^{m_i - m_i^\text{new}} \ell_i
       + \operatorname{rowsum} e^{S_{ij} - m_i^\text{new}}, \quad
   O_i \leftarrow \frac{e^{m_i - m_i^\text{new}} \ell_i\, O_i
       + e^{S_{ij} - m_i^\text{new}} V_j}{\ell_i^\text{new}} .

The output is exact, and slow-memory traffic falls from
:math:`\Theta(Nd + N^2)` to :math:`\Theta(N^2 d^2 / M)`.

**NumPy shows no speedup.** There is no SRAM to tile into here, and Python loops
over tiles are slower than one large matrix product. What this example
reproduces is the arithmetic (identical output) and the traffic count, which is
what makes the method fast on a GPU.
"""

# %%
import time

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit.efficiency.visualizers import plots

rng = np.random.default_rng(0)
q, k, v = rng.normal(size=(3, 4, 256, 16))  # 4 heads, N = 256, d = 16
for causal in [False, True]:
    a = ef.flash_attention(q, k, v, 16, 16, causal=causal)
    b = ef.naive_attention(q, k, v, causal=causal)
    err = float(np.max(np.abs(a.out - b.out)))
    print(f"causal={causal}: max |flash - naive| = {err:.1e}")
    assert err < 1e-12
    assert np.max(np.abs(a.lse - b.lse)) < 1e-12

# A real head of the trained TinyGPT gives the same output too.
gpt = ef.load_gpt()
x = ef.corpus("val")[:64].reshape(2, 32)
h = ef.get_submodule(gpt, "blocks.0.attn.qkv")
inp = ef.record_inputs(gpt, ["blocks.0.attn.qkv"], lambda: gpt(x))["blocks.0.attn.qkv"]
proj = inp @ h.weight.data + h.bias.data
Q, K, V = (proj[:, i * 32 : i * 32 + 8].reshape(2, 32, 8) for i in range(3))
head = ef.flash_attention(Q, K, V, 8, 8, causal=True).out
assert np.max(np.abs(head - ef.naive_attention(Q, K, V, causal=True).out)) < 1e-12

# %%
# Traffic against sequence length
# -------------------------------
# With an SRAM of :math:`M = 4096` elements and :math:`d = 16`, the block sizes
# are :math:`B_r = 16` query rows and :math:`B_c = 64` key rows.

d, sram = 16, 4096
br, bc = ef.block_sizes(sram, d)
assert (br, bc) == (16, 64)
lengths = [64, 128, 256, 512, 1024]
traffic: dict[str, list[float]] = {"naive": [], "FlashAttention": []}
seconds: dict[str, list[float]] = {"naive": [], "FlashAttention": []}
for N in lengths:
    q1, k1, v1 = rng.normal(size=(3, N, d))
    for label in traffic:
        t0 = time.perf_counter()
        if label == "naive":
            res = ef.naive_attention(q1, k1, v1)
        else:
            res = ef.flash_attention(q1, k1, v1, br, bc)
        seconds[label].append(time.perf_counter() - t0)
        traffic[label].append(res.traffic)
for i, N in enumerate(lengths):
    print(
        f"N={N:5d}: traffic naive {traffic['naive'][i]:>9,} flash "
        f"{traffic['FlashAttention'][i]:>9,} | seconds naive {seconds['naive'][i]:.4f} "
        f"flash {seconds['FlashAttention'][i]:.4f}"
    )
ratio = np.array(traffic["FlashAttention"]) / np.array(traffic["naive"])
assert np.all(ratio < 1) and ratio[-1] < 0.25  # under a quarter at N = 1024
print(
    "NumPy speedup of the tiled loop at N = 1024:",
    f"{seconds['naive'][-1] / seconds['FlashAttention'][-1]:.2f}x (below 1: no speedup)",
)

# %%
# An independent check
# --------------------
# Count the traffic by hand. Naive attention moves :math:`4Nd + 4N^2 + N`
# elements. FlashAttention reads :math:`K, V` once (:math:`2Nd`) and, for each
# of the :math:`T_c = N / B_c` key blocks, reads :math:`Q, O, \ell, m`
# (:math:`N(2d + 2)`) and writes :math:`O, \ell, m` (:math:`N(d + 2)`).

for i, N in enumerate(lengths):
    tc = N // bc
    assert traffic["naive"][i] == 4 * N * d + 4 * N * N + N
    assert traffic["FlashAttention"][i] == 2 * N * d + tc * N * (2 * d + 2) + tc * N * (d + 2)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_sweep(
    lengths, traffic, xlabel="sequence length N", ylabel="elements moved", log=True, ax=ax1
)
ax1.set_xscale("log")
ax1.set_title("Slow-memory traffic (M = 4096, d = 16)")
plots.plot_sweep(lengths, seconds, xlabel="sequence length N", ylabel="seconds", log=True, ax=ax2)
ax2.set_xscale("log")
ax2.set_title("NumPy wall time: no speedup without SRAM")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Hold :math:`N = 1024` and :math:`d = 16` and sweep the SRAM size
# :math:`M \in \{1024, 4096, 16384, 65536\}`. Confirm that the FlashAttention
# traffic falls roughly as :math:`1 / M` until a single tile holds all keys.
#
# A worked solution is in :doc:`/exercises/efficiency`.
