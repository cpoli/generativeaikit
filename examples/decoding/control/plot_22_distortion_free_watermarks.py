r"""
Distortion-free watermarks: Gumbel and SynthID-Text (2022-2024)
===============================================================

A green list changes what the model says. Aaronson proposed to hide the mark
in the *randomness* instead: a key and the last few tokens give one uniform
:math:`r_x` per token, and the sampler takes

.. math::

   x^* = \arg\max_x r_x^{1/p(x)} .

By the Gumbel-max trick :math:`x^*` has exactly the distribution :math:`p` over
random keys, yet whoever holds the key sees suspiciously large :math:`r`.
Kuditipudi et al. gave such schemes robustness to edits. SynthID-Text
(Dathathri et al.) used a *tournament* on keyed random bits, whose winner has,
layer by layer, :math:`p'(x) = p(x)\,[1 + g(x) - \sum_y g(y)\, p(y)]`.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.utils import softmax

dec = generativeaikit.decoding
V, key = 50, 42
lm = dec.random_markov_lm(V, seed=0, concentration=1.0)
schemes = {
    "Gumbel": (dec.gumbel_watermark_processor, dec.detect_gumbel_watermark),
    "tournament": (dec.tournament_processor, dec.detect_tournament_watermark),
}

# %%
# No distortion, averaged over keys
# ---------------------------------
# For one fixed context, average the next-token distribution over 3,000 keys.
# Both schemes give back the model's probabilities; a green list does not.

logits = np.log([0.5, 0.25, 0.15, 0.07, 0.03])
context = np.array([1, 2, 3, 4]), np.array([], dtype=int)
average = {}
for name, make in [
    ("Gumbel", dec.gumbel_watermark_processor),
    ("tournament", dec.tournament_processor),
    ("green list", dec.watermark_processor),
]:
    average[name] = np.mean([softmax(make(5, k)(*context, logits)) for k in range(3000)], axis=0)
    error = np.max(np.abs(average[name] - softmax(logits)))
    print(f"{name:>10}: largest error {error:.3f}")
    assert error < 0.035 if name != "green list" else error > 0.05

# %%
# Detected with the key only
# --------------------------
# The detectors return p-values: the chance that text written without the key
# scores as high. They fall quickly with length, and stay ordinary for the
# wrong key.

lengths = np.array([10, 20, 40, 80, 160])
curves = {}
for name, (make, detect) in schemes.items():
    texts = [
        dec.generate(lm, np.array([s]), 160, s, processors=[make(V, key)]).tokens for s in range(20)
    ]
    for who, k in (("right key", key), ("wrong key", key + 1)):
        p = [[detect(x[:n], V, k).p_value for x in texts] for n in lengths]
        curves[name, who] = np.median(p, axis=1)
        print(f"{name}, {who}: median p at 160 tokens {curves[name, who][-1]:.1e}")
    assert curves[name, "right key"][-1] < 1e-10
    assert curves[name, "wrong key"][-1] > 0.05

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
width = 0.2
axes[0].bar(np.arange(5) - 1.5 * width, softmax(logits), width, color="0.6", label="model")
for i, (name, p) in enumerate(average.items()):
    axes[0].bar(np.arange(5) + (i - 0.5) * width, p, width, label=name)
axes[0].set(xlabel="token", ylabel="probability", title="Average over keys")
axes[0].legend()
for (name, who), p in curves.items():
    color = "C0" if name == "Gumbel" else "C1"
    style = "o-" if who == "right key" else "o:"
    axes[1].loglog(lengths, p, style, color=color, label=f"{name}, {who}")
axes[1].set_xticks(lengths, lengths)
axes[1].minorticks_off()
axes[1].set(xlabel="tokens", ylabel="median p-value", title="Detection")
axes[1].legend(fontsize="small")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# When the model is certain of the next token, neither watermark leaves a
# trace. Show that the expected Gumbel score per token is
# :math:`\psi(1 + 1/p) + 0.5772` for a token chosen with probability :math:`p`,
# which is 1 at :math:`p = 1`, its value without a watermark.
#
# A worked solution is in :doc:`/exercises/decoding`.
