r"""
Temperature sampling (1985)
===========================

The Boltzmann machine of Ackley, Hinton and Sejnowski drew its states with
probabilities borrowed from statistical physics, with a temperature :math:`T`
setting how random they are. Language models use the same rule on their
logits:

.. math::

   p_T(x) = \frac{e^{\ell_x / T}}{\sum_y e^{\ell_y / T}}, \qquad
   \frac{dH}{dT} = \frac{\operatorname{Var}_{p_T}(\ell)}{T^3} \ge 0 .

:math:`T \to 0` is greedy decoding, :math:`T \to \infty` is uniform guessing,
and the entropy :math:`H` only rises in between. So instead of a temperature
one can ask for an entropy.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.decoding.utils import softmax

dec = generativeaikit.decoding
logits = np.array([3.0, 2.2, 1.0, 0.4, -0.5, -1.5])

# %%
# From greedy to uniform
# ----------------------
# Sampling at each temperature follows the formula, and the two limits are the
# arg max and the uniform distribution.

rng = np.random.default_rng(0)
draws = {
    t: np.array([dec.sample_categorical(logits / t, rng) for _ in range(4000)])
    for t in (0.3, 1.0, 3.0)
}
for t, x in draws.items():
    test = dec.chi_square_test(x, softmax(logits / t))
    print(f"T = {t}: entropy {dec.entropy(logits / t):.3f} nats, chi-square p = {test.p_value:.2f}")
    assert test.p_value > 0.01
assert np.isclose(softmax(logits / 0.01)[0], 1.0, rtol=1e-6)
assert np.allclose(softmax(logits / 1e9), 1 / 6, rtol=1e-6)

# %%
# The entropy only rises
# ----------------------
# Its slope is the variance of the logits over :math:`T^3`. Bisection therefore
# finds the temperature that gives one nat, about 2.7 equally likely tokens.

temps = np.geomspace(0.1, 30, 200)
entropies = np.array([dec.entropy(logits / t) for t in temps])
assert np.all(np.diff(entropies) > 0)

p = softmax(logits)
slope = (dec.entropy(logits / 1.0001) - dec.entropy(logits / 0.9999)) / 0.0002
variance = p @ logits**2 - (p @ logits) ** 2
print(f"dH/dT at T = 1: {slope:.5f}, variance of the logits: {variance:.5f}")
assert np.isclose(slope, variance, rtol=1e-4)

one_nat = dec.temperature_for_entropy(logits, 1.0)
print(f"one nat of entropy at T = {one_nat:.3f}")
assert np.isclose(dec.entropy(logits / one_nat), 1.0, rtol=1e-6)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for t, x in draws.items():
    axes[0].plot(softmax(logits / t), "o-", label=f"T = {t}")
    axes[0].plot(np.bincount(x, minlength=6) / len(x), "kx", ms=5)
axes[0].set(xlabel="token", ylabel="probability", title="Exact (lines) and sampled (crosses)")
axes[0].legend()
axes[1].plot(temps, entropies)
axes[1].axhline(np.log(6), color="0.6", ls=":")
axes[1].plot(one_nat, 1.0, "o", color="#dc2626")
axes[1].annotate("one nat", (one_nat, 1.0), (8, -12), textcoords="offset points")
axes[1].set_xscale("log")
axes[1].set(xlabel="temperature", ylabel="entropy (nats)", title="Entropy rises from 0 to log 6")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Show that among all distributions :math:`q`, :math:`p_T` is the one that
# maximises :math:`\mathbb{E}_q[\ell] + T\, H(q)`, and that the maximum is
# :math:`T \log \sum_x e^{\ell_x / T}`.
#
# A worked solution is in :doc:`/exercises/decoding`.
