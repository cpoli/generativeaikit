r"""
Forward-backward and posterior decoding (1974)
==============================================

Viterbi finds the best whole path. To make the fewest *symbol* errors, Bahl,
Cocke, Jelinek and Raviv asked for the probability of each state given all the
observations, from one pass forwards and one backwards:

.. math::

   \alpha_t(j) = b_j(o_t) \sum_i \alpha_{t-1}(i)\, a_{ij}, \qquad
   \beta_t(i) = \sum_j a_{ij}\, b_j(o_{t+1})\, \beta_{t+1}(j), \qquad
   \gamma_t(i) \propto \alpha_t(i)\, \beta_t(i) .

Taking the most probable state at every step minimises the expected number of
wrong states. The same recursions train hidden Markov models and the CTC loss.
"""

# %%
import itertools

import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

dec = generativeaikit.decoding
hmm = dec.casino_hmm()

# %%
# Exact on a short sequence
# -------------------------
# On ten rolls, compare with the sum over all :math:`2^{10}` paths.

obs = dec.sample_hmm(hmm, 10, seed=1).observations
paths = np.array(list(itertools.product(range(2), repeat=10)))
weight = np.exp([dec.path_log_prob(hmm, p, obs) for p in paths])
short = dec.forward_backward(hmm, obs)
print(f"log P(rolls) = {short.log_likelihood:.6f}, brute force {np.log(weight.sum()):.6f}")
assert np.isclose(short.log_likelihood, np.log(weight.sum()), rtol=1e-6)
assert np.allclose(short.probs[:, 1], weight @ paths / weight.sum(), rtol=1e-6)

# %%
# Fewer wrong states than Viterbi
# -------------------------------
# Over 100 sequences of 300 rolls, posterior decoding gets more states right,
# and the posterior is calibrated: of the rolls given 80% for "loaded", about
# 80% were loaded.

samples = [dec.sample_hmm(hmm, 300, seed=s) for s in range(100)]
post = [dec.forward_backward(hmm, s.observations) for s in samples]
right_post = np.mean([p.states == s.states for p, s in zip(post, samples, strict=True)])
right_path = np.mean([dec.viterbi(hmm, s.observations).states == s.states for s in samples])
print(f"states right: posterior {right_post:.3f}, Viterbi {right_path:.3f}")
assert right_post > right_path

gamma = np.concatenate([p.probs[:, 1] for p in post])
loaded = np.concatenate([s.states for s in samples])
bins = np.minimum((gamma * 10).astype(int), 9)
said = np.array([gamma[bins == b].mean() for b in range(10)])
was = np.array([loaded[bins == b].mean() for b in range(10)])
assert np.max(np.abs(said - was)) < 0.05

fig, axes = plt.subplots(1, 2, figsize=(11, 4), width_ratios=[2, 1])
t = np.arange(300)
axes[0].fill_between(t, samples[0].states, step="mid", color="0.85", label="loaded die in play")
axes[0].plot(t, post[0].probs[:, 1], color="#2563eb", label="posterior")
axes[0].set(xlabel="roll", ylabel="P(loaded | all rolls)", title="The dishonest casino")
axes[0].set_ylim(0, 1.25)
axes[0].legend(loc="upper right", ncols=2, fontsize="small")
axes[1].plot([0, 1], [0, 1], color="0.7", ls="--")
axes[1].plot(said, was, "o", color="#2563eb")
axes[1].set(xlabel="posterior", ylabel="fraction loaded", title="Calibration")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Posterior decoding may return a path that the model forbids. Build a
# three-state example in which it uses a transition of probability zero.
#
# A worked solution is in :doc:`/exercises/decoding`.
