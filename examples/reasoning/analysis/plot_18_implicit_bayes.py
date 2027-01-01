r"""
In-context learning as implicit Bayesian inference (2021)
=========================================================

Xie, Raghunathan, Liang and Ma asked why a model trained only to predict the next
token learns from examples in its prompt. Their answer: each training document is
written about a hidden concept :math:`\theta`, so a good predictor must infer the
concept from the text so far,

.. math::

   p(x_{t+1} \mid x_{1:t}) = \sum_\theta p(x_{t+1} \mid x_{1:t}, \theta)\,
   p(\theta \mid x_{1:t}).

A prompt of examples is not a document the model has ever seen, but all its examples
share one concept, so the posterior still concentrates on it.

Here each concept is a hidden Markov model over 12 tokens. No network is trained: the
predictor is the exact Bayesian one, which is what a perfect language model of these
documents would be.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

R = generativeaikit.reasoning

# %%
# The posterior finds the concept
# -------------------------------
# Four independent examples of five tokens from concept 2, joined into one prompt. The
# probability of each concept is computed after every token.
mix = R.concept_mixture(concepts=8, states=4, vocab=12, seed=0)
rng = np.random.default_rng(1)
prompt = np.concatenate([mix.sample(2, 5, rng) for _ in range(4)])
posterior = np.array([R.concept_posterior(mix, prompt[:t]) for t in range(1, len(prompt) + 1)])
print("probability of the true concept:", posterior[[0, 4, 9, 19], 2].round(3).tolist())
assert posterior[-1].argmax() == 2 and posterior[-1, 2] > 0.95

# %%
# More examples and longer examples
# ---------------------------------
# The query is the start of one more example, and the answer is its most likely last
# token under the true concept. Accuracy rises with the number of examples. At a fixed
# number, longer examples help too, since each one says more about the concept: Xie et
# al. found both effects in trained transformers.
shots = [0, 1, 2, 4, 8, 16]
results = {n: R.implicit_bayes(mix, shots, length=n, trials=300, seed=0) for n in (2, 3, 5, 8)}
for n, r in results.items():
    print(f"length {n}: accuracy {r.accuracy.round(2).tolist()}")
for r in results.values():
    assert np.all(np.diff(r.posterior) > 0) and r.accuracy[-1] > r.accuracy[0] + 0.2
assert all(results[8].accuracy[i] > results[2].accuracy[i] for i in range(len(shots)))

fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
image = axes[0].imshow(
    posterior.T, aspect="auto", cmap="Blues", vmin=0, vmax=1, extent=(0.5, 20.5, 7.5, -0.5)
)
for t in range(5, 20, 5):
    axes[0].axvline(t + 0.5, color="0.5", lw=0.8, ls=":")
axes[0].set(xlabel="tokens read", ylabel="concept", title="posterior (true concept: 2)")
fig.colorbar(image, ax=axes[0])
for n, r in results.items():
    axes[1].plot(shots, r.posterior, "o-", label=f"{n} tokens each")
    axes[2].plot(shots, r.accuracy, "o-", label=f"{n} tokens each")
axes[1].set(xlabel="examples in the prompt", ylabel="probability", ylim=(0, 1.05))
axes[1].set_title("belief in the true concept")
axes[2].set(xlabel="examples in the prompt", ylabel="accuracy", ylim=(0, 1.05))
axes[2].set_title("answers to the query")
axes[2].legend(fontsize=8, loc="lower right")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# The model must tell the concepts apart. Compare mixtures of 2, 8 and 32 concepts at
# 0, 2 and 8 examples of 3 tokens. What happens to the accuracy?
#
# A worked solution is in :doc:`/exercises/reasoning`.
