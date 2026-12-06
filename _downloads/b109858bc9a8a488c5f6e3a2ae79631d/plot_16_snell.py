r"""
Scaling LLM test-time compute optimally can be more effective than scaling parameters (2024)
=============================================================================================

Snell, Lee, Xu and Kumar asked when it pays to spend compute at inference, sampling
many answers and choosing among them, rather than training a larger model. With
:math:`k` samples of a model with :math:`N` parameters, answering costs about

.. math::

   C_{\text{inference}} = 2\,N\,T\,k

FLOPs for :math:`T` generated tokens. Their finding: on problems the base model can
partly solve, sampling and verifying beats a larger model at matched compute; on
problems it cannot, nothing replaces scale. Here every addition model of the
``emergence`` checkpoint drew 16 answers per problem at temperature 1, checked by
``generativeaikit.datasets.verify``. Three selection rules: majority vote, best-of-:math:`k`
by the model's own log-probability, and pass@:math:`k` (an oracle verifier, an upper
bound).
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit

sc = generativeaikit.scaling
t = sc.checkpoint_table("emergence")
N, answers, solved, logp = t["params"], t["answers"], t["solved"], t["logp"]
ks = [1, 2, 4, 8, 16]
T = float(np.mean(t["mask"].sum(axis=1)))
vote = np.array(
    [[sc.majority_vote_accuracy(a, s, k) for k in ks] for a, s in zip(answers, solved, strict=True)]
)
best = np.array(
    [[sc.best_of_n_accuracy(s, lp, k) for k in ks] for s, lp in zip(solved, logp, strict=True)]
)
cover = np.array([[float(np.mean(sc.pass_at_k(16, s.sum(axis=1), k))) for k in ks] for s in solved])

# %%
# Sampling against size
# ---------------------
# Every model gains from more samples, and the oracle's coverage shows how much a better
# verifier could add. The 14k model with four samples beats one sample of the 25k
# model, at 2.3 times its inference compute and about half its training compute. But
# the 6.6k model with sixteen samples stays far below one sample of the 14k model:
# where the base model is weak, sampling cannot stand in for parameters.

for n, v, b, c in zip(N, vote, best, cover, strict=True):
    print(
        f"N = {n:>6.0f}: vote {v[0]:.2f} -> {v[-1]:.2f}, best-of-k {b[-1]:.2f}, pass@16 {c[-1]:.2f}"
    )
assert np.all(vote[1:, -1] >= vote[1:, 0]) and np.all(best[1:, -1] >= best[1:, 0])
assert np.all(cover[:, -1] >= np.maximum(vote[:, -1], best[:, -1]))
assert best[4, 2] > best[5, 0]  # 14k x 4 samples beats 25k x 1
assert best[3, -1] < best[4, 0] and vote[3, -1] < vote[4, 0]  # 6.6k x 16 loses to 14k x 1

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
colours = plt.get_cmap("viridis")(np.linspace(0.1, 0.9, N.size))
for i, colour in enumerate(colours):
    flops = 2 * N[i] * T * np.array(ks)
    axes[0].semilogx(flops, best[i], "o-", c=colour, label=f"N = {N[i]:.0f}")
    axes[1].semilogx(flops, vote[i], "o-", c=colour, label=f"N = {N[i]:.0f}")
    axes[0].semilogx(flops, cover[i], ":", c=colour)
axes[0].set(
    xlabel="inference FLOPs per problem",
    ylabel="accuracy",
    title="best-of-k by log-probability (dotted: pass@k)",
    ylim=(-0.02, 1.02),
)
axes[1].set(
    xlabel="inference FLOPs per problem",
    ylabel="accuracy",
    title="majority vote",
    ylim=(-0.02, 1.02),
)
axes[1].legend(fontsize="small")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Weighted majority voting sums each answer's probability instead of counting it. Using
# ``answers`` and ``np.exp(logp)``, implement it for :math:`k = 16` and compare it with
# both rules for each model size.
#
# A worked solution is in :doc:`/exercises/scaling`.
