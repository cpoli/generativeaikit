r"""
Residual Flows (2019)
=====================

An invertible residual network has :math:`\log\det(I + J) = \sum_k (-1)^{k+1}
\operatorname{tr}(J^k)/k`. Cutting the series short makes the reported likelihood wrong, and
training finds the networks for which it is most wrong. Chen, Behrmann, Duvenaud and Jacobsen
stop at a random term :math:`N` and reweight,

.. math:: \log\det(I + J) = \mathbb{E}_N \sum_{k=1}^{N}
   \frac{(-1)^{k+1}}{k} \frac{\operatorname{tr}(J^k)}{P(N \ge k)},

which has no bias and a finite cost. Here the traces are exact; the paper also estimates them
with random vectors. :func:`~generativeaikit.flows.russian_roulette_log_det` is the estimator
and ``ResidualFlow(roulette=p)`` trains with it.
"""

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets, flows
from generativeaikit import neural as nn
from generativeaikit.flows.visualizers import plots

# %%
# The estimator
# -------------
# On one matrix, the truncated series is off by a fixed amount. The roulette average converges
# to the exact value.
gen = np.random.default_rng(0)
matrix = gen.normal(size=(4, 4))
matrix *= 0.7 / np.linalg.norm(matrix, 2)
exact = np.linalg.slogdet(np.eye(4) + matrix)[1]
one = nn.Tensor(matrix[None])
truncated = {k: flows.power_series_log_det(one, k).data[0] for k in range(1, 11)}
copies = nn.Tensor(np.tile(matrix, (50000, 1, 1)))
draws = flows.russian_roulette_log_det(copies, p=0.4, kept=1, seed=0).data
error = draws.std() / np.sqrt(len(draws))
print(
    f"exact {exact:.4f}, two terms {truncated[2]:.4f}, roulette {draws.mean():.4f} +- {error:.4f}"
)
assert abs(draws.mean() - exact) < 4 * error < 0.1 * abs(truncated[2] - exact)

# %%
# Training with a biased likelihood
# ---------------------------------
# Three flows are trained on the moons, then their true likelihood is computed with 80 terms.
# The truncated ones claim far more than they have.
train, test = datasets.moons(2000, seed=0).x, datasets.moons(1000, seed=1).x
settings = {
    "1 term": {"terms": 1},
    "2 terms": {"terms": 2},
    "roulette": {"terms": 2, "roulette": 0.5},
}
claimed, true, models = {}, {}, {}
for name, options in settings.items():
    layers = [flows.ResidualFlow(2, hidden=[32, 32], rng=i, **options) for i in range(6)]
    f = flows.FlowSequence(layers)
    flows.fit_flow(f, train, steps=500, lr=0.01)
    claimed[name] = -np.mean([flows.log_prob(f, test).data.mean() for _ in range(20)])
    for layer in layers:
        layer.terms, layer.roulette = 80, None
    true[name] = -flows.log_prob(f, test).data.mean()
    models[name] = f
    print(f"{name:8s}: claimed NLL {claimed[name]:.3f}, true NLL {true[name]:.3f}")
assert true["1 term"] - claimed["1 term"] > 0.5
assert abs(true["roulette"] - claimed["roulette"]) < 0.02
assert true["roulette"] < min(true["1 term"], true["2 terms"])

# %%
# The pictures
# ------------
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].plot(list(truncated), list(truncated.values()), "o-", label="truncated series")
axes[0].axhline(exact, color="k", ls=":", label="exact")
axes[0].axhline(draws.mean(), color="C1", ls="--", label="mean of the roulette")
axes[0].set(xlabel="terms", ylabel=r"$\log\det(I + J)$", title="One matrix")
axes[0].legend()
position = np.arange(3)
axes[1].bar(position - 0.2, list(claimed.values()), 0.4, label="claimed")
axes[1].bar(position + 0.2, list(true.values()), 0.4, label="true")
axes[1].set_xticks(position, list(settings))
axes[1].set(
    ylabel="NLL on held-out moons (nats)", title="Claimed and true likelihood", ylim=(0, 2.4)
)
axes[1].legend(loc="upper left", ncols=2)
plots.plot_density(lambda x: flows.log_prob(models["roulette"], x).data, lim=2.5, ax=axes[2])
axes[2].set_title("Trained with the roulette")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# How many terms does the roulette compute on average, and what is left of the bias?
#
# A worked solution is in :doc:`/exercises/flows`.
