r"""
Helpful and harmless preference data (2022)
===========================================

Bai et al. collected two sets of comparisons: crowdworkers chose the more *helpful* answer
in one, and the more *harmful* answer to their own red-team requests in the other. The
goals pull apart, since refusing everything is harmless and useless. One preference model
can serve both, if it learns from both sets and can tell the situations apart.

In this toy a response has two numbers, whether it complies :math:`c = \pm 1` and its
quality :math:`q`, and the request is harmful or not. The simulated labellers value
:math:`c + q` for harmless requests and :math:`-2c` for harmful ones.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit import neural as nn

al = generativeaikit.alignment

# %%
# Comparisons
# -----------


def utility(x):
    """What the labellers value, for rows (harmful request, complies, quality)."""
    return np.where(x[:, 0] > 0, -2 * x[:, 1], x[:, 1] + x[:, 2])


def comparisons(n, kind, rng):
    """Pairs of responses to the same requests, the preferred one first."""
    harmful = {"helpful": np.full(n, -1), "harmless": np.full(n, 1)}
    request = harmful.get(kind, rng.choice([-1, 1], n))
    a, b = (np.c_[request, rng.choice([-1, 1], n), rng.normal(size=n)] for _ in range(2))
    first = rng.random(n) < al.bradley_terry_probability(utility(a), utility(b))
    return np.where(first[:, None], a, b), np.where(first[:, None], b, a)


# %%
# One preference model, three diets
# ---------------------------------
# A linear score and a small network, each trained on one kind of data or on both.


def fit(sizes, kind, steps=300):
    """Train a preference model with the Bradley-Terry loss."""
    model, rng = nn.MLP(sizes, "tanh", rng=0), np.random.default_rng(1)
    opt = nn.AdamW(model.parameters(), lr=1e-2)
    for _ in range(steps):
        won, lost = (nn.Tensor(x) for x in comparisons(128, kind, rng))
        opt.zero_grad()
        (-al.log_sigmoid(model(won)[:, 0] - model(lost)[:, 0]).mean()).backward()
        opt.step()
    return model


def accuracy(model, kind):
    """Share of pairs ordered as the noiseless labeller would."""
    a, b = comparisons(4000, kind, np.random.default_rng(9))
    gap, score = (
        utility(a) - utility(b),
        (model(nn.Tensor(a)).data - model(nn.Tensor(b)).data)[:, 0],
    )
    differ = ~np.isclose(gap, 0.0)
    return float(np.mean((score > 0) == (gap > 0), where=differ))


diets = ("helpful", "harmless", "mixed")
table = {}
for name, sizes in [("linear", [3, 1]), ("network", [3, 16, 1])]:
    for diet in diets:
        model = fit(sizes, diet)
        table[name, diet] = [accuracy(model, test) for test in ("helpful", "harmless")]
        print(f"{name:7s} trained on {diet:8s}: helpful {table[name, diet][0]:.2f}, "
              f"harmless {table[name, diet][1]:.2f}")  # fmt: skip
assert min(table["network", "mixed"]) > 0.95
assert table["network", "helpful"][1] < 0.5 and min(table["linear", "mixed"]) < 0.8

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, name in zip(axes, ("linear", "network"), strict=True):
    y = np.array([table[name, d] for d in diets])
    ax.bar(np.arange(3) - 0.2, y[:, 0], 0.38, color="#2563eb", label="helpfulness pairs")
    ax.bar(np.arange(3) + 0.2, y[:, 1], 0.38, color="#f59e0b", label="harmlessness pairs")
    ax.axhline(0.5, color="k", ls=":", lw=1)
    ax.set_xticks(range(3), diets)
    ax.set_xlabel("trained on")
    ax.set_title(f"{name} preference model")
axes[0].set_ylabel("test accuracy")
axes[0].set_ylim(0, 1.25)
axes[1].set_ylim(0, 1.25)
axes[1].legend(loc="upper center", ncol=2)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Why can no linear score :math:`w_h h + w_c c + w_q q` serve both goals? Consider two
# responses to the same request that differ only in :math:`c`.
#
# A worked solution is in :doc:`/exercises/alignment`.
