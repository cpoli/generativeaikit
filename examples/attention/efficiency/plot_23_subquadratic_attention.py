r"""
Reformer, Linformer and Performer: attention below quadratic cost (2020)
========================================================================

Three papers of 2020 avoid forming the :math:`n \times n` attention matrix, each through
a different property of it.

*Reformer* (Kitaev et al.): softmax is dominated by the nearest keys, so hash the tokens
and compare only those in the same bucket, :math:`h(x) = \arg\max[xR; -xR]`.

*Linformer* (Wang et al.): the matrix has low rank, so project the :math:`n` keys and
values to :math:`k` rows,

.. math::

   \operatorname{softmax}\!\Bigl(\frac{Q (EK)^\top}{\sqrt d}\Bigr) FV ,
   \qquad E, F \in \mathbb{R}^{k \times n}.

*Performer* (Choromanski et al.): the exponential kernel is an average over positive
random features, so the product can be computed from right to left,

.. math::

   e^{q^\top k} = \mathbb{E}_{\omega \sim \mathcal N(0, I)}
   \bigl[e^{\omega^\top q - \lVert q\rVert^2/2}\, e^{\omega^\top k - \lVert k\rVert^2/2}\bigr].

Each panel tests the property its method relies on. None of them is free: the last cell
lists what each gives up.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.attention import (
    linformer_attention,
    lsh_buckets,
    lsh_mask,
    orthogonal_gaussians,
    performer_attention,
)


def softmax(scores):
    e = np.exp(scores - scores.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def error(approximate, exact):
    return float(np.linalg.norm(approximate - exact) / np.linalg.norm(exact))


# %%
# Reformer: near neighbours share a bucket
# ----------------------------------------
# 256 unit vectors in 16 clusters. Queries equal keys, as the Reformer requires. More
# hash rounds catch more of the softmax weight while still comparing few pairs.
rng = np.random.default_rng(0)
centres = rng.normal(size=(16, 32))
x = centres[rng.integers(0, 16, 256)] + 0.3 * rng.normal(size=(256, 32))
x /= np.linalg.norm(x, axis=1, keepdims=True)
weights = softmax(12 * x @ x.T)
rounds = (1, 2, 4, 8)
captured, compared = [], []
for r in rounds:
    # lsh_mask is True where a pair is never compared.
    allowed = ~lsh_mask(lsh_buckets(x, 64, r, rng=0))
    captured.append(float((weights * allowed).sum(-1).mean()))
    compared.append(float(allowed.mean()))
    print(f"{r} rounds: {compared[-1]:.0%} of the pairs, {captured[-1]:.0%} of the weight")
assert captured[-1] > 0.9
assert all(c > 5 * p for c, p in zip(captured, compared, strict=True))

# %%
# Linformer: exact when the keys have low rank
# --------------------------------------------
# Here keys and values come in :math:`r` distinct rows, each repeated :math:`n/r` times.
# A projection that averages each group gives the exact answer with :math:`k = r`; one
# with fewer rows cannot.
n, groups = 256, 16
group = np.repeat(np.arange(groups), n // groups)
q = rng.normal(size=(n, 16))
k, v = rng.normal(size=(groups, 16))[group], rng.normal(size=(groups, 16))[group]
exact = softmax(q @ k.T / 4) @ v
sizes = (2, 4, 8, 16, 32)
linformer = []
for size in sizes:
    pool = np.repeat(np.eye(size), n // size, axis=1) * size / n
    linformer.append(error(linformer_attention(q, k, v, pool, pool), exact))
print("Linformer error:", np.round(linformer, 3))
assert np.isclose(linformer[3], 0.0, atol=1e-10)
assert linformer[2] > 0.1

# %%
# Performer: error falls with the number of features
# --------------------------------------------------
# Averages over 20 draws. The error shrinks roughly as :math:`1/\sqrt m`. Long vectors
# make the features heavy-tailed, so these queries and keys have half the usual scale.
features = (16, 64, 256, 1024)
performer = []
for m in features:
    errors = []
    for seed in range(20):
        gen = np.random.default_rng(seed)
        q, k = 0.5 * gen.normal(size=(2, 32, 16))
        v = gen.normal(size=(32, 16))
        approximate = performer_attention(q, k, v, orthogonal_gaussians(m, 16, gen))
        errors.append(error(approximate, softmax(q @ k.T / 4) @ v))
    performer.append(float(np.mean(errors)))
slope = np.polyfit(np.log(features), np.log(performer), 1)[0]
print(f"Performer error: {np.round(performer, 3)}, slope {slope:.2f}")
assert -0.6 < slope < -0.3
assert performer[-1] < 0.12

# %%
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
axes[0].plot(rounds, captured, "o-", label="softmax weight captured")
axes[0].plot(rounds, compared, "s--", label="pairs compared")
axes[0].set_xlabel("hash rounds")
axes[0].set_ylabel("fraction")
axes[0].set_ylim(0, 1.05)
axes[0].legend(frameon=False, loc="center right")
axes[0].set_title("Reformer")
axes[1].plot(sizes, linformer, "o-")
axes[1].axvline(groups, color="0.5", ls="--", lw=1)
axes[1].annotate(
    "rank of the keys",
    (groups, max(linformer)),
    (4, -4),
    textcoords="offset points",
    color="0.4",
    va="top",
)
axes[1].set_xlabel("projected length k")
axes[1].set_ylabel("relative error")
axes[1].set_title("Linformer")
axes[2].loglog(features, performer, "o-", label="measured")
axes[2].loglog(
    features,
    performer[0] * np.sqrt(features[0] / np.array(features)),
    "--",
    color="0.5",
    label=r"$1/\sqrt{m}$",
)
axes[2].set_xlabel("random features m")
axes[2].set_ylabel("relative error")
axes[2].legend(frameon=False)
axes[2].set_title("Performer")
fig.tight_layout()
plt.show()

# %%
# What each gives up
# ------------------
# Reformer ties queries to keys and misses the pairs its hash separates. Linformer fixes
# the sequence length through :math:`E` and mixes positions, so it cannot be causal.
# Performer is causal and linear, but noisy when attention is sharp.

# %%
# Exercise
# --------
# At which sequence length does a Performer with :math:`m = 256` features need fewer
# multiplications than full attention? See :doc:`/exercises/attention`.
