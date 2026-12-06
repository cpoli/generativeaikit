r"""
Heavy-Hitter Oracle (2023)
==========================

The KV cache grows with every generated token. Zhang et al. observed that the
attention mass of large trained models concentrates on a few *heavy-hitter*
tokens, and that a token's attention so far predicts its attention later. H2O
keeps a fixed budget of :math:`k` keys: the most recent ones plus those with the
largest accumulated attention, evicting at step :math:`t`

.. math::

   j^\star = \arg\min_{j \in \mathcal S_t \setminus \text{recent}}
             \sum_{\tau \le t} \operatorname{softmax}\big(q_\tau K_{\mathcal S_\tau}^\top
             / \sqrt d\big)_j .

First a simulated head with heavy hitters, then the real heads of the bundled
TinyGPT -- where the premise fails, and H2O loses to a plain sliding window.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit.efficiency.visualizers import plots


def heavy_hitter_head(T: int, d: int, heavy: list[int], seed: int) -> tuple[np.ndarray, ...]:
    """Queries share a direction u; the keys at ``heavy`` point along it."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=d)
    u *= 5.0 / np.linalg.norm(u)
    q = u + 0.5 * rng.normal(size=(T, d))
    k = rng.normal(size=(T, d))
    k[heavy] = u + 0.3 * rng.normal(size=(len(heavy), d))
    return q, k, rng.normal(size=(T, d))


heavy = [0, 30, 70, 120, 180]
traces = [heavy_hitter_head(256, 16, heavy, seed) for seed in range(8)]
budgets = [8, 16, 32, 64]
policies = ["h2o", "recent", "random"]


def sweep(heads: list[tuple[np.ndarray, ...]], budgets: list[int]) -> dict[str, list[float]]:
    return {
        p: [float(np.mean([ef.evict_attention(*h, b, p).error for h in heads])) for b in budgets]
        for p in policies
    }


simulated = sweep(traces, budgets)
for i, b in enumerate(budgets):
    print(f"simulated, budget {b:2d}: " + ", ".join(f"{p} {simulated[p][i]:.3f}" for p in policies))
for p in ["recent", "random"]:
    assert all(h < 0.5 * r for h, r in zip(simulated["h2o"], simulated[p], strict=True))

# %%
# The TinyGPT heads: no heavy hitters
# -----------------------------------
# Capture the queries, keys and values of all 8 heads on 16 held-out windows of
# 32 characters. A character-level model this small attends almost only to the
# last few characters, so the recent half of H2O's budget is too small and its
# heavy-hitter half is spent on keys that no longer matter.

gpt = ef.load_gpt()
ids = ef.corpus("val")[: 16 * 32].reshape(16, 32)
names = [f"blocks.{i}.attn.qkv" for i in range(2)]
inputs = ef.record_inputs(gpt, names, lambda: gpt(ids))
heads = []
for name in names:
    layer = ef.get_submodule(gpt, name)
    qkv = (inputs[name] @ layer.weight.data + layer.bias.data).reshape(16, 32, 3, 4, 8)
    heads += [tuple(qkv[b, :, i, h] for i in range(3)) for b in range(16) for h in range(4)]
local = []
for q, k, _ in heads:
    s = q @ k.T / np.sqrt(8) + np.triu(np.full((32, 32), -np.inf), 1)
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    local.append(np.mean([p[t, max(0, t - 3) : t + 1].sum() for t in range(32)]))
print(f"TinyGPT: {np.mean(local):.0%} of the attention falls on the last 4 characters")
small = [4, 8, 16]
real = sweep(heads, small)
for i, b in enumerate(small):
    print(f"TinyGPT,   budget {b:2d}: " + ", ".join(f"{p} {real[p][i]:.3f}" for p in policies))
assert np.mean(local) > 0.8
assert all(h > r for h, r in zip(real["h2o"], real["recent"], strict=True))  # premise fails

# %%
# An independent check
# --------------------
# Recompute every bounded step by hand from the reported cache contents; check
# the budget is never exceeded, that the heavy hitters survive, that a budget of
# the full length is lossless, and that H2O with an all-recent window is the
# sliding window.

q, k, v = traces[0]
res = ef.evict_attention(q, k, v, 16, "h2o")
assert np.all(res.kept.sum(axis=1) <= 16)
for t in range(256):
    keep = np.flatnonzero(res.kept[t])
    s = q[t] @ k[keep].T / 4.0
    w = np.exp(s - s.max())
    assert np.allclose(res.out[t], w @ v[keep] / w.sum(), atol=1e-12)
assert all(res.kept[j:, j].all() for j in heavy)
assert ef.evict_attention(q, k, v, 256, "h2o").error < 1e-12
window = ef.evict_attention(q, k, v, 16, "h2o", recent=16)
assert np.array_equal(window.kept, ef.evict_attention(q, k, v, 16, "recent").kept)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
plots.plot_sweep(
    budgets, simulated, xlabel="KV budget (of 256)", ylabel="relative error", log=True, ax=axes[0]
)
axes[0].set_title("Simulated head with 5 heavy hitters")
plots.plot_sweep(
    small, real, xlabel="KV budget (of 32)", ylabel="relative error", log=True, ax=axes[1]
)
axes[1].set_title("TinyGPT heads: local attention")
plots.plot_matrix(
    res.kept.astype(float),
    title="H2O cache per step (budget 16)",
    cmap="Blues",
    colorbar=False,
    ax=axes[2],
)
axes[2].set_xlabel("key position")
axes[2].set_ylabel("decoding step")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# On the TinyGPT heads at budget 8, vary H2O's recent window from 0 to 8. Which
# split between heavy hitters and recent tokens gives the lowest error, and is
# it ever better than the sliding window?
#
# A worked solution is in :doc:`/exercises/efficiency`.
