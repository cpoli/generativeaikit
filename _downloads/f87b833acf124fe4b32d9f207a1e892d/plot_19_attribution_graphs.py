r"""
Attribution graphs from transcoders (Ameisen et al., 2025)
==========================================================

SAEs find features but not how they connect. Ameisen et al. replace each MLP with a
*transcoder*, a sparse dictionary trained to map the MLP's input to its output. On one
prompt they then freeze the attention patterns and norm scales and add the
transcoder's error as a constant. The *replacement model* reproduces the real one
exactly and is linear in its leaves: token embeddings, active features and errors.
Every node's value then splits into edge weights, gradient times value,

.. math::

   v_\text{node} = v_\text{node}(\mathbf 0) + \sum_{s \in \text{leaves}}
   \frac{\partial v_\text{node}}{\partial a_s}\, a_s ,
   \qquad
   \text{influence} = \bigl[(I - \hat A)^{-1} - I\bigr]_\text{logit},

and the total influence of a node on the logit sums the products of normalized
edge weights along every path. The result is a graph of the computation on that one
prompt, which a person can read.

The model is the facts transformer of the causal-tracing example, with two bundled
64-latent transcoders, one per MLP.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    attribution_graph,
    dictionary_stats,
    facts,
    graph_influence,
    run_with_cache,
)
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.visualizers import plot_attribution_graph, plot_bars

arrays = checkpoint("facts")
model = unpack(arrays, "model")
transcoders = [unpack(arrays, f"tc{i}") for i in range(2)]
task = facts()

# %%
# Transcoders
# -----------
# Each transcoder predicts its MLP's output from its input with over 99% of the
# variance explained, using about 20 of 64 latents per token.
names = [f"blocks.{i}.hook_mlp_{io}" for i in range(2) for io in ("in", "out")]
_, cache = run_with_cache(model, task.tokens, names=names)
for i, tc in enumerate(transcoders):
    xin = cache[f"blocks.{i}.hook_mlp_in"].reshape(-1, 32)
    yout = cache[f"blocks.{i}.hook_mlp_out"].reshape(-1, 32)
    stats = dictionary_stats(tc, xin, yout)
    print(f"transcoder {i}: explained variance {stats.explained_variance:.4f}, L0 {stats.l0:.1f}")
    assert stats.explained_variance > 0.99 and stats.l0 < 32

# %%
# The graph of one fact
# ---------------------
# The graph's logit equals the model's, and every node is its baseline plus the sum
# of its incoming edges. The error nodes carry about 1% of the logit, so the
# features explain almost all of it.
i = 5
ids, target = task.tokens[i : i + 1], int(task.objects[i])
graph = attribution_graph(model, transcoders, ids, target)
with nn.no_grad():
    logit = float(model(ids).data[0, -1, target])
kinds = np.array(graph.kinds)
direct = graph.adjacency[-1]
print(f"{len(graph.labels)} nodes; logit {logit:.2f} = graph {graph.values[-1]:.2f}")
for kind in ("input", "feature", "error"):
    print(f"  direct from {kind}s: {direct[kinds == kind].sum():+.2f}")
assert abs(graph.values[-1] - logit) < 1e-8
assert np.allclose(graph.values, graph.baseline + graph.adjacency.sum(axis=1), atol=1e-8)
assert abs(direct[kinds == "error"].sum()) < 0.05 * logit

# %%
# Subject features and answer features
# ------------------------------------
# Rank features by influence and compare graphs. Facts 4 and 5 share a subject, while
# fact 10 is about another subject. Layer-0 features on the subject's second token are
# largely shared by the same subject's two facts and by no other subject's. Layer-1
# features at the last token differ for every fact: they write the answer.
influence = graph_influence(graph)


def top_features(row: int, prefix: str, position: int, k: int = 5) -> set[str]:
    g = attribution_graph(model, transcoders, task.tokens[row : row + 1], int(task.objects[row]))
    inf = graph_influence(g)
    ranked = [
        g.labels[j]
        for j in np.argsort(-inf)
        if g.labels[j].startswith(prefix) and g.labels[j].endswith(f"@{position}")
    ]
    return set(ranked[:k])


subject = {row: top_features(row, "L0F", 1) for row in (4, 5, 10)}
answer = {row: top_features(row, "L1F", 2) for row in (4, 5)}
print("shared subject features, same subject:", sorted(subject[4] & subject[5]))
print("shared subject features, other subject:", sorted(subject[4] & subject[10]))
assert task.subject[4] == task.subject[5] != task.subject[10]
assert len(subject[4] & subject[5]) >= 3 and not subject[4] & subject[10]
assert not answer[4] & answer[5]

# %%
# Plots
# -----
order = np.argsort(-influence)[:12]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
plot_attribution_graph(graph, axes[0], top=25)
axes[0].set_title(f"attribution graph of fact {i}")
plot_bars(influence[order], [graph.labels[k] for k in order], axes[1], title="influence")
axes[1].tick_params(axis="x", rotation=60)
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Prune the graph: keep the leaves with the highest influence until they add up to 80%
# of the total, and count them. How many of the graph's nodes does the explanation
# need?
#
# A worked solution is in :doc:`/exercises/interpretability`.
