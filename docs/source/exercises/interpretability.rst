Exercises: generativeaikit.interpretability
===========================================

.. include:: /_generated/nav/interpretability.rst

Worked solutions to the exercises at the end of the gallery examples. Each solution
loads the bundled checkpoint that its example uses and runs in about a second.

1. Is a token attracted to itself?
----------------------------------

From :doc:`/api/gallery/interpretability/circuits/plot_10_circuits_framework`.
Compute the QK circuit of each layer-1 head with
:func:`~generativeaikit.interpretability.qk_circuit` and its copying score. Is a token most
attracted to itself?

.. dropdown:: Solution

   No. The layer-1 heads copy through their OV circuits, but their QK circuits do not
   match a token to itself. Their copying scores are small or negative, and at most 2
   of the 16 tokens attend most to themselves. An induction head does not look for the
   current token. It looks for the token *after* an earlier copy of it, and that
   signal reaches its keys from the previous-token head in layer 0 (K-composition),
   not from the token embeddings that the QK circuit multiplies.

   .. doctest::

      >>> import numpy as np
      >>> from generativeaikit.interpretability import copying_score, qk_circuit
      >>> from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
      >>> model = unpack(checkpoint("induction"), "model")
      >>> circuits = [qk_circuit(model, 1, h) for h in range(4)]
      >>> [round(copying_score(qk), 2) for qk in circuits]
      [-0.17, 0.26, -0.62, -0.56]
      >>> [int((qk.argmax(1) == np.arange(16)).sum()) for qk in circuits]
      [0, 2, 0, 2]

2. Ablating the previous-token head
-----------------------------------

From :doc:`/api/gallery/interpretability/circuits/plot_11_induction_heads`.
Ablate L0H3 by zeroing its pattern with a hook on ``blocks.0.attn.hook_pattern`` and
recompute the second-copy accuracy and the layer-1 induction scores.

.. dropdown:: Solution

   Second-copy accuracy falls from about 0.8 to 0.16, and every induction score drops
   to 0.2 or below. Without the previous-token head the layer-1 heads cannot find the
   token that followed the earlier copy, so the circuit needs both layers. Accuracy is
   still above the 1/16 of chance because the first copy is still visible to the model.

   .. doctest::

      >>> import numpy as np
      >>> from generativeaikit.interpretability import (
      ...     induction_scores, patch_hook, repeated_tokens, run_with_cache)
      >>> from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
      >>> model = unpack(checkpoint("induction"), "model")
      >>> ids = repeated_tokens(64, 12, 16, seed=99)
      >>> l0, l1 = "blocks.0.attn.hook_pattern", "blocks.1.attn.hook_pattern"
      >>> _, cache = run_with_cache(model, ids, names=[l0])
      >>> ablate = patch_hook(np.zeros_like(cache[l0]), (slice(None), 3))
      >>> logits, ablated = run_with_cache(model, ids, names=[l1], fns={l0: ablate})
      >>> pred = logits.data.argmax(-1)
      >>> round(float((pred[:, 12:-1] == ids[:, 13:]).mean()), 2)
      0.16
      >>> induction_scores(ablated[l1], 12).round(2).tolist()
      [0.2, 0.19, 0.2, 0.05]

3. Rewriting facts at two sites
-------------------------------

From :doc:`/api/gallery/interpretability/circuits/plot_12_causal_tracing_rome`.
Edit every fourth fact at layer 0 with the key read at the subject's last token
(``subject_position=1``), as in GPT-J, and at the last token (``2``). How often does
each edit take?

.. dropdown:: Solution

   At the last token every edit takes. At the subject's last token only 7 of 12 do.
   Both edits leave about 98% of the other facts unchanged. That matches the causal
   trace: this model looks facts up at the last position, after attention has carried
   the subject there, so a key read at the subject is only partly the key that the
   MLP sees when it recalls.

   .. doctest::

      >>> import numpy as np
      >>> from generativeaikit import neural as nn
      >>> from generativeaikit.interpretability import facts, rome_edit
      >>> from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
      >>> model, task = unpack(checkpoint("facts"), "model"), facts()
      >>> def predictions(m):
      ...     with nn.no_grad():
      ...         return m(task.tokens).data[:, -1].argmax(1)
      >>> base = predictions(model)
      >>> for position in (1, 2):
      ...     success, kept = [], []
      ...     for i in range(0, 48, 4):
      ...         new = task.object_offset + (task.objects[i] - task.object_offset + 1) % 12
      ...         after = predictions(
      ...             rome_edit(model, task.tokens[i : i + 1], int(new), 0, position, task.tokens))
      ...         others = np.arange(48) != i
      ...         success.append(after[i] == new)
      ...         kept.append((after[others] == base[others]).mean())
      ...     print(position, int(sum(success)), round(float(np.mean(kept)), 2))
      1 7 0.98
      2 12 0.98

4. Patching at the last position
--------------------------------

From :doc:`/api/gallery/interpretability/circuits/plot_14_ioi_patching`.
Patch the heads at the final position only (``position=13``). Which layer-0 head loses
most of its effect, and what does that say about where it works?

.. dropdown:: Solution

   Layer 1 is unchanged, since it only matters at the last position. In layer 0, H1,
   H2 and H3 lose almost all of their effect: they work at earlier positions, moving
   name information into the later name tokens that layer 1 reads. H2 loses the most
   in absolute terms. L0H0 keeps more than half of its effect, so part of its work is
   done at the final token itself.

   .. doctest::

      >>> from generativeaikit.interpretability import ioi_prompts, logit_difference, patch_heads
      >>> from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
      >>> model, prompts = unpack(checkpoint("ioi"), "model"), ioi_prompts(200, seed=7)
      >>> def metric(logits):
      ...     return logit_difference(logits, prompts.io, prompts.s)
      >>> full = patch_heads(model, prompts.tokens, prompts.corrupted, metric).normalized
      >>> last = patch_heads(
      ...     model, prompts.tokens, prompts.corrupted, metric, position=13).normalized
      >>> full.round(2).tolist()
      [[0.42, 0.08, 0.22, 0.18], [0.15, 0.17, 0.2, 0.2]]
      >>> last.round(2).tolist()
      [[0.25, 0.0, 0.04, 0.0], [0.15, 0.17, 0.2, 0.2]]
      >>> int((full - last)[0].argmax())
      2

5. How many frequencies does grokking need?
-------------------------------------------

From :doc:`/api/gallery/interpretability/circuits/plot_16_grokking`.
Recompute the restricted loss of the final model with only the single strongest
frequency, and with the five strongest. How many frequencies does the algorithm need?

.. dropdown:: Solution

   One frequency is not enough: its restricted loss is about 1.9. The three key
   frequencies bring it to 0.02, and five give almost exactly zero. A single cosine
   :math:`\cos(w_k(a + b - c))` peaks at the right :math:`c` but is nearly as high at
   its neighbours. Summing a few frequencies makes the true answer the only peak, the
   constructive interference of Nanda et al.

   .. doctest::

      >>> from generativeaikit.interpretability import (
      ...     key_frequencies, logit_table, restricted_logits, table_loss)
      >>> from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
      >>> model = unpack(checkpoint("grokking"), "model")
      >>> table, embedding = logit_table(model), model.embed.weight.data
      >>> for n in (1, 3, 5):
      ...     loss = table_loss(restricted_logits(table, key_frequencies(embedding, n)))
      ...     print(n, f"{loss:.2f}")
      1 1.87
      3 0.02
      5 0.00

6. A fresh toy model of superposition
-------------------------------------

From :doc:`/api/gallery/interpretability/features/plot_13_superposition`.
Train a fresh :func:`~generativeaikit.interpretability.train_toy_model` of 5 features in
2 dimensions at sparsity 0.9 for 1000 steps. Does it already find the pentagon?

.. dropdown:: Solution

   Yes. All five feature dimensionalities are 2/5 to within 0.01, so 1000 steps are
   enough for this small problem to settle into the regular pentagon.

   .. doctest::

      >>> import numpy as np
      >>> from generativeaikit.interpretability import feature_dimensionality, train_toy_model
      >>> toy = train_toy_model(5, 2, 0.9, importance_decay=1.0, steps=1000)
      >>> D = feature_dimensionality(toy.W.data)
      >>> bool(np.allclose(D, 0.4, atol=0.015))
      True

7. Dictionary size
------------------

From :doc:`/api/gallery/interpretability/features/plot_17_saes`.
Train SAEs with 8 and 32 latents at :math:`\lambda = 0.2`. How many of the 13 features
does each recover with cosine above 0.95?

.. dropdown:: Solution

   Eight latents recover one feature and 32 recover 12. A dictionary smaller than the
   number of features has to merge them, so its rows point between features and match
   none well. A larger one has room for every feature, and with the penalty extra
   latents mostly die or duplicate rather than split features.

   .. doctest::

      >>> import numpy as np
      >>> from generativeaikit.interpretability import max_cosine, sparse_features, train_dictionary
      >>> from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
      >>> W = unpack(checkpoint("superposition"), "wide").W.data
      >>> true = W[np.linalg.norm(W, axis=1) > 0.5]
      >>> h = sparse_features(4000, 20, 0.9, seed=1) @ W
      >>> for n in (8, 32):
      ...     sae = train_dictionary(h, n_latents=n, l1=0.2, steps=2000, seed=0)
      ...     print(n, int((max_cosine(sae.decoder(), true) > 0.95).sum()))
      8 1
      32 12

8. Pruning an attribution graph
-------------------------------

From :doc:`/api/gallery/interpretability/features/plot_19_attribution_graphs`.
Prune the graph: keep the leaves with the highest influence until they add up to 80%
of the total, and count them. How many of the graph's nodes does the explanation need?

.. dropdown:: Solution

   Fifteen of the 134 nodes carry 80% of the leaves' influence on the logit. Influence
   is concentrated in a few subject and answer features, which is what makes pruned
   graphs readable at the scale of the paper.

   .. doctest::

      >>> import numpy as np
      >>> from generativeaikit.interpretability import attribution_graph, facts, graph_influence
      >>> from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
      >>> arrays, task = checkpoint("facts"), facts()
      >>> model = unpack(arrays, "model")
      >>> transcoders = [unpack(arrays, f"tc{i}") for i in range(2)]
      >>> graph = attribution_graph(model, transcoders, task.tokens[5:6], int(task.objects[5]))
      >>> leaves = np.array([kind != "output" for kind in graph.kinds])
      >>> ranked = np.sort(graph_influence(graph)[leaves])[::-1]
      >>> n = int(np.searchsorted(np.cumsum(ranked), 0.8 * ranked.sum()) + 1)
      >>> n, len(graph.labels)
      (15, 134)
