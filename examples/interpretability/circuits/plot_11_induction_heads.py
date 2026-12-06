r"""
Induction heads (Olsson et al., 2022)
=====================================

An *induction head* completes patterns: having seen ``... A B ...``, at the next ``A``
it attends to the ``B`` that followed it last time and copies it. It needs two heads
in two layers. A *previous-token head* writes each token's predecessor into its
residual stream, and the induction head's key reads that (K-composition), so the query
``A`` matches the position whose previous token was ``A``:

.. math::

   \mathrm{attn}(t \to s) \text{ is high when } x_{s-1} = x_t,
   \qquad \text{prediction at } t = x_s .

On a random sequence repeated once, induction gives a sharp signature. Loss on the
first copy stays at chance, loss on the second copy is low, and the attention of
position :math:`t` sits on :math:`t - \text{half} + 1`. Olsson et al. tie the
appearance of these heads to the "phase change" in in-context learning.

The model is the bundled 2-layer attention-only transformer of the previous example.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit.interpretability import (
    induction_scores,
    previous_token_scores,
    repeated_tokens,
    run_with_cache,
)
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.visualizers import plot_attention, plot_bars

model = unpack(checkpoint("induction"), "model")
half = 12
ids = repeated_tokens(64, half, 16, seed=99)
names = ["blocks.0.attn.hook_pattern", "blocks.1.attn.hook_pattern"]
logits, cache = run_with_cache(model, ids, names=names)
logits = np.asarray(getattr(logits, "data", logits))

# %%
# Previous-token and induction scores
# -----------------------------------
# L0H3 attends to the previous token almost always. Three layer-1 heads attend to
# the induction position most of the time; on these tokens no layer-0 head does.
prev = previous_token_scores(cache[names[0]])
ind1 = induction_scores(cache[names[1]], half)
ind0 = induction_scores(cache[names[0]], half)
print("previous-token, layer 0", prev.round(2).tolist())
print("induction, layer 1     ", ind1.round(2).tolist())
print("induction, layer 0     ", ind0.round(2).tolist())
assert prev[3] > 0.9
assert np.all(ind1[:3] > 0.5) and ind1[3] < 0.2
assert ind0.max() < 0.1

# %%
# In-context learning
# -------------------
# The first copy is random, so its next tokens are unpredictable (chance is 1/16).
# The second copy is predicted from context.
pred = logits.argmax(-1)
first = (pred[:, : half - 1] == ids[:, 1:half]).mean()
second = (pred[:, half:-1] == ids[:, half + 1 :]).mean()
print(f"next-token accuracy: first copy {first:.2f}, second copy {second:.2f}")
assert first < 0.1 and second > 0.75

# %%
# The induction stripe
# --------------------
# L1H0's attention on one sequence: on the second copy, each query attends to the
# diagonal offset ``half - 1`` positions back, the token after its earlier twin.
pattern = cache[names[1]][0, 0]
stripe = pattern[np.arange(half, 2 * half), np.arange(1, half + 1)].mean()
print(f"mean attention on the stripe {stripe:.2f}")
assert stripe > 0.5

fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
heads = [f"H{h}" for h in range(4)]
plot_bars(prev, heads, axes[0], title="layer 0: previous-token score")
plot_bars(ind1, heads, axes[1], title="layer 1: induction score")
plot_attention(pattern, [str(t) for t in ids[0]], axes[2])
axes[2].set_title("L1H0 attention")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Ablate L0H3 by zeroing its pattern with a hook on ``blocks.0.attn.hook_pattern``
# and recompute the second-copy accuracy and the layer-1 induction scores.
#
# A worked solution is in :doc:`/exercises/interpretability`.
