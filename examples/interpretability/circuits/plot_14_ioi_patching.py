r"""
Activation patching and the IOI circuit (Wang et al., 2022)
===========================================================

In "when Mary and John went to the store, John gave a drink to", a model should
answer *Mary*, the indirect object (IO), not *John*, the repeated subject (S). Wang
et al. found the circuit for this in GPT-2 small with *activation patching*. Run the
model on a corrupted prompt, overwrite one activation with its value from the clean
run, and see how much of the clean behaviour comes back:

.. math::

   \text{effect}(a) = \frac{m(\text{corrupt} \mid a \leftarrow a_\text{clean})
   - m(\text{corrupt})}{m(\text{clean}) - m(\text{corrupt})},
   \qquad m = \text{logit}(\text{IO}) - \text{logit}(\text{S}).

An effect of 1 means the activation carries everything that distinguishes the runs.
The corrupted prompts replace both earlier names by fresh ones (Wang et al.'s "ABC"
distribution). The subject at position 9 is kept, so what is lost is *which* earlier
name is not repeated.

The model is the bundled 2-layer, 4-head transformer (with MLPs) trained on 14-token
IOI prompts over 8 names.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import neural as nn
from generativeaikit.interpretability import (
    ioi_prompts,
    logit_difference,
    patch_heads,
    patch_scan,
    residual_names,
    run_with_cache,
)
from generativeaikit.interpretability.utils.checkpoints import checkpoint, unpack
from generativeaikit.interpretability.visualizers import plot_heatmap, plot_patching

model = unpack(checkpoint("ioi"), "model")
prompts = ioi_prompts(200, seed=7)


def metric(logits: np.ndarray) -> float:
    return logit_difference(logits, prompts.io, prompts.s)


with nn.no_grad():
    clean_logits = model(prompts.tokens).data
accuracy = (clean_logits[:, -1].argmax(1) == prompts.io).mean()
print(f"IO is the top answer on {accuracy:.0%} of clean prompts")
assert accuracy == 1.0

# %%
# Patch the residual stream
# -------------------------
# Restoring the input embedding at the two earlier names (positions 1 and 3)
# recovers part of the logit difference, and no other input position matters. By the
# last residual, everything sits at the final position. Between them, after block 0,
# the information is spread over the prompt and only partly moved to the end: the
# moving is finished by block 1's attention.
result = patch_scan(model, prompts.tokens, prompts.corrupted, residual_names(model), metric)
effect = result.normalized
print(f"logit difference: clean {result.clean:.2f}, corrupt {result.corrupt:.2f}")
print("embedding at the names", effect[0, [1, 3]].round(2).tolist())
print(f"after block 0 at the end {effect[1, -1]:.2f}")
assert result.clean > result.corrupt + 5
assert np.all(effect[0, [1, 3]] > 0.15)
assert np.abs(np.delete(effect[0], [1, 3])).max() < 1e-10
assert abs(effect[2, -1] - 1.0) < 1e-10 and np.abs(effect[2, :-1]).max() < 1e-10
assert 0.2 < effect[1, -1] < 0.6

# %%
# Patch each head
# ---------------
# Patching one head's output at every position: L0H0 restores the most, and every
# layer-1 head restores some. The tiny model spreads the work over many heads rather
# than the crisp name-mover and S-inhibition classes of GPT-2 small.
heads = patch_heads(model, prompts.tokens, prompts.corrupted, metric).normalized
print("head effects\n", heads.round(2))
assert heads.argmax() == 0
assert np.all(heads[1] > 0.1)

# %%
# Where layer 1 looks
# -------------------
# From the final position, L1H3 attends mostly to S2, the repeated name, which is the
# signal "this name is the subject, do not answer it".
_, cache = run_with_cache(model, prompts.tokens, names=["blocks.1.attn.hook_pattern"])
pattern = cache["blocks.1.attn.hook_pattern"][:, :, -1]
rows = np.arange(len(pattern))
to_s2 = pattern[:, :, 9].mean(0)
to_io = pattern[rows, :, prompts.io_position].mean(0)
print("attention to S2", to_s2.round(2).tolist(), "to IO", to_io.round(2).tolist())
assert to_s2.argmax() == 3 and to_s2[3] > 0.3

# %%
# Plots
# -----
words = ["when", "A", "and", "B", "went", "to", "the", "store", ",", "S", "gave", "a", "drink"]
fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
plot_patching(result, axes[0])
axes[0].set_xticks(range(14), [*words, "to"], rotation=90, fontsize=7)
axes[0].set_title("residual patching")
plot_heatmap(heads, axes[1], [f"H{h}" for h in range(4)], ["L0", "L1"], "head patching")
fig.tight_layout()
plt.show()

# %%
# Exercise
# --------
# Patch the heads at the final position only (``position=13``). Which layer-0 head
# loses most of its effect, and what does that say about where it works?
#
# A worked solution is in :doc:`/exercises/interpretability`.
