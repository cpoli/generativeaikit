r"""
LoRA (2021)
===========

Hu et al. froze the pretrained weights and trained only a low-rank update:

.. math::

   h = x W_0 + \frac{\alpha}{r}\, x A B, \qquad
   A \in \mathbb R^{d_\text{in} \times r},\; B \in \mathbb R^{r \times d_\text{out}},\;
   B_0 = 0 ,

so training starts at the pretrained function, the trainable count falls from
:math:`d_\text{in} d_\text{out}` to :math:`r(d_\text{in} + d_\text{out})`, and
after training :math:`W_0 + \tfrac{\alpha}{r}AB` merges into one matrix with no
inference cost.

Adapt the bundled TinyGPT to a shifted domain -- the validation plays in
UPPER CASE, a distribution it has rarely seen -- with full fine-tuning and with
LoRA at ranks 1 to 8 on every linear layer.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import efficiency as ef
from generativeaikit import neural as nn
from generativeaikit.efficiency.visualizers import plots

tok = ef.tokenizer()
known = set(tok.chars)
text = "".join(c for c in datasets.shakespeare("val").upper() if c in known)
ids = tok.encode(text)
cut = int(0.8 * len(ids))
train, test = ids[:cut], ids[cut:]
gpt = ef.load_gpt()
before = ef.perplexity(gpt, test)
print(f"pretrained model on upper case: perplexity {before:.1f}")

# %%
# Full fine-tuning against LoRA
# -----------------------------
# 300 steps each; LoRA uses a 10x larger learning rate, as is usual.

full = ef.copy_model(gpt)
runs = {"full": ef.train_lm(full, train, steps=300, batch=16, lr=1e-3, seed=0)}
results = {"full": (ef.perplexity(full, test), sum(p.size for p in full.parameters()))}
ranks = [1, 2, 4, 8]
for r in ranks:
    lora = ef.apply_lora(gpt, rank=r)
    params = ef.trainable_parameters(lora)
    runs[f"r={r}"] = ef.train_lm(lora, train, steps=300, batch=16, lr=1e-2, seed=0, params=params)
    results[f"r={r}"] = (ef.perplexity(lora, test), sum(p.size for p in params))
for name, (ppl, n) in results.items():
    print(f"{name:5s} {n:6d} trainable parameters, perplexity {ppl:.2f}")
ppl = [results[f"r={r}"][0] for r in ranks]
assert all(a > b for a, b in zip(ppl[:-1], ppl[1:], strict=True))  # rank helps, monotonically
assert ppl[-1] < 1.05 * results["full"][0]  # r = 8 matches full fine-tuning
assert results["r=8"][1] < 0.3 * results["full"][1]

# %%
# An independent check
# --------------------
# Merging folds the adapter into the frozen weight: the merged model is a plain
# TinyGPT with the same outputs, and each update :math:`\tfrac{\alpha}{r}AB` has
# rank at most :math:`r` (count its singular values above rounding).

merged = ef.merge_lora(lora)
x = test[:64].reshape(2, 32)
with nn.no_grad():
    assert np.allclose(merged(x).data, lora(x).data, atol=1e-10)
delta = merged.blocks[0].mlp.layers[0].weight.data - gpt.blocks[0].mlp.layers[0].weight.data
singular = np.linalg.svd(delta, compute_uv=False)
assert np.sum(singular > 1e-10 * singular[0]) == 8
assert all(isinstance(m, nn.Linear) for _, m in ef.linear_layers(merged))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_curves({k: v.losses for k, v in runs.items()}, smooth=20, ax=ax1)
ax1.set_title("Fine-tuning loss on upper-case text")
plots.plot_sweep(
    [results[f"r={r}"][1] for r in ranks],
    {"LoRA": ppl},
    baseline=results["full"][0],
    xlabel="trainable parameters",
    ax=ax2,
)
ax2.set_xscale("log")
ax2.set_title("Rank 1, 2, 4, 8 against full fine-tuning (dashed)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Adapt only the attention layers (``targets`` = the four ``attn.qkv`` and
# ``attn.proj`` names) at rank 8. How much worse is it than adapting every
# layer, and how many parameters does it save?
#
# A worked solution is in :doc:`/exercises/efficiency`.
