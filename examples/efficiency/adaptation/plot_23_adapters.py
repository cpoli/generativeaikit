r"""
Adapters (2019)
===============

Fine-tuning a copy of a large model for every task stores the whole model every time.
Houlsby et al. froze the pretrained weights and inserted small *adapters*, a bottleneck with
a skip connection after each sublayer:

.. math::

   \operatorname{adapter}(h) = h + \phi(h D + b_D)\, U + b_U, \qquad
   D \in \mathbb R^{d \times m},\; U \in \mathbb R^{m \times d},\; m \ll d .

With :math:`U` near zero the adapter starts as the identity, so training starts from the
pretrained function. Each adapter has :math:`2md + m + d` parameters. On BERT the paper came
within 0.4% of full fine-tuning on GLUE while adding 3.6% of parameters per task.

Adapt the bundled TinyGPT to the validation plays in UPPER CASE, the task of
:doc:`/api/gallery/efficiency/adaptation/plot_11_lora`, with bottlenecks of 1 to 8.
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
ids = tok.encode("".join(c for c in datasets.shakespeare("val").upper() if c in known))
cut = int(0.8 * len(ids))
train, test = ids[:cut], ids[cut:]
gpt = ef.load_gpt()
before = ef.perplexity(gpt, test)
print(f"pretrained model on upper case: perplexity {before:.1f}")

# %%
# Bottleneck width against full fine-tuning
# -----------------------------------------
# 300 steps each, on the same batches.

full = ef.copy_model(gpt)
runs = {"full": ef.train_lm(full, train, steps=300, batch=16, lr=1e-3, seed=0)}
full_ppl, full_size = ef.perplexity(full, test), sum(p.size for p in full.parameters())
print(f"full fine-tuning: {full_size} trainable parameters, perplexity {full_ppl:.2f}")
widths = [1, 2, 4, 8]
ppl, sizes = [], []
for m in widths:
    adapted = ef.apply_adapters(gpt, bottleneck=m)
    params = ef.trainable_parameters(adapted)
    runs[f"m={m}"] = ef.train_lm(
        adapted, train, steps=300, batch=16, lr=1e-2, seed=0, params=params
    )
    ppl.append(ef.perplexity(adapted, test))
    sizes.append(sum(p.size for p in params))
    print(f"m={m}: {sizes[-1]} trainable parameters, perplexity {ppl[-1]:.2f}")
assert all(a > b for a, b in zip(ppl[:-1], ppl[1:], strict=True))  # width helps
assert max(ppl) < 0.2 * before  # 1.3% of the parameters already do most of the work
assert full_ppl < ppl[-1] < 1.3 * full_ppl  # full fine-tuning is still better here
assert sizes[-1] < 0.08 * full_size

# %%
# An independent check
# --------------------
# Four adapters of :math:`2md + m + d` parameters account for every trainable number; the
# pretrained weights are bit for bit unchanged; and a fresh adapter is the identity.

d = 32
assert sizes == [4 * (2 * m * d + m + d) for m in widths]
wrapped = adapted.blocks[0].attn.proj
assert np.array_equal(wrapped.base.weight.data, gpt.blocks[0].attn.proj.weight.data)
x = test[:64].reshape(2, 32)
with nn.no_grad():
    assert np.array_equal(ef.apply_adapters(gpt, 8)(x).data, gpt(x).data)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_curves({k: v.losses for k, v in runs.items()}, smooth=20, ax=ax1)
ax1.set_title("Fine-tuning loss on upper-case text")
plots.plot_sweep(sizes, {"adapters": ppl}, baseline=full_ppl, xlabel="trainable parameters", ax=ax2)
ax2.set_xscale("log")
ax2.set_title("Bottleneck 1, 2, 4, 8 against full fine-tuning (dashed)")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# A LoRA update merges into the frozen weight after training. Can an adapter be merged in the
# same way? Look at :math:`f(x) + f(-x) - 2 f(0)` for the adapted layer :math:`f`.
#
# A worked solution is in :doc:`/exercises/efficiency`.
