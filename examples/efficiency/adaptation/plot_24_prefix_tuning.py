r"""
Prefix tuning (2021)
====================

GPT-3 was steered by text placed before the input. Li and Liang made that context
continuous: they froze the whole model and trained :math:`L` extra keys and values in every
attention layer, which all the tokens can attend to,

.. math::

   \operatorname{Attn}(Q, K, V) \;\to\;
   \operatorname{softmax}\!\left(\frac{Q\,[P_K; K]^\top}{\sqrt{d_h}}\right)[P_V; V] ,

for :math:`2 L d` parameters per layer. Lester et al. trained only :math:`L` input
embeddings (*prompt tuning*) and found that the gap to full fine-tuning closes as the
pretrained model grows.

Tune prefixes of 1 to 16 positions on the upper-case task of
:doc:`/api/gallery/efficiency/adaptation/plot_11_lora`. This model is tiny, so expect the
gap to stay open.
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


def tune(model: nn.Module, lr: float) -> tuple[np.ndarray, float, int]:
    """Losses, test perplexity and trainable parameters after 300 steps."""
    params = ef.trainable_parameters(model)
    run = ef.train_lm(model, train, steps=300, batch=16, lr=lr, seed=0, params=params)
    return run.losses, ef.perplexity(model, test), sum(p.size for p in params)


# %%
# Prefix length
# -------------
# A prefix learns slowly, hence the larger learning rate. An adapter of similar size is the
# comparison.

lengths = [1, 4, 16]
models = {f"prefix L={n}": ef.apply_prefix(gpt, n) for n in lengths}
results = {name: tune(model, lr=3e-2) for name, model in models.items()}
results["adapters m=2"] = tune(ef.apply_adapters(gpt, 2), lr=1e-2)
for name, (_, p, n) in results.items():
    print(f"{name:13s} {n:5d} trainable parameters, perplexity {p:.2f}")
ppl = [results[f"prefix L={n}"][1] for n in lengths]
sizes = [results[f"prefix L={n}"][2] for n in lengths]
adapter = results["adapters m=2"][1]
assert ppl[0] > ppl[1] > ppl[2]  # longer prefixes help
assert ppl[0] < 0.3 * before  # 128 numbers already take most of the loss away
assert min(ppl) > 1.2 * adapter  # but on a tiny model a prefix stays behind an adapter

# %%
# An independent check
# --------------------
# Recompute one tuned attention layer with plain NumPy: the prefix adds columns to the score
# matrix that the causal mask never hides.

layer = models["prefix L=16"].blocks[0].attn
rng = np.random.default_rng(0)
x = rng.normal(size=(6, 32))
heads, width = 4, 8
q, k, v = (
    a.reshape(6, heads, width).transpose(1, 0, 2)
    for a in np.split(x @ layer.base.qkv.weight.data + layer.base.qkv.bias.data, 3, axis=1)
)
k = np.concatenate([layer.keys.data[0], k], axis=1)
v = np.concatenate([layer.values.data[0], v], axis=1)
scores = q @ k.transpose(0, 2, 1) / np.sqrt(width)
scores[:, np.triu(np.ones((6, 16 + 6), dtype=bool), 16 + 1)] = -np.inf
weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
weights /= weights.sum(axis=-1, keepdims=True)
out = (weights @ v).transpose(1, 0, 2).reshape(6, 32)
out = out @ layer.base.proj.weight.data + layer.base.proj.bias.data
with nn.no_grad():
    assert np.allclose(layer(nn.Tensor(x[None])).data[0], out)
assert sizes == [2 * 2 * n * 32 for n in lengths]  # 2 layers, keys and values

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_curves({k: r[0] for k, r in results.items()}, smooth=20, ax=ax1)
ax1.set_title("Training loss on upper-case text")
plots.plot_sweep(sizes, {"prefix tuning": ppl}, xlabel="trainable parameters", ax=ax2)
ax2.plot(results["adapters m=2"][2], adapter, "s", color="C3", label="adapters m=2")
ax2.set_xscale("log", base=2)
ax2.set_ylim(bottom=0)
ax2.legend()
ax2.set_title("Prefixes of 1, 4 and 16 positions")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Suppose every score is equal. What share of a token's attention goes to a prefix of length
# :math:`L` at position :math:`t`? By how much must the prefix scores exceed the others to
# hold half of the attention at :math:`t = 1000` with :math:`L = 10`?
#
# A worked solution is in :doc:`/exercises/efficiency`.
