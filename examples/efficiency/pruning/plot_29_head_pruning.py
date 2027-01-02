r"""
Pruning heads and filters (2016-2019)
=====================================

Zeros scattered through a matrix save nothing on hardware that multiplies dense matrices. Li
et al. removed whole filters of a convolution, which leaves a smaller dense network. In a
Transformer the natural pieces are the attention heads. Michel, Levy and Neubig put a gate
:math:`\xi_h` on each head,

.. math::

   \operatorname{MHAtt}(x) = \sum_h \xi_h \operatorname{Att}_h(x), \qquad
   I_h = \mathbb E\left|\frac{\partial \mathcal L}{\partial \xi_h}\right| ,

and removed the heads with the smallest importance :math:`I_h`. Voita et al. learned the gates
with a sparsity penalty. Both found that many heads can go and that a few cannot. Test that on
the 8 heads of the trained TinyGPT, then remove hidden neurons by Li's rule.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import efficiency as ef
from generativeaikit import neural as nn
from generativeaikit.efficiency.visualizers import plots

model = ef.load_gpt()
train, val = ef.corpus("train"), ef.corpus("val")
base = ef.perplexity(model, val)
importance = ef.head_importance(model, train, batches=16)
ALL = [[0, 1, 2, 3], [0, 1, 2, 3]]

# %%
# One head at a time
# ------------------
# The importance comes from one sweep of backward passes. The true cost needs a new evaluation
# for each head.

alone = np.zeros((2, 4))
for layer in range(2):
    for head in range(4):
        keep = [list(h) for h in ALL]
        keep[layer].remove(head)
        alone[layer, head] = ef.perplexity(ef.prune_heads(model, keep), val)
        print(
            f"layer {layer} head {head}: importance {importance[layer, head]:.4f},"
            f" perplexity without it {alone[layer, head]:5.2f} (full model {base:.2f})"
        )
assert importance.argmax() == alone.argmax() == 0
assert importance.argmin() == alone.argmin() == 6

# %%
# The heads are far from equal: without the first head of layer 0 the perplexity nearly doubles,
# and without the third of layer 1 it rises by 3%.
#
# Head after head
# ---------------
# Remove them in order of importance, from either end, always leaving one per layer.


def sweep(order: np.ndarray) -> tuple[list[float], list[int]]:
    """Perplexity and parameter count as heads are removed in the given order."""
    keep = [list(h) for h in ALL]
    ppl, size = [base], [model.num_parameters()]
    for index in order:
        layer, head = divmod(int(index), 4)
        if len(keep[layer]) > 1:
            keep[layer].remove(head)
            small = ef.prune_heads(model, keep)
            ppl.append(ef.perplexity(small, val))
            size.append(small.num_parameters())
    return ppl, size


order = np.argsort(importance.ravel())
least, sizes = sweep(order)
most, _ = sweep(order[::-1])
for n, (a, b, size) in enumerate(zip(least, most, sizes, strict=True)):
    print(f"{n} heads removed: least important first {a:5.2f}, most {b:5.2f}, {size} parameters")
assert least[3] < 1.2 * base and all(a < b for a, b in zip(least[1:], most[1:], strict=True))

# %%
# Three of eight heads go for 16% in perplexity, without retraining. Hidden neurons are less
# forgiving in this small model, which has none to spare:

fractions = [0.0, 0.125, 0.25, 0.5]
neurons = [ef.perplexity(ef.prune_neurons(model, f), val) for f in fractions]
for f, ppl in zip(fractions, neurons, strict=True):
    print(f"{f:5.1%} of the neurons removed: perplexity {ppl:5.2f}")
assert neurons == sorted(neurons)

# %%
# An independent check
# --------------------
# A pruned layer must equal the full one with the other heads multiplied by zero, and the
# importance must equal the change in the loss when a gate moves a little.


def gated(layer: int, head: int, gate: float) -> nn.TinyGPT:
    """The full model with one head's output multiplied by ``gate``."""
    copy = ef.copy_model(model)
    width = copy.config.d_model // 4
    copy.blocks[layer].attn.proj.weight.data[head * width : (head + 1) * width] *= gate
    return copy


x = val[None, :32]
pruned = ef.prune_heads(model, [[1, 2, 3], [0, 1, 2, 3]])
assert np.allclose(pruned(x).data, gated(0, 0, 0.0)(x).data, rtol=1e-6, atol=1e-9)

start = np.random.default_rng(0).integers(0, val.size - 32, size=32)[:, None] + np.arange(32)
one = ef.head_importance(model, val, batches=1, batch=32, seed=0)
up, down = (float(gated(0, 0, g).loss(val[start], val[start + 1]).data) for g in (1.001, 0.999))
print(f"gradient {one[0, 0]:.6f}, finite difference {abs(up - down) / 0.002:.6f}")
assert np.isclose(one[0, 0], abs(up - down) / 0.002, rtol=1e-3)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
for layer, colour in enumerate(("C0", "C1")):
    ax1.scatter(importance[layer], alone[layer], color=colour, label=f"layer {layer}")
    for head in range(4):
        point = (importance[layer, head], alone[layer, head])
        ax1.annotate(str(head), point, xytext=(5, 4), textcoords="offset points")
ax1.axhline(base, color="0.5", linestyle="--", label="full model")
ax1.set_xlabel("importance $I_h$")
ax1.set_ylabel("perplexity without the head")
ax1.legend()
ax1.set_title("One head removed")
curves = {"least important first": least, "most important first": most}
plots.plot_sweep(range(7), curves, baseline=base, xlabel="heads removed", ax=ax2)
ax2.set_title("Heads removed one after another")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Two heads compute exactly the same output. What does removing one of them do to the layer,
# and what does removing both do? Can an importance measured one head at a time see this?
#
# A worked solution is in :doc:`/exercises/efficiency`.
