r"""
Greedy layer-wise pretraining (Bengio et al., 2006)
===================================================

Before 2006 a network with more than two hidden layers was usually worse than a
shallow one. A sigmoid has slope at most 1/4, so the gradient shrinks at every
layer on its way down and the first layers hardly move. Hinton, Osindero and Teh
trained deep networks anyway, one layer at a time and without labels. Bengio,
Lamblin, Popovici and Larochelle did the same with autoencoders. Layer
:math:`\ell` learns to rebuild the output of the layer below it,

.. math::

   h_\ell = \sigma(W_\ell h_{\ell-1} + b_\ell), \qquad
   \hat h_{\ell-1} = \sigma(W_\ell^\mathsf{T} h_\ell + c_\ell),

and the stack is then fine-tuned on the labels.

Train classifiers with 1, 3 and 5 sigmoid layers on 300 labelled digits, from
random weights and from layers pretrained on 3000 unlabelled ones.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit import pretraining as pt

DEPTHS, WIDTH, LABELLED = (1, 3, 5), 64, 300


def pixels(digits):
    x = digits.images.reshape(len(digits.images), -1)
    return (x - x.min()) / (x.max() - x.min())


train, test = datasets.digits(3000, size=8, seed=0), datasets.digits(1000, size=8, seed=1)
x, x_test = pixels(train), pixels(test)

# %%
# Fine-tune from both starting points
# -----------------------------------
# The gradient is recorded at the first step, before any label has been used.


def finetune(net, steps=600):
    opt = nn.SGD(net.parameters(), lr=0.1, momentum=0.9)
    rng = np.random.default_rng(0)
    for step in range(steps):
        rows = rng.integers(0, LABELLED, 32)
        opt.zero_grad()
        nn.cross_entropy(net(x[rows]), train.labels[rows]).backward()
        if step == 0:
            gradient = [np.linalg.norm(layer.weight.grad) for layer in net.hidden]
        opt.step()
    return np.mean(net(x_test).data.argmax(1) == test.labels), gradient


accuracy, gradient = {}, {}
for depth in DEPTHS:
    for start in ("random", "pretrained"):
        net = pt.DeepSigmoidNet([64] + [WIDTH] * depth + [10], seed=0)
        if start == "pretrained":
            pt.greedy_pretrain(net, x, steps=300, corruption=0.2)
        accuracy[start, depth], gradient[start, depth] = finetune(net)
        print(
            f"{depth} layers, {start:10s}: accuracy {accuracy[start, depth]:.3f}, "
            f"first-layer gradient {gradient[start, depth][0]:.1e}"
        )

# One layer needs no help. From three layers on, the random start stays at chance.
assert accuracy["random", 1] > 0.95
assert accuracy["random", 5] < 0.2
assert accuracy["pretrained", 5] > accuracy["random", 5] + 0.4
assert gradient["pretrained", 5][0] > 50 * gradient["random", 5][0]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(9, 3.4))
for start, color in (("random", "0.5"), ("pretrained", "C0")):
    ax.plot(DEPTHS, [accuracy[start, d] for d in DEPTHS], "o-", color=color, label=start)
    bx.semilogy(range(1, 6), gradient[start, 5], "o-", color=color, label=start)
ax.axhline(0.1, color="0.5", ls=":", lw=1)
ax.set(xlabel="hidden layers", ylabel="test accuracy", xticks=DEPTHS, ylim=(0, 1.03))
ax.legend(title="initial weights", loc="lower left")
bx.set(xlabel="layer, from the input", ylabel="gradient norm at step 1", xticks=range(1, 6))
bx.set_title("five hidden layers")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Swap the sigmoid for a remedy that came later. Give the five-layer network
# Glorot's initial weights, uniform in
# :math:`\pm 4\sqrt{6/(n_\mathrm{in} + n_\mathrm{out})}` for a sigmoid. Does it
# still need pretraining?
#
# A worked solution is in :doc:`/exercises/pretraining`.
