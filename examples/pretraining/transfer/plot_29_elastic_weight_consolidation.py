r"""
Elastic weight consolidation (Kirkpatrick et al., 2017)
=======================================================

Continue pretraining on a new kind of text and the model forgets the old one.
Elastic weight consolidation approximates what the old data says about the
weights by a Gaussian around their old values :math:`\theta^*`, with the Fisher
information :math:`F_i` as its precision, and adds that to the new loss:

.. math::

   L(\theta) = L_\text{new}(\theta)
   + \frac{\lambda}{2} \sum_i F_i (\theta_i - \theta_i^*)^2 .

Weights that the old data does not care about move freely; the others are held
by stiff springs. Here a character model learns Shakespeare, then addition
problems. The control is an ordinary L2 pull with every :math:`F_i` replaced by
the mean, so that only the *distribution* of the stiffness differs.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.systems.forgetting import ewc_penalty, fisher_diagonal
from generativeaikit.pretraining.utils import domain_texts, windows

T = 32
plays = datasets.shakespeare("train")
sums = domain_texts(4000, seed=0)["arithmetic"]
tok = datasets.CharTokenizer.from_text(plays + datasets.shakespeare("val") + sums)
old, new = tok.encode(plays), tok.encode(sums)
held = np.random.default_rng(9)
test_old = pt.causal_lm(windows(tok.encode(datasets.shakespeare("val")), T + 1, 256, held))
test_new = pt.causal_lm(
    windows(tok.encode(domain_texts(1000, seed=1)["arithmetic"]), T + 1, 256, held)
)


def evaluate(model):
    with nn.no_grad():
        return [pt.objective_loss(model, b).item() for b in (test_old, test_new)]


def train(model, ids, steps, lr, penalty=None, seed=0):
    opt, rng = nn.AdamW(model.parameters(), lr=lr, weight_decay=0.0), np.random.default_rng(seed)
    for _ in range(steps):
        opt.zero_grad()
        loss = pt.objective_loss(model, pt.causal_lm(windows(ids, T + 1, 16, rng)))
        (loss if penalty is None else loss + penalty(model)).backward()
        opt.step()


# %%
# Learn the plays and measure what matters to them
# ------------------------------------------------

model = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, T, seed=0)
train(model, old, 2000, 3e-3)
anchor = {name: value.copy() for name, value in model.state_dict().items()}
before = evaluate(model)
fisher = fisher_diagonal(model, windows(old, T + 1, 300, np.random.default_rng(1)))
mean = sum(F.sum() for F in fisher.values()) / sum(F.size for F in fisher.values())
flat = {name: np.full(F.shape, mean) for name, F in fisher.items()}

# %%
# Continue on sums, with and without springs
# ------------------------------------------

strengths = [0.03, 0.1, 0.3, 1.0]


def continued(importance, strength):
    m = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, T, seed=0)
    m.load_state_dict({name: value.copy() for name, value in anchor.items()})
    spring = None
    if importance is not None:
        spring = lambda m: ewc_penalty(m, anchor, importance, strength)  # noqa: E731
    train(m, new, 400, 1e-3, spring, seed=2)
    return evaluate(m)


plain = continued(None, 0.0)
ewc = np.array([continued(fisher, s) for s in strengths])
l2 = np.array([continued(flat, s) for s in strengths])
print(f"before           plays {before[0]:.2f}, sums {before[1]:.2f}")
print(f"no penalty       plays {plain[0]:.2f}, sums {plain[1]:.2f}")
for s, a, b in zip(strengths, ewc, l2, strict=True):
    print(f"lambda {s:<9g} EWC {a[0]:.2f}, {a[1]:.2f}    L2 {b[0]:.2f}, {b[1]:.2f}")

forgotten = plain[0] - before[0]
assert forgotten > 0.5
assert ewc[2, 0] - before[0] < 0.35 * forgotten  # most of the plays are kept
assert ewc[2, 1] < plain[1] + 0.1  # and the sums are still learned
assert np.all(ewc[1:] < l2[1:])  # better than L2 on both, at every strength from 0.1

fig, ax = plt.subplots(figsize=(6.4, 4))
ax.plot(ewc[:, 1], ewc[:, 0], "o-", label="EWC")
ax.plot(l2[:, 1], l2[:, 0], "s-", label="L2 to the old weights")
ax.plot(plain[1], plain[0], "k^", label="no penalty")
ax.axhline(before[0], color="gray", ls=":", label="before continuing")
ax.set(
    xlabel="loss on sums (new)",
    ylabel="loss on plays (old)",
    title="Lower left is better: learning without forgetting",
)
ax.legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Rehearsal is the simple alternative: mix some of the old text into the new
# batches. Continue with a quarter of each batch drawn from the plays. How does it
# compare with EWC, and when can it not be used?
#
# A worked solution is in :doc:`/exercises/pretraining`.
