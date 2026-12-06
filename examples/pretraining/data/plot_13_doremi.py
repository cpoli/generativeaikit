r"""
Domain reweighting with DoReMi (Xie et al., 2023)
=================================================

A pretraining corpus is a mixture of domains (web, books, code, …), and the
mixture weights are usually set by hand. Xie et al. learned them with a small
*proxy* model. First train a *reference* model on the uniform mixture. Then
train the proxy with Group DRO: at every step, measure each domain's *excess
loss* over the reference and move the weights towards the domains where the
proxy lags most,

.. math::

   \lambda_i = \overline{\max(\ell_\theta - \ell_\text{ref},\ 0)}_{\,i},
   \qquad \alpha \leftarrow \operatorname{normalize}\bigl(\alpha \odot e^{\eta\lambda}\bigr),

with a little uniform smoothing. The average of the weights over the run is
the mixture for the real model. Domains that are easy (already learned) or
hopeless (pure noise) both have small excess loss and lose weight.

The four domains here are Shakespeare, balanced brackets, addition problems
and copy strings (:func:`generativeaikit.pretraining.utils.data.domain_texts`).
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import DOMAINS, domain_texts
from generativeaikit.pretraining.visualizers import plot_doremi_weights

L, STEPS = 33, 500

train_texts, test_texts = domain_texts(400, seed=0), domain_texts(200, seed=1)
tok = datasets.CharTokenizer.from_text("".join(train_texts.values()) + "".join(test_texts.values()))
train_ids = [tok.encode(train_texts[d]) for d in DOMAINS]
test_ids = [tok.encode(test_texts[d]) for d in DOMAINS]
for d in DOMAINS:
    print(f"{d:12s} {next(line for line in train_texts[d].splitlines()[1:] if line)!r}")


def model(seed=0):
    return pt.TinyTransformer(tok.vocab_size, 32, 2, 4, L - 1, seed=seed)


def train(weights, steps):
    m = model()
    opt = nn.AdamW(m.parameters(), lr=3e-3)
    draw = pt.mixture_sampler(train_ids, np.asarray(weights, dtype=float), 16, L)
    rng = np.random.default_rng(0)
    for _ in range(steps):
        opt.zero_grad()
        pt.objective_loss(m, pt.causal_lm(draw(rng))).backward()
        opt.step()
    return m


def per_domain_loss(m):
    rng = np.random.default_rng(3)
    with nn.no_grad():
        return np.array(
            [
                pt.token_losses(m, pt.mixture_sampler([d], np.ones(1), 128, L)(rng)).data.mean()
                for d in test_ids
            ]
        )


# %%
# Reference, then the proxy
# -------------------------

uniform = np.full(len(DOMAINS), 1 / len(DOMAINS))
reference = train(uniform, 300)
result = pt.doremi(model(seed=1), reference, train_ids, DOMAINS, steps=300, length=L, seed=0)
weights = dict(zip(DOMAINS, result.average.tolist(), strict=True))
print("DoReMi weights:", {d: round(w, 3) for d, w in weights.items()})
# Brackets are learned fast and lose weight; Shakespeare stays hard and gains it.
assert weights["dyck"] < 0.25 < weights["shakespeare"]
assert weights["shakespeare"] == max(weights.values())

# %%
# Train on the uniform and the DoReMi mixtures
# --------------------------------------------

losses = {"uniform": per_domain_loss(train(uniform, STEPS))}
losses["DoReMi"] = per_domain_loss(train(result.average, STEPS))
for name, values in losses.items():
    print(
        f"{name:8s} held-out loss per domain {values.round(3)}, "
        f"mean {values.mean():.3f}, worst {values.max():.3f}"
    )
flat, tuned = losses.values()
# Group DRO targets the worst domain: it improves, at no real cost to the mean.
assert tuned.max() < flat.max() - 0.05
assert tuned.mean() < flat.mean() + 0.05

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
plot_doremi_weights(result, ax=axes[0])
for k, (name, values) in enumerate(losses.items()):
    axes[1].bar(np.arange(len(DOMAINS)) + 0.4 * (k - 0.5), values, 0.4, label=name)
axes[1].set_xticks(np.arange(len(DOMAINS)), DOMAINS)
axes[1].set_ylabel("held-out loss per token")
axes[1].legend()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Add a fifth domain of uniformly random characters. What weight does DoReMi
# give it, and why does the excess loss, not the loss itself, decide?
#
# A worked solution is in :doc:`/exercises/pretraining`.
