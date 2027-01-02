r"""
Domain-adaptive pretraining (Gururangan et al., 2020)
=====================================================

"Don't stop pretraining": before fine-tuning a general model on a task, continue
its pretraining on unlabelled text from the domain of the task. Gururangan and
co-authors did this to RoBERTa for biomedical papers, computer science, news and
reviews. The gains were consistent in every domain but news, the one closest to the
original corpus. They compared domains by how much of their vocabulary they share,
measured here on characters:

.. math:: o(A, B) = \frac{|V_A \cap V_B|}{|V_A \cup V_B|}.

Pretrain one small model on Shakespeare and continue it on three other domains:
repeated digit strings, balanced brackets and sums. Then freeze each model and
probe it on a task in each domain: has a tenth of the characters been replaced?
"""

# %%
import copy

import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import domain_texts, windows

T, DOMAINS = 32, ("copy", "arithmetic", "dyck")

texts = domain_texts(3000, seed=0)
shakespeare = datasets.shakespeare("train")
tok = datasets.CharTokenizer.from_text(shakespeare + "".join(texts.values()))
data = {name: tok.encode(texts[name]) for name in DOMAINS}
for name in DOMAINS:
    print(f"{name:11s}{texts[name][:45]!r}")


def train(model, ids, steps, lr):
    opt, rng = nn.AdamW(model.parameters(), lr=lr), np.random.default_rng(0)
    for step in range(steps):
        opt.lr = lr * min(1, (step + 1) / 20) * (1 + np.cos(np.pi * step / steps)) / 2
        opt.zero_grad()
        pt.objective_loss(model, pt.causal_lm(windows(ids, T + 1, 16, rng))).backward()
        opt.step()
    return model


# %%
# Pretrain once, then continue on each domain
# -------------------------------------------

base = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, T, seed=0)
train(base, tok.encode(shakespeare), 800, 5e-3)
models = {"none": base}
for name in DOMAINS:
    models[name] = train(copy.deepcopy(base), data[name], 300, 3e-3)

# %%
# Probe every model on every task
# -------------------------------
# Accuracy is averaged over five training sets of 200 labelled windows.

accuracy = np.empty((len(models), len(DOMAINS)))
for j, task in enumerate(DOMAINS):
    test = pt.corruption_task(data[task], tok.vocab_size, 1000, T, rate=0.1, seed=99)
    train_sets = [
        pt.corruption_task(data[task], tok.vocab_size, 200, T, rate=0.1, seed=s) for s in range(5)
    ]
    for i, model in enumerate(models.values()):
        features = pt.pooled_features(model, test.ids)
        accuracy[i, j] = np.mean(
            [
                pt.linear_probe(
                    pt.pooled_features(model, t.ids), t.labels, features, test.labels, ridge=1.0
                ).test_accuracy
                for t in train_sets
            ]
        )
gain = 100 * (accuracy[1:] - accuracy[0])

characters = {name: set(texts[name]) for name in DOMAINS}
overlap = np.array(
    [
        [
            100 * len(characters[a] & characters[b]) / len(characters[a] | characters[b])
            for b in DOMAINS
        ]
        for a in DOMAINS
    ]
)
print("accuracy without adaptation:", accuracy[0].round(3))
print("gain in points, one row per domain of adaptation:")
print(gain.round(1))

# Each domain helps its own task. The two domains made of digits also help each
# other; brackets and digits share nothing, and adapting to one hurts the other.
own, digits = np.diag(gain), gain[:2, :2]
assert own.min() > 0
assert digits.min() > 3
assert max(gain[2, :2].max(), gain[:2, 2].max()) < 0

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
panels = (
    (gain, "gain in probe accuracy (points)", "RdBu", -12, 12, "+.1f"),
    (overlap, "shared characters (%)", "Blues", 0, 130, ".0f"),
)
for ax, (values, title, cmap, low, high, fmt) in zip(axes, panels, strict=True):
    ax.imshow(values, cmap=cmap, vmin=low, vmax=high, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        color = "w" if value > 0.65 * high else "k"
        ax.text(j, i, format(value, fmt), ha="center", va="center", color=color)
    ax.set_xticks(range(3), DOMAINS)
    ax.set_yticks(range(3), DOMAINS)
    ax.set(title=title, xlabel="domain of the task")
axes[0].set_ylabel("domain of adaptation")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# What does adaptation cost? Measure the next-character loss on Shakespeare
# before and after 300 steps on sums.
#
# A worked solution is in :doc:`/exercises/pretraining`.
