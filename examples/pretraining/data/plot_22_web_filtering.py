r"""
Filtering web text: from CCNet and C4 to FineWeb (2019-2024)
============================================================

Most of a web crawl is not worth reading: menus, tables, advertisements, broken
encodings. Filters came in three generations. C4 and later Gopher used
hand-written rules, such as limits on the mean word length. CCNet scored each
page with a language model trained on Wikipedia and kept the pages of low
perplexity,

.. math:: \mathrm{PPL}(d) = \exp\Bigl(-\frac1n \sum_{i=1}^{n} \log p(c_i \mid c_{<i})\Bigr).

DataComp-LM and FineWeb-Edu trained a classifier on examples of the pages they
wanted.

Build a crawl that is 40% Shakespeare and 60% junk of five kinds, filter it in
all three ways, and train the same model on what is left.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import windows

T, STEPS, BATCH, LR = 32, 400, 16, 5e-3

# Shakespeare has no digits, and the tables are made of them.
corpus, val_text = datasets.shakespeare("train"), datasets.shakespeare("val")
tok = datasets.CharTokenizer.from_text(corpus + val_text + "0123456789")
val = tok.encode(val_text)
reference, held_out = val[: len(val) // 2], val[len(val) // 2 :]

web = pt.web_documents(2000, junk=0.6, seed=0)
kinds = np.array(web.kinds)
for kind in ("prose", *pt.JUNK_KINDS):
    print(f"{kind:9s}{web.texts[web.kinds.index(kind)][:60]!r}")

# %%
# Three generations of filter
# ---------------------------
# The perplexity model reads trusted text, and the classifier 300 labelled pages.

rules = np.array([all(pt.quality_rules(text).values()) for text in web.texts])

lm = pt.NGramPerplexity(reference, tok.vocab_size, order=4)
perplexity = np.array([lm.perplexity(tok.encode(text)) for text in web.texts])

labelled = pt.web_documents(300, junk=0.6, seed=7)
classifier = pt.QualityClassifier(labelled.texts, labelled.is_prose.astype(int))

filters = {
    "no filter": np.ones(len(kinds), dtype=bool),
    "rules": rules,
    "perplexity": perplexity <= np.quantile(perplexity, 0.4),
    "classifier": classifier.score(web.texts) > 0.5,
    "only prose": web.is_prose,
}
kept = {
    name: [keep[kinds == kind].mean() for kind in ("prose", *pt.JUNK_KINDS)]
    for name, keep in filters.items()
}

# %%
# Train on what each filter keeps
# -------------------------------

test = pt.causal_lm(windows(held_out, T + 1, 256, np.random.default_rng(0)))
loss = {}
for name, keep in filters.items():
    ids = tok.encode("\n".join(t for t, k in zip(web.texts, keep, strict=True) if k))
    model = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, T, seed=0)
    opt, rng = nn.AdamW(model.parameters(), lr=LR), np.random.default_rng(0)
    for step in range(STEPS):
        opt.lr = LR * min(1, (step + 1) / 20) * (1 + np.cos(np.pi * step / STEPS)) / 2
        opt.zero_grad()
        pt.objective_loss(model, pt.causal_lm(windows(ids, T + 1, BATCH, rng))).backward()
        opt.step()
    with nn.no_grad():
        loss[name] = pt.objective_loss(model, test).item()
    print(f"{name:11s} keeps {keep.sum():4d} documents, held-out loss {loss[name]:.3f}")

# Rules cannot see that the words are in the wrong order or that the text is spam.
assert kept["rules"][4] > 0.9 and kept["rules"][5] > 0.9
assert kept["classifier"][5] < 0.05
assert loss["only prose"] < loss["no filter"] - 0.08
assert max(loss["perplexity"], loss["classifier"]) < loss["no filter"] - 0.04

fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.6), width_ratios=(1.5, 1))
table = np.array(list(kept.values())[1:4])
ax.imshow(table, cmap="Blues", vmin=0, vmax=1.3, aspect="auto")
for (i, j), value in np.ndenumerate(table):
    ax.text(j, i, f"{value:.0%}", ha="center", va="center", color="w" if value > 0.8 else "k")
ax.set_xticks(range(6), ("prose", *pt.JUNK_KINDS))
ax.set_yticks(range(3), list(kept)[1:4])
ax.set_title("documents kept")
bx.barh(list(loss), list(loss.values()), color=["0.6", "C0", "C0", "C0", "C2"])
bx.set(xlim=(min(loss.values()) - 0.1, max(loss.values()) + 0.03), xlabel="loss on clean text")
bx.set_title(f"after {STEPS} steps")
bx.invert_yaxis()
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# The perplexity filter keeps the best 40%, which is the true share of prose.
# Nobody knows that share for a real crawl. Keep 20% and 80% instead: what
# fraction of the kept documents is prose, and how much of the prose is lost?
#
# A worked solution is in :doc:`/exercises/pretraining`.
