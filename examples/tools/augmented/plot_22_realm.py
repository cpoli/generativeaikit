r"""
REALM: learning to retrieve from the language-modelling loss (2020)
===================================================================

Guu and colleagues trained the retriever with no labelled passages. The retrieved document
:math:`z` is a hidden variable, and the loss is the marginal likelihood of the answer,

.. math::

   p(y \mid x) = \sum_z p(z \mid x)\, p(y \mid x, z), \qquad
   \frac{\partial \log p(y \mid x)}{\partial s_z} = p(z \mid x, y) - p(z \mid x),

where :math:`s_z` is the retrieval score. A document that explains the answer better than
expected gets a higher score.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

import generativeaikit
from generativeaikit.tools.visualizers import plots

tl = generativeaikit.tools

# %%
# Retrieval without labels
# ------------------------
# Each of 64 documents states a value for one key, and a query asks for the value of a key.
# Training uses 48 keys; the loss sees answers, never which document held them. If the values
# never change, the reader can memorise answers and the retriever learns nothing. If each step
# uses a new edition of the documents with new values, only looking them up works, and the
# retriever also finds the 16 held-out keys.

split = np.random.default_rng(0).permutation(64)
train, held_out = split[:48], split[48:]
models, recall = {}, {}
for name, editions in (("one edition", False), ("new editions", True)):
    model = tl.RealmModel(seed=0)
    tl.train_realm(model, train, editions=editions)
    models[name] = model
    recall[f"{name}\ntrained keys"] = model.recall(train)
    recall[f"{name}\nheld-out keys"] = model.recall(held_out)
for name, r in recall.items():
    print(name.replace("\n", ", "), f"recall@1 = {r:.2f}")
assert recall["new editions\nheld-out keys"] > 0.9
assert recall["one edition\ntrained keys"] < 0.3

# %%
# The signal
# ----------
# The gain of each document for one query, before training. The documents that state the right
# value gain and the others lose; over many editions only the right document gains steadily.

query = int(train[0])
rng = np.random.default_rng(1)
fresh = tl.RealmModel(seed=0)
prior = np.exp(fresh.log_prior(np.array([query])).data[0])
gains = []
for _ in range(200):
    values = rng.integers(0, 8, 64)
    # A reader that has learned to copy the document's value with probability 0.9.
    likelihood = np.where(values == values[query], 0.9, 0.1 / 7)
    gains.append(tl.document_gain(prior, likelihood))
gains = np.array(gains)
print("sum of the gains:", f"{abs(gains.sum(axis=1)).max():.0e}")
print("largest mean gain at document", gains.mean(axis=0).argmax(), "for query", query)
assert np.allclose(gains.sum(axis=1), 0, atol=1e-12)
assert gains.mean(axis=0).argmax() == query

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
plots.plot_rates(recall, ylabel="recall@1", ax=axes[0])
colors = np.where(np.arange(64) == query, "C1", "C0")
axes[1].bar(np.arange(64), gains.mean(axis=0), color=colors)
axes[1].set_xlabel("document (orange: the right one)")
axes[1].set_ylabel("mean gain")
axes[1].set_title("Averaged over 200 editions")
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Three documents have prior probabilities 0.5, 0.3 and 0.2, and give the right answer with
# probabilities 0.1, 0.8 and 0.1. Compute the gain of each. When are all gains zero?
#
# A worked solution is in :doc:`/exercises/tools`.
