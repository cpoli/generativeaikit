r"""
Duplicated data and verbatim memorization (Carlini et al.; Lee et al., 2021)
============================================================================

Web corpora repeat themselves: boilerplate, mirrored pages, licences. Carlini
et al. (2021) showed that a language model can be prompted to emit training
text verbatim, and Kandpal, Lee et al. found that extraction depends steeply on
how many times a sequence was duplicated. Lee et al. (2022) removed every
repeated substring of at least 50 tokens (*ExactSubstr*) and found that the
deduplicated models emit memorized text about ten times less often, and
train no worse.

Insert random 24-letter "secrets" into Shakespeare 1 to 64 times each, train
on the result, and prompt with the first half of each secret: is the second
half extracted exactly by greedy decoding? Then deduplicate and retrain. A
secret is random, so its second half can only come from memory:

.. math::

   \text{extraction rate}(c) = \Pr\bigl[\operatorname{greedy}(x_{1:12}) = x_{13:24}
   \;\big|\; x \text{ seen } c \text{ times}\bigr].
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from generativeaikit import datasets
from generativeaikit import neural as nn
from generativeaikit import pretraining as pt
from generativeaikit.pretraining.utils import shakespeare_ids, windows
from generativeaikit.pretraining.visualizers import plot_extraction

T, STEPS, PER = 32, 1000, 4
COPIES = (1, 2, 4, 8, 16, 32, 64)

tok, _ = shakespeare_ids("train")
text = datasets.shakespeare("train")[:50_000]
rng = np.random.default_rng(0)
letters = list("abcdefghijklmnopqrstuvwxyz")
secrets = {c: ["".join(rng.choice(letters, 24)) + "\n" for _ in range(PER)] for c in COPIES}
for i, (copies, group) in enumerate(secrets.items()):
    for j, secret in enumerate(group):
        text = pt.insert_copies(text, secret, copies, seed=10 * i + j)
print(f"{len(text):,} characters, {PER} secrets at each of {COPIES} copies")
print("one secret:", repr(secrets[64][0]))


def train(corpus):
    ids = tok.encode(corpus)
    model = pt.TinyTransformer(tok.vocab_size, 32, 2, 4, T, seed=0)
    opt = nn.AdamW(model.parameters(), lr=3e-3)
    rng = np.random.default_rng(0)
    for _ in range(STEPS):
        opt.zero_grad()
        pt.objective_loss(model, pt.causal_lm(windows(ids, T + 1, 16, rng))).backward()
        opt.step()
    return model


def extraction_rates(model):
    rates = []
    for group in secrets.values():
        encoded = tok.encode("".join(group)).reshape(PER, 25)
        rates.append(pt.extraction(model, encoded[:, :12], encoded[:, 12:24], T).rate)
    return np.array(rates)


# %%
# Train on the duplicated corpus
# ------------------------------

duplicated = extraction_rates(train(text))
print("extraction rate by copies:", dict(zip(COPIES, duplicated.round(2).tolist(), strict=True)))
# Seen once or twice, a secret is safe; seen dozens of times, it comes out.
assert duplicated[:2].max() == 0.0 and duplicated[-1] == 1.0
assert np.all(np.diff(duplicated) >= 0)

# %%
# Deduplicate and retrain
# -----------------------
# Every repeat of a 24-character window goes, so each secret keeps at most one
# copy. The scan also finds repeats in Shakespeare itself (speaker names,
# refrains), and a removed span can clip the edge of a neighbouring secret.

dedup = pt.dedup_exact(text, min_length=24)
inserted = sum(c * PER * 25 for c in COPIES)
print(f"removed {dedup.removed:,} characters; the inserted copies were {inserted:,}")
assert all(dedup.text.count(s[:-1]) <= 1 for group in secrets.values() for s in group)
deduplicated = extraction_rates(train(dedup.text))
print("after dedup:", dict(zip(COPIES, deduplicated.round(2).tolist(), strict=True)))
assert deduplicated.max() == 0.0

fig, ax = plt.subplots(figsize=(6, 3.6))
plot_extraction(COPIES, {"duplicated": duplicated, "after deduplication": deduplicated}, ax=ax)
fig.tight_layout()

plt.show()

# %%
# Exercise
# --------
# Extraction here is all-or-nothing on 12 characters. Use ``matched`` (the
# fraction reproduced before the first error) instead of ``exact``: at which
# number of copies does memorization *begin*?
#
# A worked solution is in :doc:`/exercises/pretraining`.
